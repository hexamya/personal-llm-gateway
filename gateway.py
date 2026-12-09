"""Private, single-process OpenAI-compatible gateway for local Ollama."""
import asyncio
import hmac
import json
import os
import sqlite3
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError

UPSTREAM = "http://127.0.0.1:11434"
MAX_BODY = 65536

class Message(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: str
    content: str

class Chat(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: str = Field(min_length=1, max_length=100)
    messages: list[Message] = Field(min_length=1,max_length=64)
    stream: bool = False
    max_tokens: int = Field(default=512,ge=1,le=2048)
    temperature: float = Field(default=0.2,ge=0,le=2)
    top_p: float = Field(default=1.0,gt=0,le=1)
    stream_options: dict[str,Any] | None = None

def error(status, message, kind="invalid_request_error"):
    return JSONResponse(status_code=status,content={"error":{"message":message,"type":kind,"code":str(status)}})

class Ledger:
    def __init__(self,path):
        self.path=Path(path)
        self.path.parent.mkdir(parents=True,exist_ok=True)
        with self.connect() as db:
            db.execute("CREATE TABLE IF NOT EXISTS usage (created INTEGER NOT NULL, model TEXT NOT NULL, status TEXT NOT NULL, elapsed_ms INTEGER NOT NULL, prompt_tokens INTEGER, completion_tokens INTEGER)")
    def connect(self):
        return sqlite3.connect(self.path,timeout=5)
    def record(self,model,status,elapsed,usage=None):
        usage=usage if isinstance(usage,dict) else {}
        def count(name):
            n=usage.get(name)
            return n if type(n) is int and n>=0 else None
        with self.connect() as db:
            db.execute("INSERT INTO usage VALUES (?,?,?,?,?,?)",(int(time.time()),model,status,round(elapsed*1000),count("prompt_tokens"),count("completion_tokens")))
    def summary(self):
        with self.connect() as db:
            row=db.execute("SELECT count(*),coalesce(sum(status='ok'),0),coalesce(sum(prompt_tokens),0),coalesce(sum(completion_tokens),0),count(prompt_tokens),round(avg(elapsed_ms),1) FROM usage").fetchone()
        return dict(zip(("requests","successful","prompt_tokens","completion_tokens","requests_with_prompt_usage","average_latency_ms"),row))

class Gate:
    # Single event loop/worker only. Bound in-flight and waiting requests.
    def __init__(self,max_waiting=3):
        self.lock=asyncio.Semaphore(1);self.waiting=0;self.max_waiting=max_waiting
    async def acquire(self):
        if self.waiting >= self.max_waiting+1: return False
        self.waiting+=1
        try:
            await asyncio.wait_for(self.lock.acquire(),timeout=30)
            return True
        except TimeoutError:
            return False
        finally:
            self.waiting-=1
    def release(self): self.lock.release()

def create_app(api_key=None, models=None, db_path=None, transport=None):
    @asynccontextmanager
    async def lifespan(app):
        key=api_key if api_key is not None else os.environ.get("GATEWAY_API_KEY","")
        if len(key)<32: raise RuntimeError("Set GATEWAY_API_KEY to a random secret of at least 32 characters")
        names=models if models is not None else os.environ.get("GATEWAY_MODELS","qwen3.5:9b").split(",")
        app.state.key=key
        app.state.models=tuple(dict.fromkeys(x.strip() for x in names if x.strip() and not x.strip().endswith("-cloud") and ":" in x))
        if not app.state.models: raise RuntimeError("No allowed local models")
        app.state.gate=Gate()
        app.state.ledger=Ledger(db_path or os.environ.get("GATEWAY_DB",str(Path.home()/".personal-llm-gateway"/"usage.sqlite3")))
        async with httpx.AsyncClient(base_url=UPSTREAM,timeout=httpx.Timeout(300,connect=5),transport=transport,trust_env=False) as client:
            app.state.client=client
            yield
    app=FastAPI(title="Personal LLM Gateway",version="0.1.0",lifespan=lifespan,docs_url=None,redoc_url=None,openapi_url=None)

    @app.middleware("http")
    async def authenticate(request: Request,call_next):
        # No unauthenticated routes; reject duplicate Authorization headers.
        supplied=request.headers.getlist("authorization")
        expected="Bearer "+request.app.state.key
        if len(supplied)!=1 or not hmac.compare_digest(supplied[0].encode(),expected.encode()):
            return error(401,"Invalid API key","authentication_error")
        return await call_next(request)

    @app.get("/health")
    async def health(request: Request):
        try:
            r=await request.app.state.client.get("/api/version")
            r.raise_for_status()
            return {"status":"ok","ollama":r.json().get("version")}
        except (httpx.HTTPError,ValueError):
            return error(503,"Local Ollama is unavailable","server_error")

    @app.get("/v1/models")
    async def list_models(request: Request):
        try:
            r=await request.app.state.client.get("/api/tags");r.raise_for_status()
            installed={m.get("name") for m in r.json().get("models",[])}
        except (httpx.HTTPError,ValueError):
            return error(503,"Local Ollama is unavailable","server_error")
        return {"object":"list","data":[{"id":m,"object":"model","created":0,"owned_by":"local"} for m in request.app.state.models if m in installed]}

    @app.get("/usage")
    async def usage(request: Request):
        return request.app.state.ledger.summary()

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        buf=bytearray()
        async for chunk in request.stream():
            if len(buf)+len(chunk)>MAX_BODY: return error(413,"Request body too large")
            buf.extend(chunk)
        try:
            data=Chat.model_validate_json(bytes(buf))
        except ValidationError:
            return error(400,"Invalid or unsupported chat request")
        if data.model not in app.state.models: return error(404,"Model is not allowed")
        if any(m.role not in ("system","user","assistant") for m in data.messages): return error(400,"Unsupported message role")
        if sum(len(m.content) for m in data.messages)>24000: return error(400,"Input exceeds character limit")
        if data.stream_options is not None and (not data.stream or set(data.stream_options)!={"include_usage"} or type(data.stream_options["include_usage"]) is not bool):
            return error(400,"Unsupported stream options")
        if not await app.state.gate.acquire(): return error(429,"Inference queue is full or timed out","rate_limit_error")
        start=time.monotonic(); ledger=app.state.ledger; upstream=None; handed_off=False
        def record(status,usage=None):
            try: ledger.record(data.model,status,time.monotonic()-start,usage)
            except sqlite3.Error: pass
        try:
            # Native Ollama chat keeps inference configuration controlled by the gateway.
            payload={"model":data.model,"messages":[m.model_dump() for m in data.messages],"stream":data.stream,"think":False,"options":{"num_ctx":8192,"num_predict":data.max_tokens,"temperature":data.temperature,"top_p":data.top_p}}
            req=app.state.client.build_request("POST","/api/chat",json=payload)
            upstream=await app.state.client.send(req,stream=True)
            if upstream.status_code!=200:
                record("upstream_error")
                return error(502,"Local model rejected the request","server_error")
            completion_id="chatcmpl-"+os.urandom(12).hex()
            created=int(time.time())
            common={"id":completion_id,"created":created,"model":data.model}
            def counts(event):
                p=event.get("prompt_eval_count");c=event.get("eval_count")
                if type(p) is int and type(c) is int: return {"prompt_tokens":p,"completion_tokens":c,"total_tokens":p+c}
                return None
            def finish(event): return "length" if event.get("done_reason")=="length" else "stop"
            if not data.stream:
                body=json.loads(await upstream.aread())
                if not body.get("done") or "error" in body: raise ValueError("incomplete")
                u=counts(body)
                response={**common,"object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":body["message"]["content"]},"finish_reason":finish(body)}]}
                if u is not None: response["usage"]=u
                record("ok",u)
                return response
            async def generate():
                status="interrupted";u=None
                def sse(obj): return "data: "+json.dumps(obj,ensure_ascii=False)+"\n\n"
                def packet(delta,reason=None): return {**common,"object":"chat.completion.chunk","choices":[{"index":0,"delta":delta,"finish_reason":reason}]}
                try:
                    yield sse(packet({"role":"assistant","content":""}))
                    async for line in upstream.aiter_lines():
                        if not line: continue
                        event=json.loads(line)
                        if "error" in event: raise ValueError("upstream failure")
                        content=event.get("message",{}).get("content","")
                        if content: yield sse(packet({"content":content}))
                        if event.get("done"):
                            u=counts(event);yield sse(packet({},finish(event)))
                            if (data.stream_options or {}).get("include_usage") and u is not None:
                                yield sse({**common,"object":"chat.completion.chunk","choices":[],"usage":u})
                            status="ok";yield "data: [DONE]\n\n";return
                    raise ValueError("incomplete")
                except (httpx.HTTPError,ValueError,KeyError,TypeError):
                    status="stream_error"
                    yield sse({"error":{"message":"Local inference stream interrupted","type":"server_error"}})
                finally:
                    try: await upstream.aclose()
                    finally:
                        app.state.gate.release();record(status,u)
            response=StreamingResponse(generate(),media_type="text/event-stream",headers={"Cache-Control":"no-cache","X-Accel-Buffering":"no"})
            handed_off=True
            return response
        except (httpx.HTTPError,ValueError,KeyError,TypeError):
            record("upstream_error")
            return error(502,"Local inference failed","server_error")
        finally:
            if not handed_off:
                try:
                    if upstream is not None: await upstream.aclose()
                finally: app.state.gate.release()
    return app

app=create_app()
