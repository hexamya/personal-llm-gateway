import json
import tempfile
import unittest
from pathlib import Path
import httpx
from fastapi.testclient import TestClient
from gateway import create_app

KEY="test-only-key-"+"x"*32
HEAD={"Authorization":"Bearer "+KEY}
MODEL="qwen3.5:9b"
BODY={"model":MODEL,"messages":[{"role":"user","content":"hello"}]}
def mock(req):
    if req.url.path=="/api/version": return httpx.Response(200,json={"version":"test"})
    if req.url.path=="/api/tags": return httpx.Response(200,json={"models":[{"name":MODEL},{"name":"other:1b"}]})
    b=json.loads(req.content)
    assert b["think"] is False and b["options"]["num_ctx"]==8192
    final={"done":True,"done_reason":"stop","message":{"content":"hello"},"prompt_eval_count":10,"eval_count":2}
    if b["stream"]:
        return httpx.Response(200,content=(json.dumps({"message":{"content":"hello"},"done":False})+"\n"+json.dumps({**final,"message":{"content":""}})+"\n").encode())
    return httpx.Response(200,json=final)

class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.client=TestClient(create_app(KEY,[MODEL],Path(self.tmp.name)/"db.sqlite",httpx.MockTransport(mock)))
        self.client.__enter__()
    def tearDown(self):
        self.client.__exit__(None,None,None); self.tmp.cleanup()
    def test_auth(self):
        self.assertEqual(self.client.get("/v1/models").status_code,401)
        self.assertEqual(self.client.get("/health",headers={"Authorization":"Bearer wrong"}).status_code,401)
    def test_health(self):
        self.assertEqual(self.client.get("/health",headers=HEAD).json()["status"],"ok")
    def test_models(self):
        self.assertEqual([m["id"] for m in self.client.get("/v1/models",headers=HEAD).json()["data"]],[MODEL])
    def test_chat(self):
        r=self.client.post("/v1/chat/completions",headers=HEAD,json=BODY)
        self.assertEqual(r.status_code,200)
        self.assertEqual(r.json()["choices"][0]["message"]["content"],"hello")
        self.assertEqual(r.json()["usage"]["total_tokens"],12)
        u=self.client.get("/usage",headers=HEAD).json()
        self.assertEqual(u["requests"],1);self.assertEqual(u["completion_tokens"],2)
    def test_stream(self):
        r=self.client.post("/v1/chat/completions",headers=HEAD,json={**BODY,"stream":True,"stream_options":{"include_usage":True}})
        self.assertEqual(r.status_code,200);self.assertIn("data: [DONE]",r.text);self.assertIn('"total_tokens": 12',r.text)
        self.assertEqual(self.client.get("/usage",headers=HEAD).json()["successful"],1)
    def test_unknown_model(self):
        self.assertEqual(self.client.post("/v1/chat/completions",headers=HEAD,json={**BODY,"model":"other:1b"}).status_code,404)
    def test_unsupported(self):
        self.assertEqual(self.client.post("/v1/chat/completions",headers=HEAD,json={**BODY,"tools":[]}).status_code,400)
    def test_limit(self):
        self.assertEqual(self.client.post("/v1/chat/completions",headers=HEAD,json={**BODY,"max_tokens":5000}).status_code,400)
        self.assertEqual(self.client.post("/v1/chat/completions",headers=HEAD,content="x"*70000).status_code,413)
    def test_fail_closed(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(RuntimeError):
                with TestClient(create_app("",[MODEL],Path(d)/"db")): pass
