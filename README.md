# Personal LLM Gateway

A single-user, self-hosted, OpenAI-compatible API for local Ollama models. FastAPI, SQLite usage metadata, bearer-key authentication, streaming SSE and bounded inference queue. Based on the Qwen CPU experiments in [local-llm-lab](https://github.com/hexamya/local-llm-lab).

## Quick start (Linux / Codespaces development)

Use a machine with preferably at least 16 GB of RAM for the 9B model and 8K context; actual requirements vary. Codespaces is for temporary development/testing, not production hosting. Check machine type, remaining included quota and spending limit before creating a codespace. The devcontainer installs Python dependencies only; it does not automatically download a model or start a server.

1. Install Ollama from its official instructions at https://ollama.com/download/linux.
2. In a terminal, run:

```bash
OLLAMA_HOST=127.0.0.1:11434 OLLAMA_NO_CLOUD=1 ollama serve
```

If Ollama is already running, configure that instance for localhost and cloud disabled instead. In a separate terminal:

```bash
ollama pull qwen3.5:9b
python -m pip install -r requirements.txt
read -rsp 'Gateway secret (at least 32 random characters): ' GATEWAY_API_KEY; echo
export GATEWAY_API_KEY
python -m uvicorn gateway:app --host 127.0.0.1 --port 8000 --workers 1 --no-access-log
```

Generate and store a random key in a password manager first. For local Windows use PowerShell environment variables and the same uvicorn command. Do not commit keys or expose Ollama port 11434. Keep the Codespaces port private. To call the gateway from your computer while the codespace is running, use the authenticated GitHub CLI port forwarding command (install gh, log in, then choose your codespace):

```bash
gh codespace ports forward 8000:8000 -c YOUR_CODESPACE_NAME
```

Keep the forwarding terminal open. Your local SDK then uses localhost:8000; do not make the port public. Check forwarding and connectivity in your actual environment.

## OpenAI SDK

Install the OpenAI Python SDK in the client environment and set the same GATEWAY_API_KEY locally:

```python
import os
from openai import OpenAI

client = OpenAI(base_url='http://127.0.0.1:8000/v1', api_key=os.environ['GATEWAY_API_KEY'])
response = client.chat.completions.create(model='qwen3.5:9b', messages=[{'role':'user','content':'Hello!'}], max_tokens=128)
print(response.choices[0].message.content)
```

Use stream=True for SSE; stream_options={"include_usage": True} requests token counts if Ollama supplies them. Other endpoints: GET /v1/models, GET /health and GET /usage (all require bearer auth).

## Scope and privacy

The gateway implements text-only chat completions and models listing, not the entire OpenAI API. No tool calling, embeddings, vision, Responses API or multiple choices in v0.1. Unknown fields fail explicitly. Allowed models are configured in GATEWAY_MODELS; pull only trusted local model tags, keep Ollama cloud disabled. A single inference slot, bounded queue, input/output limits, and upstream timeouts protect resources. Character limits are not exact token counts. Context is fixed at 8192, thinking disabled. Prompt and completion bodies are not stored by the gateway; SQLite records model, status, elapsed time and available token counts under the user's home directory. Protect the host, logs and database; running in Codespaces means processing on a cloud VM rather than your personal computer. No production hardening or multi-user isolation. Never expose the unauthenticated Ollama port. Public source does not require a public API.

## Tests

```bash
python -m unittest discover -s tests -v
```

CI uses a mock Ollama HTTP transport and no model downloads. A live model smoke test and Codespaces forwarding are separate manual checks. Stop the codespace when done to conserve compute quota.
