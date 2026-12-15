import httpx
from app.core.config import Settings
from app.llm.client import LLMClient

s = Settings()
print("provider=", s.model_provider)
print("model_id=", s.model_id)
print("ollama_base_url=", s.ollama_base_url)

# quick connectivity check
try:
    r = httpx.get(s.ollama_base_url.rstrip('/') + '/api/tags', timeout=5.0)
    print("ollama_tags_status=", r.status_code)
except Exception as e:
    print("ollama_tags_error=", e)

llm = LLMClient(s)
res = llm.generate("Reply with exactly: AETHER OK")
print("used_fallback=", res.used_fallback)
print("text=")
print(res.text)
