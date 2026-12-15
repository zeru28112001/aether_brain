from app.core.config import Settings
from app.llm.client import LLMClient

s = Settings()
llm = LLMClient(s)
res = llm.generate("Reply with exactly: AETHER OK")
print("model_id=", res.model_id)
print("used_fallback=", res.used_fallback)
print("text=")
print(res.text)
