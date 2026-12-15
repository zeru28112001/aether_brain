# Myanmar LoRA Training Data (MLX-LM)

Place JSONL files in this folder:
- `train.jsonl`
- `valid.jsonl`

## Format (chat messages)
Each line is one JSON object:

```json
{"messages":[{"role":"system","content":"You are AETHER..."},{"role":"user","content":"..."},{"role":"assistant","content":"..."}]}
```

Keep responses natural Burmese when the user asks in Burmese. Include task types:
- self-introduction / assistant behavior
- planning responses
- tool-use decisions (JSON)
- memory/context decisions
- short factual/helpful answers
