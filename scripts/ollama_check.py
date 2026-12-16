"""One text-only sanity check on the unmodified local GGUF, outside the MLX benchmark."""
import json
from pathlib import Path
from urllib.request import build_opener, ProxyHandler, Request

from tokenizers import Tokenizer

root = Path("results/defiant-selection")
tok = Tokenizer.from_file(".models/defiant/tokenizer.json")
case = json.loads((root/"manifest.json").read_text())["cases"][0]
request = dict(model="defiant-fable-9b:latest", prompt=tok.decode(case[0]), raw=True,
               stream=False, keep_alive=0, options=dict(temperature=0, num_ctx=2048, num_predict=13))
url = "http://127.0.0.1:11434/api/"
client = build_opener(ProxyHandler({}))
with client.open(url+"ps", timeout=5) as reply:
    if json.load(reply)["models"]:
        raise RuntimeError("Ollama occupato, nessun modello modificato")
with client.open(Request(url+"generate", json.dumps(request).encode(),
                         {"Content-Type": "application/json"}), timeout=120) as reply:
    result = json.load(reply)
reference = json.loads((root/"runs.jsonl").read_text().splitlines()[0])["text"]
data = dict(model=request["model"], case=0, expected=case[2], options=request["options"],
            prompt_eval_count=result["prompt_eval_count"], eval_count=result["eval_count"],
            response=result["response"], mlx_resident=reference)
print(json.dumps(data, ensure_ascii=False))
