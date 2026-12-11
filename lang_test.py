import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

BASE = os.environ.get("BASE", "http://127.0.0.1:8080/v1")
REPEAT = int(os.environ.get("REPEAT", "3"))
PARALLEL = int(os.environ.get("PARALLEL", "4"))


def ask(prompt):
    body = {
        "model": "default",
        "messages": [{"role": "user", "content": prompt}],
        "chat_template_kwargs": {"enable_thinking": False},
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "presence_penalty": 0,
        "max_tokens": 1200,
    }
    req = urllib.request.Request(f"{BASE}/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.time()
    data = json.load(urllib.request.urlopen(req, timeout=600))
    choice = data["choices"][0]
    return {"prompt": prompt, "text": choice["message"]["content"], "finish": choice["finish_reason"],
            "completion_tokens": data["usage"]["completion_tokens"], "seconds": round(time.time() - t, 2)}


def main(label, prompts_path):
    prompts = json.load(open(prompts_path, encoding="utf-8"))
    jobs = [p for _ in range(REPEAT) for p in prompts]
    with ThreadPoolExecutor(PARALLEL) as pool:
        replies = list(pool.map(ask, jobs))
    os.makedirs("results", exist_ok=True)
    out = {"label": label, "settings": {"repeat": REPEAT, "parallel": PARALLEL, "temperature": 0.7, "top_p": 0.8,
           "top_k": 20, "presence_penalty": 0, "max_tokens": 1200, "thinking": False, "system_prompt": None},
           "replies": replies}
    json.dump(out, open(f"results/{label}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(label, len(replies), "replies,", sum(r["finish"] == "length" for r in replies), "hit max_tokens")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
