"""Run the test sets through a vLLM server and write LLaMA-Factory-style
generated_predictions.jsonl files, so src/evaluate.py (and the judge) can score them.

  python serving/scripts/eval_vllm.py --base-url http://localhost:8080 --max-samples 3000

Then:
  PREDICTIONS_AR=saves/vllm/eval_en2ar/generated_predictions.jsonl \
  PREDICTIONS_EN=saves/vllm/eval_ar2en/generated_predictions.jsonl \
  python -m src.evaluate

Note: the LLaMA-Factory eval used beam search (num_beams=4). Here decoding is greedy
(temperature 0) + repetition_penalty, so report this as a separate row in your table.
"""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor

import httpx

SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."


def as_prompt(instr, inp):
    # same shape as the 'prompt' field written by LLaMA-Factory (judge.py parses it)
    return (
        f"<|im_start|>system\n{SYSTEM}<|im_end|>\n"
        f"<|im_start|>user\n{instr}\n{inp}<|im_end|>\n<|im_start|>assistant\n"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:8080")
    ap.add_argument("--model", default="masri")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out-dir", default="saves/vllm")
    ap.add_argument("--max-samples", type=int, default=3000)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--repetition-penalty", type=float, default=1.05)
    a = ap.parse_args()

    client = httpx.Client(timeout=120)

    def call(row):
        r = client.post(
            f"{a.base_url}/v1/chat/completions",
            json={
                "model": a.model,
                "messages": [
                    {"role": "user", "content": f"{row['instruction']}\n{row['input']}"}
                ],
                "temperature": 0,
                "max_tokens": 1024,
                "repetition_penalty": a.repetition_penalty,
            },
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]

    for tag in ("en2ar", "ar2en"):
        rows = json.load(
            open(os.path.join(a.data_dir, f"test_{tag}.json"), encoding="utf-8")
        )
        rows = rows[: a.max_samples]
        with ThreadPoolExecutor(a.concurrency) as ex:
            preds = list(ex.map(call, rows))
        out_dir = os.path.join(a.out_dir, f"eval_{tag}")
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, "generated_predictions.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for r, p in zip(rows, preds):
                f.write(
                    json.dumps(
                        {
                            "prompt": as_prompt(r["instruction"], r["input"]),
                            "predict": p,
                            "label": r["output"],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        print(f"{tag}: wrote {len(preds)} rows -> {path}")


if __name__ == "__main__":
    main()
