"""Quantize the merged model to W4A16 (GPTQ) with llm-compressor.
Run on Kaggle/Colab (free T4), NOT on the 4 GB card.

  pip install llmcompressor
  python quantize_w4a16.py --train-json data/train.json --push rodinaahmed30/qwen2.5-1.5b-masri-W4A16

Calibration uses your own training rows in the training chat format, so Arabic
is represented (generic English calibration data hurts Arabic quality).
"""

import argparse
import json

from datasets import Dataset
from transformers import AutoTokenizer

try:
    from llmcompressor import oneshot
except ImportError:  # older versions
    from llmcompressor.transformers import oneshot
from llmcompressor.modifiers.quantization import GPTQModifier


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="rodinaahmed30/qwen2.5-1.5b-masri-translation")
    ap.add_argument("--train-json", default="data/train.json")
    ap.add_argument("--out", default="qwen2.5-1.5b-masri-W4A16")
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--push", default="")
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    rows = json.load(open(a.train_json, encoding="utf-8"))[: a.n * 4]

    def render(r):
        msgs = [
            {"role": "user", "content": f"{r['instruction']}\n{r['input']}"},
            {"role": "assistant", "content": r["output"]},
        ]
        return {"text": tok.apply_chat_template(msgs, tokenize=False)}

    ds = Dataset.from_list(rows).map(render)
    ds = ds.map(
        lambda x: tok(x["text"], max_length=a.max_len, truncation=True, add_special_tokens=False),
        remove_columns=ds.column_names,
    )

    recipe = GPTQModifier(targets="Linear", scheme="W4A16", ignore=["lm_head"])
    oneshot(
        model=a.model,
        dataset=ds,
        recipe=recipe,
        max_seq_length=a.max_len,
        num_calibration_samples=min(a.n, len(ds)),
        output_dir=a.out,
    )
    tok.save_pretrained(a.out)
    if a.push:
        from huggingface_hub import HfApi

        HfApi().create_repo(a.push, exist_ok=True)
        HfApi().upload_folder(folder_path=a.out, repo_id=a.push)


if __name__ == "__main__":
    main()
