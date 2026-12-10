import argparse
import json
import os
import re

import sacrebleu


def load_data(filepath):
    preds, refs = [], []
    skipped = 0
    with open(filepath, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            pred, ref = d.get("predict"), d.get("label")
            if not isinstance(pred, str) or not isinstance(ref, str):
                skipped += 1
                continue
            preds.append(pred.strip())
            refs.append(ref.strip())
    if skipped:
        print(f"  warning: skipped {skipped} row(s) without text")
    return preds, refs


def arnorm(s):
    s = re.sub(r"[\u064B-\u0652\u0640]", "", s)
    s = re.sub("[إأآ]", "ا", s).replace("ى", "ي").replace("ة", "ه")
    return s


def write_metrics(prediction_path, bleu, chrf):
    path = os.path.join(os.path.dirname(prediction_path), "metrics.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"bleu": bleu, "chrf++": chrf}, f, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", required=True, help="Experiment name, e.g. exp11")
    args = parser.parse_args()

    pred_ar = f"saves/{args.exp}/eval_en2ar/generated_predictions.jsonl"
    pred_en = f"saves/{args.exp}/eval_ar2en/generated_predictions.jsonl"

    # 1. English -> Egyptian Arabic
    p_ar, r_ar = load_data(pred_ar)
    p_ar_norm = [arnorm(p) for p in p_ar]
    r_ar_norm = [arnorm(r) for r in r_ar]

    bleu_ar = sacrebleu.corpus_bleu(p_ar_norm, [r_ar_norm], tokenize="intl").score
    chrf_ar = sacrebleu.corpus_chrf(p_ar_norm, [r_ar_norm], word_order=2).score

    print("=" * 45)
    print(" 🇪🇬 English -> Egyptian Arabic Evaluation:")
    print(f"  rows   : {len(p_ar)}")
    print(f"  BLEU   : {bleu_ar:.2f}")
    print(f"  chrF++ : {chrf_ar:.2f}")

    # 2. Egyptian Arabic -> English
    p_en, r_en = load_data(pred_en)

    bleu_en = sacrebleu.corpus_bleu(p_en, [r_en]).score
    chrf_en = sacrebleu.corpus_chrf(p_en, [r_en], word_order=2).score

    print("=" * 45)
    print(" 🇬🇧 Egyptian Arabic -> English Evaluation:")
    print(f"  rows   : {len(p_en)}")
    print(f"  BLEU   : {bleu_en:.2f}")
    print(f"  chrF++ : {chrf_en:.2f}")
    print("=" * 45)

    write_metrics(pred_ar, bleu_ar, chrf_ar)
    write_metrics(pred_en, bleu_en, chrf_en)


if __name__ == "__main__":
    main()
