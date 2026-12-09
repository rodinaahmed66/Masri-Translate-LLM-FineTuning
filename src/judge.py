"""Run the LLM judge on both directions.  Usage: python -m src.judge fine"""

import json
import os
import random
import re
import sys
import time

import pandas as pd
from deepeval.test_case import LLMTestCase
from IPython.display import display

from configs import get_settings
from src.LLM_as_Judge import GroqJudge, build_metrics

USER_TURN = re.compile(r"<\|im_start\|>user\s*(.*?)\s*<\|im_end\|>", re.S)


def main():
    s = get_settings()
    args = sys.argv[1:]
    tag = "fine"
    exp = None
    i = 0
    while i < len(args):
        if args[i] == "--exp" and i + 1 < len(args):
            exp = args[i + 1]
            i += 2
        elif not args[i].startswith("--"):
            tag = args[i]
            i += 1
        else:
            i += 1
    if not exp:
        raise SystemExit("pass --exp, e.g. python -m src.judge fine --exp exp11")
    os.makedirs(s.JUDGE_OUTPUT_DIR, exist_ok=True)
    scores_path = f"{s.JUDGE_OUTPUT_DIR}/judge_scores_{tag}.jsonl"

    def run_judge():
        metrics = build_metrics(GroqJudge())
        done = set()
        if os.path.exists(scores_path):
            with open(scores_path, encoding="utf-8") as f:
                done = {(r["direction"], r["idx"]) for r in map(json.loads, f)}

        with open(scores_path, "a", encoding="utf-8") as out:
            for direction, path in [
                ("en2ar", f"saves/{exp}/eval_en2ar/generated_predictions.jsonl"),
                ("ar2en", f"saves/{exp}/eval_ar2en/generated_predictions.jsonl"),
            ]:
                with open(path, encoding="utf-8") as f:
                    rows = [json.loads(line) for line in f]
                picked = sorted(
                    random.Random(s.SEED).sample(
                        range(len(rows)), min(s.JUDGE_N, len(rows))
                    )
                )
                for k, i in enumerate(picked, 1):
                    if (direction, i) in done:
                        continue
                    r = rows[i]
                    m = USER_TURN.search(r["prompt"])
                    case = LLMTestCase(
                        input=m.group(1) if m else r["prompt"],
                        actual_output=r["predict"].strip(),
                        expected_output=r["label"].strip(),
                    )
                    scores = {}
                    failed_metric = False
                    for metric in metrics:
                        try:
                            metric.measure(case, _show_indicator=False)
                            scores[metric.name] = {
                                "score": round(metric.score * 10, 1),  # GEval is 0-1
                                "reason": metric.reason,
                            }
                        except Exception as e:
                            # daily quota reached: stop the whole run, nothing is lost
                            if "daily limit" in str(e).lower():
                                print(
                                    "\nGroq DAILY limit reached. Re-run this cell after the reset; it resumes."
                                )
                                return
                            scores[metric.name] = {
                                "score": None,
                                "reason": f"error: {e}",
                            }
                            failed_metric = True
                            print(f"  {metric.name} failed: {str(e)[:200]}")

                    # do not save rows with a failed metric: they will be judged again on the next run
                    if failed_metric:
                        print(
                            f"[{tag}] {direction} {k}/{len(picked)} skipped (will retry on next run)"
                        )
                        time.sleep(s.SLEEP_BETWEEN)
                        continue

                    row = {
                        "direction": direction,
                        "idx": i,
                        "input": case.input,
                        "prediction": case.actual_output,
                        "reference": case.expected_output,
                        "scores": scores,
                    }
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
                    out.flush()
                    print(f"[{tag}] {direction} {k}/{len(picked)}")
                    time.sleep(s.SLEEP_BETWEEN)  # small gap to avoid per-minute limits

    run_judge()

    # Summary (mean score out of 10)
    with open(scores_path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]

    long = [
        {"direction": r["direction"], "criterion": c, "score": v["score"]}
        for r in rows
        for c, v in r["scores"].items()
    ]
    df = pd.DataFrame(long)
    failed = df["score"].isna().sum()
    summary = (
        df.dropna()
        .groupby(["direction", "criterion"])["score"]
        .mean()
        .round(2)
        .unstack("criterion")[s.CRITERIA]
    )
    display(summary)
    print(f"rows judged: {len(rows)} | failed metric calls: {failed}")

    summary.to_json(f"{s.JUDGE_OUTPUT_DIR}/judge_summary_{tag}.json", indent=2)

    # Spot-check: the lowest-scored examples with the judge's reasons
    def show_lowest(criterion="overall", n=5):
        items = [
            r for r in rows if r["scores"].get(criterion, {}).get("score") is not None
        ]
        items.sort(key=lambda r: r["scores"][criterion]["score"])
        for r in items[:n]:
            print("=" * 80)
            print(
                f"{r['direction']} | idx {r['idx']} | {criterion}: {r['scores'][criterion]['score']}/10"
            )
            print("INPUT     :", r["input"][:300])
            print("PREDICTION:", r["prediction"][:300])
            print("REFERENCE :", r["reference"][:300])
            for c, v in r["scores"].items():
                print(f"  [{c}] {v['score']}: {v['reason'][:250]}")

    show_lowest("overall", 5)


if __name__ == "__main__":
    main()
