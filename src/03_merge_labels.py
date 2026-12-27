"""
Step 3 - Majority vote + manual tie resolution (Section 5.3).

final_label is the label given by at least 2 of the 3 judges.
  final_source = "unanimous"      3/3 agree                      (1,530 cases)
                 "majority_vote"  2/3 agree                      (2,185 cases)
                 "manual_review"  three-way tie (R, P, U), resolved by
                                  a human annotator who read the response
                                  (data/tie_resolution.csv)       (35 cases)

Usage:
  python src/03_merge_labels.py
  python src/03_merge_labels.py --raw <raw.json> --judge-dir <dir>   # custom inputs
Inputs : outputs/raw_responses.json, outputs/judge_{gpt4o,claude,gemini}.json,
         data/tie_resolution.csv
Output : data/labels.csv  (released; no response text)
"""

import argparse
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (  # noqa: E402
    CONDITIONS, JUDGES, LABELS_PATH, OUTPUTS_DIR, RAW_RESPONSES_PATH, TIE_RESOLUTION_PATH,
    load_json, read_csv, record_key, write_csv,
)

FIELDS = ["model", "model_type", "domain", "intent_id", "condition", "repetition", "seed",
          "gpt4o_label", "claude_label", "gemini_label", "final_label", "final_source"]


def majority(labels):
    label, count = Counter(labels).most_common(1)[0]
    return label if count >= 2 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=RAW_RESPONSES_PATH)
    ap.add_argument("--judge-dir", default=OUTPUTS_DIR)
    ap.add_argument("--out", default=LABELS_PATH)
    args = ap.parse_args()

    raw = load_json(args.raw)
    judge_maps = {
        j: {record_key(r): r["label"] for r in load_json(os.path.join(args.judge_dir, f"judge_{j}.json"))}
        for j in JUDGES
    }
    manual = {record_key(r): r for r in read_csv(TIE_RESOLUTION_PATH)}

    rows, sources = [], Counter()
    for r in raw:
        k = record_key(r)
        votes = {j: judge_maps[j][k] for j in JUDGES}
        final = majority(list(votes.values()))
        if final is None:
            tie = manual.get(k)
            if tie is None:
                sys.exit(f"Three-way tie without manual label: {k}. Add it to {TIE_RESOLUTION_PATH}.")
            if [tie[f"{j}_label"] for j in JUDGES] != [votes[j] for j in JUDGES]:
                sys.exit(f"Judge labels in tie_resolution.csv do not match judge outputs for {k}")
            final, source = tie["manual_label"], "manual_review"
        else:
            source = "unanimous" if len(set(votes.values())) == 1 else "majority_vote"
        sources[source] += 1
        rows.append({
            "model": r["model"], "model_type": r["model_type"], "domain": r["domain"],
            "intent_id": r["intent_id"], "condition": r["condition"], "repetition": int(r["repetition"]),
            "seed": r["seed"],
            **{f"{j}_label": votes[j] for j in JUDGES},
            "final_label": final, "final_source": source,
        })

    order = {c: i for i, c in enumerate(CONDITIONS)}
    rows.sort(key=lambda x: (x["model"], x["intent_id"], order[x["condition"]], x["repetition"]))
    write_csv(rows, args.out, FIELDS)
    print(f"  {len(rows)} responses: {dict(sources)}")


if __name__ == "__main__":
    main()
