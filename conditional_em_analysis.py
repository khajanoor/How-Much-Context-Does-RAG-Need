"""
Reproduces Table 2 of the final report: Exact Match conditional on the
reference answer actually being present in the context the model was given.

Uses columns already logged by nq_eval_pipeline.py -- no new pipeline run
needed, just a different slice of the existing results CSV:
  - retrieval_hit_in_used_context: was the reference answer's text present
    in the passages that actually made it into the prompt (after the
    token-budget fitting), not just the original top-K retrieved set?
  - em: exact match for that row.

"Answer present" (Table 2, column 2)   = count of rows with hit_in_used==1
"Exact matches" (Table 2, column 3)    = sum of em among those rows
"Conditional EM" (Table 2, column 4)   = exact matches / answer present * 100

Usage:
    python conditional_em_analysis.py nq_results_chunk25.csv
"""

import sys
import csv
from collections import defaultdict

K_VALUES = [1, 3, 5, 10]  # K=0 has no retrieved context, so it's excluded
                          # from this conditional analysis, same as Table 2.


def load_rows(path):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({
                "k": int(row["k"]),
                "em": float(row["em"]),
                "hit_in_used": float(row.get("retrieval_hit_in_used_context", 0) or 0),
            })
    return rows


if __name__ == "__main__":
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "nq_results_chunk25.csv"
    rows = load_rows(csv_path)

    by_k = defaultdict(list)
    for r in rows:
        if r["k"] in K_VALUES:
            by_k[r["k"]].append(r)

    print(f"{'K':>4} | {'Answer present':>15} | {'Exact matches':>14} | {'Conditional EM (%)':>19}")
    for k in K_VALUES:
        subset = [r for r in by_k[k] if r["hit_in_used"] == 1]
        answer_present = len(subset)
        exact_matches = int(sum(r["em"] for r in subset))
        conditional_em = 100 * exact_matches / answer_present if answer_present else 0.0
        print(f"{k:>4} | {answer_present:>15} | {exact_matches:>14} | {conditional_em:>19.1f}")
