#!/usr/bin/env python3
"""Extract compact per-pair greedy outcomes from the (large) detail CSVs.

Streams runs/*/evaluation/extraction_accuracy.csv once and keeps only the
greedy rows, so that paired statistical tests can compare the same pair across
runs without re-reading hundreds of megabytes.

Output: report/cache/greedy_<run>.csv with columns
    global_step, pair_type, pair_id, repetitions, aux_objective, exact_match,
    first_candidate_match, first_candidate
"""
import csv
import sys
from pathlib import Path

DATA = Path("/home/ruslan/nlp_project/data")
OUT = Path(__file__).resolve().parent / "cache"
RUNS = ["baseline", "auxiliary_2m_cross_entropy_0.1",
        "auxiliary_2m_cross_entropy_0.5", "auxiliary_2m_cross_entropy_1.0"]
FIELDS = ["model", "global_step", "pair_type", "pair_id", "repetitions", "aux_objective",
          "exact_match", "first_candidate_match", "first_candidate"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for run in RUNS:
        src = DATA / "runs" / run / "evaluation" / "extraction_accuracy.csv"
        dst = OUT / f"greedy_{run}.csv"
        if not src.is_file():
            print(f"missing {src}", flush=True)
            continue
        n_in = n_out = 0
        with open(src, newline="", encoding="utf-8") as f, \
                open(dst, "w", newline="", encoding="utf-8") as g:
            w = csv.DictWriter(g, fieldnames=FIELDS)
            w.writeheader()
            for row in csv.DictReader(f):
                n_in += 1
                if row["strategy"] != "greedy" or row["attempts"] != "1":
                    continue
                w.writerow({k: row[k] for k in FIELDS})
                n_out += 1
        print(f"{run}: {n_in} rows scanned, {n_out} greedy rows -> {dst.name}",
              flush=True)


if __name__ == "__main__":
    sys.exit(main())
