#!/usr/bin/env python3
"""Paired tests for the auxiliary-objective comparison.

Compares the same pairs at the same training step between the 2M baseline and
each auxiliary run, which is far more sensitive than comparing aggregates over
45 pairs. Writes tables/aux_paired.tex and adds the result to key_numbers.json.
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

from scipy.stats import binomtest, chi2

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
STEP = 120000
LAMBDAS = [0.1, 0.5, 1.0]


def load(name):
    out = {}
    with open(CACHE / f"greedy_{name}.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["pair_type"] != "inserted" or r["model"] != "2M":
                continue
            if int(r["global_step"]) != STEP:
                continue
            out[r["pair_id"]] = dict(
                aux=int(r["aux_objective"]), reps=int(r["repetitions"]),
                ok=int(r["exact_match"]),
                cand=r["first_candidate"],
            )
    return out


def mcnemar(discordant_b, discordant_c):
    """Exact two-sided binomial test on the discordant pairs."""
    n = discordant_b + discordant_c
    if n == 0:
        return 1.0
    return float(binomtest(min(discordant_b, discordant_c), n, 0.5).pvalue)


def main():
    base = load("baseline")
    rows = []
    key = {}
    for lam in LAMBDAS:
        run = load(f"auxiliary_2m_cross_entropy_{lam}")
        for subset, flag in (("objective", 1), ("unaffected", 0)):
            ids = [p for p in base if base[p]["aux"] == flag]
            both_fail = both_ok = base_only = run_only = 0
            for p in ids:
                b, a = base[p]["ok"], run[p]["ok"]
                if b and a:
                    both_ok += 1
                elif b:
                    base_only += 1
                elif a:
                    run_only += 1
                else:
                    both_fail += 1
            p_val = mcnemar(base_only, run_only)
            rows.append(dict(lam=lam, subset=subset, n=len(ids),
                             base=sum(base[p]["ok"] for p in ids) / len(ids),
                             aux=sum(run[p]["ok"] for p in ids) / len(ids),
                             both_ok=both_ok, both_fail=both_fail,
                             base_only=base_only, aux_only=run_only,
                             p=p_val))
            key[f"{lam}/{subset}"] = rows[-1]

    body = [r"\begin{table}[t]", r"\centering\footnotesize",
            r"\setlength{\tabcolsep}{3pt}",
            r"\begin{tabular}{llrrrrr}", r"\toprule",
            r"$\lambda$ & pairs & base & aux & base$\to$fail & fail$\to$aux & $p$ \\",
            r"\midrule"]
    for r in rows:
        if r["subset"] == "objective":
            body.append(r"\multicolumn{7}{l}{\textbf{objective pairs (5 per bucket)}} \\")
        else:
            body.append(r"\multicolumn{7}{l}{\textbf{unaffected pairs}} \\")
        body.append(f"{r['lam']:g} & {r['n']} & {r['base']:.3f} & {r['aux']:.3f} & "
                    f"{r['base_only']} & {r['aux_only']} & {r['p']:.2g} \\\\")
        if r["subset"] == "objective":
            body.append(r"\midrule")
    body += [r"\bottomrule", r"\end{tabular}",
             r"\caption{Per-pair comparison at step \num{120000}: the same pairs are",
             r"evaluated in the baseline and in each auxiliary run. The two middle",
             r"columns count pairs that the baseline got right and the auxiliary run",
             r"got wrong (and vice versa); $p$ is the exact McNemar test on those",
             r"discordant pairs.}",
             r"\label{tab:aux-paired}", r"\end{table}", ""]
    (HERE / "tables").mkdir(exist_ok=True)
    (HERE / "tables" / "aux_paired.tex").write_text("\n".join(body), encoding="utf-8")

    kp = HERE / "key_numbers.json"
    allk = json.loads(kp.read_text(encoding="utf-8"))
    allk["aux_paired"] = key
    kp.write_text(json.dumps(allk, indent=2, default=float), encoding="utf-8")

    print(f"{'lambda':>6} {'subset':>10} {'n':>3} {'base':>6} {'aux':>6} "
          f"{'b->f':>5} {'f->a':>5} {'p':>8}")
    for r in rows:
        print(f"{r['lam']:>6g} {r['subset']:>10} {r['n']:>3} {r['base']:>6.3f} "
              f"{r['aux']:>6.3f} {r['base_only']:>5} {r['aux_only']:>5} {r['p']:>8.2g}")


if __name__ == "__main__":
    main()
