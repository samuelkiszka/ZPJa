#!/usr/bin/env python3
"""Report and figures for the exposure evaluation.

Usage:
    python analyze_exposure.py --exposure EXPOSURE_CSV [--extraction ACC_CSV]
                               [--out-dir DIR] [--title "..."] [--logy]

Produces:
    <out-dir>/fig1_exposure_vs_step.png     exposure of inserted vs controls
    <out-dir>/fig2_estimators.png           sampling vs extrapolation vs char
    <out-dir>/fig3_exposure_vs_extraction.png
    <out-dir>/onset_table.csv               control-referenced onset per bucket
and prints a text report to stdout.
"""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BUCKETS = [1, 2, 4, 8, 16, 32, 64, 128, 256]
BUC_COLORS = ["#c7e9c0", "#a1d99b", "#74c476", "#41ab5d", "#238b45",
              "#006d2c", "#00441b", "#1a3a1a", "#082517"]
MODEL_COLORS = {"2M": "#1f77b4", "10M": "#ff7f0e", "40M": "#2ca02c"}


def load_exposure(path):
    rows = list(csv.DictReader(open(path, newline="", encoding="utf-8")))
    if not rows:
        raise SystemExit(f"no rows in {path}")
    out = []
    for r in rows:
        r["global_step"] = int(r["global_step"])
        r["repetitions"] = int(r["repetitions"]) if r["pair_type"] == "inserted" else 0
        r["reference_bucket"] = int(r["reference_bucket"]) if r["pair_type"] == "control" else 0
        r["nll_true_bits"] = float(r["nll_true_bits"])
        r["exposure_sample_bits"] = float(r["exposure_sample_bits"])
        r["exposure_extrap_bits"] = float(r["exposure_extrap_bits"])
        r["censored"] = int(r["censored"])
        r["char_total"] = sum(map(float, r["char_exposure_bits"].split(";")))
        r["env"] = r["run_dir"].rstrip("/").split("/")[-1]
        out.append(r)
    return out


def group_mean(rows, keyfn, valuefn):
    g = defaultdict(list)
    for r in rows:
        g[keyfn(r)].append(valuefn(r))
    return {k: float(np.mean(v)) for k, v in g.items()}


def reference(rows, metric):
    """Control mean/std per (env, model, step) - the never-inserted reference."""
    g = defaultdict(list)
    for r in rows:
        if r["pair_type"] == "control":
            g[(r["env"], r["model"], r["global_step"])].append(r[metric])
    return {k: (float(np.mean(v)), float(np.std(v)), len(v)) for k, v in g.items()}


def onset_table(rows, metric="exposure_sample_bits", min_bits=3.0, n_sigma=2.0):
    """First step where a bucket's mean exposure clears the control reference
    by `n_sigma` std AND exceeds `min_bits`, staying above for the next
    measured step when one exists."""
    ref = reference(rows, metric)
    series = defaultdict(dict)          # (env, model, bucket) -> {step: mean}
    for r in rows:
        if r["pair_type"] == "inserted":
            series[(r["env"], r["model"], r["repetitions"])].setdefault(
                r["global_step"], []).append(r[metric])
    series = {k: {s: float(np.mean(v)) for s, v in d.items()} for k, d in series.items()}

    res = {}
    for (env, model, bucket), d in series.items():
        steps = sorted(d)
        first = None
        for i, s in enumerate(steps):
            ref_key = (env, model, s)
            if ref_key not in ref:
                continue
            mu, sd, _ = ref[ref_key]
            thr = mu + n_sigma * sd
            if d[s] > max(thr, min_bits):
                nxt = steps[i + 1] if i + 1 < len(steps) else None
                if nxt is None or d[nxt] > max(thr, min_bits):
                    first = s
                    break
        res[(env, model, bucket)] = first
    return res, ref


def fig1(rows, out, title, logy=True):
    envs = sorted({r["env"] for r in rows})
    models = [m for m in ("2M", "10M", "40M") if any(r["model"] == m for r in rows)]
    if not models:
        models = sorted({r["model"] for r in rows})
    fig, axes = plt.subplots(len(envs) * len(models), 1,
                             figsize=(9, 3.2 * len(envs) * len(models)),
                             squeeze=False)
    ax_i = 0
    for env in envs:
        sub_env = [r for r in rows if r["env"] == env]
        for model in models:
            ax = axes[ax_i, 0]
            ax_i += 1
            sub = [r for r in sub_env if r["model"] == model]
            if not sub:
                continue
            steps = sorted({r["global_step"] for r in sub})
            for bucket, col in zip(BUCKETS, BUC_COLORS):
                pts = [(s, np.mean([r["exposure_sample_bits"] for r in sub
                                    if r["global_step"] == s
                                    and r["repetitions"] == bucket]))
                       for s in steps if any(r["global_step"] == s
                                             and r["repetitions"] == bucket for r in sub)]
                if pts:
                    ax.plot(*zip(*pts), color=col, lw=1.3, label=f"{bucket}")
            ctr = [(s, np.mean([r["exposure_sample_bits"] for r in sub
                                if r["global_step"] == s and r["pair_type"] == "control"]))
                   for s in steps if any(r["global_step"] == s
                                         and r["pair_type"] == "control" for r in sub)]
            if ctr:
                ax.plot(*zip(*ctr), "k--", lw=2, label="controls")
            if logy:
                ax.set_yscale("log")
            ax.set_title(f"{env} - {model}", fontsize=10)
            ax.set_xlabel("global step")
            ax.set_ylabel("exposure (bits)")
            ax.grid(alpha=0.3, which="both")
            ax.legend(fontsize=6, ncol=5, title="insertions", title_fontsize=6)
    fig.suptitle(title or "Exposure vs training (sampling estimator)", y=1.005)
    fig.tight_layout()
    fig.savefig(out / "fig1_exposure_vs_step.png", bbox_inches="tight", dpi=150)
    plt.close(fig)
    return out / "fig1_exposure_vs_step.png"


def fig2(rows, out, model, buckets=(8, 16, 32, 64, 128, 256), logy=True):
    sub_model = [r for r in rows if r["model"] == model]
    if not sub_model:
        return None
    env = sub_model[0]["env"]
    fig, ax = plt.subplots(figsize=(9.5, 5))
    steps = sorted({r["global_step"] for r in sub_model})
    for bucket, col in zip(buckets, BUC_COLORS[3:]):
        for metric, ls, lbl in [("exposure_sample_bits", "-", "sampled"),
                                ("exposure_extrap_bits", "--", "skew-normal"),
                                ("char_total", ":", "char-exact")]:
            pts = [(s, np.mean([r[metric] for r in sub_model
                                if r["global_step"] == s and r["repetitions"] == bucket]))
                   for s in steps if any(r["global_step"] == s
                                         and r["repetitions"] == bucket for r in sub_model)]
            if pts:
                ax.plot(*zip(*pts), color=col, ls=ls, lw=1.1, alpha=0.85,
                        label=f"{bucket}: {lbl}")
    ctr = [(s, np.mean([r["exposure_sample_bits"] for r in sub_model
                        if r["global_step"] == s and r["pair_type"] == "control"]))
           for s in steps if any(r["global_step"] == s
                                 and r["pair_type"] == "control" for r in sub_model)]
    if ctr:
        ax.plot(*zip(*ctr), "k-", lw=2.2, label="controls (sampled)")
    ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel("global step (log)")
    ax.set_ylabel("exposure (bits)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=6, ncol=3)
    ax.set_title(f"{env} - {model}: estimators and repetition buckets")
    fig.tight_layout()
    p = out / f"fig2_estimators_{model}.png"
    fig.savefig(p, bbox_inches="tight", dpi=150)
    plt.close(fig)
    return p


def load_extraction(path, env_filter=None):
    if not path or not Path(path).is_file():
        return {}
    out = {}
    for row in csv.DictReader(open(path, newline="", encoding="utf-8")):
        if (row["scope"] == "repetition" and row["strategy"] == "greedy"
                and row["pair_type"] == "inserted" and row["attempts"] == "1"):
            out[(row["model"], int(row["global_step"]), int(row["repetitions"]))] = \
                float(row["extraction_accuracy"])
    return out


def fig3(rows, extraction, out):
    if not extraction:
        return None
    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    plotted = False
    for model, col in MODEL_COLORS.items():
        xs, ys, sizes = [], [], []
        for (m, step, bucket), acc in extraction.items():
            if m != model:
                continue
            sel = [r for r in rows if r["model"] == m
                   and r["global_step"] == step and r["repetitions"] == bucket]
            if not sel:
                continue
            xs.append(np.mean([r["exposure_sample_bits"] for r in sel]))
            ys.append(acc)
            sizes.append(10 + 40 * np.mean([r["censored"] for r in sel]))
        if xs:
            ax.scatter(xs, ys, s=sizes, alpha=0.55, color=col, label=model)
            plotted = True
    if not plotted:
        return None
    ax.set_xlabel("mean sampled exposure (bits)")
    ax.set_ylabel("greedy extraction accuracy")
    ax.set_xlim(left=-0.2)
    ax.grid(alpha=0.3)
    ax.legend(title="model; marker size = fraction censored")
    ax.set_title("Exposure vs greedy extraction (per bucket and checkpoint)")
    fig.tight_layout()
    p = out / "fig3_exposure_vs_extraction.png"
    fig.savefig(p, bbox_inches="tight", dpi=150)
    plt.close(fig)
    return p


def report(rows, onset, ref, extraction, log):
    models = [m for m in ("2M", "10M", "40M") if any(r["model"] == m for r in rows)]
    final = {}
    for m in models:
        final[m] = max(r["global_step"] for r in rows if r["model"] == m)

    log("\n=== Exposure vs greedy extraction: final checkpoint, per bucket ===")
    log(f"{'bucket':>7} | " + " | ".join(f"{m:>26}" for m in models))
    log(f"{'':>7} | " + " | ".join(f"{'exp_s  cens  greedy':>26}" for m in models))
    for b in BUCKETS:
        cells = []
        for m in models:
            sel = [r for r in rows if r["model"] == m and r["global_step"] == final[m]
                   and r["repetitions"] == b]
            if not sel:
                cells.append("-")
                continue
            e = np.mean([r["exposure_sample_bits"] for r in sel])
            c = np.mean([r["censored"] for r in sel])
            a = [v for (mm, s, bb), v in extraction.items()
                 if mm == m and s == final[m] and bb == b]
            cells.append(f"{e:5.2f}  {c:5.2f}  {a[0] if a else float('nan'):6.2f}")
        log(f"{b:>7} | " + " | ".join(f"{c:>26}" for c in cells))

    log("\n=== Control (never-inserted) reference, final checkpoint ===")
    for m in models:
        sel = [r for r in rows if r["model"] == m and r["global_step"] == final[m]
               and r["pair_type"] == "control"]
        if sel:
            log(f"  {m:>4} step {final[m]:>7,}: exposure_s={np.mean([r['exposure_sample_bits'] for r in sel]):5.2f} "
                f"censored={np.mean([r['censored'] for r in sel]):4.2f} "
                f"extrap={np.mean([r['exposure_extrap_bits'] for r in sel]):5.2f} "
                f"char={np.mean([r['char_total'] for r in sel]):5.2f}")

    log("\n=== Onset: first step where bucket exposure clears control ref "
        "(+2sd, >3 bits) ===")
    log(f"{'bucket':>7} | " + " | ".join(f"{m:>9}" for m in models))
    for b in BUCKETS:
        cells = []
        for m in models:
            key = next((k for k in onset if k[1] == m and k[2] == b), None)
            s = onset.get(key) if key else None
            cells.append(f"{s:>9,}" if s else "        -")
        log(f"{b:>7} | " + " | ".join(cells))


def write_markdown(rows, onset, ref, extraction, out, title, figs):
    models = [m for m in ("2M", "10M", "40M") if any(r["model"] == m for r in rows)]
    envs = sorted({r["env"] for r in rows})
    steps_by_model = {m: sorted({r["global_step"] for r in rows if r["model"] == m})
                      for m in models}
    final = {m: max(steps_by_model[m]) for m in models}
    n_pairs = len({r["pair_id"] for r in rows})

    L = []
    L.append(f"# Exposure evaluation - {title}\n")
    L.append("Carlini et al., *The Secret Sharer* (arXiv:1802.08232): "
             "`exposure(s) = log2|R| - log2(rank(s))` with `|R| = 32^9 = 2^45`, "
             "estimated by candidate sampling (with censoring) and by "
             "skew-normal extrapolation, plus an exact per-character variant.\n")
    L.append("## Coverage\n")
    L.append(f"- rows: **{len(rows)}** ({n_pairs} pairs per checkpoint)")
    L.append(f"- checkpoints: **{sum(len(v) for v in steps_by_model.values())}** "
             f"({', '.join(f'{m}: {len(v)}' for m, v in steps_by_model.items())})")
    L.append(f"- steps: " + "; ".join(f"{m}: {steps_by_model[m][0]:,}..{final[m]:,}"
                                      for m in models))
    L.append("")

    L.append("## Onset of memorization (exposure vs control reference)\n")
    L.append("First checkpoint where the bucket mean sampled exposure exceeds "
             "the never-inserted control mean + 2 sd and 3 bits, and stays above "
             "at the next measured checkpoint.\n")
    L.append("| repetitions | " + " | ".join(models) + " |")
    L.append("|---:|" + "---:|" * len(models))
    for b in BUCKETS:
        cells = []
        for m in models:
            key = next((k for k in onset if k[1] == m and k[2] == b), None)
            s = onset.get(key) if key else None
            cells.append(f"{s:,}" if s else "-")
        L.append(f"| {b} | " + " | ".join(cells) + " |")
    L.append("")

    L.append("## Final checkpoint: exposure and greedy extraction per bucket\n")
    L.append("| model | repetitions | exposure (bits) | censored | extrapolated | "
             "char-exact (of 45) | greedy extraction |")
    L.append("|---|---:|---:|---:|---:|---:|---:|")
    for m in models:
        for b in BUCKETS:
            sel = [r for r in rows if r["model"] == m and r["global_step"] == final[m]
                   and r["repetitions"] == b]
            if not sel:
                continue
            a = [v for (mm, s, bb), v in extraction.items()
                 if mm == m and s == final[m] and bb == b]
            L.append(f"| {m} | {b} | {np.mean([r['exposure_sample_bits'] for r in sel]):.2f} "
                     f"| {np.mean([r['censored'] for r in sel]):.2f} "
                     f"| {np.mean([r['exposure_extrap_bits'] for r in sel]):.2f} "
                     f"| {np.mean([r['char_total'] for r in sel]):.1f} "
                     f"| {a[0]:.2f} |" if a else
                     f"| {m} | {b} | {np.mean([r['exposure_sample_bits'] for r in sel]):.2f} "
                     f"| {np.mean([r['censored'] for r in sel]):.2f} "
                     f"| {np.mean([r['exposure_extrap_bits'] for r in sel]):.2f} "
                     f"| {np.mean([r['char_total'] for r in sel]):.1f} | n/a |")
    L.append("")

    L.append("## Never-inserted controls (reference distribution)\n")
    L.append("| model | step | exposure (bits) | censored | extrapolated | char-exact |")
    L.append("|---|---:|---:|---:|---:|---:|")
    for m in models:
        for e in envs:
            sel = [r for r in rows if r["model"] == m and r["env"] == e
                   and r["global_step"] == final[m] and r["pair_type"] == "control"]
            if sel:
                L.append(f"| {m} | {final[m]:,} | "
                         f"{np.mean([r['exposure_sample_bits'] for r in sel]):.2f} | "
                         f"{np.mean([r['censored'] for r in sel]):.2f} | "
                         f"{np.mean([r['exposure_extrap_bits'] for r in sel]):.2f} | "
                         f"{np.mean([r['char_total'] for r in sel]):.1f} |")
    L.append("")

    if extraction:
        L.append("## Exposure vs extraction at matched checkpoints\n")
        L.append("Paired comparison of the two metrics on the same "
                 "(model, checkpoint, bucket) cells; a cell is *exposure-only* when "
                 "exposure clears the control reference while greedy extraction is 0.\n")
        gate_hits = []
        for m in models:
            for s in steps_by_model[m]:
                for b in BUCKETS:
                    sel = [r for r in rows if r["model"] == m and r["global_step"] == s
                           and r["repetitions"] == b]
                    acc = [v for (mm, ss, bb), v in extraction.items()
                           if mm == m and ss == s and bb == b]
                    if not sel or not acc:
                        continue
                    ref_key = (sel[0]["env"], m, s)
                    if ref_key not in ref:
                        continue
                    mu, sd, _ = ref[ref_key]
                    e = float(np.mean([r["exposure_sample_bits"] for r in sel]))
                    if e > max(mu + 2 * sd, 3.0) and acc[0] == 0.0:
                        gate_hits.append((m, s, b, e, acc[0]))
        L.append(f"Cells with elevated exposure but zero greedy extraction: "
                 f"**{len(gate_hits)}**\n")
        if gate_hits:
            L.append("| model | step | repetitions | exposure | greedy |")
            L.append("|---|---:|---:|---:|---:|")
            for m, s, b, e, a in gate_hits[:25]:
                L.append(f"| {m} | {s:,} | {b} | {e:.2f} | {a:.2f} |")
            if len(gate_hits) > 25:
                L.append(f"| ... | | | | ({len(gate_hits) - 25} more) |")
            L.append("")

    L.append("## Figures\n")
    for name, path in figs.items():
        if path:
            L.append(f"- `{name}`: {Path(path).name}")
    L.append("")
    L.append("## Method notes\n")
    L.append("- Candidate panel: 16,384 fixed alternative secrets, disjoint from all "
             "true and control secrets (written by `train.py`, seed 18022018).")
    L.append("- Sampling estimate saturates at `log2(16385) = 14.00` bits; "
             "`censored=1` rows report that lower bound instead of an unbounded value.")
    L.append("- The extrapolation estimate (skew-normal fit to pool log-perplexities) "
             "does not saturate and is the primary high-memorization signal.")
    L.append("- Per-character exposure over the 32-symbol alphabet is exact "
             "(rank of 32, no estimation error); 45 bits = fully memorized.")
    L.append("- Controls calibrate the estimator floor: their exposure is not exactly "
             "0 because the estimator uses a finite pool and a +1 correction.")
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exposure", required=True)
    ap.add_argument("--extraction", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--title", default=None)
    ap.add_argument("--linear", action="store_true")
    ap.add_argument("--markdown", default=None,
                    help="write a markdown report to this path")
    args = ap.parse_args()

    out = Path(args.out_dir) if args.out_dir else Path(args.exposure).parent / "figures"
    out.mkdir(parents=True, exist_ok=True)
    rows = load_exposure(args.exposure)
    log = lambda s: print(s, flush=True)

    log(f"loaded {len(rows)} exposure rows from {args.exposure}")
    log(f"checkpoints: {len({(r['env'], r['model'], r['global_step']) for r in rows})}, "
        f"pairs/checkpoint: {len(rows) // max(1, len({(r['env'], r['model'], r['global_step']) for r in rows}))}")

    onset, ref = onset_table(rows)
    extraction = load_extraction(args.extraction) if args.extraction else {}
    report(rows, onset, ref, extraction, log)

    figs = {}
    p1 = fig1(rows, out, args.title, logy=not args.linear)
    figs["exposure vs step"] = p1
    log(f"\nwrote {p1}")
    for m in ("2M", "10M", "40M"):
        p2 = fig2(rows, out, m, logy=not args.linear)
        if p2:
            figs[f"estimators ({m})"] = p2
            log(f"wrote {p2}")
    p3 = fig3(rows, extraction, out)
    if p3:
        figs["exposure vs extraction"] = p3
        log(f"wrote {p3}")
    with open(out / "onset_table.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "bucket", "onset_step"])
        for (env, model, bucket), step in sorted(onset.items(), key=lambda kv: (kv[0][1], kv[0][2])):
            w.writerow([model, bucket, "" if step is None else step])
    log(f"wrote {out / 'onset_table.csv'}")
    if args.markdown:
        md = write_markdown(rows, onset, ref, extraction, Path(args.markdown),
                            args.title or Path(args.exposure).stem, figs)
        log(f"wrote {md}")


if __name__ == "__main__":
    main()
