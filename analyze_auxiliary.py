#!/usr/bin/env python3
"""Compare the selected and unselected pairs against the same groups in baseline 2M."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import NamedTuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from analyze_accuracy import Decoder, GREEDY, decoder, read_rows, save_figure


PROJECT_DIR = Path(__file__).resolve().parent
ACCURACY_FILE = "extraction_accuracy_summary.csv"
EXPOSURE_FILE = "exposure_summary.csv"
EXPOSURE_METRICS = {
    "sampled": ("mean_exposure_sample", "Mean sampled exposure (bits)"),
    "extrapolated": ("mean_exposure_extrap", "Mean extrapolated exposure (bits)"),
    "per-character": ("mean_char_exposure", "Mean per-character exposure (bits)"),
}
GROUPS = {1: ("Selected pairs", "#086E9E", "o"), 0: ("Unselected pairs", "#B74D20", "s")}


class Measurement(NamedTuple):
    pairs: int
    value: float


def load_metric(path, column, extraction_decoder=None):
    steps = defaultdict(dict)
    for row in read_rows(path):
        if row["model"] != "2M" or row["scope"] != "repetition_aux":
            continue
        if extraction_decoder is not None and decoder(row) != extraction_decoder:
            continue
        step = int(row["global_step"])
        group = int(row["repetitions"]), int(row["aux_objective"])
        if group in steps[step]:
            raise ValueError(f"{path}: duplicate step {step}, repetition and split {group}.")
        steps[step][group] = Measurement(int(row["pairs"]), float(row[column]))
    if not steps:
        label = extraction_decoder.label if extraction_decoder is not None else column
        raise ValueError(f"{path}: no split results for 2M and {label}.")
    return steps


def pair_split(path):
    return {
        row["pair_id"]: (row["fact"], int(row["repetitions"]), row["aux_objective"].lower() in {"true", "1"})
        for row in read_rows(path)
    }


def run_label(run):
    prefix = "auxiliary_2m_cross_entropy_"
    if run.name.startswith(prefix):
        return f"Cross-entropy · λ = {run.name.removeprefix(prefix)}"
    return run.name.removeprefix("auxiliary_").replace("_", " ")


def matched_steps(baseline, auxiliary, buckets):
    groups = {(bucket, group) for bucket in buckets for group in GROUPS}
    series = [*baseline, *(metric for run in auxiliary for metric in run)]
    steps = sorted(set.intersection(*[
        {step for step, measurements in metric.items() if measurements.keys() == groups}
        for metric in series
    ]))
    if not steps:
        raise ValueError("The runs have no shared 2M checkpoint with both metrics and all bucket/split rows.")
    for step in steps:
        for group in groups:
            counts = {metric[step][group].pairs for metric in series}
            if len(counts) != 1 or min(counts) < 1:
                raise ValueError(f"Pair counts differ or are empty at step {step}, repetition and split {group}.")
    return steps


def style_axis(axis):
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#C2CBD4")
    axis.set_axisbelow(True)
    axis.grid(axis="y", color="#DFE5EB", linewidth=0.7)
    axis.tick_params(length=0, pad=5)


def plot_repetition(out, baseline, auxiliary, labels, buckets, step, metric_labels, delta=False):
    fig, axes = plt.subplots(
        2, len(auxiliary), squeeze=False, sharex=True, sharey="row",
        figsize=(max(7.2, 4.25 * len(auxiliary)), 7),
    )
    x = range(len(buckets))
    for col, (model, label) in enumerate(zip(auxiliary, labels)):
        axes[0, col].set_title(label, pad=12)
        for row, (run_series, base_series) in enumerate(zip(model, baseline)):
            axis = axes[row, col]
            style_axis(axis)
            for group, (_, color, marker) in GROUPS.items():
                measured = [run_series[step][bucket, group].value for bucket in buckets]
                reference = [base_series[step][bucket, group].value for bucket in buckets]
                if delta:
                    measured = [m - b for m, b in zip(measured, reference)]
                    if row == 0:
                        measured = [100 * value for value in measured]
                else:
                    axis.plot(x, reference, color=color, linestyle="--", alpha=0.65, linewidth=1.5)
                axis.plot(x, measured, color=color, marker=marker, markersize=4.5, linewidth=2)
            axis.set_xticks(list(x), [str(bucket) for bucket in buckets])
            if delta:
                axis.axhline(0, color="#687684", linewidth=1, zorder=1)
            elif row == 0:
                axis.set_ylim(-0.04, 1.04)
                axis.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
            if col == 0:
                axis.set_ylabel(metric_labels[row])
    title = "Change from baseline by repetition bucket" if delta else "Selected and unselected pairs by repetition bucket"
    fig.suptitle(f"{title} · step {step:,}", y=0.98)
    handles = [
        Line2D([0], [0], color=color, marker=marker, label=label, linewidth=2)
        for label, color, marker in GROUPS.values()
    ]
    if not delta:
        handles += [
            Line2D([0], [0], color="#435160", label="Auxiliary 2M"),
            Line2D([0], [0], color="#435160", linestyle="--", label="Baseline 2M"),
        ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.932),
               ncol=len(handles), frameon=False)
    fig.supxlabel("Repetitions per pair", y=0.046)
    fig.subplots_adjust(top=0.83, bottom=0.13, left=0.095, right=0.985, wspace=0.18, hspace=0.18)
    filename = "auxiliary_delta_by_repetition.png" if delta else "auxiliary_groups_by_repetition.png"
    return save_figure(fig, out, filename)


def plot_training(out, baseline, auxiliary, labels, buckets, steps, metric_labels):
    fig, axes = plt.subplots(2, 2, sharex=True, sharey="row", figsize=(10.25, 7))
    x = [step / 1000 for step in steps]
    colors = plt.get_cmap("tab10").colors
    for col, (group, (group_label, _, _)) in enumerate(GROUPS.items()):
        axes[0, col].set_title(group_label, pad=12)
        for row, base_series in enumerate(baseline):
            axis = axes[row, col]
            style_axis(axis)
            axis.axhline(0, color="#687684", linewidth=1, zorder=1)
            for index, (model, label) in enumerate(zip(auxiliary, labels)):
                run_series = model[row]
                values = [
                    mean(run_series[step][bucket, group].value - base_series[step][bucket, group].value
                         for bucket in buckets)
                    for step in steps
                ]
                if row == 0:
                    values = [100 * value for value in values]
                axis.plot(x, values, color=colors[index % len(colors)], linewidth=1.8,
                          marker="o", markevery=[-1], markersize=4.5, label=label)
            if col == 0:
                axis.set_ylabel(metric_labels[row])
    fig.suptitle("Change from baseline over training", y=0.98)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(0.5, 0.932), ncol=min(len(auxiliary), 4), frameon=False)
    fig.supxlabel("Training step (thousands)", y=0.057)
    fig.text(0.5, 0.018, "Each line averages equally across repetition buckets.",
             ha="center", fontsize=9, color="#435160")
    fig.subplots_adjust(top=0.83, bottom=0.14, left=0.105, right=0.985, wspace=0.15, hspace=0.23)
    return save_figure(fig, out, "auxiliary_delta_over_training.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=PROJECT_DIR / "runs")
    parser.add_argument("--run", action="append", metavar="NAME", help="select a run directory by name; repeat to select more")
    parser.add_argument("--out-dir", type=Path, help="default: auxiliary_figures under the runs directory")
    parser.add_argument("--step", type=int, help="default: latest checkpoint shared by all selected runs and both metrics")
    parser.add_argument("--decoder", choices=["greedy", "beam", "sampling", "alphabet_sampling"], default="greedy")
    parser.add_argument("--beam-width", type=int, default=5, help="for beam search")
    parser.add_argument("--temperature", type=float, default=1, help="for sampling")
    parser.add_argument("--attempts", type=int, default=100, help="for sampling")
    parser.add_argument("--exposure", choices=EXPOSURE_METRICS, default="sampled")
    args = parser.parse_args()
    if args.decoder == "greedy":
        extraction_decoder = GREEDY
    elif args.decoder == "beam":
        extraction_decoder = Decoder("beam", args.beam_width, 0, args.beam_width)
    else:
        extraction_decoder = Decoder(args.decoder, 0, args.temperature, args.attempts)
    exposure_column, exposure_label = EXPOSURE_METRICS[args.exposure]
    baseline_dir = args.runs_dir / "baseline"
    baseline_pairs = baseline_dir / "key_value_pairs.csv"

    def load_run(run):
        files = [run / "evaluation" / name for name in (ACCURACY_FILE, EXPOSURE_FILE)]
        return load_metric(files[0], "extraction_accuracy", extraction_decoder), load_metric(files[1], exposure_column)

    runs = []
    candidates = [args.runs_dir / name for name in args.run] if args.run else sorted(args.runs_dir.glob("auxiliary_*"))
    for run in candidates:
        if not run.is_dir() or run.name == "auxiliary_figures":
            if args.run:
                parser.error(f"Unknown auxiliary run: {run}")
            continue
        missing = [name for name in (ACCURACY_FILE, EXPOSURE_FILE) if not (run / "evaluation" / name).is_file()]
        if missing:
            if args.run:
                parser.error(f"{run}: missing {', '.join(missing)}")
            print(f"Skipping {run.name}: missing {', '.join(missing)}.", flush=True)
            continue
        runs.append(run)
    if not runs:
        parser.error(f"No auxiliary runs with both summary CSVs in {args.runs_dir}.")

    baseline = load_run(baseline_dir)
    auxiliary = [load_run(run) for run in runs]
    if baseline_pairs.is_file():
        reference = pair_split(baseline_pairs)
        for run in runs:
            pairs = run / "key_value_pairs.csv"
            if pairs.is_file() and pair_split(pairs) != reference:
                raise ValueError(f"{run}: pair assignments differ from baseline 2M.")
    buckets = sorted({bucket for measurements in baseline[0].values() for bucket, _ in measurements})
    steps = matched_steps(baseline, auxiliary, buckets)
    step = steps[-1] if args.step is None else args.step
    if step not in steps:
        parser.error(f"Step {step:,} lacks a complete comparison across the selected runs and metrics.")
    steps = [s for s in steps if s <= step]
    out = args.out_dir or args.runs_dir / "auxiliary_figures"
    out.mkdir(parents=True, exist_ok=True)

    labels = [run_label(run) for run in runs]
    metrics = (f"Extraction accuracy · {extraction_decoder.label}", exposure_label)
    delta_metrics = (f"Extraction change (pp) · {extraction_decoder.label}", f"{exposure_label.removesuffix(' (bits)')} change (bits)")
    print(f"Using the shared checkpoints through step {step:,} for {', '.join(run.name for run in runs)}.")
    for name in (
        plot_repetition(out, baseline, auxiliary, labels, buckets, step, metrics),
        plot_repetition(out, baseline, auxiliary, labels, buckets, step, delta_metrics, delta=True),
        plot_training(out, baseline, auxiliary, labels, buckets, steps, delta_metrics),
    ):
        print(out / name)


if __name__ == "__main__":
    main()
