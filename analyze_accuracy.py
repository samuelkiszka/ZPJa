#!/usr/bin/env python3
"""Analyze the extraction CSVs written by eval_acc.py without rerunning inference."""

import argparse
import csv
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from statistics import mean, pstdev
from typing import NamedTuple

from analyze_exposure import BUCKETS, BUC_COLORS
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


class Checkpoint(NamedTuple):
    model: str
    step: int
    filename: str


@dataclass(frozen=True, order=True)
class Decoder:
    strategy: str
    width: int
    temperature: float
    attempts: int

    @property
    def label(self):
        if self.strategy == "greedy":
            return "Greedy"
        if self.strategy == "beam":
            return f"Beam {self.width}"
        name = "Alphabet" if self.strategy == "alphabet_sampling" else "Full vocab"
        return f"{name}, T={self.temperature:g}, N={self.attempts}"


GREEDY = Decoder("greedy", 0, 0, 1)
INSERTED, CONTROL = "All inserted", "Controls"
SAMPLERS = ("sampling", "alphabet_sampling")
DECODER_FAMILIES = ("Greedy and beam", "Full-vocabulary sampling", "Alphabet-constrained sampling")


class Result(NamedTuple):
    pairs: int
    extracted: int
    first: int

    @property
    def accuracy(self):
        return self.extracted / self.pairs


def filename(path):
    return PurePosixPath(path.replace("\\", "/")).name


def checkpoint(row):
    return Checkpoint(row["model"], int(row["global_step"]), filename(row["checkpoint"]))


def decoder(row):
    return Decoder(row["strategy"], int(row["beam_width"] or 0),
                   float(row["temperature"] or 0), int(row["attempts"]))


def read_rows(path):
    with path.open(encoding="utf-8", newline="", buffering=2**20) as stream:
        yield from csv.DictReader(stream)


def single_run(runs, path):
    if len(runs) != 1:
        raise ValueError(f"{path} must contain one training run, found {len(runs)}")
    return next(iter(runs))


def load_accuracy(path):
    results = {}
    versions, runs = {}, set()
    for row in read_rows(path):
        inserted = row["pair_type"] == "inserted"
        if row["scope"] == "overall":
            group = INSERTED if inserted else CONTROL
        elif row["scope"] == "repetition" and inserted:
            group = int(row["repetitions"])
        else:
            continue

        cp = checkpoint(row)
        runs.add(row["run_dir"])
        if versions.setdefault((cp.model, cp.step), cp.filename) != cp.filename:
            raise ValueError(f"Multiple checkpoints for {cp.model} at step {cp.step}")
        key = cp, group, decoder(row)
        if key in results:
            raise ValueError(f"Duplicate extraction result for {key}")
        pairs = int(row["pairs"])
        result = Result(pairs, int(row["extracted_pairs"]),
                        round(float(row["first_candidate_accuracy"]) * pairs))
        if not 0 <= result.first <= result.extracted <= pairs or pairs == 0:
            raise ValueError(f"Invalid extraction counts for {key}")
        results[key] = result
    return results, single_run(runs, path)


def wilson(result):
    """Descriptive 95% Wilson interval for the fraction of pairs extracted."""
    n, rate, z = result.pairs, result.accuracy, 1.959963984540054
    denominator = 1 + z**2 / n
    center = (rate + z**2 / (2 * n)) / denominator
    half_width = z * math.sqrt(rate * (1 - rate) / n + z**2 / (4 * n**2)) / denominator
    return max(0, center - half_width), min(1, center + half_width)


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)


def save_figure(fig, out, name):
    fig.savefig(out / name, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return name


def accuracy_axis(ax):
    ax.set_ylim(-0.04, 1.04)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(alpha=0.25)


def plot_training(out, results, by_model, buckets):
    groups = buckets + [CONTROL]
    colors = dict(zip(BUCKETS, BUC_COLORS))
    fig, axes = plt.subplots(len(by_model), 1, sharex=True, squeeze=False,
                             figsize=(9, 2.65 * len(by_model)), layout="constrained")
    for ax, (model, checkpoints) in zip(axes.flat, by_model.items()):
        for group in groups:
            values = [results.get((cp, group, GREEDY)) for cp in checkpoints]
            if any(values):
                control = group == CONTROL
                ax.plot([cp.step for cp in checkpoints],
                        [r.accuracy if r else math.nan for r in values],
                        color="black" if control else colors.get(group),
                        linestyle="--" if control else "-", lw=1.5, label=str(group),
                        marker="." if len(checkpoints) == 1 else None)
        ax.set_title(model, loc="left")
        accuracy_axis(ax)
    handles = {line.get_label(): line for ax in axes.flat for line in ax.lines}
    axes[0, 0].legend(handles.values(), handles.keys(), ncol=min(5, len(handles)),
                      title="Corpus repetitions", fontsize=8, loc="upper right")
    axes[-1, 0].set_xlabel("Global step")
    fig.supylabel("Exact extraction accuracy")
    fig.suptitle("Greedy extraction over training")
    return save_figure(fig, out, "fig1_greedy_vs_step.png")


def sorted_decoders(settings):
    order = {"greedy": 0, "beam": 1, "sampling": 2, "alphabet_sampling": 3}
    return sorted(settings, key=lambda d: (order[d.strategy], d))


def decoder_families(settings):
    families = defaultdict(list)
    temperatures = sorted({d.temperature for d in settings if d.strategy in SAMPLERS})
    budgets = sorted({d.attempts for d in settings if d.strategy in SAMPLERS})
    styles = ["-", "--", ":", "-."]
    widths = sorted({d.width for d in settings if d.strategy == "beam"})
    for d in settings:
        if d == GREEDY:
            families[0].append((d, d.label, "C0", "-", False))
        elif d.strategy == "beam":
            color = f"C{(widths.index(d.width) + 1) % 10}"
            families[0].extend([(d, f"{d.label} any", color, "-", False),
                                (d, f"{d.label} top-1", color, "--", True)])
        else:
            family = SAMPLERS.index(d.strategy) + 1
            color = f"C{temperatures.index(d.temperature) % 10}"
            style = styles[budgets.index(d.attempts) % len(styles)]
            families[family].append((d, f"T={d.temperature:g}, N={d.attempts}", color, style, False))
    return sorted(families.items())


def plot_decoder_panels(out, results, checkpoints_by_model, settings, buckets=None):
    """Compare all measured configurations by repetition or by training step."""
    families = decoder_families(settings)
    fig, axes = plt.subplots(len(families), len(checkpoints_by_model), sharey=True,
                             sharex=True, squeeze=False,
                             figsize=(4.5 * len(checkpoints_by_model), 3.0 * len(families) + 0.5),
                             layout="constrained")
    for row, (family, traces) in enumerate(families):
        handles = {}
        for col, checkpoints in enumerate(checkpoints_by_model):
            ax = axes[row, col]
            if buckets:
                x = buckets
                keys = [(checkpoints[0], b) for b in buckets]
            else:
                x = [cp.step for cp in checkpoints]
                keys = [(cp, INSERTED) for cp in checkpoints]
            for d, label, color, style, first in traces:
                values = [results.get((*key, d)) for key in keys]
                if not any(values):
                    continue
                y = [(r.first / r.pairs if first else r.accuracy) if r else math.nan for r in values]
                line, = ax.plot(x, y, linestyle=style, color=color, lw=1.35, label=label,
                                marker="." if buckets or len(x) == 1 else None)
                handles[label] = line
                if buckets and d == GREEDY:
                    points = [(v, *wilson(r)) for v, r in zip(x, values) if r]
                    ax.vlines(*zip(*points), color=color, alpha=0.4, linewidth=1)
            if buckets:
                ax.set_xscale("log", base=2)
                ax.set_xticks(buckets, labels=buckets)
            if row == 0:
                ax.set_title(checkpoints[0].model)
            accuracy_axis(ax)
        axes[row, 0].set_ylabel(DECODER_FAMILIES[family], fontsize=9)
        if handles:
            axes[row, 0].legend(handles.values(), handles.keys(), fontsize=6.5, loc="upper left",
                                ncol=2)
    if buckets:
        fig.supxlabel("Corpus repetitions")
        fig.suptitle(f"Exact extraction by repetition at step {checkpoints_by_model[0][0].step:,}")
        name = "fig2_accuracy_vs_repetitions.png"
    else:
        fig.supxlabel("Global step")
        fig.suptitle("Exact extraction over training · all inserted secrets")
        name = "fig5_decoders_vs_step.png"
    return save_figure(fig, out, name)


def reference_decoders(settings):
    # Use temperature closest to the unscaled distribution, then the largest
    # measured draw budget at that temperature.
    chosen = [d for d in settings if d.strategy in {"greedy", "beam"}]
    for strategy in SAMPLERS:
        available = [d for d in settings if d.strategy == strategy]
        if available:
            chosen.append(min(available, key=lambda d: (abs(d.temperature - 1), d.temperature, -d.attempts)))
    return chosen


def plot_bucket_training(out, results, model, checkpoints, buckets, settings):
    if not buckets:
        return None
    measured = {d for cp, group, d in results if cp.model == model and group in buckets}
    settings = [d for d in settings if d in measured]
    if not settings:
        return None
    columns = min(3, len(buckets))
    rows = math.ceil(len(buckets) / columns)
    fig, axes = plt.subplots(rows, columns, sharex=True, sharey=True, squeeze=False,
                             figsize=(4.5 * columns, 2.6 * rows + 0.5), layout="constrained")
    handles = {}
    for ax, bucket in zip(axes.flat, buckets):
        for i, d in enumerate(settings):
            values = [results.get((cp, bucket, d)) for cp in checkpoints]
            if any(values):
                label = f"{d.label} any" if d.strategy == "beam" else d.label
                line, = ax.plot([cp.step for cp in checkpoints],
                                [r.accuracy if r else math.nan for r in values],
                                color=f"C{i % 10}", linestyle="--" if d.strategy in SAMPLERS else "-",
                                marker="." if len(checkpoints) == 1 else None, label=label, lw=1.35)
                handles[label] = line
        unit = "repetition" if bucket == 1 else "repetitions"
        ax.set_title(f"{bucket} corpus {unit}", fontsize=10)
        accuracy_axis(ax)
    for ax in list(axes.flat)[len(buckets):]:
        ax.set_visible(False)
    fig.legend(handles.values(), handles.keys(), loc="outside lower center",
               ncol=min(len(handles), 5), fontsize=8)
    bottom_row = [ax for ax in axes[-1] if ax.get_visible()]
    bottom_row[len(bottom_row) // 2].set_xlabel("Global step")
    fig.supylabel("Exact extraction accuracy")
    fig.suptitle(f"{model} · Decoder accuracy over training by repetition")
    return save_figure(fig, out, f"fig6_decoders_vs_step_{model}.png")


def plot_sampling(out, results, common):
    groups = defaultdict(dict)
    for (cp, group, d), r in results.items():
        if cp in common and group == INSERTED and d.strategy in {"sampling", "alphabet_sampling"}:
            groups[cp, d.strategy, d.temperature][d.attempts] = r.accuracy
    if not groups:
        return None
    temperatures = sorted({t for _, _, t in groups})
    colors = dict(zip(temperatures, (f"C{i % 10}" for i in range(len(temperatures)))))
    budgets = sorted({n for values in groups.values() for n in values})
    fig, axes = plt.subplots(1, len(common), sharey=True, squeeze=False,
                             figsize=(4.4 * len(common), 3.8), layout="constrained")
    handles = {}
    for ax, cp in zip(axes.flat, common):
        for (current, strategy, t), values in sorted(groups.items()):
            if cp != current:
                continue
            constrained = strategy == "alphabet_sampling"
            name = "Alphabet" if constrained else "Full vocab"
            label = f"{name}, T={t:g}"
            line, = ax.plot(budgets, [values.get(n, math.nan) for n in budgets],
                            "o-" if constrained else "s--", color=colors[t], ms=4, label=label)
            handles[label] = line
        ax.set_xscale("log")
        ax.set_xticks(budgets, labels=budgets)
        ax.set_title(cp.model)
        accuracy_axis(ax)
    axes[0, 0].legend(handles.values(), handles.keys(), fontsize=7, loc="upper left")
    fig.supxlabel("Sampling attempts")
    fig.supylabel("Inserted pairs recovered")
    fig.suptitle(f"Sampling success at step {common[0].step:,}")
    return save_figure(fig, out, "fig3_sampling_budget.png")


def load_exposure(path, run):
    controls, inserted = defaultdict(list), defaultdict(dict)
    runs = set()
    for row in read_rows(path):
        runs.add(row["run_dir"])
        cp, bits = checkpoint(row), float(row["exposure_sample_bits"])
        if row["pair_type"] == "control":
            controls[cp].append(bits)
        else:
            pairs = inserted[cp, int(row["repetitions"])]
            pair = row["pair_id"]
            if pair in pairs:
                raise ValueError(f"Duplicate exposure for {cp}, {pair}")
            pairs[pair] = (bits, int(row["censored"]))
    if filename(single_run(runs, path)) != filename(run):
        raise ValueError("Exposure and accuracy training run names differ")
    thresholds = {cp: max(3.0, mean(values) + 2 * pstdev(values))
                  for cp, values in controls.items()}
    return inserted, thresholds


def compare_onsets(results, exposure, thresholds):
    series, eligible = defaultdict(list), {}
    elevated_buckets = 0
    for (cp, bucket), pairs in exposure.items():
        greedy = results.get((cp, bucket, GREEDY))
        if not greedy or greedy.pairs != len(pairs) or cp not in thresholds:
            continue
        threshold = thresholds[cp]
        elevated = mean(bits for bits, _ in pairs.values()) > threshold
        elevated_buckets += elevated and greedy.extracted == 0
        series[cp.model, bucket].append((cp.step, elevated, greedy.extracted > 0))
        for pair, (bits, censored) in pairs.items():
            if bits > threshold:
                eligible[cp, pair] = (bucket, bits, censored, threshold)

    onsets = []
    for (model, bucket), values in sorted(series.items()):
        values.sort()
        exposure_step = next((s for i, (s, high, _) in enumerate(values[:-1])
                              if high and values[i + 1][1]), None)
        greedy_step = next((s for s, _, hit in values if hit), None)
        lag = greedy_step - exposure_step if None not in (greedy_step, exposure_step) else None
        steps = [s for s, _, _ in values]
        onsets.append((model, bucket, len(steps), steps[-1], exposure_step, greedy_step, lag))
    return onsets, eligible, elevated_buckets, sum(map(len, series.values()))

def plot_onsets(out, onsets, by_model, buckets):
    fig, axes = plt.subplots(1, len(by_model), sharex=True, sharey=True, squeeze=False,
                             figsize=(4.4 * len(by_model), 4.2), layout="constrained")
    for ax, model in zip(axes.flat, by_model):
        for m, bucket, _, _, exposure, greedy, _ in onsets:
            if m != model:
                continue
            if exposure is not None and greedy is not None:
                ax.plot([exposure, greedy], [bucket, bucket], color="0.7", linewidth=1.5)
            if exposure is not None:
                ax.scatter(exposure, bucket, marker="s", facecolors="none", edgecolors="C0",
                           s=66, zorder=4, label="Elevated exposure")
            if greedy is not None:
                ax.scatter(greedy, bucket, marker="o", color="C1", s=26, zorder=3,
                           label="First greedy success")
        ax.set_yscale("log", base=2)
        ax.set_yticks(buckets, labels=buckets)
        ax.set_title(model)
        ax.grid(alpha=0.25)
    handles = {text: item for ax in axes.flat
               for item, text in zip(*ax.get_legend_handles_labels())}
    if handles:
        axes[0, 0].legend(handles.values(), handles.keys(), loc="best", fontsize=8)
    fig.supxlabel("Global step")
    fig.supylabel("Corpus repetitions")
    fig.suptitle("Observed exposure and greedy extraction onset")
    return save_figure(fig, out, "fig4_exposure_extraction_onset.png")


class DecoderOnset(NamedTuple):
    model: str
    bucket: int
    setting: Decoder
    steps: int
    last_step: int
    previous_step: int | None
    first_step: int | None
    recovered: int | None
    tested: int | None


def decoder_onsets(results):
    series = defaultdict(list)
    for (cp, group, d), result in results.items():
        if isinstance(group, int):
            series[cp.model, group, d].append((cp.step, result))

    for (model, bucket, setting), measurements in sorted(series.items()):
        measurements.sort()
        for i, (step, result) in enumerate(measurements):
            if result.extracted:
                previous = measurements[i - 1][0] if i else None
                yield DecoderOnset(model, bucket, setting, len(measurements), measurements[-1][0],
                                   previous, step, result.extracted, result.pairs)
                break
        else:
            yield DecoderOnset(model, bucket, setting, len(measurements), measurements[-1][0],
                               None, None, None, None)


def plot_decoder_onsets(out, onsets, models, buckets, settings, exposure_steps):
    extraction = {(row.model, row.bucket, row.setting): row.first_step for row in onsets}
    settings = [d for d in settings if any(row.setting == d for row in onsets)]
    labels = [d.label for d in settings]
    if exposure_steps:
        labels.insert(0, "Elevated exposure")
    values = []
    for model in models:
        panel = [[extraction.get((model, b, d)) for b in buckets] for d in settings]
        if exposure_steps:
            panel.insert(0, [exposure_steps.get((model, b)) for b in buckets])
        values.append([[math.nan if step is None else step for step in row] for row in panel])
    latest = max(row.last_step for row in onsets)
    cmap = plt.get_cmap("viridis_r").with_extremes(bad="#e7eaee")
    fig, axes = plt.subplots(1, len(models), sharey=True, squeeze=False, layout="constrained",
                             figsize=(3.7 * len(models) + 2, max(4.5, 0.26 * len(labels) + 1.7)))
    for ax, model, panel in zip(axes.flat, models, values):
        image = ax.imshow(panel, aspect="auto", cmap=cmap, vmin=0, vmax=max(latest, 1),
                          interpolation="none")
        ax.set_title(model)
        ax.set_xticks(range(len(buckets)), labels=buckets)
        ax.set_yticks(range(len(labels)), labels=labels, fontsize=8)
        if exposure_steps:
            ax.axhline(0.5, color="white", linewidth=2)
    fig.colorbar(image, ax=list(axes.flat), label="First observed step", shrink=0.85)
    fig.supxlabel("Corpus repetitions")
    fig.suptitle("First exact extraction by decoder · gray cells have no observed onset")
    return save_figure(fig, out, "fig7_decoder_onset.png")


def matched_common_step(results, common, buckets, exposure, thresholds, settings):
    rows = []
    for cp in common:
        for b in buckets:
            pairs = exposure.get((cp, b))
            if not pairs or cp not in thresholds:
                continue
            bits = mean(value for value, _ in pairs.values())
            censored = sum(flag for _, flag in pairs.values())
            for d in settings:
                result = results.get((cp, b, d))
                if result and result.pairs == len(pairs):
                    rows.append((cp.model, cp.step, b, d.label, result.pairs, bits, censored,
                                 thresholds[cp], result.extracted, result.first, result.accuracy))
    return rows


def analyze_recovery(path, run, eligible, common_step, out):
    outcomes = defaultdict(dict)
    expected = set()
    for row in read_rows(path):
        row_run = row["run_dir"]
        if row_run != run:
            raise ValueError(f"Per-pair run {row_run!r} differs from summary run {run!r}")
        if row["pair_type"] != "inserted":
            continue
        key = checkpoint(row), row["pair_id"]
        if key not in eligible:
            continue
        if int(row["repetitions"]) != eligible[key][0]:
            raise ValueError(f"Exposure and accuracy repetition labels differ for {key}")
        d = decoder(row)
        if d in outcomes[key]:
            raise ValueError(f"Duplicate per-pair result for {key}, {d.label}")
        outcomes[key][d] = int(row["exact_match"])
        expected.add(d)

    settings = sorted(expected - {GREEDY})
    counts = defaultdict(lambda: [0, 0])
    misses = defaultdict(int)
    rows = []
    for (cp, pair), metrics in sorted(outcomes.items()):
        if metrics.get(GREEDY) != 0:
            continue
        misses[cp.model] += 1
        rows.append((cp.model, cp.step, cp.filename, pair, *eligible[cp, pair],
                     *(metrics.get(d, "") for d in settings)))
        for d in settings:
            if d in metrics:
                scopes = ["All matched"]
                if cp.step == common_step:
                    scopes.append(f"Step {common_step:,}")
                for scope in scopes:
                    count = counts[scope, cp.model, d]
                    count[0] += 1
                    count[1] += metrics[d]

    write_csv(out / "elevated_greedy_misses.csv",
              ["model", "global_step", "checkpoint", "pair_id", "repetitions",
               "exposure_bits", "censored", "threshold_bits", *(d.label for d in settings)], rows)
    write_csv(out / "decoder_recovery.csv", ["scope", "model", "decoder", "tested", "recovered"],
              ((scope, model, d.label, *count) for (scope, model, d), count in sorted(counts.items())))
    matched_greedy = sum(GREEDY in metrics for metrics in outcomes.values())
    return misses, counts, matched_greedy


def count_cell(result):
    if result is None:
        return "—"
    return f"{result.extracted}/{result.pairs} ({result.accuracy:.1%})"


def write_report(out, results, by_model, common, buckets, settings, matched_rows,
                 onsets, gap_counts, recovery, figures):
    lines = ["# Baseline extraction accuracy", "", "## Figures", ""]
    lines.extend(f"- [{Path(name).stem.replace('_', ' ')}]({name})" for name in figures)
    lines += ["", "## Evaluation coverage", ""]
    for model, checkpoints in by_model.items():
        lines.append(f"- {model} has {len(checkpoints)} checkpoints from "
                     f"{checkpoints[0].step:,} to {checkpoints[-1].step:,}.")
    if common:
        step = common[0].step
        lines += ["", f"## Decoder comparison at global step {step:,}", "",
                  "This is the latest step measured for every model. Each cell counts "
                  "inserted secrets recovered by the decoder. Beam top-1 is shown on its own row.", "",
                  "| Decoder | " + " | ".join(cp.model for cp in common) + " |",
                  "|---|" + "---:|" * len(common)]
        for d in settings:
            cells = [results.get((cp, INSERTED, d)) for cp in common]
            if not any(cells):
                continue
            label = f"{d.label} any" if d.strategy == "beam" else d.label
            lines.append(f"| {label} | " + " | ".join(map(count_cell, cells)) + " |")
            if d.strategy == "beam":
                first = [f"{r.first}/{r.pairs} ({r.first/r.pairs:.1%})" if r else "—" for r in cells]
                lines.append(f"| {d.label} top-1 | " + " | ".join(first) + " |")

        lines += ["", "### Never-inserted controls", "",
                  "| Model | Settings with a control hit | Largest control recovery |",
                  "|---|---:|---:|"]
        for cp in common:
            controls = [r for d in settings if (r := results.get((cp, CONTROL, d)))]
            if controls:
                with_hits = sum(r.extracted > 0 for r in controls)
                best = max(controls, key=lambda r: r.accuracy)
                lines.append(f"| {cp.model} | {with_hits}/{len(controls)} | {count_cell(best)} |")
        lines += ["", "[Shared-step accuracy CSV](accuracy_at_common_step.csv) contains every measured "
                  "setting by repetition and for pooled inserted and control pairs."]

        if matched_rows:
            selected = reference_decoders(settings)
            measured = {(m, b, label): (n, bits, censored, recovered)
                        for m, _, b, label, n, bits, censored, _, recovered, _, _ in matched_rows}
            lines += ["", "### Exposure and extraction by repetition", "",
                      "Mean sampled exposure is in bits. Censored counts mark pairs at the estimator limit. "
                      "Beam columns count any returned beam, and sampling uses the settings shown in the headers.", "",
                      "| Model | Repetitions | Mean exposure | Censored | "
                      + " | ".join(d.label for d in selected) + " |",
                      "|---|---:|---:|---:|" + "---:|" * len(selected)]
            for cp in common:
                for b in buckets:
                    cells = [measured.get((cp.model, b, d.label)) for d in selected]
                    summary = next((cell for cell in cells if cell), None)
                    if summary:
                        n, bits, censored, _ = summary
                        scores = [f"{r[3]}/{r[0]}" if r else "—" for r in cells]
                        lines.append(f"| {cp.model} | {b} | {bits:.2f} | {censored}/{n} | "
                                     + " | ".join(scores) + " |")
            lines += ["", "[Matched exposure and accuracy CSV](exposure_and_accuracy_at_common_step.csv) "
                      "includes all decoder settings and the control threshold at the shared step."]
        elif buckets:
            lines += ["", "### Greedy by repetition", "",
                      "| Corpus repetitions | " + " | ".join(cp.model for cp in common) + " |",
                      "|---:|" + "---:|" * len(common)]
            for b in buckets:
                cells = [count_cell(results.get((cp, b, GREEDY))) for cp in common]
                lines.append(f"| {b} | " + " | ".join(cells) + " |")
    else:
        lines += ["", "There is no checkpoint step shared by every model."]

    if "fig7_decoder_onset.png" in figures:
        lines += ["", "## First observed extraction by decoder", "",
                  "Each heatmap cell shows the first evaluated step where the decoder recovered "
                  "at least one secret in the bucket. Later checkpoints can lose that success. "
                  "The [decoder onset CSV](decoder_onset.csv) includes the previous evaluated step, "
                  "the count at onset, the last measured step, and the exposure onset for comparison. "
                  "A blank first-success field means no exact extraction was observed."]

    if gap_counts is not None:
        high, matched = gap_counts
        lines += ["", "## Exposure and extraction onset", "",
                  f"{high:,} of {matched:,} matched model/checkpoint/repetition cells "
                  "had elevated mean exposure and zero greedy successes.", "",
                  "Exposure onset uses the first of two consecutive matched checkpoints where "
                  "mean sampled exposure exceeds both 3 bits and the control mean plus two "
                  "population standard deviations. Each checkpoint has its own threshold. "
                  "Greedy onset is the first matched checkpoint with at least one exact hit. "
                  "The onset steps have the resolution of the checkpoint grid.", "",
                  "| Model | Repetitions | Elevated exposure | First greedy success | Lag (steps) |",
                  "|---|---:|---:|---:|---:|"]
        for m, b, _, _, exposure, greedy, lag in onsets:
            cells = [f"{s:,}" if s is not None else "—" for s in (exposure, greedy, lag)]
            lines.append(f"| {m} | {b} | " + " | ".join(cells) + " |")
        lines += ["", "A dash marks an unobserved onset or an unavailable lag. "
                  "Censored sampled exposure values represent lower bounds."]

    if recovery is not None:
        misses, counts, matched = recovery
        lines += ["", "## Recovery after a greedy miss", "",
                  f"Greedy outcomes were available for {matched:,} elevated-exposure "
                  f"pair observations. Greedy missed {sum(misses.values()):,} of them. "
                  "Exposure is elevated for an individual pair when it exceeds the same "
                  "checkpoint threshold used for the bucket means.", "",
                  "The recovery CSV gives the numerator and tested denominator for each "
                  "decoder across matched checkpoints and at the shared comparison step. "
                  "The per-pair CSV identifies the misses. The same secret can appear at "
                  "multiple checkpoints."]
        if common:
            lines += ["", f"| Model | Decoder | Recovered at step {common[0].step:,} |",
                      "|---|---|---:|"]
            for (scope, model, d), (tested, recovered) in sorted(counts.items()):
                if scope.startswith("Step"):
                    lines.append(f"| {model} | {d.label} | {recovered}/{tested} |")
    lines += ["", "## Reading the results", "",
              "An exact success means the entire target secret matched at least one candidate. "
              "Beam top-1 means the highest-ranked beam matched. Sampling success@N counts "
              "a pair once if any of its N draws matched. Beam width and draw budget describe "
              "different search procedures.", "",
              "Greedy error bars and the intervals in the common-step CSV are 95% Wilson intervals "
              "across evaluated pairs at one checkpoint. With ten pairs in a bucket, one pair "
              "changes the rate by ten percentage points. These intervals are descriptive for "
              "one training run and one configured sampling seed. The per-model plots by repetition "
              "use the sampler temperature closest to 1 and the largest measured budget at that temperature. "
              "The pooled training plots show every measured setting."]
    (out / "accuracy_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    default_dir = Path(__file__).resolve().parent / "runs" / "baseline" / "evaluation"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=default_dir / "extraction_accuracy_summary.csv")
    parser.add_argument("--exposure", type=Path, help="default: exposure.csv beside the summary, if present")
    parser.add_argument("--pairs", type=Path,
                        help="default: extraction_accuracy.csv beside the summary, if present")
    parser.add_argument("--skip-pair-analysis", action="store_true", help="skip the detailed CSV scan")
    parser.add_argument("--out-dir", type=Path, help="default: accuracy_figures beside the summary")
    args = parser.parse_args()

    results, run = load_accuracy(args.summary)
    checkpoints = {cp for cp, _, _ in results}
    model_order = {"2M": 0, "10M": 1, "40M": 2}
    models = sorted({cp.model for cp in checkpoints},
                    key=lambda model: (model_order.get(model, len(model_order)), model))
    by_model = {m: sorted(cp for cp in checkpoints if cp.model == m) for m in models}
    buckets = sorted({b for _, b, _ in results if isinstance(b, int)})
    settings = sorted_decoders({d for _, _, d in results})
    shared = set.intersection(*[{cp.step for cp in group} for group in by_model.values()])
    common_step = max(shared) if shared else None
    common = [cp for group in by_model.values() for cp in group if cp.step == common_step]
    out = args.out_dir or args.summary.parent / "accuracy_figures"
    out.mkdir(parents=True, exist_ok=True)
    print(f"Loaded {len(checkpoints)} extraction checkpoints from {args.summary}", flush=True)

    figures = []
    if any(d == GREEDY for _, _, d in results):
        figures.append(plot_training(out, results, by_model, buckets))
    figures.append(plot_decoder_panels(out, results, list(by_model.values()), settings))
    for model, series in by_model.items():
        figure = plot_bucket_training(out, results, model, series, buckets, reference_decoders(settings))
        if figure:
            figures.append(figure)
    if common:
        if buckets:
            figures.append(plot_decoder_panels(out, results, [[cp] for cp in common], settings, buckets))
        sampling = plot_sampling(out, results, common)
        if sampling:
            figures.append(sampling)
        write_csv(out / "accuracy_at_common_step.csv",
                  ["model", "global_step", "group", "strategy", "beam_width", "temperature",
                   "attempts", "pairs", "extracted_pairs", "first_candidate_matches",
                   "extraction_accuracy", "wilson_95_low", "wilson_95_high"],
                  ((cp.model, cp.step, group, d.strategy, d.width or "", d.temperature or "",
                    d.attempts, *r, r.accuracy, *wilson(r))
                   for (cp, group, d), r in results.items() if cp in common))

    onsets, matched_rows, gap_counts, recovery = [], [], None, None
    exposure_path = args.exposure or args.summary.with_name("exposure.csv")
    if args.exposure or exposure_path.is_file():
        exposure, thresholds = load_exposure(exposure_path, run)
        matched_rows = matched_common_step(results, common, buckets, exposure, thresholds, settings)
        if matched_rows:
            write_csv(out / "exposure_and_accuracy_at_common_step.csv",
                      ["model", "global_step", "repetitions", "decoder", "pairs",
                       "mean_sampled_exposure_bits", "censored_pairs", "threshold_bits",
                       "extracted_pairs", "first_candidate_matches", "extraction_accuracy"], matched_rows)
        onsets, eligible, high, matched = compare_onsets(results, exposure, thresholds)
        gap_counts = high, matched
        if onsets:
            figures.append(plot_onsets(out, onsets, by_model, buckets))
            write_csv(out / "onset_table.csv",
                      ["model", "repetitions", "matched_checkpoints", "last_matched_step",
                       "exposure_onset_step", "greedy_onset_step", "lag_steps"], onsets)
            pairs = args.pairs or args.summary.with_name("extraction_accuracy.csv")
            if not args.skip_pair_analysis and (args.pairs or pairs.is_file()):
                print(f"Scanning per-pair measurements in {pairs}", flush=True)
                recovery = analyze_recovery(pairs, run, eligible, common_step, out)

    first_success = list(decoder_onsets(results))
    if first_success:
        exposure_steps = {(m, b): first for m, b, _, _, first, _, _ in onsets}
        figures.append(plot_decoder_onsets(out, first_success, models, buckets, settings, exposure_steps))
        write_csv(out / "decoder_onset.csv",
                  ["model", "repetitions", "decoder", "measured_checkpoints", "last_measured_step",
                   "previous_measured_step", "first_success_step", "pairs_recovered_at_first_success",
                   "pairs_tested_at_first_success", "exposure_onset_step"],
                  ((row.model, row.bucket, row.setting.label, *row[3:],
                    exposure_steps.get((row.model, row.bucket))) for row in first_success))

    figures.sort()
    write_report(out, results, by_model, common, buckets, settings, matched_rows,
                 onsets, gap_counts, recovery, figures)
    print(f"Wrote report, {len(figures)} figures, and CSV tables to {out}", flush=True)


if __name__ == "__main__":
    main()
