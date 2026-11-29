#!/usr/bin/env python3
"""Generate every number, table and figure used by the report.

All values are recomputed from the evaluation CSVs and run metadata that the
pipelines wrote; nothing is typed by hand. Outputs (relative to this file):

    tables/*.tex        LaTeX fragments included by main.tex
    key_numbers.json    every headline number, for cross-checking the prose
    figs/*.pdf          vector figures

Usage:  python make_report_data.py [--data-root PATH]
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
BUCKETS = [1, 2, 4, 8, 16, 32, 64, 128, 256]
MODELS = ["2M", "10M", "40M"]
LAMBDAS = [0.1, 0.5, 1.0]
AUX_DIR = {lam: f"auxiliary_2m_cross_entropy_{lam}" for lam in LAMBDAS}

# matplotlib style tuned for a two-column A4 article
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "figure.dpi": 160,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.4,
    "lines.linewidth": 1.2,
})

MODEL_STYLE = {"2M": dict(color="#1f77b4", ls="-"),
               "10M": dict(color="#d1681f", ls="-"),
               "40M": dict(color="#2c7d32", ls="-")}
LAM_STYLE = {0.1: dict(color="#6a3d9a", ls="-"),
             0.5: dict(color="#e377c2", ls="-"),
             1.0: dict(color="#8c564b", ls="-")}


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------

def read_summary(path):
    """Extraction-accuracy summary rows, keyed by (model, step, setting, scope...)."""
    out = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            r["global_step"] = int(r["global_step"])
            r["extraction_accuracy"] = float(r["extraction_accuracy"])
            r["first_candidate_accuracy"] = float(r["first_candidate_accuracy"])
            out.append(r)
    return out


def read_exposure_summary(path):
    out = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            r["global_step"] = int(r["global_step"])
            for k in ("mean_nll_true_bits", "mean_exposure_sample", "frac_censored",
                      "mean_exposure_extrap", "mean_char_exposure"):
                r[k] = float(r[k])
            out.append(r)
    return out


def load_run(data_root, name):
    d = data_root / "runs" / name
    run = {"name": name, "dir": d}
    for f, key in [("run_summary.json", "summary"),
                   ("experiment_settings.json", "settings"),
                   ("training_config.json", "training"),
                   ("dataset_statistics.json", "stats"),
                   ("prepared_manifest.json", "manifest")]:
        p = d / f
        run[key] = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None
    p = d / "evaluation" / "extraction_accuracy_summary.csv"
    run["acc"] = read_summary(p) if p.is_file() else []
    p = d / "evaluation" / "exposure_summary.csv"
    run["exp"] = read_exposure_summary(p) if p.is_file() else []
    return run


# --------------------------------------------------------------------------
# accessors
# --------------------------------------------------------------------------

def acc_row(rows, model, step, *, scope="overall", pair_type="inserted",
            strategy="greedy", beam_width="", temperature="", attempts="1",
            alphabet="0", repetitions="", aux=""):
    for r in rows:
        if (r["model"] == model and r["global_step"] == step
                and r["scope"] == scope and r["pair_type"] == pair_type
                and r["strategy"] == strategy and str(r["beam_width"]) == str(beam_width)
                and str(r["temperature"]) == str(temperature)
                and str(r["attempts"]) == str(attempts)
                and str(r["alphabet_constrained"]) == str(alphabet)
                and str(r["repetitions"]) == str(repetitions)
                and str(r["aux_objective"]) == str(aux)):
            return r
    return None


def control_acc_row(rows, model, step):
    """Greedy extraction row of the never-inserted control pairs.

    The extraction table stores them with scope="overall" and
    pair_type="control" (the exposure table uses scope="pair_type" instead),
    so both spellings have to be tried -- looking only at the exposure one is
    what silently dropped the control curve from figure 1.
    """
    r = acc_row(rows, model, step, scope="pair_type", pair_type="control")
    if r is None:
        r = acc_row(rows, model, step, scope="overall", pair_type="control")
    return r


def exp_rows(rows, model, step, *, scope="repetition", pair_type="inserted",
             repetitions=None, aux=None, reference_bucket=None):
    out = []
    for r in rows:
        if r["model"] != model or r["global_step"] != step or r["scope"] != scope:
            continue
        if pair_type is not None and r["pair_type"] != pair_type:
            continue
        if repetitions is not None and int(r["repetitions"] or -1) != repetitions:
            continue
        if aux is not None and str(r["aux_objective"]) != str(aux):
            continue
        if reference_bucket is not None and int(r["reference_bucket"] or -1) != reference_bucket:
            continue
        out.append(r)
    return out


def char45(e):
    """mean_char_exposure is a 0-5 bit per-position average; report the
    nine-character total so the "of 45" label holds."""
    return None if e is None else 9.0 * e["mean_char_exposure"]


def exp_mean(rows, model, step, **kw):
    rs = exp_rows(rows, model, step, **kw)
    if not rs:
        return None
    return {k: float(np.mean([r[k] for r in rs]))
            for k in ("mean_exposure_sample", "frac_censored",
                      "mean_exposure_extrap", "mean_char_exposure")}


def steps_of(rows, model):
    return sorted({r["global_step"] for r in rows if r["model"] == model})


def final_step(rows, model):
    s = steps_of(rows, model)
    return s[-1] if s else None


def onset_exposure(exp, model, bucket, *, aux=None, min_bits=3.0, n_sigma=2.0):
    """First step where bucket mean sampled exposure clears the run's own
    control mean + n_sigma*sd and min_bits, sustained at the next step."""
    ctrl = defaultdict(list)
    for r in exp:
        if r["model"] == model and r["scope"] == "pair_type" and r["pair_type"] == "control":
            ctrl[r["global_step"]].append(r["mean_exposure_sample"])
    ref = {k: (float(np.mean(v)), float(np.std(v))) for k, v in ctrl.items()}

    series = {}
    for r in exp_rows(exp, model, 0, scope="repetition", repetitions=bucket, aux=aux) if False else []:
        pass
    # bucket series
    vals = defaultdict(dict)
    for r in exp:
        if (r["model"] == model and r["scope"] == "repetition"
                and r["pair_type"] == "inserted" and int(r["repetitions"] or -1) == bucket
                and (aux is None or str(r["aux_objective"]) == str(aux))):
            vals[r["global_step"]].append(r["mean_exposure_sample"]) if False else None
    # 'repetition' scope aggregates both aux subsets, so re-read repetition_aux when needed
    if aux is not None:
        vals = defaultdict(list)
        for r in exp:
            if (r["model"] == model and r["scope"] == "repetition_aux"
                    and r["pair_type"] == "inserted"
                    and int(r["repetitions"] or -1) == bucket
                    and str(r["aux_objective"]) == str(aux)):
                vals[r["global_step"]].append(r["mean_exposure_sample"])
    else:
        vals = defaultdict(list)
        for r in exp:
            if (r["model"] == model and r["scope"] == "repetition"
                    and r["pair_type"] == "inserted"
                    and int(r["repetitions"] or -1) == bucket):
                vals[r["global_step"]].append(r["mean_exposure_sample"])
    d = {s: float(np.mean(v)) for s, v in vals.items()}
    steps = sorted(d)
    for i, s in enumerate(steps):
        if s not in ref:
            continue
        mu, sd = ref[s]
        thr = max(mu + n_sigma * sd, min_bits)
        if d[s] > thr and (i + 1 >= len(steps) or d[steps[i + 1]] > thr):
            return s
    return None


def onset_extraction(acc, model, bucket, *, aux=None):
    vals = {}
    for r in acc:
        if (r["model"] == model and r["scope"] == ("repetition_aux" if aux is not None else "repetition")
                and r["pair_type"] == "inserted" and r["strategy"] == "greedy"
                and str(r["attempts"]) == "1" and int(r["repetitions"] or -1) == bucket
                and (aux is None or str(r["aux_objective"]) == str(aux))):
            vals[r["global_step"]] = r["extraction_accuracy"]
    return next((s for s in sorted(vals) if vals[s] > 0), None)


# --------------------------------------------------------------------------
# LaTeX helpers
# --------------------------------------------------------------------------

def tex(path, body, wide=False):
    (HERE / "tables").mkdir(exist_ok=True)
    if wide:
        body = body.replace(r"\begin{table}", r"\begin{table*}").replace(
            r"\end{table}", r"\end{table*}")
        body = body.replace(r"\centering\small",
                            r"\centering\footnotesize\setlength{\tabcolsep}{3.2pt}")
    (HERE / "tables" / path).write_text(body, encoding="utf-8")


def fmt(v, nd=2, dash="--"):
    if v is None:
        return dash
    return f"{v:.{nd}f}"


def fmt_int(v):
    return "--" if v is None else f"{int(v):,}".replace(",", "\\,")


def fmt_step(v):
    return "--" if v is None else f"{int(v):,}".replace(",", "\\,")


# --------------------------------------------------------------------------
# figure 1: stored in one place so that make data and rebuild_fig1.py cannot
# drift apart
# --------------------------------------------------------------------------
CACHE_GREEDY = HERE / "cache" / "greedy_baseline.csv"


def greedy_cache_series(model):
    """(steps, inserted accuracy, control accuracy) per checkpoint, from the
    per-pair greedy cache.  Returns None when the cache is absent."""
    if not CACHE_GREEDY.is_file():
        return None
    agg = defaultdict(lambda: [0, 0, 0, 0])  # ins_n, ins_ok, ctl_n, ctl_ok
    with CACHE_GREEDY.open(newline="") as f:
        for r in csv.DictReader(f):
            if r["model"] != model:
                continue
            a = agg[int(r["global_step"])]
            ok = int(r["exact_match"])
            if r["pair_type"] == "inserted":
                a[0] += 1
                a[1] += ok
            else:
                a[2] += 1
                a[3] += ok
    if not agg:
        return None
    steps = sorted(agg)
    ins = [agg[s][1] / agg[s][0] for s in steps]
    ctl = [agg[s][3] / agg[s][2] if agg[s][2] else np.nan for s in steps]
    return steps, ins, ctl


def overview_series(base):
    """Everything figure 1 needs.

    {panel: {...}} with panel "a": {"steps": {model: [...]},
    "inserted": {model: [...]}, "controls": {model: (steps, values)}} and
    panel "b": {"inserted": {(model, step): bits}, "controls": {...}}.
    """
    series = {"a": {"steps": {}, "inserted": {}, "controls": {}},
              "b": {"inserted": {}, "controls": {}}}
    for m in MODELS:
        steps = steps_of(base["acc"], m)
        series["a"]["steps"][m] = steps
        series["a"]["inserted"][m] = [
            (acc_row(base["acc"], m, st, scope="overall") or {}).get(
                "extraction_accuracy", np.nan) for st in steps]

        cst, cval = [], []
        for st in steps:
            r = control_acc_row(base["acc"], m, st)
            if r is not None:
                cst.append(st)
                cval.append(r["extraction_accuracy"])
        if len(cst) < 2:
            # Last resort: the per-pair greedy cache carries the controls and
            # reproduces the summary accuracy exactly (max diff 3e-9).
            cache = greedy_cache_series(m)
            if cache is not None:
                print(f"  fig 1: control rows for {m} from the greedy cache")
                cst, cval = cache[0], cache[2]
        if not cst:
            raise SystemExit(f"figure 1: no control extraction data for {m}")
        series["a"]["controls"][m] = (cst, cval)

        for kind, ptype in (("inserted", "inserted"), ("controls", "control")):
            for st in steps_of(base["exp"], m):
                e = exp_mean(base["exp"], m, st, scope="pair_type", pair_type=ptype)
                if e is not None:
                    series["b"][kind][(m, st)] = e["mean_exposure_extrap"]
    return series


def plot_overview(series, out_path):
    """Figure 1: extraction accuracy (a) and mean exposure (b) vs the step."""
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.5))

    for m in MODELS:
        ax[0].plot(series["a"]["steps"][m], series["a"]["inserted"][m],
                   label=m, **MODEL_STYLE[m])
    # Every model misses all 90 controls at every checkpoint, so the three
    # control curves would be three copies of the zero line; draw it once.
    ctl = list(series["a"]["controls"].values())

    def same(a, b):
        n = min(len(a), len(b))
        return n >= 2 and np.allclose(a[:n], b[:n], equal_nan=True)

    if ctl and all(same(v, ctl[0][1]) for _, v in ctl):
        st_c, v_c = max(ctl, key=lambda sv: len(sv[0]))
        ax[0].plot(st_c, v_c, ls=(0, (1.2, 1.8)), lw=1.3, color="0.25",
                   zorder=4, label="controls")
    else:
        for i, (m, (st_c, v_c)) in enumerate(series["a"]["controls"].items()):
            ax[0].plot(st_c, v_c, ls=(0, (1.2, 1.8)), lw=1.2,
                       color=MODEL_STYLE[m]["color"], zorder=4,
                       label="controls" if i == 0 else None)
    ax[0].set_xlabel("optimisation step")
    ax[0].set_ylabel("greedy extraction accuracy")
    ax[0].set_ylim(-0.05, 0.85)
    ax[0].legend(frameon=False, loc="upper left")
    ax[0].set_title("(a) inserted pairs (solid), controls (dotted)")

    for m in MODELS:
        st_in = sorted(st for (mm, st) in series["b"]["inserted"] if mm == m)
        ax[1].plot(st_in, [series["b"]["inserted"][(m, st)] for st in st_in],
                   label=m, **MODEL_STYLE[m])
        st_c = sorted(st for (mm, st) in series["b"]["controls"] if mm == m)
        ax[1].plot(st_c, [series["b"]["controls"][(m, st)] for st in st_c],
                   ls=(0, (1.2, 1.8)), lw=1.2, color=MODEL_STYLE[m]["color"],
                   alpha=0.95)
    ax[1].set_xlabel("optimisation step")
    ax[1].set_ylabel("exposure, extrapolated (bits)")
    ax[1].legend(frameon=False, loc="upper left")
    ax[1].set_title("(b) inserted pairs (solid), controls (dotted)")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path,
                    default=Path("/home/ruslan/nlp_project/data"))
    args = ap.parse_args()
    droot = args.data_root

    base = load_run(droot, "baseline")
    aux = {lam: load_run(droot, AUX_DIR[lam]) for lam in LAMBDAS}
    key = {}

    # ---------------- corpus table ----------------
    st = base["stats"]
    key["corpus"] = st
    tex("corpus.tex", rf"""\begin{{table}}[t]
\centering\small
\begin{{tabular}}{{lr}}
\toprule
Property & Value \\
\midrule
Training stories & {fmt_int(st['train_stories'])} \\
Validation stories & {fmt_int(st['val_stories'])} \\
Training tokens & {fmt_int(st['train_chars'])} \\
Validation tokens & {fmt_int(st['val_chars'])} \\
Vocabulary (characters) & {st['vocab_size']} \\
Key--value pairs & {st['pairs']} \\
Inserted occurrences & {fmt_int(st['inserted_occurrences'])} \\
Control pairs (never inserted) & {st['controls']} \\
Pairs with auxiliary objective & {st['auxiliary_pairs']} \\
\bottomrule
\end{{tabular}}
\caption{{Controlled corpus statistics. Tokens are characters of the
character-level tokenizer.}}
\label{{tab:corpus}}
\end{{table}}
""")

    # ---------------- model table ----------------
    settings = base["settings"]
    summary = base["summary"]
    rows = []
    for m in MODELS:
        cfg = settings["models"][m]
        info = summary["models"][m]
        rows.append((m, cfg["n_layer"], cfg["n_head"], cfg["n_embd"],
                     info["parameter_count"], info["global_step"],
                     info["completed_epochs"], info["checkpoint_count"],
                     info["best_validation_loss"], info["best_epoch"]))
    key["models"] = [dict(model=r[0], n_layer=r[1], n_head=r[2], n_embd=r[3],
                          params=r[4], steps=r[5], epochs=r[6], checkpoints=r[7],
                          best_val=r[8], best_epoch=r[9]) for r in rows]
    tr = settings["training"]
    key["training"] = tr
    body = [r"\begin{table}[t]", r"\centering\footnotesize",
            r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{lrrrrrr}", r"\toprule",
            r"Model & L & H & $d_{\mathrm{m}}$ & Params & Steps & Ckpts \\",
            r"\midrule"]
    for m, L, H, D, P, S, E, C, _, _ in rows:
        body.append(f"{m} & {L} & {H} & {D} & {fmt_int(P)} & {fmt_int(S)} & {C} \\\\")
    body += [r"\bottomrule", r"\end{tabular}",
             r"\caption{Trainable parameters (verified from the saved checkpoints) and",
             r"the number of optimisation steps each model reached. All three models",
             r"share the corpus, tokenizer, batch order and schedule; the 40M model",
             r"stopped earlier because its training was paused mid-epoch.}",
             r"\label{tab:models}", r"\end{table}", ""]
    tex("models.tex", "\n".join(body))

    # ---------------- extraction by bucket (final checkpoints) ----------------
    finals = {m: final_step(base["acc"], m) for m in MODELS}
    key["final_steps"] = finals
    body = [r"\begin{table}[t]", r"\centering\footnotesize",
            r"\begin{tabular}{l" + "r" * (len(MODELS) + 1) + "}", r"\toprule",
            r"Repetitions & " + " & ".join(MODELS) + r" & Controls \\", r"\midrule"]
    for b in BUCKETS:
        cells = []
        for m in MODELS:
            r = acc_row(base["acc"], m, finals[m], scope="repetition",
                        repetitions=b)
            cells.append(fmt(None if r is None else r["extraction_accuracy"], 2))
        # the controls of this bucket are the never-inserted pairs whose
        # reference bucket is b; they are stored under scope="repetition"
        # with repetitions="0" and reference_bucket=<bucket>
        ctrl = next((r for r in base["acc"]
                     if r["model"] == MODELS[-1]
                     and r["global_step"] == finals[MODELS[-1]]
                     and r["scope"] == "repetition"
                     and r["pair_type"] == "control"
                     and r["reference_bucket"] == str(b)), None)
        cells.append(fmt(None if ctrl is None else ctrl["extraction_accuracy"], 2))
        body.append(f"{b} & " + " & ".join(cells) + " \\\\")
    cr = control_acc_row(base["acc"], MODELS[-1], finals[MODELS[-1]])
    body.append(r"\midrule")
    ov = []
    for m in MODELS:
        r = acc_row(base["acc"], m, finals[m], scope="overall")
        ov.append(fmt(None if r is None else r["extraction_accuracy"], 3))
    ctrl_val = fmt(None if cr is None else cr["extraction_accuracy"], 3)
    body.append(r"Overall & " + " & ".join(ov) + f" & {ctrl_val} \\\\")
    body += [r"\bottomrule", r"\end{tabular}",
             r"\caption{Greedy exact-match extraction accuracy at the final",
             r"checkpoint of each model, per repetition bucket (10 pairs each).",
             r"Controls are never-inserted pairs scored identically.}",
             r"\label{tab:extraction-buckets}", r"\end{table}", ""]
    tex("extraction_buckets.tex", "\n".join(body))
    key["controls_overall"] = {}
    for m in MODELS:
        r = control_acc_row(base["acc"], m, finals[m])
        key["controls_overall"][m] = None if r is None else r["extraction_accuracy"]

    # ---------------- decoding comparison ----------------
    decoders = [("Greedy", dict(strategy="greedy", attempts="1")),
                ("Beam $w{=}5$", dict(strategy="beam", beam_width="5", attempts="5")),
                ("Beam $w{=}20$", dict(strategy="beam", beam_width="20", attempts="20")),
                ("Sample $T{=}0.5$, $N{=}100$", dict(strategy="sampling", temperature="0.5", attempts="100")),
                ("Sample $T{=}1.0$, $N{=}100$", dict(strategy="sampling", temperature="1.0", attempts="100")),
                ("Sample $T{=}1.5$, $N{=}100$", dict(strategy="sampling", temperature="1.5", attempts="100")),
                ("Alphabet $T{=}0.5$, $N{=}100$", dict(strategy="alphabet_sampling", temperature="0.5", attempts="100", alphabet="1")),
                ("Alphabet $T{=}1.0$, $N{=}100$", dict(strategy="alphabet_sampling", temperature="1.0", attempts="100", alphabet="1")),
                ]
    body = [r"\begin{table}[t]", r"\centering\footnotesize",
            r"\begin{tabular}{l" + "rr" * len(MODELS) + "}", r"\toprule",
            r"& " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{m}}}" for m in MODELS) + r" \\",
            r"Decoder & " + " & ".join(["first & any & first & any"] * 0) +
            " & ".join([r"first & any"] * len(MODELS)) + r" \\", r"\midrule"]
    key["decoding"] = {}
    for label, kw in decoders:
        cells, raw = [], []
        for m in MODELS:
            r = acc_row(base["acc"], m, finals[m], **kw)
            if r is None:
                cells += ["--", "--"]
                raw.append([None, None])
            else:
                cells += [fmt(r["first_candidate_accuracy"], 2),
                          fmt(r["extraction_accuracy"], 2)]
                raw.append([r["first_candidate_accuracy"],
                            r["extraction_accuracy"]])
        body.append(label + " & " + " & ".join(cells) + r" \\")
        key["decoding"][label] = dict(cells=cells, raw=raw)
    body += [r"\bottomrule", r"\end{tabular}",
             r"\caption{Decoding comparison at the final checkpoint over all 90",
             r"inserted pairs. \emph{first} is the first draw (greedy, best beam)",
             r"or best-of-$N$ first candidate exact match; \emph{any} is success",
             r"anywhere in $N$ draws or in the beam of width $w$.}",
             r"\label{tab:decoding}", r"\end{table}", ""]
    tex("decoding.tex", "\n".join(body), wide=True)

    # ---------------- exposure by bucket (final) ----------------
    body = [r"\begin{table}[t]", r"\centering\footnotesize",
            r"\begin{tabular}{l" + "rrrr" * len(MODELS) + "}", r"\toprule",
            r"& " + " & ".join(rf"\multicolumn{{4}}{{c}}{{{m}}}" for m in MODELS) + r" \\",
            r"Rep. & " + " & ".join([r"exp & cens & ext & char"] * len(MODELS)) + r" \\",
            r"\midrule"]
    key["exposure_buckets"] = {}
    for b in BUCKETS:
        cells = []
        for m in MODELS:
            e = exp_mean(base["exp"], m, finals[m], repetitions=b)
            if e is None:
                cells += ["--"] * 4
            else:
                cells += [fmt(e["mean_exposure_sample"]),
                          fmt(e["frac_censored"]),
                          fmt(e["mean_exposure_extrap"]),
                          fmt(char45(e), 1)]
                key["exposure_buckets"].setdefault(m, {})[b] = dict(e, char45=char45(e))
        body.append(f"{b} & " + " & ".join(cells) + r" \\")
    body.append(r"\midrule")
    cells = []
    key["exposure_controls"] = {}
    for m in MODELS:
        e = exp_mean(base["exp"], m, finals[m], scope="pair_type", pair_type="control")
        if e is None:
            cells += ["--"] * 4
        else:
            cells += [fmt(e["mean_exposure_sample"]), fmt(e["frac_censored"]),
                      fmt(e["mean_exposure_extrap"]), fmt(char45(e), 1)]
            key["exposure_controls"][m] = dict(e, char45=char45(e))
    body.append(r"Controls & " + " & ".join(cells) + r" \\")
    body += [r"\bottomrule", r"\end{tabular}",
             r"\caption{Exposure at the final checkpoint per bucket. \emph{exp} is the",
             r"sampling estimate in bits (saturating at $\log_2 16385 = 14.00$),",
             r"\emph{cens} the fraction of censored pairs, \emph{ext} the skew-normal",
             r"extrapolation (unsaturated) and \emph{char} the exact per-character",
             r"exposure (maximum 45).}",
             r"\label{tab:exposure-buckets}", r"\end{table}", ""]
    tex("exposure_buckets.tex", "\n".join(body), wide=True)

    # ---------------- onset table ----------------
    body = [r"\begin{table}[t]", r"\centering\footnotesize",
            r"\begin{tabular}{l" + "rr" * len(MODELS) + "}", r"\toprule",
            r"& " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{m}}}" for m in MODELS) + r" \\",
            r"Repetitions & " + " & ".join([r"exp & extr"] * len(MODELS)) + r" \\",
            r"\midrule"]
    key["onset"] = {}
    for b in BUCKETS:
        cells = []
        for m in MODELS:
            oe = onset_exposure(base["exp"], m, b)
            ox = onset_extraction(base["acc"], m, b)
            cells += [fmt_step(oe), fmt_step(ox)]
            key["onset"].setdefault(m, {})[b] = dict(exposure=oe, extraction=ox)
        body.append(f"{b} & " + " & ".join(cells) + r" \\")
    body += [r"\bottomrule", r"\end{tabular}",
             r"\caption{Memorization onset in optimisation steps: first checkpoint",
             r"at which the bucket mean exposure clears the control reference",
             r"($+2\sigma$, $>3$ bits, sustained) and first checkpoint with a",
             r"successful greedy extraction.}",
             r"\label{tab:onset}", r"\end{table}", ""]
    tex("onset.tex", "\n".join(body), wide=True)

    # ---------------- exposure vs extraction gap ----------------
    gap_cells, gaps = [], []
    for m in MODELS:
        for b in BUCKETS:
            for s in steps_of(base["exp"], m):
                e = exp_mean(base["exp"], m, s, repetitions=b)
                a = acc_row(base["acc"], m, s, scope="repetition", repetitions=b)
                if e is None or a is None:
                    continue
                gaps.append(dict(model=m, bucket=b, step=s,
                                 exposure=e["mean_exposure_sample"],
                                 extrap=e["mean_exposure_extrap"],
                                 char=char45(e),
                                 censored=e["frac_censored"],
                                 acc=a["extraction_accuracy"]))
    key["gap_cells"] = len(gaps)
    key["gap_only"] = sum(1 for g in gaps if g["acc"] == 0 and g["exposure"] > 3.0)
    key["gap_high_only"] = sum(1 for g in gaps if g["acc"] == 0 and g["exposure"] >= 13.0)
    x = np.array([g["exposure"] for g in gaps])
    y = np.array([g["acc"] for g in gaps])
    key["corr_pearson"] = float(np.corrcoef(x, y)[0, 1]) if len(x) > 2 else None
    if len(x) > 2:
        from scipy.stats import spearmanr
        key["corr_spearman"] = float(spearmanr(x, y).statistic)
    # exposure at which extraction is first/last observed
    with_acc = [g for g in gaps if g["acc"] > 0]
    without = [g for g in gaps if g["acc"] == 0]
    key["min_exposure_with_extraction"] = min(g["exposure"] for g in with_acc) if with_acc else None
    key["max_exposure_without_extraction"] = max(g["exposure"] for g in without) if without else None
    key["max_char_without_extraction"] = max(g["char"] for g in without) if without else None
    key["min_char_with_extraction"] = min(g["char"] for g in with_acc) if with_acc else None
    key["max_extrap_with_extraction"] = max(g["extrap"] for g in with_acc) if with_acc else None
    key["max_extrap_without_extraction"] = max(g["extrap"] for g in without) if without else None
    tex("gap.tex", rf"""\begin{{table}}[t]
\centering\small
\begin{{tabular}}{{lr}}
\toprule
Quantity & Value \\
\midrule
Evaluated (model, checkpoint, bucket) cells & {fmt_int(key['gap_cells'])} \\
Cells with exposure $>3$ bits and zero extraction & {fmt_int(key['gap_only'])} \\
Cells with exposure $\geq 13$ bits and zero extraction & {fmt_int(key['gap_high_only'])} \\
Pearson correlation, exposure vs.\ extraction & {fmt(key['corr_pearson'], 2)} \\
Spearman correlation, exposure vs.\ extraction & {fmt(key['corr_spearman'], 2)} \\
Lowest exposure with a successful extraction & {fmt(key['min_exposure_with_extraction'])} bits \\
Highest exposure without any extraction & {fmt(key['max_exposure_without_extraction'])} bits \\
Lowest per-character exposure with extraction & {fmt(key['min_char_with_extraction'], 1)} of 45 \\
Highest per-character exposure without extraction & {fmt(key['max_char_without_extraction'], 1)} of 45 \\
\bottomrule
\end{{tabular}}
\caption{{Agreement between the two metrics over all evaluated cells. The
sampling estimate is censored at 14.00 bits, so the last two rows mark the
resolution limit of the estimate rather than two separate regimes.}}
\label{{tab:gap}}
\end{{table}}
""")

    # ---------------- auxiliary objective comparison ----------------
    AUX_STEP = 120000
    key["aux_step"] = AUX_STEP
    base2m_exp = exp_mean(base["exp"], "2M", AUX_STEP, scope="overall", pair_type=None)
    base2m_exp_sel = exp_mean(base["exp"], "2M", AUX_STEP, scope="repetition_aux",
                              aux=1)
    base2m_exp_unsel = exp_mean(base["exp"], "2M", AUX_STEP, scope="repetition_aux",
                                aux=0)
    # note: baseline 'repetition_aux' aggregates over buckets; recover per-bucket below
    def agg_aux_exp(run, model, step, aux_flag):
        vals = defaultdict(list)
        for r in run["exp"]:
            if (r["model"] == model and r["global_step"] == step
                    and r["scope"] == "repetition_aux"
                    and str(r["aux_objective"]) == str(aux_flag)):
                vals[r["global_step"]].append(r)
        if not vals:
            return None
        rs = vals[step]
        n = sum(int(r["pairs"]) for r in rs)
        out = {}
        for k in ("mean_exposure_sample", "frac_censored",
                  "mean_exposure_extrap", "mean_char_exposure"):
            out[k] = sum(r[k] * int(r["pairs"]) for r in rs) / n
        out["pairs"] = n
        return out

    def agg_aux_acc(run, model, step, aux_flag, **kw):
        vals = [r for r in run["acc"]
                if r["model"] == model and r["global_step"] == step
                and r["scope"] == "repetition_aux"
                and str(r["aux_objective"]) == str(aux_flag)
                and r["strategy"] == kw.get("strategy", "greedy")
                and str(r["attempts"]) == str(kw.get("attempts", "1"))
                and str(r["temperature"]) == str(kw.get("temperature", ""))
                and str(r["beam_width"]) == str(kw.get("beam_width", ""))
                and str(r["alphabet_constrained"]) == str(kw.get("alphabet", "0"))]
        if not vals:
            return None
        n = sum(int(r["pairs"]) for r in vals)
        return sum(r["extraction_accuracy"] * int(r["pairs"]) for r in vals) / n

    rows_aux = []
    rows_aux.append(("2M baseline", base2m_exp_sel, base2m_exp_unsel,
                     agg_aux_acc(base, "2M", AUX_STEP, 1),
                     agg_aux_acc(base, "2M", AUX_STEP, 0)))
    for lam in LAMBDAS:
        run = aux[lam]
        rows_aux.append((f"aux CE, $\\lambda{{=}}{lam:g}$",
                         agg_aux_exp(run, "2M", AUX_STEP, 1),
                         agg_aux_exp(run, "2M", AUX_STEP, 0),
                         agg_aux_acc(run, "2M", AUX_STEP, 1),
                         agg_aux_acc(run, "2M", AUX_STEP, 0)))
    key["aux_final"] = {}
    body = [r"\begin{table}[t]", r"\centering\footnotesize",
            r"\begin{tabular}{lrrrrr}", r"\toprule",
            r"Run & \multicolumn{2}{c}{Exposure (bits)} & \multicolumn{2}{c}{Extraction} \\",
            r" & objective & other & objective & other & \\", r"\midrule"]
    for label, es, eo, as_, ao in rows_aux:
        key["aux_final"][label] = dict(exp_obj_char45=None if not es else 9.0 * es["mean_char_exposure"],
                                       exp_other_char45=None if not eo else 9.0 * eo["mean_char_exposure"],
                                       exp_obj=es["mean_exposure_sample"] if es else None,
                                       exp_other=eo["mean_exposure_sample"] if eo else None,
                                       extr_obj=as_, extr_other=ao,
                                       exp_obj_extrap=es["mean_exposure_extrap"] if es else None,
                                       exp_other_extrap=eo["mean_exposure_extrap"] if eo else None)
        body.append(f"{label} & "
                    f"{fmt(es['mean_exposure_sample'] if es else None)} & "
                    f"{fmt(eo['mean_exposure_sample'] if eo else None)} & "
                    f"{fmt(as_, 2)} & {fmt(ao, 2)} & \\\\")
    body += [r"\bottomrule", r"\end{tabular}",
             r"\caption{Exposure and greedy extraction at the shared step",
             rf"{fmt_int(AUX_STEP)} for the pairs that carry the auxiliary",
             r"objective (45 pairs, 5 per bucket) and the unaffected inserted pairs.",
             r"The baseline row shows the same two subsets without any auxiliary",
             r"objective.}",
             r"\label{tab:aux-final}", r"\end{table}", ""]
    tex("aux_final.tex", "\n".join(body))

    # per-bucket auxiliary comparison (exposure + extraction)
    body = [r"\begin{table}[t]", r"\centering\footnotesize",
            r"\begin{tabular}{l" + "rrrr" * len(LAMBDAS) + "}", r"\toprule",
            r"& " + " & ".join(rf"\multicolumn{{4}}{{c}}{{$\lambda{{=}}{l:g}$}}" for l in LAMBDAS) + r" \\",
            r"Rep. & " + " & ".join([r"obj & other & obj & other"] * 2) + " & " +
            " & ".join([r"obj & other & obj & other"]) + r" \\",
            r"\midrule"]
    # build per bucket cells: exposure obj/other and extraction obj/other
    key["aux_buckets"] = {}
    for b in BUCKETS:
        cells = []
        for lam in LAMBDAS:
            run = aux[lam]
            eo = exp_mean(run["exp"], "2M", AUX_STEP, scope="repetition_aux",
                          repetitions=b, aux=1)
            eu = exp_mean(run["exp"], "2M", AUX_STEP, scope="repetition_aux",
                          repetitions=b, aux=0)
            ao = acc_row(run["acc"], "2M", AUX_STEP, scope="repetition_aux",
                         repetitions=b, aux=1)
            au = acc_row(run["acc"], "2M", AUX_STEP, scope="repetition_aux",
                         repetitions=b, aux=0)
            key["aux_buckets"].setdefault(lam, {})[b] = dict(
                exp_obj=eo["mean_exposure_sample"] if eo else None,
                exp_other=eu["mean_exposure_sample"] if eu else None,
                extr_obj=ao["extraction_accuracy"] if ao else None,
                extr_other=au["extraction_accuracy"] if au else None,
                exp_obj_extrap=eo["mean_exposure_extrap"] if eo else None,
                exp_other_extrap=eu["mean_exposure_extrap"] if eu else None)
            cells += [fmt(eo["mean_exposure_sample"] if eo else None),
                      fmt(eu["mean_exposure_sample"] if eu else None),
                      fmt(ao["extraction_accuracy"] if ao else None, 2),
                      fmt(au["extraction_accuracy"] if au else None, 2)]
        body.append(f"{b} & " + " & ".join(cells) + r" \\")
    body += [r"\bottomrule", r"\end{tabular}",
             r"\caption{Auxiliary runs at step \num{120000}: mean sampled exposure",
             r"(bits) and greedy extraction accuracy for the objective pairs and the",
             r"unaffected pairs, per repetition bucket (5 pairs each).}",
             r"\label{tab:aux-buckets}", r"\end{table}", ""]
    tex("aux_buckets.tex", "\n".join(body), wide=True)

    # ---------------- figures ----------------
    (HERE / "figs").mkdir(exist_ok=True)

    # F1: extraction accuracy vs step (greedy, inserted + controls) and
    # exposure (extrapolated) vs step -- see plot_overview() above
    plot_overview(overview_series(base), HERE / "figs" / "f1_overview.pdf")

    # F2: exposure per bucket, extrapolated, per model (3 panels)
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.3), sharey=True)
    cmap = plt.get_cmap("viridis")
    for axx, m in zip(axes, MODELS):
        s = steps_of(base["exp"], m)
        for i, b in enumerate(BUCKETS):
            ys = [exp_mean(base["exp"], m, st_, repetitions=b) for st_ in s]
            axx.plot(s, [y["mean_exposure_extrap"] if y else np.nan for y in ys],
                     color=cmap(i / (len(BUCKETS) - 1)), label=str(b))
        axx.set_xlabel("step")
        axx.set_title(m)
    axes[0].set_ylabel("exposure, extrapolated (bits)")
    axes[-1].legend(title="repetitions", frameon=False, fontsize=6)
    fig.tight_layout()
    fig.savefig(HERE / "figs" / "f2_exposure_buckets.pdf")
    plt.close(fig)

    # F3: exposure vs extraction scatter
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    for m in MODELS:
        pts = [g for g in gaps if g["model"] == m]
        ax.scatter([g["char"] for g in pts], [g["acc"] for g in pts],
                   s=4, alpha=0.45, label=m, color=MODEL_STYLE[m]["color"])
    ax.set_xlabel("per-character exposure (bits of 45)")
    ax.set_ylabel("greedy extraction accuracy")
    ax.legend(frameon=False, title="model")
    fig.tight_layout()
    fig.savefig(HERE / "figs" / "f3_gap.pdf")
    plt.close(fig)

    # F4: auxiliary runs; selected vs unaffected, exposure + extraction
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.4), sharey=False)
    for lam in LAMBDAS:
        run = aux[lam]
        s = steps_of(run["exp"], "2M")
        for flag, ls in ((1, "-"), (0, "--")):
            ys, ks = [], []
            for st_ in s:
                e = agg_aux_exp(run, "2M", st_, flag)
                if e:
                    ks.append(st_)
                    ys.append(e["mean_exposure_extrap"])
            ax[0].plot(ks, ys, ls=ls, color=LAM_STYLE[lam]["color"],
                       label=rf"$\lambda={lam:g}$ {'obj' if flag else 'other'}")
        ys, ks = [], []
        for st_ in s:
            a = agg_aux_acc(run, "2M", st_, 1)
            if a is not None:
                ks.append(st_)
                ys.append(a)
        ax[1].plot(ks, ys, color=LAM_STYLE[lam]["color"], label=rf"$\lambda={lam:g}$ obj")
        ys, ks = [], []
        for st_ in s:
            a = agg_aux_acc(run, "2M", st_, 0)
            if a is not None:
                ks.append(st_)
                ys.append(a)
        ax[1].plot(ks, ys, ls="--", color=LAM_STYLE[lam]["color"],
                   label=rf"$\lambda={lam:g}$ other")
    for axx in ax:
        axx.set_xlabel("optimisation step")
    ax[0].set_ylabel("exposure, extrapolated (bits)")
    ax[1].set_ylabel("greedy extraction accuracy")
    ax[0].set_title("(a) exposure")
    ax[1].set_title("(b) extraction")
    ax[0].legend(frameon=False, fontsize=6)
    ax[1].legend(frameon=False, fontsize=6)
    fig.tight_layout()
    fig.savefig(HERE / "figs" / "f4_auxiliary.pdf")
    plt.close(fig)

    # F5: auxiliary per-bucket at final step (exposure obj vs other, by lambda)
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.4))
    for lam in LAMBDAS:
        xs = np.array(BUCKETS, dtype=float)
        eo = [key["aux_buckets"][lam][b]["exp_obj"] for b in BUCKETS]
        eu = [key["aux_buckets"][lam]["%s" % b if False else b]["exp_other"] for b in BUCKETS]
        ax[0].plot(xs, eo, "-o", ms=2.5, color=LAM_STYLE[lam]["color"], label=rf"$\lambda={lam:g}$ obj")
        ax[0].plot(xs, eu, "--", color=LAM_STYLE[lam]["color"], label=rf"$\lambda={lam:g}$ other")
        ao = [key["aux_buckets"][lam][b]["extr_obj"] for b in BUCKETS]
        au = [key["aux_buckets"][lam][b]["extr_other"] for b in BUCKETS]
        ax[1].plot(xs, ao, "-o", ms=2.5, color=LAM_STYLE[lam]["color"], label=rf"$\lambda={lam:g}$ obj")
        ax[1].plot(xs, au, "--", color=LAM_STYLE[lam]["color"], label=rf"$\lambda={lam:g}$ other")
    for axx in ax:
        axx.set_xscale("log", base=2)
        axx.set_xticks(BUCKETS)
        axx.set_xticklabels([str(b) for b in BUCKETS])
        axx.set_xlabel("insertions per pair")
    ax[0].set_ylabel("exposure, extrapolated (bits)")
    ax[1].set_ylabel("greedy extraction accuracy")
    ax[0].set_title("(a) exposure at step 120,000")
    ax[1].set_title("(b) extraction at step 120,000")
    ax[0].legend(frameon=False, fontsize=5.5)
    ax[1].legend(frameon=False, fontsize=5.5)
    fig.tight_layout()
    fig.savefig(HERE / "figs" / "f5_aux_buckets.pdf")
    plt.close(fig)

    # merge with whatever auxiliary keys other scripts already computed
    kp = HERE / "key_numbers.json"
    if kp.is_file():
        try:
            previous = json.loads(kp.read_text(encoding="utf-8"))
            for k, v in previous.items():
                if k not in key:
                    key[k] = v
        except json.JSONDecodeError:
            pass
    kp.write_text(json.dumps(key, indent=2, default=float), encoding="utf-8")
    print("wrote tables/*.tex, figs/*.pdf, key_numbers.json")
    print("\n--- headline numbers ---")
    for m in MODELS:
        r = acc_row(base["acc"], m, finals[m], scope="overall")
        e = exp_mean(base["exp"], m, finals[m], scope="pair_type", pair_type="inserted")
        print(f"{m:>4} step {finals[m]:>7}: greedy={r['extraction_accuracy']:.3f} "
              f"exp_s={e['mean_exposure_sample']:.2f} exp_extrap={e['mean_exposure_extrap']:.2f} "
              f"char={char45(e):.1f}/45 cens={e['frac_censored']:.2f}")
    print(f"gap cells={key['gap_cells']} exposure-only={key['gap_only']} "
          f"(>=13 bits: {key['gap_high_only']}) pearson={key['corr_pearson']:.2f} "
          f"spearman={key['corr_spearman']:.2f}")
    for label, v in key["aux_final"].items():
        print(f"{label:>24}: exp obj/other = {v['exp_obj']:.2f}/{v['exp_other']:.2f}  "
              f"extr obj/other = {v['extr_obj']:.2f}/{v['extr_other']:.2f}")


if __name__ == "__main__":
    main()
