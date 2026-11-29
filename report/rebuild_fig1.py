#!/usr/bin/env python3
"""Rebuild figs/f1_overview.pdf from artefacts that are on this machine.

`make data` (make_report_data.py) is the canonical generator: it recomputes every
figure from the evaluation CSVs.  Those CSVs live on the MetaCentrum mount
(`data/runs/.../evaluation/`), which is not always mounted.  This script is the
offline stand-in for the *one* figure that the report text discusses in detail:

    panel (a)  greedy extraction accuracy  <- cache/greedy_baseline.csv
               (per-pair extraction results, controls included; reproduces the
               summary CSV to 3e-9)
    panel (b)  mean extrapolated exposure  <- cache/f1_panelB_archive.csv
               (recovered from the polyline vertices of the archived vector
               figure; every drawn vertex is one evaluated checkpoint, so the
               recovered values are the plotted values to <1e-3 bits)

Both are then drawn by make_report_data.plot_overview(), i.e. the very same
drawing code that `make data` uses, so the canonical and the offline figure
cannot drift apart.

Usage:
    python rebuild_fig1.py                # rebuild figs/f1_overview.pdf
    python rebuild_fig1.py --selftest     # also exercise the canonical
                                          # overview_series() code path
"""
import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_report_data as M  # noqa: E402  (drawing code + style live there)

HERE = Path(__file__).resolve().parent
GREEDY_CACHE = HERE / "cache" / "greedy_baseline.csv"
ARCHIVE = HERE / "cache" / "f1_panelB_archive.csv"
FIG = HERE / "figs" / "f1_overview.pdf"

# Geometry of the archived f1_overview.pdf (derived from its grid lines and
# tick labels).  x: device x of step 0 and device x per 20 000 steps.
X0 = {"a": 41.064972, "b": 285.398097}
DX_PER_20K = 29.916978
# panel (b) y axis: device y of exposure 1 and device y per bit.
B_Y_AT_1 = 47.391922
B_Y_PER_BIT = 26.4395833333333

MODEL_RGB = {(0.122, 0.467, 0.706): "2M",
             (0.82, 0.408, 0.122): "10M",
             (0.173, 0.49, 0.196): "40M"}


# --------------------------------------------------------------------------
# panel (a): per-pair greedy cache
# --------------------------------------------------------------------------
def greedy_series(model):
    """(steps, inserted accuracy, control accuracy) from the per-pair cache."""
    if not GREEDY_CACHE.is_file():
        raise SystemExit(f"missing {GREEDY_CACHE}; run extract_greedy_cache.py")
    agg = defaultdict(lambda: [0, 0, 0, 0])  # ins_n, ins_ok, ctl_n, ctl_ok
    with GREEDY_CACHE.open(newline="") as f:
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
    steps = sorted(agg)
    ins = [agg[s][1] / agg[s][0] for s in steps]
    ctl = [agg[s][3] / agg[s][2] if agg[s][2] else np.nan for s in steps]
    return steps, ins, ctl


# --------------------------------------------------------------------------
# panel (b): recover the plotted series from the archived vector figure
# --------------------------------------------------------------------------
def trace_panel_b(pdf_path=FIG):
    """Recover (model, series, step) -> exposure, from the archived figure."""
    from pypdf import PdfReader

    stream = PdfReader(str(pdf_path)).pages[0].get_contents().get_data()
    text = stream.decode("latin-1")
    out = {}
    for block in re.findall(r"(q\b.*?\bQ)\n?", text, flags=re.S):
        if " re W n" not in block or not re.search(r"\bS\b", block):
            continue
        clip = re.search(r"([\d.]+) ([\d.]+) ([\d.]+) ([\d.]+) re W n", block)
        col = re.search(r"([\d.]+) ([\d.]+) ([\d.]+) RG", block)
        if not col or float(clip.group(1)) < 200:      # right panel only
            continue
        rgb = tuple(round(float(x), 3) for x in col.groups())
        if rgb not in MODEL_RGB:
            continue
        model = MODEL_RGB[rgb]
        kind = "controls" if "[ 1 1.65 ]" in block else "inserted"
        pts = [(float(a), float(b))
               for a, b in re.findall(r"([\d.-]+) ([\d.-]+) (?:m|l)\b", block)]
        for x, y in pts:
            step = int(round((x - X0["b"]) / DX_PER_20K * 20000))
            out[(model, kind, step)] = 1.0 + (y - B_Y_AT_1) / B_Y_PER_BIT
    if not out:
        raise SystemExit("could not recover panel (b) from the archived figure")
    return out


def write_archive(out):
    rows = sorted((m, k, s, v) for (m, k, s), v in out.items())
    with ARCHIVE.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "series", "step", "exposure_extrap"])
        for m, k, s, v in rows:
            w.writerow([m, k, s, f"{v:.6f}"])
    return len(rows)


def read_archive():
    out = {}
    with ARCHIVE.open(newline="") as f:
        for r in csv.DictReader(f):
            out[(r["model"], r["series"], int(r["step"]))] = float(r["exposure_extrap"])
    return out


# --------------------------------------------------------------------------
# validation against the numbers the report quotes
# --------------------------------------------------------------------------
def validate(series):
    """Check the recovered curves against numbers the report already quotes."""
    import json

    kn = M.HERE / "key_numbers.json"
    if not kn.is_file():
        print("  (no key_numbers.json; skipping validation)")
        return
    key = json.loads(kn.read_text(encoding="utf-8"))
    bad = 0

    for i, m in enumerate(M.MODELS):
        got = series["a"]["inserted"][m][-1]
        want = key["decoding"]["Greedy"]["raw"][i][0]
        ok = abs(got - want) < 1e-6
        bad += not ok
        print(f"  {m:>3} greedy extraction  cache={got:7.4f}  key_numbers={want:7.4f}  "
              f"{'ok' if ok else 'MISMATCH'}")
        ctl = np.asarray(series["a"]["controls"][m][1], float)
        ok = bool(np.allclose(ctl, 0.0))
        bad += not ok
        print(f"  {m:>3} control extraction cache={np.nanmax(ctl):7.4f}  expected 0.0000  "
              f"{'ok' if ok else 'MISMATCH'}")

    finals = {}
    for m in M.MODELS:
        st = max(s for (mm, s) in series["b"]["controls"] if mm == m)
        got = series["b"]["controls"][(m, st)]
        want = key["exposure_controls"][m]["mean_exposure_extrap"]
        ok = abs(got - want) < 0.01
        bad += not ok
        print(f"  {m:>3} control exposure   figure={got:7.4f}  key_numbers={want:7.4f}  "
              f"{'ok' if ok else 'MISMATCH'}")
        st = max(s for (mm, s) in series["b"]["inserted"] if mm == m)
        finals[m] = series["b"]["inserted"][(m, st)]
    ok = 0.5 < finals["2M"] < finals["10M"] < finals["40M"] < 6.0
    bad += not ok
    print("  inserted exposure at the final checkpoint: "
          + ", ".join(f"{m}={finals[m]:.3f}" for m in M.MODELS)
          + ("  ok" if ok else "  MISMATCH"))
    if bad:
        raise SystemExit("recovered panel (b) does not match key_numbers.json")


# --------------------------------------------------------------------------
def build_series():
    """Same shape as make_report_data.overview_series()."""
    a = {"steps": {}, "inserted": {}, "controls": {}}
    b = {"inserted": {}, "controls": {}}
    if ARCHIVE.is_file():
        archive = read_archive()
    else:
        archive = trace_panel_b()
        n = write_archive(archive)
        print(f"recovered panel (b): {n} points -> {ARCHIVE.relative_to(HERE)}")
    for m in M.MODELS:
        steps, ins, ctl = greedy_series(m)
        a["steps"][m] = steps
        a["inserted"][m] = ins
        a["controls"][m] = (steps, ctl)
        for (mm, kind, st), v in archive.items():
            if mm == m:
                b[kind][(m, st)] = v
    return {"a": a, "b": b}


def selftest():
    """Exercise make_report_data.overview_series() on synthetic rows."""
    rows_acc, rows_exp = [], []
    for m in M.MODELS:
        for st in (0, 2000, 4000):
            rows_acc.append(dict(model=m, global_step=st, scope="overall",
                                 pair_type="inserted", strategy="greedy",
                                 beam_width="", temperature="", attempts="1",
                                 alphabet_constrained="0", repetitions="",
                                 aux_objective="", extraction_accuracy=0.1 * st / 4000))
            rows_exp.append(dict(model=m, global_step=st, scope="pair_type",
                                 pair_type="inserted", strategy="greedy",
                                 beam_width="", temperature="", attempts="1",
                                 alphabet_constrained="0", repetitions="",
                                 aux_objective="", mean_exposure_sample=2.0,
                                 frac_censored=0.0, mean_exposure_extrap=1.0 + st / 4000,
                                 mean_char_exposure=20.0))
    base = {"acc": rows_acc, "exp": rows_exp}
    series = M.overview_series(base)
    assert series["b"]["inserted"][("2M", 4000)] > 1.9, series["b"]["inserted"]
    tmp = HERE / "figs" / "_selftest_f1.pdf"
    M.plot_overview(series, tmp)
    tmp.unlink()
    print("selftest: overview_series() + plot_overview() ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    series = build_series()
    validate(series)
    if args.selftest:
        selftest()
    M.plot_overview(series, FIG)
    print(f"wrote {FIG.relative_to(HERE)}")


if __name__ == "__main__":
    main()
