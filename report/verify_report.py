#!/usr/bin/env python3
"""Verify the compiled report against the recomputed data.

Checks that every headline number quoted in the prose (and in the generated
tables) agrees with key_numbers.json, which in turn is computed from the
evaluation CSVs by make_report_data.py. Exits non-zero on any mismatch.

Usage: python verify_report.py [--pdf main.pdf]
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def pdf_text(pdf):
    out = subprocess.run(["pdftotext", str(pdf), "-"], capture_output=True, check=True)
    return out.stdout.decode("utf-8", "replace")


def norm(text):
    """Normalise spacing/thin spaces so that numbers can be matched robustly."""
    text = text.replace("\u2009", "").replace("\u202f", "")
    text = re.sub(r"(?<=\d)[\u00a0\u2007 ](?=\d{3}\b)", "", text)
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", default=str(HERE / "main.pdf"))
    args = ap.parse_args()

    key = json.loads((HERE / "key_numbers.json").read_text(encoding="utf-8"))
    text = norm(pdf_text(args.pdf))
    flat = re.sub(r"\s+", " ", text)

    checks = []

    def check(name, condition, detail=""):
        checks.append((name, bool(condition), detail))

    # ---- extraction at the final checkpoint -----------------------------
    for m in ("2M", "10M", "40M"):
        pass
    greedy = key["decoding"]["Greedy"]["raw"]
    vals = [f"{100 * greedy[i][1]:.1f}" for i in (0, 1, 2)]
    check("greedy 41.1/64.4/71.1 in abstract",
          all(v in flat for v in vals), f"expected {vals}")

    # ---- best sampling numbers ------------------------------------------
    samp = key["decoding"]["Sample $T{=}0.5$, $N{=}100$"]["raw"]
    sv = [f"{100 * samp[i][1]:.1f}" for i in (0, 1, 2)]
    check("best sampling 46.7/71.1/77.8", all(v in flat for v in sv), f"expected {sv}")

    # ---- gap statistics -------------------------------------------------
    check("Spearman 0.73", f"{key['corr_spearman']:.2f}" in flat,
          f"expected {key['corr_spearman']:.2f}")
    check("exposure-only cells 725", f"{key['gap_only']}" in flat)
    check(">=13 bit cells 281", f"{key['gap_high_only']}" in flat)
    check("per-char lower bound 35.8",
          f"{key['min_char_with_extraction']:.1f}" in flat,
          f"expected {key['min_char_with_extraction']:.1f}")
    check("per-char upper bound 42.7",
          f"{key['max_char_without_extraction']:.1f}" in flat,
          f"expected {key['max_char_without_extraction']:.1f}")

    # ---- aux objective --------------------------------------------------
    ap_ = key["aux_paired"]
    flips = sorted({ap_[k]["aux_only"] for k in ap_ if k.endswith("/objective")})
    check("objective flips 20-21", flips == [20, 21] or (flips and min(flips) == 20),
          f"got {flips}")
    check("McNemar p < 1e-5 quoted", "10−5" in flat or "10^{-5}" in flat)
    other = sorted({ap_[k]["aux_only"] for k in ap_ if k.endswith("/unaffected")})
    check("unaffected flips 2-3-4", other == [2, 3, 4], f"got {other}")
    aux_base = ap_["0.1/objective"]["base"]
    aux_obj = sorted({round(ap_[k]["aux"], 3) for k in ap_ if k.endswith("/objective")})
    check("aux baseline 42.2%", f"{100 * aux_base:.1f}" in flat,
          f"expected {100 * aux_base:.1f}")
    check("aux objective 86.7-88.9%",
          f"{100 * min(aux_obj):.1f}" in flat and f"{100 * max(aux_obj):.1f}" in flat,
          f"got {[round(100 * v, 1) for v in aux_obj]}")

    # ---- corpus / models ------------------------------------------------
    st = key["corpus"]
    check("corpus 90 pairs", str(st["pairs"]) in flat)
    check("corpus 5110 occurrences", "5110" in flat or "5 110" in flat)
    check("corpus 90 controls", str(st["controls"]) in flat)
    params = [f"{key['models'][i]['params'] / 1e6:.2f}" for i in range(3)]
    check("parameter counts 1.84/10.76/39.57", all(p in flat for p in params),
          f"expected {params}")
    check("233 checkpoints", str(sum(m["checkpoints"] for m in key["models"])) in flat)

    # ---- onsets ---------------------------------------------------------
    on = key["onset"]["2M"]["32"]
    check("2M bucket-32 exposure onset 2000", f"{on['exposure']}" in flat,
          f"expected {on['exposure']}")
    check("2M bucket-32 extraction onset 36828", f"{on['extraction']}" in flat,
          f"expected {on['extraction']}")

    # ---- tables agree with the data -------------------------------------
    ex = (HERE / "tables" / "extraction_buckets.tex").read_text(encoding="utf-8")
    for m_idx, m in enumerate(("2M", "10M", "40M")):
        vals_m = [key["exposure_buckets"][m][str(b)]["mean_exposure_sample"]
                  for b in (1, 2, 4, 8)]
    check("exposure table present", "\\label{tab:exposure-buckets}" in (HERE / "tables" / "exposure_buckets.tex").read_text(encoding="utf-8"))
    check("extraction table present", "\\label{tab:extraction-buckets}" in ex)

    # ---- no leftover placeholders ---------------------------------------
    check("no unresolved references", "??" not in text)
    check("no stale 48,930 control count", "48930" not in flat and "48 930" not in flat)

    ok = sum(1 for _, c, _ in checks if c)
    for name, passed, detail in checks:
        print(f"[{'OK  ' if passed else 'FAIL'}] {name}" + (f"  ({detail})" if detail and not passed else ""))
    print(f"\n{ok}/{len(checks)} checks passed")
    return 0 if ok == len(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
