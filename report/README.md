# Report

LaTeX report for the project *How much can a language model memorize?*, generated
entirely from the evaluation data (no number is typed by hand).

## Build

```bash
make            # regenerate tables/figures + compile main.pdf
make verify     # check every quoted number against the data
make clean
```

Requirements: `pdflatex`, `biber`, `latexmk`, and a Python environment with
`numpy`, `scipy`, `matplotlib` (the project's `.venv` works).

## Layout

| path | content |
|---|---|
| `main.tex` | the document |
| `references.bib` | bibliography (verified against the publisher pages) |
| `make_report_data.py` | computes `tables/*.tex`, `figs/*.pdf`, `key_numbers.json` from the evaluation CSVs |
| `extract_greedy_cache.py` | streams the large extraction detail CSVs into compact per-pair caches |
| `paired_tests.py` | exact McNemar tests for the auxiliary-objective comparison |
| `verify_report.py` | asserts that the compiled PDF quotes the recomputed values |
| `rebuild_fig1.py` | rebuilds `figs/f1_overview.pdf` from artefacts that are available offline (`make fig1`) |
| `tables/` | generated LaTeX tables (do not edit by hand) |
| `figs/` | generated vector figures (do not edit by hand) |
| `key_numbers.json` | every headline number used by the prose |

## Data sources

The scripts read the artefacts of the training runs:

```
data/runs/baseline/evaluation/{extraction_accuracy,exposure}{,_summary}.csv
data/runs/auxiliary_2m_cross_entropy_{0.1,0.5,1.0}/evaluation/...
data/runs/baseline/{run_summary,training_config,dataset_statistics}.json
```

`make_report_data.py --data-root PATH` changes the root (default
`/home/ruslan/nlp_project/data`).

## Rebuilding figure 1 without the evaluation data

`make data` is the canonical generator: it reads the evaluation CSVs under
`data/runs/*/evaluation/` and recomputes every table and figure.  Those CSVs are
on the MetaCentrum mount, which is not always available.

`rebuild_fig1.py` rebuilds the one figure that the text discusses in most detail
from artefacts that stay on this machine:

* panel (a), greedy extraction accuracy, from `cache/greedy_baseline.csv`
  (per-pair results including the controls; it reproduces the summary accuracy
  to $3\times10^{-9}$);
* panel (b), mean extrapolated exposure, from `cache/f1_panelB_archive.csv`,
  recovered from the polyline vertices of the archived vector figure (each drawn
  vertex is one evaluated checkpoint, so the recovered values are the plotted
  values to $<10^{-3}$ bits; they are checked against `key_numbers.json`).

Both panels are drawn by `make_report_data.plot_overview()`, the same code that
`make data` uses, so the offline and the canonical figure cannot drift apart.
Run `make fig1` for the offline rebuild, or `make data` once the mount is back
(the canonical run overwrites the recovered series with the CSV values).  The two
paths were checked against each other: the canonical figure drawn from the CSVs
and the offline figure have identical content streams, so the recovered panel (b)
is the plotted one.
