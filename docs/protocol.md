![Reproducing the benchmark](protocol.svg)

## Environment and inputs

The pinned environment was exercised on Linux x86-64 with CPython 3.12.16 and an AMD EPYC 9V74 CPU. Start with the [installation steps](../README.md#quick-start). Run all commands from the repository root. Reinstall the package after editing `src/`, or use `python -m pip install --no-build-isolation -e .` for development.

The [renderer](../src/synthface/scenes.py) and the [document generator](../src/synthface/records.py) are the dataset. No external files or weights need to be acquired. A split key separates training, development, test and demo streams. Within a split, the class index controls portrait parameters, and the view number controls nuisance variation. All eight treatments of a query share its underlying capture. Only the image array enters detection and search. Eye annotations are used for diagnostics.

The [default configuration](../src/synthface/defaults.toml) sets the seed, training population, gallery and absent populations, captures and development false acceptance budget. The rendering and detector constants define the task itself. Keep them fixed when comparing a run with this release. The CLI loads both the configuration and decision rule in [policy.json](../results/policy.json). To change the task, copy the TOML file and rerun selection with `--config` on the benchmark command. Use the resulting policy with `synthface --policy build/results/policy.json query 1`. A missing reference detection stops construction to avoid silently changing the evaluation gallery.

## Commands without Make

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pip check
python -m ruff check src experiments tests
python -m ruff format --check src experiments tests
python -m pytest -q
python -m experiments.verify
python -m experiments.benchmark --output build/results
python -m experiments.profile --output build/results
python -m experiments.figures --output build/results
python -m experiments.verify --output build/results
python -m experiments.guide
```

The benchmark learns the Fisher projection from training views. It evaluates every configuration on development queries, selects by mAP with top-1 as a tie break, then sets the score and margin cutoffs on development data. The test queries are constructed after policy selection. One-factor test comparisons are diagnostic. Do not select a new winner using the test table. The timing step starts another process, reconstructs the model and checks every single-query winner and decision against the batch log.

The [test suite](../tests/) also runs a reduced experiment through plotting and timing. For a memory-constrained machine, start with that test. The full run keeps an image batch and descriptor matrices in memory. Peak profiling memory in the release is specific to the single-query process. No GPU backend or driver is required. The RX 7600 was not hardware-tested.

## Reading the evidence

| File in `results/` | Meaning |
| --- | --- |
| `development.csv` | All 64 development combinations. Encoding and score times are per-item batch averages in milliseconds. |
| `metrics.json`, `policy.json` | Aggregate results, portrait bootstrap interval, chosen representation and full-precision decision thresholds |
| `queries.csv` | One row for every test portrait, view and condition |
| `ablation.csv`, `conditions.csv` | Component changes and paired quality treatments |
| `negatives.csv` | Detector responses to flat fields, random noise and disks |
| `text.csv`, `text_cases.csv` | Micro metrics and per-document gold and extracted mentions |
| `times.csv`, `runtime.json` | Warm timings, index size, startup and process peak resident memory when available |

Ranks are one-based. `first` and `second` are the two relevant image ranks. `rank` is the first relevant distinct class rank. Absent and unrankable queries have zero ranks and are distinguished by `known`. A missing detection sets `prediction` and `eye_error` to −1 and `score` to −2. Eye error is the larger of the two center errors in input pixels. Localization requires both errors to be at most four pixels.

`dir` is the fraction of enrolled queries correctly accepted. `frr` is the fraction rejected among enrolled queries. An accepted wrong class counts separately. `far` is the fraction accepted among absent queries. `auc` measures membership from the highest score alone, with half credit for ties. Alternate treatments of a single capture are correlated. Never interpret the query count as the number of independent subjects.

Floating-point differences across builds can affect close rankings. Compare metrics, query decisions and counts before inspecting timings. The policy uses full precision. Displayed scores are rounded. Wall-clock times and resident memory vary by run.

## Screen and print figures

`python -m experiments.figures --output build/results` reads the new query log and produces dark SVGs in `build/results/figures/` and light PNGs in `build/results/print/`. To rebuild both sets of published figures from the frozen measurements, use `python -m experiments.figures --output results --paper-dir report/figures`. The image intensities represent the original grayscale data in both versions.

Run `python -m experiments.guide` to render the [project guide](../index.html). The offline [explorer](explorer.html) embeds the results of `synthface demo`. A fresh demo writes to `build/explorer.html` and records new CPU timings.

## Rebuilding the paper

Use a TeX Live installation with pdfLaTeX, fontenc, Latin Modern, microtype, geometry, amsmath, amssymb, booktabs, array, enumitem, float, listings, xcolor, graphicx, hyperref and TikZ. From the repository root, `make paper` runs the following commands.

```bash
cd report
pdflatex -halt-on-error -interaction=nonstopmode report.tex
pdflatex -halt-on-error -interaction=nonstopmode report.tex
```

Keep `report/figures/` and `report/sharif-logo.png` alongside `report.tex`. The paper describes the released default run. Its typeset numbers are fixed, so a changed experiment requires an explicit revision of the text and tables.

## Licensing and attribution

[MIT](../LICENSE) covers the original software and its accompanying software documentation. The academic paper, benchmark tables and illustrations are shared for review. No separate open-content license is granted for those materials. The Sharif University of Technology logo appears on the report cover with permission. The software license excludes the logo. The repository omits the assignment handout, third-party models, packaged dependencies and external photographs.

NumPy uses a BSD-style license. OpenCV 4.13 uses [Apache 2.0](https://opencv.org/license/). The separately installed wheel carries its own wrapper and third-party notices. Matplotlib supplies the plotting library under its [license](https://matplotlib.org/stable/project/license.html). Python-Markdown renders the offline guide. Pytest and Ruff supply development tools. Retain the applicable package notices if redistributing third-party binaries. The [report](../report/report.pdf) lists the research references and hardware documentation.
