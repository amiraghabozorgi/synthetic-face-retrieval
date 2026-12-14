![Synthetic face retrieval](docs/title.svg)

**When should an image search return no record?** This project measures the difference between ranking the correct portrait first and having enough evidence to attach a record. It uses a small gallery of procedurally drawn faces, a CPU-trained visual descriptor and a local archive of fictional documents.

[Query explorer](docs/explorer.html) · [Project guide](index.html) · [Read the paper](report/report.pdf) · [LaTeX source](report/report.tex) · [Per-query results](results/queries.csv) · [Reproduction guide](docs/protocol.md)

[![Three test queries showing successful retrieval, a rejected misalignment and a false acceptance](results/figures/cases.svg)](results/figures/cases.svg)

A blurred query in the middle row produces a poor alignment. Both nearest references score too low to release a record. The last row shows the opposite risk. An absent portrait clears both thresholds and gets the wrong card.

## Held-out results

The gallery contains 160 reference views of 80 enrolled portraits. Two additional captures of each enrolled portrait and 40 absent portraits receive eight paired image treatments. Training, development, test and interactive demo use separate portrait populations.

| Measure | Test result | Interpretation |
| --- | ---: | --- |
| Top-1 and top-5 | 99.375% | 1,272 of 1,280 enrolled queries |
| Mean average precision | 0.99334 | Both relevant reference images count |
| Correct and accepted | 97.50% | 1,248 enrolled queries released the right record |
| Rejected enrolled queries | 2.50% | 32 of 1,280, including all eight ranking errors |
| False acceptance | 0.78125% | 5 of 640 absent queries, concentrated in two portraits |
| Membership ROC-AUC | 0.99314 | Uses the best score alone |
| Median / p95 query time | 1.138 / 1.363 ms | Warm CPU execution, excluding rendering |

The 95% portrait-bootstrap interval for top-1 was 98.83–99.84%. The study measures similarity within a single drawing system. It cannot establish performance on photographs or identify people.

[![Top-1 versus correct acceptance under eight image conditions](results/figures/conditions.svg)](results/figures/conditions.svg)

Occlusion left the right portrait first in all 160 enrolled queries, yet 22 were rejected. A fixed crop in place of alignment reduced top-1 to 17.188%. The 64-dimensional Fisher projection alone matched fused top-1. Percentile stretching won narrowly on development mAP, while every tested enhancement tied on test top-1. See the [ablations](results/ablation.csv), [development grid](results/development.csv) and [operating boundary](results/figures/boundary.svg).

## Quick start

Download and unzip the [project archive](https://github.com/amiraghabozorgi/synthetic-face-retrieval/archive/refs/heads/main.zip). Open `index.html` for the full guide or `docs/explorer.html` to browse all 64 recorded queries offline. Both use blue Courier New on a near-black background. On systems without Courier New, the browser uses the next available monospace font.

### Run locally

The reference environment is CPython 3.12 on Linux x86-64. Start from the repository root. A CPU is sufficient. Initial package installation needs a package index or a local wheel cache.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation .
synthface query 7 --condition mixed
synthface demo
```

Open `build/explorer.html` in a browser. It contains 64 recorded queries with input, alignment, enhancement, ranked images, scores, CPU times and attributed fields. Choose P007 to inspect a regional disagreement or P119 to try an absent portrait. The page runs offline and has no upload control.

The CLI computes a fresh query. Demo indices 0–79 are enrolled and 80–119 are absent. Views 2 and 3 are independent captures. Each invocation fits the small projection and builds the reference index in memory.

```bash
synthface query 119 --condition occlusion --view 3
make check
make reproduce
make guide
make paper
```

`make check` runs dependency, style, test and evidence checks. `make reproduce` fits the model, selects the method, evaluates, profiles, plots and verifies a new run under `build/results/`. The checked-in results remain unchanged. `make guide` rebuilds the offline guide from the two Markdown files. `make paper` uses pdfLaTeX and the released figures. The [guide](docs/protocol.md) includes commands without Make, configuration details and output definitions.

## How it works

1. **Generate and localize.** Separate random streams control face shape and camera-like variations. Multiscale normalized correlation finds pairs of cartoon eyes. A similarity transform aligns each accepted image to 64 × 64 pixels.
2. **Encode.** Eight preprocessing strategies, four descriptors and two metrics give 64 development candidates. The selected representation joins a regularized Fisher projection trained on 720 views with histograms of oriented gradients.
3. **Retrieve or abstain.** Cosine similarity ranks the best view per class. Both its score and its lead over the runner-up must clear development thresholds. Similarities are uncalibrated. A missing detection also causes abstention.
4. **Read the selected record.** Rule-based entity extraction tracks normalized source spans. Missing and contradictory fields remain unresolved. On 20 synthetic fixtures, contextual rules achieved micro F1 of 0.915, compared with 0.622 for literal labels. The [fixture log](results/text_cases.csv) includes the false positives and omissions.

The project replaces web search and profile scraping with a closed synthetic collection. It requires no API key, personal photograph, external dataset or pretrained weights. The detector depends on this renderer's geometry. The [paper](report/report.pdf) explains the scope of the comparison with published embedding and language models.

## Repository map

| Path | Contents |
| --- | --- |
| [src/synthface](src/synthface/) | Renderer, detector, descriptors, search, extraction, CLI and HTML template |
| [experiments](experiments/) | Selection, evaluation, timing, plotting and independent checks |
| [tests](tests/) | Unit, integration, invalid input and end-to-end tests |
| [results](results/) | Frozen policy, per-query evidence, tables, timing and figures |
| [docs](docs/) | Interactive query gallery and reproduction protocol |
| [report](report/) | Ten-page paper, equations, references and editable source |

## Author and license

[Amir Mohammad Aghabozorgi](https://github.com/amiraghabozorgi) · Digital Image Processing · Sharif University of Technology · November 2025

The original software is available under the [MIT License](LICENSE). See [scope and dependencies](docs/protocol.md#licensing-and-attribution) for the other materials.
