export OPENBLAS_NUM_THREADS = 1
export OMP_NUM_THREADS = 1
export MKL_NUM_THREADS = 1
OUT ?= build/results
.PHONY: check demo reproduce paper guide

check:
	python -m pip check
	python -m ruff check src experiments tests
	python -m ruff format --check src experiments tests
	python -m pytest -q
	python -m experiments.verify

demo:
	synthface demo

reproduce:
	python -m experiments.benchmark --output "$(OUT)"
	python -m experiments.profile --output "$(OUT)"
	python -m experiments.figures --output "$(OUT)"
	python -m experiments.verify --output "$(OUT)"

paper:
	cd report && pdflatex -halt-on-error -interaction=nonstopmode report.tex
	cd report && pdflatex -halt-on-error -interaction=nonstopmode report.tex

guide:
	python -m experiments.guide
