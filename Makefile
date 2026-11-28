PY ?= .venv/bin/python

.PHONY: venv build test lint fmt palette clean

venv:            ## create .venv and install RayInk in editable mode with dev dependencies
	command -v uv >/dev/null && uv venv .venv || python3 -m venv .venv
	command -v uv >/dev/null && uv pip install --python $(PY) -e ".[dev]" || $(PY) -m pip install -e ".[dev]"

build:           ## build the Rust core (CLI binary + shared library used through ctypes)
	cd core && cargo build --release

test: build      ## run full test suite (reference-vs-Rust, design-vs-drive-model, e2e, colour, geometry)
	$(PY) -m pytest

lint:            ## check Rust formatting and Python lint (needs ruff in the venv)
	cd core && cargo fmt --check
	$(PY) -m ruff check rayink tests tools

fmt:             ## format Rust sources
	cd core && cargo fmt

palette: build   ## calibrate and print the default palette
	$(PY) -m rayink palette

clean:           ## remove build products and caches only - generated images in out/ are kept
	rm -rf core/target out/cal out/tmp .ruff_cache .pytest_cache
	find . -name __pycache__ -not -path "./.venv/*" -prune -exec rm -rf {} +
