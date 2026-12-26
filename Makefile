LATEX ?= tectonic
PYTHON ?= python3
.PHONY: all article example verify reproduce dist
all: article

article:
	mkdir -p build
	$(LATEX) -o build article.tex

example:
	mkdir -p example/build
	cd example && $(LATEX) -o build example.tex

verify:
	$(PYTHON) experiment/verify.py
	$(PYTHON) experiment/check.py

reproduce:
	$(PYTHON) experiment/experiment.py
	$(PYTHON) experiment/selection.py
	$(PYTHON) experiment/diagnostics.py
	$(PYTHON) experiment/figures.py
	$(MAKE) verify

dist:
	mkdir -p dist
	$(PYTHON) -m zipfile -c dist/misis-article.zip article.tex misisarticle.cls figures LICENSE
