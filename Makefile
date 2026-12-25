.PHONY: all test spectra values figures nbgen notebooks audit book clean

PY ?= python3

# Figures, numbers and notebooks from the tracked spectrum caches (minutes).
all: test values figures notebooks audit

test:
	$(PY) -m pytest -q

# Recompute missing spectra (cmbcore ~40 s each; CLASS runs need `classy`).
# Add FORCE=--force after any change to the numerics in cmbcore.
spectra:
	$(PY) scripts/make_spectra.py $(FORCE)

# figures/values.json -> textbook/values.tex
values:
	$(PY) scripts/make_values.py
	$(PY) scripts/make_values_tex.py
	$(PY) scripts/make_notation.py

figures:
	$(PY) scripts/make_figures.py

# notebooks/src/NB*.py -> notebooks/NB*.ipynb (without outputs)
nbgen:
	$(PY) scripts/make_notebooks.py

notebooks: nbgen
	jupyter nbconvert --to notebook --execute --inplace notebooks/NB*.ipynb

# Contracts, references, figures, literal numbers and exercises of the book
audit:
	$(PY) scripts/audit_textbook.py

book: values figures audit
	cd textbook && lualatex -interaction=nonstopmode main.tex >/dev/null \
	  && makeindex -q main \
	  && lualatex -interaction=nonstopmode main.tex >/dev/null \
	  && lualatex -interaction=nonstopmode main.tex >/dev/null \
	  && ! grep -E "undefined|multiply defined" main.log \
	  && echo "built textbook/main.pdf"

clean:
	rm -rf figures/*.png figures/*.pdf .pytest_cache **/__pycache__
