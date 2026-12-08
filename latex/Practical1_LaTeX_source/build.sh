#!/bin/sh
# Rebuild figures and the manual from source.
set -e
cd "$(dirname "$0")"
python3 scripts/make_illustrations.py figures
python3 scripts/make_plots.py figures
latexmk -pdf -interaction=nonstopmode -halt-on-error Practical1_Linear_First_Order_ODEs.tex
