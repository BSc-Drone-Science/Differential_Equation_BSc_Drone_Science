#!/bin/sh
# Rebuild figures, checks, the notebook and the manual from source.
set -e
cd "$(dirname "$0")"
cd scripts
python3 make_illustrations.py ../figures
python3 make_plots.py ../figures
python3 verify_answers.py > ../answers_check.txt
python3 build_notebook.py ../Practical6_Heat_Equation_UAV_Thermal.ipynb
cd ..
jupyter nbconvert --to notebook --execute --inplace Practical6_Heat_Equation_UAV_Thermal.ipynb
latexmk -pdf -interaction=nonstopmode -halt-on-error Practical6_Heat_Equation_1D.tex
