#!/bin/sh
# Rebuild figures, the manual and the notebook from source.
set -e
cd "$(dirname "$0")"
cd scripts
python3 make_illustrations.py ../figures
python3 make_plots.py ../figures
python3 hand_tables.py > ../hand_tables_check.txt
python3 verify_answers.py > ../answers_check.txt
python3 build_notebook.py ../Practical2_RK4_UAV_Motion.ipynb
cd ..
latexmk -pdf -interaction=nonstopmode -halt-on-error Practical2_Runge_Kutta_RK4.tex
