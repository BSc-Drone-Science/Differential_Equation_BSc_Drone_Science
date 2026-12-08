#!/bin/sh
# Rebuild figures, checks, the notebook and the manual from source.
set -e
cd "$(dirname "$0")"
cd scripts
python3 make_illustrations.py ../figures
python3 make_plots.py ../figures
python3 hand_tables.py > ../hand_tables_check.txt
python3 verify_answers.py > ../answers_check.txt
python3 build_notebook.py ../Practical3_SHM_Drone_Vibrations.ipynb
cd ..
jupyter nbconvert --to notebook --execute --inplace Practical3_SHM_Drone_Vibrations.ipynb
latexmk -pdf -interaction=nonstopmode -halt-on-error Practical3_Simple_Harmonic_Motion.tex
