# BDSFP4P02: Differential Equations — Practical Resource Portal

Static course website for **B.Sc. Drone Science, Semester IV (Minor-6: Practical)**,
Department of Physics, Rashtrasant Tukadoji Maharaj (RTM) Nagpur University, Nagpur.

Course Instructor: **Amogh Ujwal Lanjewar**, UGC-DAE-CSR Project Fellow,
Advanced Materials Research Laboratory (AMRL).

The site is plain HTML, CSS and JavaScript. There is no build step and no external
dependency; upload the folder as it is.

## Folder tree

```
(repository root)
├── index.html                 page markup
├── .nojekyll                  tells GitHub Pages to serve files as they are
├── README.md                  this file
├── css/
│   └── style.css              layout, typography, light and dark themes
├── js/
│   └── main.js                SITE_CONFIG and PRACTICALS data at the top
├── pdfs/                      practical manuals
│   ├── Practical1_Linear_First_Order_ODEs.pdf
│   ├── Practical2_Runge_Kutta_RK4.pdf
│   ├── Practical3_Simple_Harmonic_Motion.pdf
│   ├── Practical4_Damped_Oscillations.pdf
│   ├── Practical5_Simultaneous_Differential_Equations.pdf
│   ├── Practical6_Heat_Equation_1D.pdf
│   ├── Practical7_Trajectory_Simulation_Drone.pdf
│   └── Practical8_PID_Control_Simulation.pdf
├── notebooks/                 Jupyter / Google Colab notebooks
│   ├── Practical1_Integrating_Factor_Drone.ipynb
│   ├── Practical2_RK4_UAV_Motion.ipynb
│   ├── Practical3_SHM_Drone_Vibrations.ipynb
│   ├── Practical4_Damped_Oscillations_UAV.ipynb
│   ├── Practical5_Coupled_Systems_Drone_Dynamics.ipynb
│   ├── Practical6_Heat_Equation_UAV_Thermal.ipynb
│   ├── Practical7_Drone_Trajectory_Simulation.ipynb
│   └── Practical8_PID_Altitude_Hold_Simulation.ipynb
├── scripts/                   standalone Python scripts (same code as the notebooks)
│   ├── practical1_integrating_factor.py
│   ├── practical2_rk4_uav_motion.py
│   ├── practical3_shm_drone_vibrations.py
│   ├── practical4_damped_oscillations_uav.py
│   ├── practical5_coupled_systems_drone_dynamics.py
│   ├── practical6_heat_equation_uav_thermal.py
│   ├── practical7_drone_trajectory_simulation.py
│   └── practical8_pid_altitude_hold.py
└── latex/                     LaTeX source archives of the manuals (optional)
    ├── Practical1_LaTeX_source.zip
    ├── ...
    └── Practical8_LaTeX_source.zip
```

## Deployment checklist

1. **Create the repository.** On GitHub, click *New repository*. Choose a name
   (for example `de-practicals`), set it to **Public**, and create it without a README.
2. **Set the Colab links.** Open `js/main.js` and edit the first block:
   ```js
   const SITE_CONFIG = {
     GITHUB_USER: 'your-github-username',   // <- your GitHub username
     GITHUB_REPO: 'de-practicals',          // <- the repository name from step 1
     GITHUB_BRANCH: 'main',
     ...
   ```
   Colab opens notebooks with the URL
   `https://colab.research.google.com/github/<GITHUB_USER>/<GITHUB_REPO>/blob/main/notebooks/<file>.ipynb`,
   so the repository must be public and the notebooks must stay in `notebooks/`.
   Until these two values are set, the *Open in Colab* buttons show a notice instead.
3. **Upload the files.** In the new repository, click *Add file, Upload files* and drag
   in the **contents** of this folder (`index.html`, `css/`, `js/`, `pdfs/`, `notebooks/`,
   `scripts/`, `latex/`, `README.md`). `index.html` must be at the top level of the
   repository, not inside a sub-folder. GitHub's web uploader accepts up to 100 files and
   25 MB per file in one go; every file here is under 15 MB.
   The hidden file `.nojekyll` may not be picked up by drag-and-drop. If it is missing,
   create it with *Add file, Create new file*, name it `.nojekyll`, leave it empty, and commit.
   With Git instead: `git init`, `git add .`, `git commit -m "Course site"`,
   `git branch -M main`, `git remote add origin https://github.com/<user>/<repo>.git`,
   `git push -u origin main`.
4. **Turn on GitHub Pages.** Repository *Settings, Pages*. Under *Build and deployment*
   choose **Source: Deploy from a branch**, **Branch: main**, folder **/ (root)**, then *Save*.
5. **Open the site** after one or two minutes at
   `https://<GITHUB_USER>.github.io/<GITHUB_REPO>/`.
   (If the repository is named `<GITHUB_USER>.github.io`, the address is
   `https://<GITHUB_USER>.github.io/`. Paths are relative, so both work.)
6. **Check:** open one manual with *Read manual*, view one script, and click one
   *Open in Colab* link.

## Updating the site

All file names live in the `PRACTICALS` array at the top of `js/main.js`.
To replace a manual, upload the new PDF to `pdfs/` with the same name. To add a practical,
copy one entry in the array, edit its fields, and upload its files to the matching folders.
Update `LAST_UPDATED` in `SITE_CONFIG` when you publish changes.

## Notes

- **PDF viewer.** Desktop browsers show the manual inside the page. Phone and tablet
  browsers usually cannot display a PDF inside a page, so there the viewer offers
  *Open in new tab* and *Download PDF* instead.
- **Script preview** loads the `.py` file from the server. It works on GitHub Pages and on
  any local web server (`python -m http.server` in this folder), but not when `index.html`
  is opened by double-clicking, because browsers block it for local files. Downloads work
  either way.
- **Scripts** were generated from the notebooks: the code cells are unchanged and the text
  cells became section comments. Two small adjustments: Practical 1 prints the LaTeX form of
  equations when run outside Jupyter, and two printed check marks in Practical 2 became
  `[OK]`. All eight scripts were test-run with NumPy, SciPy, SymPy and Matplotlib and finish
  without errors.
- **Theme.** The first visit follows the device's light or dark setting; a manual choice
  with the header button is remembered in the browser.
