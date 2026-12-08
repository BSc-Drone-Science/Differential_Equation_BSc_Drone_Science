/* ==========================================================================
   BDSFP4P02 Differential Equations -- Practical Resource Portal
   js/main.js

   Everything the page lists comes from the two blocks below:
     1. SITE_CONFIG  -- your GitHub username / repository (used for Colab links)
     2. PRACTICALS   -- one entry per practical (manual, notebook, script, LaTeX)

   To add a practical, copy one entry in PRACTICALS, change the fields and put
   the files in pdfs/, notebooks/, scripts/ and latex/. Nothing else needs to
   change. All paths are relative, so the site works at both
   https://username.github.io/ and https://username.github.io/repo-name/.
   ========================================================================== */

'use strict';

/* --------------------------------------------------------------------------
   1. Site configuration
   -------------------------------------------------------------------------- */
const SITE_CONFIG = {
  // Replace these two values with your own before publishing.
  // Example: https://github.com/alanjewar/de-practicals  ->
  //   GITHUB_USER: 'alanjewar', GITHUB_REPO: 'de-practicals'
  GITHUB_USER: 'YOUR-GITHUB-USERNAME',
  GITHUB_REPO: 'YOUR-REPOSITORY-NAME',
  GITHUB_BRANCH: 'main',

  // Folder names inside the repository (change only if you rename them)
  DIR_PDF: 'pdfs',
  DIR_NOTEBOOK: 'notebooks',
  DIR_SCRIPT: 'scripts',
  DIR_LATEX: 'latex',

  LAST_UPDATED: 'December 2026'
};

/* --------------------------------------------------------------------------
   2. Practical data
   Fields:
     n         practical number
     title     short title (used in lists)
     full      full title as printed on the manual
     focus     method / sub-title of the practical
     drone     the drone application studied
     tools     Python libraries used
     manual    PDF file in pdfs/
     notebook  .ipynb file in notebooks/
     script    .py file in scripts/
     latex     LaTeX source archive in latex/ (optional; set to null to hide)
     sizes     display sizes [manual, notebook, script, latex]
     lines     number of lines in the script
   -------------------------------------------------------------------------- */
const PRACTICALS = [
  {
    n: 1,
    title: 'Linear First-Order ODEs',
    full: 'Solution of Linear First-Order Differential Equations',
    focus: 'Integrating factor method; variation of physical quantities with time.',
    drone: 'UAV climb velocity under linear drag, ESC capacitor charging, motor RPM spin-up.',
    tools: 'NumPy, SymPy, Matplotlib',
    manual: 'Practical1_Linear_First_Order_ODEs.pdf',
    notebook: 'Practical1_Integrating_Factor_Drone.ipynb',
    script: 'practical1_integrating_factor.py',
    latex: 'Practical1_LaTeX_source.zip',
    sizes: ['3.2 MB', '1.5 MB', '21 KB', '2.5 MB'],
    lines: 486
  },
  {
    n: 2,
    title: 'Runge-Kutta Method (RK4)',
    full: 'Solution using the Runge-Kutta Method (RK4)',
    focus: 'Euler, Heun (RK2) and classical RK4 written from scratch; error versus step size.',
    drone: 'Position and velocity of a UAV under gravity, thrust and quadratic drag.',
    tools: 'NumPy, SciPy, Matplotlib',
    manual: 'Practical2_Runge_Kutta_RK4.pdf',
    notebook: 'Practical2_RK4_UAV_Motion.ipynb',
    script: 'practical2_rk4_uav_motion.py',
    latex: 'Practical2_LaTeX_source.zip',
    sizes: ['2.0 MB', '1.0 MB', '20 KB', '1.7 MB'],
    lines: 387
  },
  {
    n: 3,
    title: 'Simple Harmonic Motion',
    full: 'Simple Harmonic Motion (SHM)',
    focus: 'Second-order SHM equation solved analytically and with RK4; displacement, velocity and acceleration versus time.',
    drone: 'Camera-gimbal vibration isolator, slung payload pendulum, propeller-arm resonance check.',
    tools: 'NumPy, SciPy, SymPy, Matplotlib',
    manual: 'Practical3_Simple_Harmonic_Motion.pdf',
    notebook: 'Practical3_SHM_Drone_Vibrations.ipynb',
    script: 'practical3_shm_drone_vibrations.py',
    latex: 'Practical3_LaTeX_source.zip',
    sizes: ['2.2 MB', '1.4 MB', '28 KB', '1.7 MB'],
    lines: 461
  },
  {
    n: 4,
    title: 'Damped Oscillations',
    full: 'Damped Oscillations',
    focus: 'Underdamped, critically damped and overdamped regimes; damping ratio and natural frequency.',
    drone: 'UAV pitch recovery after a wind gust, landing-gear shock absorber, gimbal derivative gain.',
    tools: 'NumPy, SciPy, SymPy, Matplotlib',
    manual: 'Practical4_Damped_Oscillations.pdf',
    notebook: 'Practical4_Damped_Oscillations_UAV.ipynb',
    script: 'practical4_damped_oscillations_uav.py',
    latex: 'Practical4_LaTeX_source.zip',
    sizes: ['3.2 MB', '1.5 MB', '28 KB', '2.8 MB'],
    lines: 508
  },
  {
    n: 5,
    title: 'Simultaneous Differential Equations',
    full: 'Solution of Simultaneous Differential Equations',
    focus: 'Coupled linear systems in state-space form; eigenvalue method, elimination, matrix exponential, phase planes.',
    drone: 'Coupled motor current and RPM; longitudinal and lateral UAV states; altitude hold.',
    tools: 'NumPy, SciPy, SymPy, Matplotlib',
    manual: 'Practical5_Simultaneous_Differential_Equations.pdf',
    notebook: 'Practical5_Coupled_Systems_Drone_Dynamics.ipynb',
    script: 'practical5_coupled_systems_drone_dynamics.py',
    latex: 'Practical5_LaTeX_source.zip',
    sizes: ['5.1 MB', '3.5 MB', '23 KB', '12.8 MB'],
    lines: 413
  },
  {
    n: 6,
    title: 'Heat Equation (1D)',
    full: 'Numerical Solution of the Heat Equation (1D)',
    focus: 'Explicit FTCS finite differences, stability condition, comparison with BTCS and Crank-Nicolson.',
    drone: 'Heat conduction along an aluminium motor arm; battery heatsink strip.',
    tools: 'NumPy, Matplotlib',
    manual: 'Practical6_Heat_Equation_1D.pdf',
    notebook: 'Practical6_Heat_Equation_UAV_Thermal.ipynb',
    script: 'practical6_heat_equation_uav_thermal.py',
    latex: 'Practical6_LaTeX_source.zip',
    sizes: ['6.6 MB', '1.5 MB', '23 KB', '14.2 MB'],
    lines: 402
  },
  {
    n: 7,
    title: 'Drone Trajectory Simulation',
    full: 'Trajectory Simulation of a Drone (Basic Model)',
    focus: 'Motion under gravity, tilted thrust and drag as a four-state ODE system solved with RK4.',
    drone: 'Multi-phase delivery mission; vacuum versus drag, thrust-to-weight ratio, wind.',
    tools: 'NumPy, SciPy, Matplotlib',
    manual: 'Practical7_Trajectory_Simulation_Drone.pdf',
    notebook: 'Practical7_Drone_Trajectory_Simulation.ipynb',
    script: 'practical7_drone_trajectory_simulation.py',
    latex: 'Practical7_LaTeX_source.zip',
    sizes: ['2.9 MB', '913 KB', '24 KB', '5.8 MB'],
    lines: 395
  },
  {
    n: 8,
    title: 'PID-Controlled System Simulation',
    full: 'PID-Controlled System Simulation (Introductory)',
    focus: 'Feedback system modelled with differential equations; effect of Kp, Ki and Kd on stability.',
    drone: 'Quadcopter altitude hold from 0 m to 10 m; saturation, integral windup, wind gust.',
    tools: 'NumPy, SciPy, Matplotlib',
    manual: 'Practical8_PID_Control_Simulation.pdf',
    notebook: 'Practical8_PID_Altitude_Hold_Simulation.ipynb',
    script: 'practical8_pid_altitude_hold.py',
    latex: 'Practical8_LaTeX_source.zip',
    sizes: ['3.0 MB', '1.0 MB', '18 KB', '5.9 MB'],
    lines: 327
  }
];

/* ==========================================================================
   Nothing below this line needs editing for routine updates.
   ========================================================================== */

/* ---------- Paths ---------- */
const path = {
  pdf: (f) => `${SITE_CONFIG.DIR_PDF}/${f}`,
  nb: (f) => `${SITE_CONFIG.DIR_NOTEBOOK}/${f}`,
  py: (f) => `${SITE_CONFIG.DIR_SCRIPT}/${f}`,
  tex: (f) => `${SITE_CONFIG.DIR_LATEX}/${f}`
};

function colabConfigured() {
  return !/^YOUR-/.test(SITE_CONFIG.GITHUB_USER) && !/^YOUR-/.test(SITE_CONFIG.GITHUB_REPO);
}

function colabUrl(notebookFile) {
  const { GITHUB_USER, GITHUB_REPO, GITHUB_BRANCH, DIR_NOTEBOOK } = SITE_CONFIG;
  return `https://colab.research.google.com/github/${GITHUB_USER}/${GITHUB_REPO}` +
         `/blob/${GITHUB_BRANCH}/${DIR_NOTEBOOK}/${encodeURIComponent(notebookFile)}`;
}

const pad2 = (n) => String(n).padStart(2, '0');

/* ---------- Monochrome inline icons (stroke = currentColor) ---------- */
const ICON = {
  read: '<path d="M4 4h10l6 6v10H4z"/><path d="M14 4v6h6"/><path d="M8 14h8M8 17h5"/>',
  download: '<path d="M12 4v11"/><path d="M7 10l5 5 5-5"/><path d="M5 20h14"/>',
  external: '<path d="M14 4h6v6"/><path d="M20 4l-9 9"/><path d="M18 14v6H4V6h6"/>',
  code: '<path d="M9 8l-4 4 4 4"/><path d="M15 8l4 4-4 4"/>',
  launch: '<path d="M8 5l11 7-11 7z"/>'
};
function icon(name) {
  return `<svg class="icon" viewBox="0 0 24 24" aria-hidden="true" focusable="false">${ICON[name]}</svg>`;
}

/* Small helper: build an action link/button */
function action({ label, href, iconName, download = false, external = false, data = null, kind = 'link', title = '' }) {
  const attrs = [];
  if (kind === 'button') {
    attrs.push('type="button"');
  } else {
    attrs.push(`href="${href}"`);
    if (download) attrs.push(`download`);
    if (external) attrs.push('target="_blank" rel="noopener"');
  }
  if (data) Object.entries(data).forEach(([k, v]) => attrs.push(`data-${k}="${v}"`));
  if (title) attrs.push(`title="${title}"`);
  const tag = kind === 'button' ? 'button' : 'a';
  return `<${tag} class="act" ${attrs.join(' ')}>${icon(iconName)}<span>${label}</span></${tag}>`;
}

/* ---------- Render: practical entries ---------- */
function renderPracticals() {
  const list = document.getElementById('practical-list');
  list.innerHTML = PRACTICALS.map((p) => `
    <article class="practical" id="practical-${p.n}" data-search="${(p.title + ' ' + p.full + ' ' + p.focus + ' ' + p.drone + ' practical ' + p.n).toLowerCase()}">
      <div class="practical__num" aria-hidden="true">${pad2(p.n)}</div>
      <div class="practical__body">
        <p class="practical__label">Practical ${p.n}</p>
        <h3 class="practical__title">${p.full}</h3>
        <dl class="practical__meta">
          <div><dt>Method</dt><dd>${p.focus}</dd></div>
          <div><dt>Application</dt><dd>${p.drone}</dd></div>
          <div><dt>Libraries</dt><dd>${p.tools}</dd></div>
        </dl>
        <div class="practical__actions">
          ${action({ label: 'Read manual', kind: 'button', iconName: 'read', data: { pdf: p.n } })}
          ${action({ label: 'PDF', href: path.pdf(p.manual), iconName: 'download', download: true, title: `Download ${p.manual} (${p.sizes[0]})` })}
          ${action({ label: 'Notebook', href: path.nb(p.notebook), iconName: 'download', download: true, title: `Download ${p.notebook} (${p.sizes[1]})` })}
          ${action({ label: 'Open in Colab', href: colabUrl(p.notebook), iconName: 'launch', external: true, data: { colab: p.n } })}
          ${action({ label: 'Script', kind: 'button', iconName: 'code', data: { script: p.n }, title: `View ${p.script}` })}
        </div>
      </div>
    </article>`).join('');
}

/* ---------- Render: file tables ---------- */
function renderTables() {
  document.querySelector('#table-manuals tbody').innerHTML = PRACTICALS.map((p) => `
    <tr>
      <td class="num">${pad2(p.n)}</td>
      <td><span class="file">${path.pdf(p.manual)}</span><span class="sub">${p.title}</span></td>
      <td class="size">${p.sizes[0]}</td>
      <td class="acts">
        ${action({ label: 'Read', kind: 'button', iconName: 'read', data: { pdf: p.n } })}
        ${action({ label: 'New tab', href: path.pdf(p.manual), iconName: 'external', external: true })}
        ${action({ label: 'Download', href: path.pdf(p.manual), iconName: 'download', download: true })}
      </td>
    </tr>`).join('');

  document.querySelector('#table-notebooks tbody').innerHTML = PRACTICALS.map((p) => `
    <tr>
      <td class="num">${pad2(p.n)}</td>
      <td><span class="file">${path.nb(p.notebook)}</span><span class="sub">${p.title}</span></td>
      <td class="size">${p.sizes[1]}</td>
      <td class="acts">
        ${action({ label: 'Open in Colab', href: colabUrl(p.notebook), iconName: 'launch', external: true, data: { colab: p.n } })}
        ${action({ label: 'Download', href: path.nb(p.notebook), iconName: 'download', download: true })}
      </td>
    </tr>`).join('');

  document.querySelector('#table-scripts tbody').innerHTML = PRACTICALS.map((p) => `
    <tr>
      <td class="num">${pad2(p.n)}</td>
      <td><span class="file">${p.script}</span><span class="sub">${p.title}</span></td>
      <td class="size">${p.sizes[2]}<span class="sub">${p.lines} lines</span></td>
      <td class="acts">
        ${action({ label: 'View', kind: 'button', iconName: 'code', data: { script: p.n } })}
        ${action({ label: 'Download', href: path.py(p.script), iconName: 'download', download: true })}
      </td>
    </tr>`).join('');

  document.querySelector('#table-latex tbody').innerHTML = PRACTICALS.filter((p) => p.latex).map((p) => `
    <tr>
      <td class="num">${pad2(p.n)}</td>
      <td><span class="file">${path.tex(p.latex)}</span><span class="sub">${p.title}</span></td>
      <td class="size">${p.sizes[3]}</td>
      <td class="acts">
        ${action({ label: 'Download', href: path.tex(p.latex), iconName: 'download', download: true })}
      </td>
    </tr>`).join('');

  // Jump menu
  const sel = document.getElementById('jump');
  PRACTICALS.forEach((p) => {
    const o = document.createElement('option');
    o.value = `practical-${p.n}`;
    o.textContent = `Practical ${p.n}: ${p.title}`;
    sel.appendChild(o);
  });

  // Colab notice for the site owner
  if (!colabConfigured()) {
    document.querySelectorAll('.colab-note').forEach((el) => { el.hidden = false; });
  }
}

/* ---------- Theme toggle ---------- */
const THEME_KEY = 'bdsfp4p02-theme';
function currentTheme() {
  return document.documentElement.getAttribute('data-theme') ||
    (matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light');
}
function applyTheme(theme) {
  document.documentElement.setAttribute('data-theme', theme);
  const btn = document.getElementById('theme-toggle');
  const next = theme === 'dark' ? 'light' : 'dark';
  btn.setAttribute('aria-label', `Switch to ${next} theme`);
  btn.setAttribute('aria-pressed', String(theme === 'dark'));
  btn.querySelector('.theme-toggle__text').textContent = theme === 'dark' ? 'Light' : 'Dark';
}
function initTheme() {
  let saved = null;
  try { saved = localStorage.getItem(THEME_KEY); } catch (e) { /* storage blocked */ }
  applyTheme(saved || currentTheme());
  document.getElementById('theme-toggle').addEventListener('click', () => {
    const t = currentTheme() === 'dark' ? 'light' : 'dark';
    applyTheme(t);
    try { localStorage.setItem(THEME_KEY, t); } catch (e) { /* ignore */ }
  });
  // Follow the system setting only while the visitor has not chosen manually
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', (e) => {
    let s = null;
    try { s = localStorage.getItem(THEME_KEY); } catch (err) { /* ignore */ }
    if (!s) applyTheme(e.matches ? 'dark' : 'light');
  });
}

/* ---------- Modal helpers (native <dialog>) ---------- */
let lastFocus = null;
function openDialog(dlg) {
  lastFocus = document.activeElement;
  if (typeof dlg.showModal === 'function') dlg.showModal(); else dlg.setAttribute('open', '');
  document.body.classList.add('no-scroll');
}
function closeDialog(dlg) {
  if (typeof dlg.close === 'function') dlg.close(); else dlg.removeAttribute('open');
}
function wireDialog(dlg, onClose) {
  dlg.addEventListener('close', () => {
    document.body.classList.remove('no-scroll');
    onClose();
    if (lastFocus) lastFocus.focus();
  });
  dlg.querySelector('[data-close]').addEventListener('click', () => closeDialog(dlg));
  // Click on the backdrop closes the dialog
  dlg.addEventListener('click', (e) => { if (e.target === dlg) closeDialog(dlg); });
}

/* ---------- PDF viewer ----------
   Desktop browsers show the PDF inline in an <iframe>. Most phone browsers
   (and some tablets) cannot render PDFs inside a frame, so on those we show
   the "Open in new tab" and "Download" options instead of an empty frame. */
function canEmbedPdf() {
  if (navigator.pdfViewerEnabled === false) return false;
  const ua = navigator.userAgent || '';
  if (/Android|iPhone|iPad|iPod|Mobile/i.test(ua)) return false;
  // iPadOS reports itself as a Mac; detect it by its touch screen
  if (/Macintosh/.test(ua) && navigator.maxTouchPoints > 1) return false;
  return true;
}

function initPdfViewer() {
  const dlg = document.getElementById('pdf-dialog');
  const frame = document.getElementById('pdf-frame');
  const fallback = document.getElementById('pdf-fallback');
  wireDialog(dlg, () => { frame.src = 'about:blank'; });

  document.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-pdf]');
    if (!btn) return;
    const p = PRACTICALS.find((x) => x.n === Number(btn.dataset.pdf));
    const src = path.pdf(p.manual);
    document.getElementById('pdf-title').textContent = `Practical ${p.n}: ${p.full}`;
    document.getElementById('pdf-file').textContent = src;
    document.getElementById('pdf-newtab').href = src;
    document.getElementById('pdf-download').href = src;
    document.getElementById('pdf-fallback-newtab').href = src;
    document.getElementById('pdf-fallback-download').href = src;
    if (canEmbedPdf()) {
      frame.hidden = false; fallback.hidden = true;
      frame.src = `${src}#view=FitH`;
    } else {
      frame.hidden = true; fallback.hidden = false;
    }
    openDialog(dlg);
  });
}

/* ---------- Script viewer ----------
   Loads the .py file with fetch(). This works on GitHub Pages and any local
   web server; when the page is opened directly from disk (file://) browsers
   block fetch(), so a short note and the download link are shown instead. */
const scriptCache = new Map();
function initScriptViewer() {
  const dlg = document.getElementById('code-dialog');
  const pre = document.getElementById('code-body');
  const copyBtn = document.getElementById('code-copy');
  wireDialog(dlg, () => { pre.textContent = ''; });

  document.addEventListener('click', async (e) => {
    const btn = e.target.closest('[data-script]');
    if (!btn) return;
    const p = PRACTICALS.find((x) => x.n === Number(btn.dataset.script));
    const src = path.py(p.script);
    document.getElementById('code-title').textContent = p.script;
    document.getElementById('code-file').textContent = `${src}  |  ${p.lines} lines  |  ${p.sizes[2]}`;
    document.getElementById('code-download').href = src;
    document.getElementById('code-raw').href = src;
    pre.textContent = 'Loading...';
    copyBtn.disabled = true;
    openDialog(dlg);
    try {
      let text = scriptCache.get(src);
      if (!text) {
        const res = await fetch(src);
        if (!res.ok) throw new Error(res.status);
        text = await res.text();
        scriptCache.set(src, text);
      }
      renderCode(pre, text);
      copyBtn.disabled = false;
      copyBtn.onclick = async () => {
        try {
          await navigator.clipboard.writeText(text);
          copyBtn.querySelector('span').textContent = 'Copied';
          setTimeout(() => { copyBtn.querySelector('span').textContent = 'Copy'; }, 1600);
        } catch (err) { /* clipboard unavailable */ }
      };
    } catch (err) {
      pre.textContent = 'The preview could not be loaded here (this happens when the page is opened\n' +
        'directly from disk instead of from a web server). Use "Download" or "Raw file" above.';
    }
  });
}

/* Render code with line numbers; comments are dimmed. No external highlighter. */
function renderCode(pre, text) {
  const esc = (s) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  pre.innerHTML = text.replace(/\n$/, '').split('\n').map((line) => {
    const html = /^\s*#/.test(line) ? `<span class="c">${esc(line)}</span>` : esc(line);
    return `<span class="ln">${html}</span>`;
  }).join('');
}

/* ---------- Filter + jump menu ---------- */
function initFilter() {
  const input = document.getElementById('filter');
  const count = document.getElementById('filter-count');
  const items = [...document.querySelectorAll('.practical')];
  input.addEventListener('input', () => {
    const q = input.value.trim().toLowerCase();
    let shown = 0;
    items.forEach((el) => {
      const hit = !q || q.split(/\s+/).every((w) => el.dataset.search.includes(w));
      el.hidden = !hit;
      if (hit) shown += 1;
    });
    count.textContent = q ? `${shown} of ${items.length} practicals` : '';
  });

  document.getElementById('jump').addEventListener('change', (e) => {
    const id = e.target.value;
    if (!id) return;
    const target = document.getElementById(id);
    if (target) {
      if (target.hidden) { input.value = ''; input.dispatchEvent(new Event('input')); }
      target.scrollIntoView({ behavior: 'smooth', block: 'start' });
      history.replaceState(null, '', `#${id}`);
    }
    e.target.value = '';
  });
}

/* ---------- Colab links before configuration ---------- */
function initColabGuard() {
  document.addEventListener('click', (e) => {
    const a = e.target.closest('[data-colab]');
    if (!a || colabConfigured()) return;
    e.preventDefault();
    const note = document.getElementById('colab-warning');
    note.hidden = false;
    note.scrollIntoView({ behavior: 'smooth', block: 'center' });
  });
}

/* ---------- Mobile navigation ---------- */
function initNav() {
  const btn = document.getElementById('nav-toggle');
  const nav = document.getElementById('site-nav');
  btn.addEventListener('click', () => {
    const open = btn.getAttribute('aria-expanded') === 'true';
    btn.setAttribute('aria-expanded', String(!open));
    nav.classList.toggle('is-open', !open);
  });
  nav.addEventListener('click', (e) => {
    if (e.target.closest('a')) { btn.setAttribute('aria-expanded', 'false'); nav.classList.remove('is-open'); }
  });
}

/* ---------- Start ---------- */
document.addEventListener('DOMContentLoaded', () => {
  renderPracticals();
  renderTables();
  initTheme();
  initPdfViewer();
  initScriptViewer();
  initFilter();
  initColabGuard();
  initNav();
  document.getElementById('last-updated').textContent = SITE_CONFIG.LAST_UPDATED;
  // Honour a #practical-N link once the list exists
  if (location.hash) {
    const t = document.querySelector(location.hash);
    if (t) t.scrollIntoView();
  }
});
