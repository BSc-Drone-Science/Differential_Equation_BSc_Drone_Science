import glob
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
for f in glob.glob("/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyrepagella-*.otf"):
    font_manager.fontManager.addfont(f)
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["TeX Gyre Pagella", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 11, "axes.titlesize": 12,
    "axes.labelsize": 11, "legend.fontsize": 9.5, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
    "savefig.bbox": "tight", "savefig.dpi": 300, "lines.linewidth": 2.0,
})
NAVY="#12355b"; TEAL="#0f7c8c"; ORANGE="#e07a1f"; RED="#c0392b"; GREEN="#2e8b57"
PURPLE="#6c3483"; GREY="#5d6d7e"; SKY="#4a90d9"; LIGHT="#eef4fa"
