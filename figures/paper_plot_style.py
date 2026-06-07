"""Shared matplotlib style for TrajCatch paper figures."""
import matplotlib
import matplotlib.pyplot as plt

FONT_SIZE = 10
DPI = 300
FIG_DIR = "figures"
FORMAT = "pdf"

matplotlib.rcParams.update({
    'font.size': FONT_SIZE,
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Times', 'Liberation Serif', 'DejaVu Serif'],
    'axes.labelsize': FONT_SIZE,
    'axes.titlesize': FONT_SIZE + 1,
    'xtick.labelsize': FONT_SIZE - 1,
    'ytick.labelsize': FONT_SIZE - 1,
    'legend.fontsize': FONT_SIZE - 1,
    'figure.dpi': DPI,
    'savefig.dpi': DPI,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
    'axes.grid': False,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'text.usetex': False,
    'mathtext.fontset': 'stix',
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

COLORS = {
    'classical_ml': '#1f77b4',
    'our_sft': '#d62728',
    'prompted_api': '#7f7f7f',
    'harmless': '#2ca02c',
    'violation': '#d62728',
    'accent': '#ff7f0e',
    'neutral': '#9467bd',
}

def save_fig(fig, name, fmt=FORMAT):
    out = f"{FIG_DIR}/{name}.{fmt}"
    fig.savefig(out)
    print(f"saved {out}")
    return out
