"""One look for every figure of the project (Weeks 2 to 4).

Each method and each ETF keeps the same colour in every figure, so a reader
who has seen one chart can read the next one without the legend.
"""
import matplotlib.pyplot as plt

# One colour per method, the same in every week.
METHOD_COLORS = {
    "equal": "black",          # 1/N reference
    "max_sharpe_52": "#F28E00",  # orange: Week 1 comparison
    "selected": "#D62728",     # red: 104-week minimum variance, the rule to beat
    "knn": "#1F77B4",          # blue: our model (Week 3)
    "voting": "#7B3FA0",       # purple
    "hmm": "#2CA02C",          # green
    "tree": "#555555",         # dark grey
    "lasso": "#AAAAAA",        # light grey
}

# One colour per ETF (GLD in gold).
ASSET_COLORS = {
    "SPY": "#1B2A4A",  # navy
    "EEM": "#17A2B8",  # teal
    "IEF": "#8C8C8C",  # grey
    "LQD": "#8C5A2B",  # brown
    "GLD": "#D4A017",  # gold
    "VNQ": "#7A1E3A",  # burgundy
}


def apply_style():
    """Same fonts, axes and resolution for every figure."""
    plt.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "0.92",
        "grid.linewidth": 0.6,
        "savefig.dpi": 210,
    })
