"""One consistent chart style for every figure in the project."""

import matplotlib

matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt  # noqa: E402

from utils import config  # noqa: E402

# Fixed colour per category, used in every chart (colour follows the category, never its rank).
CATEGORY_COLORS = {"FOODS": "#257de0", "HOUSEHOLD": "#f47230", "HOBBIES": "#00b894"}
# Ordered palette for other categorical series (validated colour-blind-safe order).
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
NEUTRAL = "#8c8c8c"
TEXT = "#191919"
TEXT_SECONDARY = "#666666"


def setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.figsize": (10, 5),
            "figure.dpi": 110,
            "savefig.dpi": 130,
            "savefig.bbox": "tight",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#bbbbbb",
            "axes.grid": True,
            "grid.color": "#e6e6e6",
            "grid.linewidth": 0.8,
            "axes.axisbelow": True,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelcolor": TEXT_SECONDARY,
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_SECONDARY,
            "lines.linewidth": 2,
            "legend.frameon": False,
            "font.size": 10,
        }
    )


def save(fig, name: str) -> None:
    """Save a figure to reports/figures/<name>.png and close it."""
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES_DIR / f"{name}.png")
    plt.close(fig)
