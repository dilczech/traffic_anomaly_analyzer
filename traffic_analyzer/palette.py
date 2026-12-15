"""Shared report and chart colours; semantic roles stay stable."""
PALETTE = {
    "header": "#33465B",
    "header_text": "#E8EFF6",
    "heading": "#3478A7",
    "text": "#263445",
    "fact": "#3478A7",
    "reference": "#7A8793",
    "anomaly": "#C45151",
    "quality": "#87719B",
    "observation": "#FFF3D6",
    "high_priority": "#F8E1DE",
    "stripe": "#F5F8FB",
    "grid": "#DFE6ED",
    "paper": "#FFFFFF",
}

EXCEL_PALETTE = {
    "header": "#153441",
    "header_text": "#FFFFFF",
    "heading": "#235566",
    "text": "#183741",
    "reference": "#526974",
    "stripe": "#ECF3F6",
    "paper": "#FFFFFF",
    "accent": "#C87535",
    "high_priority": "#FCE0C5",
    "high_priority_text": "#823811",
    "observation": "#E1EEF2",
    "observation_text": "#235566",
}


def excel_colour(role):
    return EXCEL_PALETTE[role].lstrip("#")


def apply_plot_theme(plt):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "text.usetex": False,
        "text.color": PALETTE["text"],
        "axes.labelcolor": PALETTE["text"],
        "axes.titlecolor": PALETTE["heading"],
        "axes.edgecolor": PALETTE["reference"],
        "xtick.color": PALETTE["text"],
        "ytick.color": PALETTE["text"],
        "grid.color": PALETTE["grid"],
        "figure.facecolor": PALETTE["paper"],
        "axes.facecolor": PALETTE["paper"],
    })
