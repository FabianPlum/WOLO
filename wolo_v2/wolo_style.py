"""
WOLO Shared Publication Style Module — cohesive modern scientific aesthetic:
  - Harmonious muted publication palette (deep navy, teal, steel blue, slate violet,
    sage emerald, warm coral, terracotta/peach, berry-magenta accent)
  - Clean sans-serif typography legible at print column width (base 8.0-8.5 pt)
  - Consistent bold panel letters (A-F) and clean open-spine defaults for bar/line/dist plots
  - Boxed thin-frame square plots for parity and confusion matrices
  - Custom muted single-hue confusion matrix colormaps
"""
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.colors import LinearSegmentedColormap as LSC

C = dict(
    # Core model & dataset palette
    navy="#1F3A68",        # Deep navy (primary real / ground truth / OOD diamond)
    real="#264C84",        # Rich medium navy (MultiCamAnts / LOEO)
    regressor="#2A6F97",   # Steel-teal blue (ID / continuous regression)
    val="#5B9BD5",         # Clear sky-steel blue (unseen ID markers / bars)
    ood="#1A8A9C",         # Vibrant muted teal (OOD TEST-B)
    mono="#5D5196",        # Muted indigo-violet (OOD TEST-A / LMO)
    onehot="#6A5299",      # Slate violet (discrete / secondary backbone)
    synth="#2F9E73",       # Sage emerald (replicAnt synthetic)
    # Human & diagnostic contrast palette
    expert="#D1493B",      # Warm coral-vermilion (human expert / temporal unseen)
    average="#E28B72",     # Soft terracotta (human average)
    nonexpert="#F2C6B6",   # Pale peach (human non-expert / temporal seen)
    # Accent & neutral inks
    accent="#B8296B",      # Refined berry-magenta (primary model / Huber highlight)
    ink="#1E242B",         # Deep charcoal ink
    muted="#5A6470",       # Muted slate grey for secondary annotations
    grid="#DDE3EA",        # Crisp light cool-grey gridlines
    spine="#3A424C",       # Refined dark-slate axes spines
    card_bg="#F5F7FA",     # Soft card tint for schematics
    card_hi="#FDF2F7",     # Soft berry tint for highlighted schematic cards
    # Cohesive 5-curve palette (scale-response & loss curves — zero harsh neons)
    c_coral="#D1493B",
    c_navy="#1F3A68",
    c_teal="#1A8A9C",
    c_violet="#6A5299",
    c_emerald="#2F9E73",
)


def make_wolo_cmap(name: str, mid_hex: str, dark_hex: str = "#10203A"):
    return LSC.from_list(name, ["#FFFFFF", mid_hex, dark_hex])


CMAPS = {
    "real":      make_wolo_cmap("wolo_real", "#5E8FB8", "#102442"),
    "ood":       make_wolo_cmap("wolo_ood",  "#5CA8B5", "#0D333B"),
    "regressor": make_wolo_cmap("wolo_reg",  "#5B8DA6", "#112A3A"),
    "synth":     make_wolo_cmap("wolo_syn",  "#5DA88A", "#113628"),
}


def apply_wolo_rc():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Source Sans 3", "DejaVu Sans"],
        "font.size": 8.0,
        "axes.labelsize": 8.2,
        "axes.titlesize": 8.4,
        "axes.titleweight": "bold",
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "legend.fontsize": 6.8,
        "text.color": C["ink"],
        "axes.labelcolor": C["ink"],
        "xtick.color": C["ink"],
        "ytick.color": C["ink"],
        "axes.linewidth": 0.70,
        "axes.edgecolor": C["spine"],
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 3.2,
        "ytick.major.size": 3.2,
        "xtick.minor.size": 1.6,
        "ytick.minor.size": 1.6,
        "xtick.major.width": 0.60,
        "ytick.major.width": 0.60,
        "xtick.minor.width": 0.45,
        "ytick.minor.width": 0.45,
        "axes.grid": False,
        "axes.axisbelow": True,
        "grid.color": C["grid"],
        "grid.linewidth": 0.55,
        "legend.frameon": True,
        "legend.fancybox": True,
        "legend.edgecolor": "#CBD3DC",
        "legend.facecolor": "white",
        "legend.framealpha": 0.96,
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 350,
        "figure.dpi": 300,
    })


def style_open_axes(ax, ygrid: bool = True, xgrid: bool = False):
    """Clean modern open-spine axes (no top/right box, subtle cool-grey grid)."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(C["spine"])
    ax.spines["bottom"].set_color(C["spine"])
    ax.spines["left"].set_linewidth(0.75)
    ax.spines["bottom"].set_linewidth(0.75)
    ax.set_axisbelow(True)
    if ygrid:
        ax.yaxis.grid(True, color=C["grid"], lw=0.60, alpha=0.95)
    if xgrid:
        ax.xaxis.grid(True, color=C["grid"], lw=0.60, alpha=0.95)


def style_legend(leg, lw: float = 0.6):
    frame = leg.get_frame()
    frame.set_linewidth(lw)
    frame.set_edgecolor("#CBD3DC")
    frame.set_facecolor("white")
    frame.set_alpha(0.96)
    return leg


def panel_tag(fig, x: float, y: float, letter: str, size: float = 12.0):
    """Uniform bold sans-serif panel identifier across all 5 figures."""
    fig.text(
        x, y, letter,
        fontsize=size, fontweight="bold", color=C["ink"],
        ha="left", va="top",
    )


def plot_parity(ax, x_mg, y_mg, color: str, metrics_text: str, title: str = "", lim=(0.45, 68.0), s: float = 19.0):
    """Modern clean square log-log parity plot with subtle 1:1 line and legible metrics."""
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    style_open_axes(ax, ygrid=True, xgrid=True)
    ax.set_box_aspect(1)
    ax.set_xlabel("Ground truth mass [mg]")
    ax.set_ylabel("Predicted mass [mg]")
    if title:
        ax.set_title(title, pad=6, fontsize=8.0, fontweight="bold")

    ax.grid(True, which="major", color=C["grid"], lw=0.5, alpha=0.75, zorder=0)
    ax.plot(lim, lim, color=C["spine"], lw=0.80, ls=(0, (6, 4)), zorder=1)
    ax.scatter(
        x_mg, y_mg, s=s, zorder=3, linewidths=0.55,
        facecolor=mpl.colors.to_rgba(color, 0.45),
        edgecolor=mpl.colors.to_rgba(color, 0.85),
    )
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(mticker.FixedLocator([1, 10]))
        axis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{int(v)}"))
        axis.set_minor_locator(mticker.LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=12))
        axis.set_minor_formatter(mticker.NullFormatter())

    ax.text(
        0.045, 0.95, metrics_text, transform=ax.transAxes,
        va="top", ha="left", fontsize=6.7, linespacing=1.35, color=C["ink"],
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="none", alpha=0.85),
        zorder=5,
    )


def plot_confmat(ax, cm_norm: np.ndarray, labels, cmap_key: str = "real", title: str = "", show_cbar: bool = True):
    """Square normalized confusion matrix with clean colorbar and crisp cell borders."""
    im = ax.imshow(cm_norm, cmap=CMAPS.get(cmap_key, CMAPS["real"]), vmin=0.0, vmax=1.0, aspect="equal")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted class [mg]")
    ax.set_ylabel("Ground truth class [mg]")
    if title:
        ax.set_title(title, pad=6, fontsize=8.0, fontweight="bold")
    ax.set_xticks(np.arange(-0.5, len(labels), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(labels), 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=0.6)
    ax.tick_params(which="minor", bottom=False, left=False)
    if show_cbar:
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_ticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        cbar.outline.set_linewidth(0.6)
        cbar.outline.set_edgecolor(C["spine"])
        cbar.ax.tick_params(labelsize=6.6, length=2.5, width=0.55)
    return im


def draw_bracket(ax, x0, x1, y, height=0.20, orientation="up", lw=0.75, color=None):
    """Clean minimalist bracket motif."""
    col = color or C["spine"]
    s = 1.0 if orientation == "up" else -1.0
    ax.plot([x0, x0, x1, x1], [y - s * height, y, y, y - s * height], color=col, lw=lw, solid_capstyle="butt")
