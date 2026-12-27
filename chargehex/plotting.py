"""Shared chart style and hexagon maps for the notebook."""

from __future__ import annotations

from collections.abc import Sequence

import h3
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from pyproj import Transformer

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"  # colour-blind safe as a set
GREY, INK, MUTED, GRID = "#b5b5b5", "#191919", "#666666", "#e7e7e7"
BLUES = LinearSegmentedColormap.from_list(
    "chargehex_blues", ["#eef4fb", "#b6d5f8", "#6aabf1", "#257de0", "#1757ac", "#0e3d7e"]
)
_TO_UTM = Transformer.from_crs(4326, 25832, always_xy=True)


def set_style() -> None:
    """Quiet axes, so that the data stands out."""
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelcolor": MUTED,
            "axes.edgecolor": GRID,
            "axes.grid": True,
            "axes.axisbelow": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.color": GRID,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "text.color": INK,
            "legend.frameon": False,
        }
    )


def hex_polygons(cells: Sequence[str]) -> list[np.ndarray]:
    """Hexagon outlines in UTM zone 32N, so that Germany is not distorted."""
    outlines = []
    for cell in cells:
        lat, lon = np.array(h3.cell_to_boundary(cell)).T
        outlines.append(np.column_stack(_TO_UTM.transform(lon, lat)))
    return outlines


def hex_map(ax, polygons, values, title: str, label: str, vmax: float | None = None) -> None:
    """Choropleth of hexagons with a colour bar."""
    values = np.asarray(values, dtype=float)
    norm = Normalize(0, vmax if vmax is not None else np.nanmax(values))
    layer = PolyCollection(polygons, array=values, cmap=BLUES, norm=norm, linewidths=0)
    layer.set_edgecolor("face")
    layer.set_rasterized(True)
    ax.add_collection(layer)
    ax.autoscale_view()
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title)
    bar = ax.figure.colorbar(layer, ax=ax, shrink=0.55, pad=0.01, extend="max" if vmax else None)
    bar.set_label(label, color=MUTED)
    bar.outline.set_visible(False)
