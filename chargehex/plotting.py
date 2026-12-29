"""Shared chart style and hexagon maps for the notebooks."""

from __future__ import annotations

from collections.abc import Sequence

import h3
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize, PowerNorm
from matplotlib.patches import Patch
from pyproj import Transformer

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"  # colour-blind safe as a set
GREY, INK, MUTED, GRID = "#b5b5b5", "#191919", "#666666", "#e7e7e7"
# One colour per map layer, from light (little) to dark (much).
_RAMPS = {
    "residents": ["#f3eefc", "#d3c1f5", "#a988ea", "#7c4dd6", "#5a2bae", "#34136e"],  # violet
    "chargers": ["#fdf0e7", "#fccba8", "#f99d66", "#f47230", "#c04a0f", "#742803"],  # orange
    "built_up": ["#e5f6f1", "#a3e4d1", "#4fcdad", "#00b894", "#007d66", "#00483b"],  # aqua
    # Yellow to indigo, the same colours as on the web map (static/app.js).
    "forecast": ["#fdf5bf", "#cbe99c", "#82d39f", "#2fb4b4", "#1b82c4", "#2c4fa8", "#2d1b69"],
}
LAYERS = {
    name: LinearSegmentedColormap.from_list(f"chargehex_{name}", ramp)
    for name, ramp in _RAMPS.items()
}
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


def _draw_hexagons(ax, polygons, title: str, **style) -> PolyCollection:
    layer = PolyCollection(polygons, linewidths=0, **style)
    layer.set_edgecolor("face")
    layer.set_rasterized(True)
    ax.add_collection(layer)
    ax.margins(0.01)
    ax.autoscale_view()
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title)
    return layer


def hex_map(
    ax,
    polygons,
    values,
    title: str,
    label: str,
    vmax: float,
    layer: str = "forecast",
    sqrt_ticks: Sequence[float] | None = None,
) -> None:
    """Choropleth of hexagons with a colour bar. `layer` picks the colour from LAYERS.

    Giving `sqrt_ticks` switches to a square-root colour scale with these ticks. It keeps small
    values visible where a few hexagons are far above the rest.
    """
    norm = Normalize(0, vmax) if sqrt_ticks is None else PowerNorm(0.5, 0, vmax)
    values = np.asarray(values, dtype=float)
    drawn = _draw_hexagons(ax, polygons, title, array=values, cmap=LAYERS[layer], norm=norm)
    bar = ax.figure.colorbar(
        drawn, ax=ax, shrink=0.55, pad=0.01, extend="max", ticks=sqrt_ticks, format="{x:,g}"
    )
    bar.set_label(label if sqrt_ticks is None else f"{label} (square-root scale)", color=MUTED)
    bar.outline.set_visible(False)


def hex_flags(ax, polygons, flags, title: str, yes: str, no: str, layer: str) -> None:
    """Map of a yes/no value, with a legend instead of a colour bar."""
    colours = {no: LAYERS[layer](0.0), yes: LAYERS[layer](0.75)}
    faces = np.where(np.asarray(flags, dtype=bool)[:, None], colours[yes], colours[no])
    _draw_hexagons(ax, polygons, title, facecolors=faces)
    ax.legend(
        handles=[Patch(color=colours[name], label=name) for name in (yes, no)],
        loc="center left",
        bbox_to_anchor=(1.0, 0.5),
    )
