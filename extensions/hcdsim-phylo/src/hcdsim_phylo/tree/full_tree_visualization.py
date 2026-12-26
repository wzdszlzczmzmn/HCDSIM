"""Render an integrated cell tree as a rectangular, topology-only PDF."""

from collections import defaultdict
from dataclasses import dataclass
from math import ceil
from pathlib import Path
from textwrap import TextWrapper

from matplotlib import color_sequences
from matplotlib.axes import Axes
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.collections import LineCollection
from matplotlib.colors import to_hex
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from ..config.simulation import (
    DEFAULT_FULL_TREE_LABEL_MODE,
    FULL_TREE_LABEL_MODES,
    FullTreeLabelMode,
)
from .clone_tree import TreeNode, validate_tree
from .visualization import _fallback_font_families, _pdf_label, _style_literal_text

_NORMAL_COLOR = "#707070"
_SKELETON_COLOR = "#404040"
_ATTACHMENT_COLOR = "#686868"
_CONNECTOR_COLOR = "#a5a5a5"
_OUTLINE_COLOR = "#383838"
_BASE_COLORS = ("#0072b2", "#d55e00", "#009e73", "#cc79a7", "#e69f00", "#56b4e9")
_EXTRA_COLOR_INDICES = (2, 4, 6, 8, 10, 12, 16, 18, 1, 3, 5, 7, 9, 11, 13, 17, 19)
_ROLES = ("clone_founder", "cell_ancestor", "observed_cell")
_EDGE_TYPES = ("skeleton", "attachment", "lineage", "normal_lineage")
_ATTACHMENT_DASHES = (0, (3.0, 2.2))

_LEGEND_FONT_SIZE = 9
_LEGEND_ROW_HEIGHT = 0.17
_INLINE_LEGEND_LIMIT = 12
_INLINE_LEGEND_ROWS = 8

_Point = tuple[float, float]
_Segment = tuple[_Point, _Point]
_ColoredSegment = tuple[_Segment, str]
_LegendColumn = list[tuple[int, str, list[str]]]


@dataclass(frozen=True)
class _Styles:
    node_areas: tuple[float, float, float]
    node_borders: tuple[float, float, float]
    skeleton_width: float
    attachment_width: float
    lineage_width: float
    connector_width: float


def _styles(leaf_count: int) -> _Styles:
    if leaf_count <= 50:
        return _Styles((48, 14, 9), (0.55, 0.65, 0), 1.35, 0.80, 0.70, 0.50)
    if leaf_count <= 1000:
        return _Styles((42, 5, 3), (0.45, 0.40, 0), 1.20, 0.65, 0.45, 0.35)
    return _Styles((32, 1.8, 1.0), (0.40, 0.25, 0), 1.05, 0.55, 0.30, 0.25)


def _validated_founders(root: TreeNode) -> list[TreeNode]:
    nodes = validate_tree(root)
    if root.name != "normal" or root.node_type != "clone_founder":
        raise ValueError("Full tree root must be a clone_founder named 'normal'")

    founders = []
    for node in nodes:
        if not isinstance(node.name, str) or type(node.id) is not int or node.id < 0:
            raise ValueError(f"Invalid name or ID for node {node.name!r}")
        if node.node_type not in _ROLES:
            raise ValueError(f"Unknown node role {node.node_type!r} on {node.name!r}")
        if node.node_type == "observed_cell" and node.children:
            raise ValueError(f"Observed cell {node.name!r} cannot have children")
        if not node.children and node.node_type != "observed_cell":
            raise ValueError(f"Leaf {node.name!r} must be an observed_cell")
        if node.node_type == "clone_founder":
            if type(node.clone_id) is not int or node.clone_id != node.id:
                raise ValueError(f"Clone founder {node.name!r} must have clone_id equal to its ID")
            founders.append(node)

    founder_ids = {node.id for node in founders}
    for node in nodes:
        if type(node.clone_id) is not int or node.clone_id not in founder_ids:
            raise ValueError(f"Invalid clone_id {node.clone_id!r} for node {node.name!r}")
    return [root, *sorted((node for node in founders if node is not root), key=lambda node: node.id)]


def _clone_colors(founders: list[TreeNode], normal_id: int) -> dict[int, str]:
    return _clone_colors_for_ids([node.id for node in founders], normal_id)


def _clone_colors_for_ids(clone_ids: list[int], normal_id: int) -> dict[int, str]:
    tab20 = color_sequences["tab20"]
    indigo = to_hex(color_sequences["tab20b"][0])
    palette = (*_BASE_COLORS, indigo, *(to_hex(tab20[index]) for index in _EXTRA_COLOR_INDICES))
    tumor_ids = sorted(clone_id for clone_id in clone_ids if clone_id != normal_id)
    return {
        normal_id: _NORMAL_COLOR,
        **{clone_id: palette[index % len(palette)] for index, clone_id in enumerate(tumor_ids)},
    }


def _layout(root: TreeNode) -> tuple[list[TreeNode], dict[int, _Point], int]:
    nodes = []
    stack = [root]
    positions = {}
    leaf_count = 0
    while stack:
        node = stack.pop()
        nodes.append(node)
        if node.children:
            stack.extend(reversed(node.children))
        else:
            positions[node.id] = (node.depth, -leaf_count)
            leaf_count += 1

    spans = {}
    for node in reversed(nodes):
        if node.children:
            top = spans[node.children[0].id][0]
            bottom = spans[node.children[-1].id][1]
            positions[node.id] = (node.depth, (top + bottom) / 2)
            spans[node.id] = (top, bottom)
        else:
            y = positions[node.id][1]
            spans[node.id] = (y, y)
    return nodes, positions, leaf_count


def _edge_type(parent: TreeNode, child: TreeNode, normal_id: int) -> str:
    if parent.node_type == child.node_type == "clone_founder" and parent.clone_id != child.clone_id:
        return "skeleton"
    if child.node_type in ("cell_ancestor", "observed_cell") and parent.clone_id == child.clone_id:
        if parent.node_type == "clone_founder":
            return "attachment"
        if parent.node_type == "cell_ancestor":
            return "normal_lineage" if child.clone_id == normal_id else "lineage"
    raise ValueError(f"Invalid roles or clone ownership on edge {parent.name!r} -> {child.name!r}")


def _edge_segments(
    nodes: list[TreeNode], positions: dict[int, _Point], colors: dict[int, str], normal_id: int,
) -> tuple[list[_Segment], dict[str, list[_ColoredSegment]]]:
    connectors = []
    edges = defaultdict(list)
    for parent in nodes:
        if not parent.children:
            continue
        x = positions[parent.id][0]
        top = positions[parent.children[0].id][1]
        bottom = positions[parent.children[-1].id][1]
        if top != bottom:
            connectors.append(((x, top), (x, bottom)))
        for child in parent.children:
            child_x, child_y = positions[child.id]
            kind = _edge_type(parent, child, normal_id)
            if kind == "skeleton":
                color = _SKELETON_COLOR
            elif kind == "attachment":
                color = _ATTACHMENT_COLOR
            else:
                color = colors[child.clone_id]
            edges[kind].append((((x, child_y), (child_x, child_y)), color))
    return connectors, edges


def _draw_edges(
    ax: Axes, connectors: list[_Segment], edges: dict[str, list[_ColoredSegment]], styles: _Styles,
) -> None:
    if connectors:
        ax.add_collection(LineCollection(
            connectors, colors=_CONNECTOR_COLOR, linewidths=styles.connector_width, zorder=1,
        ), autolim=False)
    widths = (styles.skeleton_width, styles.attachment_width, styles.lineage_width, styles.lineage_width)
    for kind, width in zip(_EDGE_TYPES, widths):
        if not edges.get(kind):
            continue
        segments, colors = zip(*edges[kind])
        ax.add_collection(LineCollection(
            segments, colors=colors, linewidths=width,
            linestyles=_ATTACHMENT_DASHES if kind == "attachment" else "solid", zorder=2,
        ), autolim=False)


def _draw_nodes(
    ax: Axes, nodes: list[TreeNode], positions: dict[int, _Point], colors: dict[int, str], styles: _Styles,
) -> None:
    groups = defaultdict(list)
    for node in nodes:
        groups[node.node_type].append(node)
    for role, area, border in zip(_ROLES, styles.node_areas, styles.node_borders):
        group = groups[role]
        if not group:
            continue
        xs, ys = zip(*(positions[node.id] for node in group))
        colors_by_node = [colors[node.clone_id] for node in group]
        marker, fill, outline, zorder = {
            "clone_founder": ("s", colors_by_node, _OUTLINE_COLOR, 5),
            "cell_ancestor": ("o", "white", colors_by_node, 3),
            "observed_cell": ("o", colors_by_node, "none", 4),
        }[role]
        ax.scatter(
            xs, ys, s=area, marker=marker, facecolors=fill, edgecolors=outline,
            linewidths=border, clip_on=False, zorder=zorder,
        )


def _wrapped_lines(text: str, columns: int) -> list[str]:
    # Conservative character widths leave room for full-width CJK glyphs.
    wrapper = TextWrapper(width=columns, replace_whitespace=False, drop_whitespace=False,
                          expand_tabs=False, break_on_hyphens=False)
    return [part for line in text.split("\n") for part in (wrapper.wrap(line) or [""])]


def _draw_labels(
    ax: Axes, nodes: list[TreeNode], positions: dict[int, _Point], fallback_fonts: list[str],
) -> None:
    styles = {
        "clone_founder": ((5, 4), "left", "bottom", 8, 22, 6),
        "cell_ancestor": ((-4, -3), "right", "top", 7, 30, 5.5),
        "observed_cell": ((4, 0), "left", "center", 7, 27, 5.5),
    }
    for node in nodes:
        offset, ha, va, size, columns, zorder = styles[node.node_type]
        lines = _wrapped_lines(_pdf_label(node.name), columns)
        artist = ax.annotate(
            "\n".join(lines), positions[node.id], xytext=offset, textcoords="offset points",
            ha=ha, va=va, fontsize=size, color="#222222", annotation_clip=False, zorder=zorder,
        )
        _style_literal_text(artist, fallback_fonts)


def _legend_columns(
    founders: list[TreeNode], colors: dict[int, str], column_width: float, rows: int,
) -> list[_LegendColumn]:
    # Width in inches minus the color swatch and horizontal padding.
    characters = max(1, int((72 * column_width - 24) / (_LEGEND_FONT_SIZE * 1.05)))
    columns: list[_LegendColumn] = [[]]
    row = 0
    for founder in founders:
        lines = _wrapped_lines(f"[{founder.id}] {_pdf_label(founder.name)}", characters)
        if row and row + min(len(lines), rows) > rows:
            columns.append([])
            row = 0
        for start in range(0, len(lines), rows):
            if start:
                columns.append([])
                row = 0
            chunk = lines[start:start + rows]
            columns[-1].append((row, colors[founder.id], chunk))
            row += len(chunk) + 1
    return columns


def _draw_clone_legend(
    figure: Figure, columns: list[_LegendColumn], column_width: float,
    top: float, fallback_fonts: list[str], title: str,
) -> None:
    width, height = figure.get_size_inches()
    figure.text(0.35 / width, top / height, title, fontsize=10, weight="bold", va="top")
    for index, column in enumerate(columns):
        x = (0.35 + index * column_width) / width
        for row, color, lines in column:
            y = (top - 0.28 - row * _LEGEND_ROW_HEIGHT) / height
            figure.add_artist(Line2D(
                [x + 0.055 / width], [y - 0.065 / height], transform=figure.transFigure,
                marker="s", color=color, linestyle="none", markersize=6,
            ))
            artist = figure.text(
                x + 0.18 / width, y, "\n".join(lines),
                fontsize=_LEGEND_FONT_SIZE, va="top", linespacing=1.3,
            )
            _style_literal_text(artist, fallback_fonts)


def _draw_style_key(figure: Figure, bottom: float, styles: _Styles, tumor_color: str) -> None:
    width, height = figure.get_size_inches()
    role_keys = [
        Line2D([], [], marker="s", linestyle="none", color=_SKELETON_COLOR,
               markersize=6, label="Clone founder"),
        Line2D([], [], marker="o", linestyle="none", markerfacecolor="white",
               color=_SKELETON_COLOR, markersize=4.5, label="Cell ancestor"),
        Line2D([], [], marker="o", linestyle="none", color=_SKELETON_COLOR,
               markersize=3.5, label="Observed cell"),
    ]
    edge_keys = [
        Line2D([], [], color=_SKELETON_COLOR, lw=styles.skeleton_width, label="Clone skeleton"),
        Line2D([], [], color=_ATTACHMENT_COLOR, lw=styles.attachment_width,
               linestyle=_ATTACHMENT_DASHES, label="Structural attachment"),
        Line2D([], [], color=tumor_color, lw=styles.lineage_width, label="Tumor lineage (clone color)"),
        Line2D([], [], color=_NORMAL_COLOR, lw=styles.lineage_width, label="Normal lineage"),
        Line2D([], [], color=_CONNECTOR_COLOR, lw=styles.connector_width, label="Shared connector"),
    ]
    for keys, y in ((role_keys, bottom + 0.53), (edge_keys, bottom + 0.27)):
        figure.legend(
            handles=keys, loc="upper left", bbox_to_anchor=(0.35 / width, y / height),
            ncol=len(keys), frameon=False, fontsize=8, borderaxespad=0, columnspacing=1.25,
        )


def _write_legend_pages(
    pdf: PdfPages, founders: list[TreeNode], colors: dict[int, str],
    fallback_fonts: list[str], title: str,
) -> None:
    width, height = 11, 8.5
    count = 3
    column_width = (width - 0.7) / count
    rows = min(int((height - 1.0) / _LEGEND_ROW_HEIGHT), max(8, 2 * ceil(len(founders) / count)))
    columns = _legend_columns(founders, colors, column_width, rows)
    for start in range(0, len(columns), count):
        figure = Figure(figsize=(width, height), facecolor="white")
        try:
            page_title = title if not start else f"{title} (continued)"
            _draw_clone_legend(
                figure, columns[start:start + count], column_width, height - 0.35, fallback_fonts, page_title,
            )
            pdf.savefig(figure, bbox_inches=figure.bbox_inches)
        finally:
            figure.clear()


def _write_tree_page(
    figure: Figure, pdf: PdfPages, nodes: list[TreeNode], positions: dict[int, _Point],
    connectors: list[_Segment], edges: dict[str, list[_ColoredSegment]],
    founders: list[TreeNode], colors: dict[int, str], leaf_count: int, depth: int,
    label_mode: FullTreeLabelMode, fallback_fonts: list[str],
) -> None:
    width, height = figure.get_size_inches()
    column_width = (width - 0.7) / 3
    title = "Clone colors (some colors repeat)" if len(set(colors.values())) < len(colors) else "Clone colors"
    columns = []
    if len(founders) <= _INLINE_LEGEND_LIMIT:
        compact_rows = max(3, 2 * ceil(len(founders) / 3))
        proposed = _legend_columns(founders, colors, column_width, compact_rows)
        if len(proposed) > 3 and compact_rows < _INLINE_LEGEND_ROWS:
            proposed = _legend_columns(founders, colors, column_width, _INLINE_LEGEND_ROWS)
        if len(proposed) <= 3:
            columns = proposed

    if columns:
        rows = max(row + len(lines) for column in columns for row, _, lines in column)
        legend_top = 0.51 + rows * _LEGEND_ROW_HEIGHT
        _draw_clone_legend(figure, columns, column_width, legend_top, fallback_fonts, title)
    else:
        figure.text(0.35 / width, 0.25 / height, "Clone colors on the following page(s)", fontsize=9)
        legend_top = 0.36

    styles = _styles(leaf_count)
    _draw_style_key(figure, legend_top + 0.06, styles, colors[founders[1].id] if len(founders) > 1 else _BASE_COLORS[0])
    figure.text(0.35 / width, 1 - 0.23 / height, "Full cell tree", fontsize=13, weight="bold", va="top")
    figure.text(0.35 / width, 1 - 0.49 / height, "Horizontal steps show topology only", fontsize=8, va="top")

    bottom = legend_top + 0.78
    left = 0.45
    right = 2.55 if label_mode != "none" else 0.45
    top = 0.88
    ax = figure.add_axes((left / width, bottom / height, (width - left - right) / width,
                          (height - top - bottom) / height))
    ax.set_axis_off()
    ax.set_xlim(-0.12, depth + 0.12)
    ax.set_ylim(0.42 - leaf_count, 0.42)
    _draw_edges(ax, connectors, edges, styles)
    _draw_nodes(ax, nodes, positions, colors, styles)
    if label_mode != "none":
        _draw_labels(ax, nodes if label_mode == "all" else founders, positions, fallback_fonts)
    pdf.savefig(figure, bbox_inches=figure.bbox_inches)
    if not columns:
        _write_legend_pages(pdf, founders, colors, fallback_fonts, title)


def draw_full_tree_to_pdf(
    root: TreeNode, path: Path, *, label_mode: FullTreeLabelMode = DEFAULT_FULL_TREE_LABEL_MODE,
) -> None:
    """Draw an integrated tree and its keys as a vector PDF at a new path.

    The node labels are independent of the legend. Coordinates use only
    topology depth and ordered leaves. The input tree is read-only.
    """
    if label_mode not in FULL_TREE_LABEL_MODES:
        raise ValueError(f"Invalid full tree label mode {label_mode!r}. Expected all, clone, or none.")
    founders = _validated_founders(root)
    colors = _clone_colors(founders, root.id)
    nodes, positions, leaf_count = _layout(root)
    connectors, edges = _edge_segments(nodes, positions, colors, root.id)
    depth = max(node.depth for node in nodes)
    width = min(28, max(10, 8 + 0.30 * depth))
    height = min(28, max(7, 3.5 + 0.10 * leaf_count))
    fallback_fonts = _fallback_font_families(node.name for node in (nodes if label_mode == "all" else founders))
    with path.open("xb") as handle, PdfPages(handle) as pdf:
        figure = Figure(figsize=(width, height), facecolor="white")
        try:
            _write_tree_page(
                figure, pdf, nodes, positions, connectors, edges,
                founders, colors, leaf_count, depth, label_mode, fallback_fonts,
            )
        finally:
            figure.clear()
