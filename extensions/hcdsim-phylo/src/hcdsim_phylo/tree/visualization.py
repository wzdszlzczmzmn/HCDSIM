"""Adapted from HCDSIM src/hcdsim/beta_splitting_model_tree.py:106–163.

Source revision: c0925e771d9075837b9521670b132e61d63071aa.
See LICENSE for the original copyright and permission notice.
"""

from collections import deque
from collections.abc import Iterable
from pathlib import Path

import networkx as nx
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import FigureCanvasPdf
from matplotlib.figure import Figure
from matplotlib.text import Text

from .clone_tree import TreeNode, iter_nodes

# Keep renderer-inserted line breaks separate from control characters in names.
_PDF_CONTROL_ESCAPES = {
    code: f"\\x{code:02x}" for code in (*range(0x20), *range(0x7F, 0xA0))
}
_PDF_CONTROL_ESCAPES.update(str.maketrans({"\t": r"\t", "\n": r"\n", "\r": r"\r"}))


def _pdf_label(name: str) -> str:
    """Escape control characters in a name for display in a PDF."""
    return name.translate(_PDF_CONTROL_ESCAPES)


def _fallback_font_families(labels: Iterable[str]) -> list[str]:
    if all(label.isascii() for label in labels):
        return []
    available = set(font_manager.get_font_names())
    return [
        family for family in (
            "Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "WenQuanYi Zen Hei",
        )
        if family in available
    ]


def _style_literal_text(artist: Text, fallback_families: list[str]) -> None:
    artist.set_parse_math(False)
    artist.set_usetex(False)
    if fallback_families and not artist.get_text().isascii():
        artist.set_fontfamily(artist.get_fontfamily() + fallback_families)


def draw_tree(root: TreeNode) -> dict[str, tuple[float, float]]:
    """Position each node in a fraction of its parent's span, by depth."""
    positions = {}
    queue = deque([(root, 0.5, 0, 2.0)])
    while queue:
        node, x, level, width = queue.popleft()
        positions[node.name] = (x, 1 - level * 0.2)
        if node.children:
            dx = width / len(node.children)
            start_x = x - width / 2 + dx / 2
            for index, child in enumerate(node.children):
                queue.append((child, start_x + index * dx, level + 1, dx))
    return positions


def draw_tree_to_pdf(root: TreeNode, path: Path, *, show_cell_counts: bool = True) -> None:
    """Draw node names with optional cell counts using the original layout."""
    graph = nx.DiGraph()
    labels = {}
    for node in iter_nodes(root):
        graph.add_node(node.name)
        label = _pdf_label(node.name)
        labels[node.name] = f"{label}\n({node.cell_no} cells)" if show_cell_counts else label
        graph.add_edges_from((node.name, child.name) for child in node.children)

    positions = draw_tree(root)
    figure = Figure(figsize=(20, 10))
    FigureCanvasPdf(figure)
    try:
        ax = figure.add_subplot()
        nx.draw_networkx_edges(graph, positions, arrows=False, ax=ax)
        nx.draw_networkx_nodes(graph, positions, node_size=700, node_color="skyblue", ax=ax)
        artists = nx.draw_networkx_labels(
            graph, positions, labels=labels, font_size=8, font_color="black", ax=ax
        )
        fallback_families = _fallback_font_families(labels)
        for artist in artists.values():
            _style_literal_text(artist, fallback_families)

        with path.open("xb") as handle:
            figure.savefig(handle, format="pdf", dpi=300, bbox_inches="tight")
    finally:
        figure.clear()
