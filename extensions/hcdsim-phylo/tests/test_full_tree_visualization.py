import random
import re

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib import color_sequences
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.colors import to_hex, to_rgba
from matplotlib.markers import MarkerStyle

from hcdsim_phylo.tree import full_tree_visualization as drawing
from hcdsim_phylo.tree.clone_tree import TreeNode, iter_nodes, update_depths
from hcdsim_phylo.tree.io import load_tree_from_newick


def _founder(name, clone_id):
    return TreeNode(name, id=clone_id, clone_id=clone_id)


def _local(name, node_id, clone_id, role="observed_cell"):
    return TreeNode(name, id=node_id, clone_id=clone_id, node_type=role)


def _attach(parent, *children):
    parent.children.extend(children)
    for child in children:
        child.parent = parent


@pytest.fixture
def lineage():
    root = _founder("normal", 90)
    singleton = _founder("normal_cell1", 2)
    special = _founder("é: 克隆 $A$\\, O'Brien=1", 17)
    ancestor = _local("tumor_ancestor1", 101, 17, "cell_ancestor")
    normal = _local("normal_ancestor1", 105, 90, "cell_ancestor")
    _attach(root, singleton, special, normal)
    _attach(singleton, _local("normal_cell1_cell1", 100, 2))
    _attach(special, ancestor)
    _attach(ancestor, *[_local(f"tumor_cell{i}", 102 + i, 17) for i in range(3)])
    _attach(normal, _local("normal_cell2", 106, 90), _local("normal_cell3", 107, 90))
    update_depths(root)
    return root


def _many_clones(count, *, chain=False):
    root = _founder("normal", 0)
    parent = root
    for i in range(1, count):
        founder = _founder(f"clone{i}", i)
        _attach(parent, founder)
        _attach(founder, _local(f"clone{i}_cell1", count + i, i))
        if chain:
            # Keep the founder's local leaf last when appending the next skeleton child.
            if parent is not root:
                parent.children.reverse()
            parent = founder
    _attach(root, _local("normal_cell1", count, 0))
    update_depths(root)
    return root


def _snapshot(root):
    return [
        (node, id(node.children), {**vars(node), "children": tuple(node.children)})
        for node in iter_nodes(root)
    ]


def _page_count(path):
    contents = path.read_bytes()
    assert contents.startswith(b"%PDF-") and contents.rstrip().endswith(b"%%EOF")
    return len(re.findall(rb"/Type\s*/Page\b", contents))


def test_colors_are_deterministic_for_sparse_ids_and_cycle_after_full_palette():
    root = _founder("normal", 710)
    founders = [root, *[_founder(f"arbitrary{i}", i * 6) for i in range(30)]]
    mapping = drawing._clone_colors(founders, root.id)
    assert mapping == drawing._clone_colors(list(reversed(founders)), root.id)
    assert mapping[root.id] == "#707070"
    assert [mapping[i * 6] for i in range(6)] == [
        "#0072b2", "#d55e00", "#009e73", "#cc79a7", "#e69f00", "#56b4e9",
    ]
    assert mapping[36] == to_hex(color_sequences["tab20b"][0])
    assert mapping[42] == to_hex(color_sequences["tab20"][2])
    assert len({mapping[i * 6] for i in range(24)}) == 24
    assert mapping[24 * 6] == mapping[0]
    assert mapping[29 * 6] == mapping[5 * 6]


def test_ordered_layout_and_every_edge_segment(lineage):
    nodes, positions, leaves = drawing._layout(lineage)
    assert leaves == 6
    assert [(n.clone_id, positions[n.id]) for n in nodes if not n.children] == [
        (2, (2, 0)), (17, (3, -1)), (17, (3, -2)), (17, (3, -3)),
        (90, (2, -4)), (90, (2, -5)),
    ]
    assert positions[90] == (0, -2.5)
    assert positions[2] == (1, 0)
    assert positions[17] == (1, -2)
    assert positions[101] == (2, -2)
    assert positions[105] == (1, -4.5)

    colors = drawing._clone_colors(drawing._validated_founders(lineage), lineage.id)
    connectors, edges = drawing._edge_segments(nodes, positions, colors, lineage.id)
    assert connectors == [((0, 0), (0, -4.5)), ((2, -1), (2, -3)), ((1, -4), (1, -5))]
    assert set(edges) == {"skeleton", "attachment", "lineage", "normal_lineage"}
    assert sum(map(len, edges.values())) == len(nodes) - 1
    assert edges["skeleton"] == [(((0, 0), (1, 0)), "#404040"), (((0, -2), (1, -2)), "#404040")]
    assert (((1, 0), (2, 0)), "#686868") in edges["attachment"]
    assert (((0, -4.5), (1, -4.5)), "#686868") in edges["attachment"]
    assert len(edges["attachment"]) == 3
    assert [color for _, color in edges["lineage"]] == [colors[17]] * 3
    assert [color for _, color in edges["normal_lineage"]] == ["#707070"] * 2


def test_layout_handles_a_deep_ordered_skeleton():
    root = _many_clones(1400, chain=True)
    founders = drawing._validated_founders(root)
    nodes, positions, leaves = drawing._layout(root)
    assert leaves == 1400 and len(nodes) == 2800
    assert positions[1399] == (1399, 0)
    assert positions[1400] == (1, -1399)
    colors = drawing._clone_colors(founders, root.id)
    _, edges = drawing._edge_segments(nodes, positions, colors, root.id)
    assert sum(map(len, edges.values())) == len(nodes) - 1


@pytest.mark.parametrize("mode", [None, "all", "clone", "none"])
def test_pdf_artists_labels_legends_and_read_only_inputs(lineage, mode, tmp_path, monkeypatch):
    original = drawing.PdfPages.savefig
    special = lineage.children[1].name
    figures = []

    def inspect(pdf, figure, **kwargs):
        figures.append(figure)
        ax, = figure.axes
        labels = ax.texts
        selected = {"normal", "normal_cell1", special}
        if mode == "all":
            selected = {node.name for node in iter_nodes(lineage)}
        elif mode == "none":
            selected = set()
        assert {item.get_text() for item in labels} == selected
        assert all(not text.get_parse_math() and not text.get_usetex() for text in labels)
        assert any(item.get_text().replace("\n", "") == f"[17] {special}" for item in figure.texts)
        assert all(not item.get_parse_math() for item in figure.texts if item.get_text().startswith("["))
        assert [len(legend.get_texts()) for legend in figure.legends] == [3, 5]

        nodes = [item for item in ax.collections if isinstance(item, PathCollection)]
        lines = [item for item in ax.collections if isinstance(item, LineCollection)]
        assert [len(item.get_offsets()) for item in nodes] == [3, 2, 6]
        for marker, collection in zip(("s", "o", "o"), nodes):
            shape = MarkerStyle(marker)
            np.testing.assert_array_equal(
                collection.get_paths()[0].vertices, shape.get_path().transformed(shape.get_transform()).vertices,
            )
        assert [item.get_sizes()[0] for item in nodes] == [48, 14, 9]
        np.testing.assert_allclose(nodes[0].get_facecolors()[0], to_rgba("#707070"))
        np.testing.assert_allclose(nodes[1].get_facecolors()[0], to_rgba("white"))
        np.testing.assert_allclose(nodes[1].get_edgecolors()[0], to_rgba("#d55e00"))
        np.testing.assert_allclose(nodes[2].get_facecolors()[0], to_rgba("#0072b2"))
        assert [len(item.get_segments()) for item in lines] == [3, 2, 3, 3, 2]
        assert [item.get_linestyles()[0][1] is not None for item in lines] == [False, False, True, False, False]
        assert lines[1].get_linewidths()[0] > lines[2].get_linewidths()[0] > lines[3].get_linewidths()[0]
        original(pdf, figure, **kwargs)

    monkeypatch.setattr(drawing.PdfPages, "savefig", inspect)
    clone_tree = load_tree_from_newick("(a,b)normal;")
    full_before, clone_before = _snapshot(lineage), _snapshot(clone_tree)
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    generator = np.random.default_rng(42)
    generator_state = generator.bit_generator.state
    figures_before = plt.get_fignums()
    path = tmp_path / "full.pdf"
    drawing.draw_full_tree_to_pdf(lineage, path, **({} if mode is None else {"label_mode": mode}))
    assert _page_count(path) == 1
    assert _snapshot(lineage) == full_before and _snapshot(clone_tree) == clone_before
    assert random.getstate() == python_rng
    current = np.random.get_state()
    np.testing.assert_array_equal(current[1], numpy_rng[1])
    assert current[0] == numpy_rng[0] and current[2:] == numpy_rng[2:]
    assert generator.bit_generator.state == generator_state
    assert plt.get_fignums() == figures_before
    assert all(not figure.axes and not figure.texts for figure in figures)
    saved = path.read_bytes()
    with pytest.raises(FileExistsError):
        drawing.draw_full_tree_to_pdf(lineage, path)
    assert path.read_bytes() == saved


@pytest.mark.parametrize("mode", ["all", "clone", "none"])
@pytest.mark.filterwarnings("error:Glyph .* missing from font")
def test_full_pdf_escapes_controls_in_node_labels_and_clone_legend(lineage, mode, tmp_path, monkeypatch):
    founder = lineage.children[1]
    observed = founder.children[0].children[0]
    founder.name = "é\r\nCRLF\rCR\nLF\tTAB"
    observed.name = "leaf\x1bESC"
    before = _snapshot(lineage)
    savefig = drawing.PdfPages.savefig

    def check_labels(pdf, figure, **kwargs):
        escaped_founder = r"é\r\nCRLF\rCR\nLF\tTAB"
        labels = {item.get_text().replace("\n", "") for item in figure.axes[0].texts}
        assert (escaped_founder in labels) == (mode != "none")
        assert (r"leaf\x1bESC" in labels) == (mode == "all")
        assert any(item.get_text().replace("\n", "") == f"[17] {escaped_founder}" for item in figure.texts)
        return savefig(pdf, figure, **kwargs)

    monkeypatch.setattr(drawing.PdfPages, "savefig", check_labels)
    path = tmp_path / "controls.pdf"
    drawing.draw_full_tree_to_pdf(lineage, path, label_mode=mode)
    assert _page_count(path) == 1
    assert _snapshot(lineage) == before


def test_clone_legend_wraps_and_paginates_every_entry(tmp_path, monkeypatch):
    root = _many_clones(140)
    long_name = "Long-name " * 20 + "é = O'Brien"
    root.children[0].name = long_name
    original = drawing.PdfPages.savefig
    page_texts = []
    figures = []

    def inspect(pdf, figure, **kwargs):
        page_texts.append([text.get_text() for text in figure.texts])
        figures.append(figure)
        original(pdf, figure, **kwargs)

    monkeypatch.setattr(drawing.PdfPages, "savefig", inspect)
    path = tmp_path / "pages.pdf"
    drawing.draw_full_tree_to_pdf(root, path, label_mode="none")
    assert _page_count(path) == len(page_texts) >= 3
    assert "Clone colors on the following page(s)" in page_texts[0]
    assert "Clone colors (some colors repeat)" in page_texts[1]
    entries = [label for page in page_texts[1:] for label in page if label.startswith("[")]
    assert [int(label[1:label.index("]")]) for label in entries] == list(range(140))
    assert entries[1].replace("\n", "") == f"[1] {long_name}"
    assert all(not figure.axes and not figure.texts for figure in figures)


@pytest.mark.parametrize("failure_page", [1, 2])
def test_save_failure_releases_figures_and_exclusive_handle(tmp_path, monkeypatch, failure_page):
    root = _many_clones(14)
    original = drawing.PdfPages.savefig
    figures = []

    def fail(pdf, figure, **kwargs):
        figures.append(figure)
        if len(figures) == failure_page:
            raise OSError("failed rendering page")
        original(pdf, figure, **kwargs)

    monkeypatch.setattr(drawing.PdfPages, "savefig", fail)
    last_figures = plt.get_fignums()
    path = tmp_path / "failure.pdf"
    with pytest.raises(OSError, match="failed rendering page"):
        drawing.draw_full_tree_to_pdf(root, path)
    path.rename(tmp_path / "released.pdf")
    assert len(figures) == failure_page
    assert all(not figure.axes and not figure.texts and not figure.artists for figure in figures)
    assert plt.get_fignums() == last_figures


@pytest.mark.parametrize(("fault", "message"), [
    ("root-name", "root must be a clone_founder named 'normal'"),
    ("root-role", "root must be a clone_founder"),
    ("non-observed-leaf", "Leaf .* must be an observed_cell"),
    ("observed-parent", "Observed cell .* cannot have children"),
    ("unknown-role", "Unknown node role"),
    ("founder-id", "must have clone_id equal to its ID"),
    ("missing-clone", "Invalid clone_id"),
    ("boolean-clone", "Invalid clone_id"),
    ("cross-clone", "Invalid roles or clone ownership on edge"),
    ("founder-under-local", "Invalid roles or clone ownership on edge"),
    ("depth", "Invalid parent or depth"),
])
def test_drawing_rejects_invalid_input(lineage, fault, message, tmp_path):
    singleton, special, normal = lineage.children
    leaf = singleton.children[0]
    if fault == "root-name":
        lineage.name = "root"
    elif fault == "root-role":
        lineage.node_type = "cell_ancestor"
    elif fault == "non-observed-leaf":
        leaf.node_type = "cell_ancestor"
    elif fault == "observed-parent":
        normal.node_type = "observed_cell"
    elif fault == "unknown-role":
        leaf.node_type = "other"
    elif fault == "founder-id":
        singleton.clone_id = special.id
    elif fault == "missing-clone":
        leaf.clone_id = None
    elif fault == "boolean-clone":
        leaf.clone_id = True
    elif fault == "cross-clone":
        leaf.clone_id = special.id
    elif fault == "founder-under-local":
        lineage.children.remove(special)
        _attach(normal, special)
        update_depths(lineage)
    elif fault == "depth":
        leaf.depth = 1
    path = tmp_path / "invalid.pdf"
    with pytest.raises(ValueError, match=message):
        drawing.draw_full_tree_to_pdf(lineage, path)
    assert not path.exists()


def test_direct_api_rejects_unknown_label_mode(lineage, tmp_path):
    path = tmp_path / "invalid.pdf"
    with pytest.raises(ValueError, match="Invalid full tree label mode"):
        drawing.draw_full_tree_to_pdf(lineage, path, label_mode="observed")
    assert not path.exists()


@pytest.mark.parametrize(("count", "areas"), [(50, (48, 14, 9)), (51, (42, 5, 3)),
                                              (1000, (42, 5, 3)), (1001, (32, 1.8, 1.0))])
def test_size_tiers(count, areas):
    style = drawing._styles(count)
    assert style.node_areas == areas
    assert 0 < style.connector_width < style.lineage_width < style.attachment_width < style.skeleton_width
