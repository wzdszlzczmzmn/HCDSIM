import pytest
from matplotlib.figure import Figure

from hcdsim_phylo.tree import visualization
from hcdsim_phylo.tree.io import load_tree_from_newick


def test_layout_follows_original_topology_geometry():
    root = load_tree_from_newick("((tip:10)unary:1,leaf:0)normal;")
    assert visualization.draw_tree(root) == {
        "normal": (0.5, 1.0), "unary": (0.0, 0.8), "leaf": (1.0, 0.8), "tip": (0.0, 0.6),
    }


def test_pdf_contains_all_labels_and_releases_figure_on_error(tmp_path, monkeypatch):
    root = load_tree_from_newick("((克隆)unary,leaf,x)normal;")
    root.cell_no = 6
    root.children[0].cell_no = 2
    draw_labels = visualization.nx.draw_networkx_labels
    captured = {}

    def inspect_labels(graph, positions, *, labels, **kwargs):
        captured["labels"] = labels
        captured["edges"] = set(graph.edges())
        return draw_labels(graph, positions, labels=labels, **kwargs)

    def fail_save(figure, *args, **kwargs):
        captured["figure"] = figure
        captured["fonts"] = {
            label.get_text().splitlines()[0]: label.get_fontfamily()
            for label in figure.axes[0].texts
        }
        raise OSError("test PDF save failure")

    monkeypatch.setattr(visualization.nx, "draw_networkx_labels", inspect_labels)
    monkeypatch.setattr(visualization.font_manager, "get_font_names", lambda: ["Microsoft YaHei"])
    monkeypatch.setattr(Figure, "savefig", fail_save)
    pdf = tmp_path / "tree.pdf"
    with pytest.raises(OSError, match="test PDF save failure"):
        visualization.draw_tree_to_pdf(root, pdf)

    assert captured["labels"] == {
        "normal": "normal\n(6 cells)", "unary": "unary\n(2 cells)",
        "克隆": "克隆\n(0 cells)", "leaf": "leaf\n(0 cells)", "x": "x\n(0 cells)",
    }
    assert captured["edges"] == {
        ("normal", "unary"), ("unary", "克隆"), ("normal", "leaf"), ("normal", "x"),
    }
    assert captured["fonts"]["克隆"] == [*captured["fonts"]["normal"], "Microsoft YaHei"]
    assert captured["figure"].axes == []
    pdf.rename(tmp_path / "released.pdf")


@pytest.mark.filterwarnings("error:Glyph .* missing from font")
def test_clone_pdf_escapes_name_controls_and_preserves_count_break(tmp_path, monkeypatch):
    name = "é\r\nCRLF\rCR\nLF\tTAB\x1bESC\x7fDEL\x85NEL"
    root = load_tree_from_newick(f"('{name}',ordinary)normal;")
    savefig = Figure.savefig

    def check_labels(figure, *args, **kwargs):
        assert {item.get_text() for item in figure.axes[0].texts} == {
            r"é\r\nCRLF\rCR\nLF\tTAB\x1bESC\x7fDEL\x85NEL" + "\n(0 cells)",
            "normal\n(0 cells)",
            "ordinary\n(0 cells)",
        }
        return savefig(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", check_labels)
    pdf = tmp_path / "controls.pdf"
    visualization.draw_tree_to_pdf(root, pdf)

    contents = pdf.read_bytes()
    assert contents.startswith(b"%PDF-") and contents.rstrip().endswith(b"%%EOF")
    assert root.children[0].name == name
