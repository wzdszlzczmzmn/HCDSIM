import csv
import hashlib
import json
import random
import subprocess
import sys

import matplotlib as mpl
import numpy as np
import pytest
from matplotlib import image, pyplot
from matplotlib.colors import to_hex
from matplotlib.figure import Figure

from hcdsim_phylo import cell_cna_visualization as plot
from hcdsim_phylo.cell_cna_input import _load_plot_data
from hcdsim_phylo.config import CellCNAPlotConfig
from hcdsim_phylo.tree.clone_tree import TreeNode
from hcdsim_phylo.tree.full_tree_visualization import _clone_colors

CLONE_A = "tumor A, O'Brien é\r\nline"
CELL_A1 = "A1, é\r\nleaf"
DFS = ("n2", "n1", "A3", CELL_A1, "A2", "B1")
MATRIX = ("n1", "n2", "A2", CELL_A1, "A3", "B1")
NODE_IDS = (109, 45, 77, 12, 40, 2)
COLUMNS = ("A2", "B1", "n1", CELL_A1, "n2", "A3")
MATERNAL = np.array([[1, 1, 1, 1], [1, 1, 1, 1], [0, 1, 3, 0], [2, 0, 4, 10], [2, 1, 0, 0], [3, 1, 2, 1]])
PATERNAL = np.array([[1, 1, 1, 1], [1, 1, 1, 1], [2, 1, 1, 0], [0, 1, 2, 2], [2, 0, 2, 11], [1, 1, 0, 3]])


def _write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle).writerows(rows)


def _rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.reader(handle))


def _quote(value):
    return "'" + value.replace("'", "''") + "'"


def _hashes(root):
    return {file.relative_to(root): hashlib.sha256(file.read_bytes()).hexdigest()
            for file in root.rglob("*") if file.is_file() and "visualization" not in file.parts}


@pytest.fixture
def run(tmp_path):
    root = tmp_path / "moved"
    for directory in ("profile", "tree", "genome"):
        (root / directory).mkdir(parents=True)
    (root / "config.json").write_text(json.dumps({
        "genome": {"ref_genome": str(tmp_path / "absent.fa")},
        "output": {"outdir": str(tmp_path / "old-run")},
        "cna_state": {"max_cna_value": 12},
    }), encoding="utf-8")
    (root / "metadata.json").write_text('{"unrelated": true}', encoding="utf-8")
    _write(root / "tree/clone_nodes.csv", [
        ["node", "parent", "depth", "cell_no", "edge_length"],
        ["normal", "", 0, 2, ""],
        [CLONE_A, "normal", 1, 3, ""],
        ["B", CLONE_A, 2, 1, ""],
    ])
    roles = {
        "normal": (90, "", "clone_founder", 90, "normal", 0, 2),
        CLONE_A: (19, 90, "clone_founder", 19, CLONE_A, 1, 3),
        "B": (5, 19, "clone_founder", 5, "B", 2, 1),
        "normal-local": (110, 90, "cell_ancestor", 90, "normal", 1, 0),
        "A-local": (111, 19, "cell_ancestor", 19, CLONE_A, 2, 0),
        "n2": (109, 110, "observed_cell", 90, "normal", 2, 0),
        "n1": (45, 110, "observed_cell", 90, "normal", 2, 0),
        "A3": (77, 111, "observed_cell", 19, CLONE_A, 3, 0),
        CELL_A1: (12, 111, "observed_cell", 19, CLONE_A, 3, 0),
        "A2": (40, 111, "observed_cell", 19, CLONE_A, 3, 0),
        "B1": (2, 5, "observed_cell", 5, "B", 3, 0),
    }
    _write(root / "tree/full_tree_nodes.csv", [
        ["node_id", "node_name", "parent_id", "node_type", "clone_id", "clone_name",
         "depth", "cell_no", "interval_start", "interval_end", "edge_length"],
        *([values[0], name, *values[1:], 0, 1, ""] for name, values in sorted(roles.items(), key=lambda x: x[1][0])),
    ])
    _write(root / "tree/observed_cells.csv", [
        ["cell_id", "cell_name", "clone_id", "clone_name"],
        *([roles[name][0], name, *roles[name][3:5]] for name in sorted(DFS, key=lambda name: roles[name][0])),
    ])
    (root / "tree/full_tree.newick").write_bytes(
        f"(((B1)B,(A3,{_quote(CELL_A1)},A2)A-local){_quote(CLONE_A)},(n2,n1)normal-local)normal;".encode()
    )
    coords = [("chr2", 1, 3), ("chr2", 4, 5), ("chr10", 1, 3), ("chr17", 1, 2)]
    _write(root / "genome/bins.csv", [
        ["bin_id", "chromosome", "start", "end", "arm", "reference_heterozygous"],
        *([index, *coordinate, "q", 1] for index, coordinate in enumerate(coords)),
    ])
    _write(root / "profile/cell_cna_profile.csv", [
        ["Chromosome", "Start", "End", *COLUMNS],
        *([*coordinate, *(f"{MATERNAL[DFS.index(name), i]}|{PATERNAL[DFS.index(name), i]}" for name in COLUMNS)]
          for i, coordinate in enumerate(coords)),
    ])
    return root


def _config(run, **kwargs):
    return CellCNAPlotConfig(input_dir=run, **kwargs)


@pytest.mark.parametrize("mode", ["tree", "matrix"])
def test_data_order_and_chromosome_selection(run, mode, caplog):
    data = _load_plot_data(run, _config(run, cell_order=mode, chromosomes=["chr17", "chr2"]))
    order = DFS if mode == "tree" else MATRIX
    perm = [DFS.index(name) for name in order]
    assert tuple(cell.name for cell in data.cells) == order
    assert tuple(cell.id for cell in data.cells) == tuple(NODE_IDS[index] for index in perm)
    assert [(group.id, group.name, group.start, group.stop) for group in data.clones] == [
        (90, "normal", 0, 2), (19, CLONE_A, 2, 5), (5, "B", 5, 6),
    ]
    assert [(span.name, span.start, span.stop) for span in data.chromosomes] == [("chr2", 0, 2), ("chr17", 2, 3)]
    np.testing.assert_array_equal(data.maternal, MATERNAL[np.ix_(perm, [0, 1, 3])])
    np.testing.assert_array_equal(data.paternal, PATERNAL[np.ix_(perm, [0, 1, 3])])
    assert data.total_bins == 4 and data.selected_bins == 3 and data.total is None
    assert "matching by name" in caplog.text


@pytest.mark.parametrize(("max_cn", "value", "expected_dtype"), [
    (12, "10|2", np.uint8), (256, "255|1", np.uint16), (65536, "65535|1", np.int32),
    (2147483647, "2147483646|1", np.int32),
])
def test_total_integer_range_and_matrix_mode_independent_of_tree(run, max_cn, value, expected_dtype):
    (run / "config.json").write_text(json.dumps({"cna_state": {"max_cna_value": max_cn}}), encoding="utf-8")
    (run / "tree/full_tree.newick").unlink()
    (run / "tree/full_tree_nodes.csv").unlink()
    path = run / "profile/cell_cna_profile.csv"
    original = _rows(path)
    original[4][3 + COLUMNS.index(CELL_A1)] = value
    _write(path, original)
    data = _load_plot_data(run, _config(run, cell_order="matrix", mode="total"))
    expected = (MATERNAL + PATERNAL).astype(np.int64)[[DFS.index(name) for name in MATRIX]]
    expected[MATRIX.index(CELL_A1), 3] = max_cn
    np.testing.assert_array_equal(data.total, expected)
    assert data.total.dtype == expected_dtype and data.maternal is data.paternal is None


@pytest.mark.parametrize(("relative", "row", "column", "value", "expected"), [
    ("profile/cell_cna_profile.csv", 0, 3, "B1", "duplicate HSCN"),
    ("profile/cell_cna_profile.csv", 0, 3, "alien", "missing=.*extra="),
    ("profile/cell_cna_profile.csv", 1, 1, "2", "coordinate"),
    ("profile/cell_cna_profile.csv", 4, 3, "1|2|0", "invalid HSCN"),
    ("profile/cell_cna_profile.csv", 4, 3, "-1|0", "invalid HSCN"),
    ("profile/cell_cna_profile.csv", 4, 3, "1.0|0", "invalid HSCN"),
    ("profile/cell_cna_profile.csv", 4, 3, "|0", "invalid HSCN"),
    ("profile/cell_cna_profile.csv", 4, 3, "12|1", "exceeds configured"),
    ("profile/cell_cna_profile.csv", 4, 3, "4294967296|0", "exceeds configured"),
    ("profile/cell_cna_profile.csv", 4, 5, "0|2", "normal cells"),
    ("tree/observed_cells.csv", 2, 0, "2", "duplicate observed"),
    ("tree/observed_cells.csv", 2, 3, "unknown", "unknown clone"),
    ("tree/observed_cells.csv", 2, 2, "90", "inconsistent clone ID"),
    ("tree/clone_nodes.csv", 1, 3, "3", "expected 3"),
    ("tree/clone_nodes.csv", 3, 1, "B", "earlier parent"),
    ("tree/full_tree_nodes.csv", 1, 2, "90", "parent ID"),
    ("tree/full_tree_nodes.csv", 1, 3, "cell_ancestor", "needs at least two"),
    ("genome/bins.csv", 2, 0, "0", "bin_id"),
    ("genome/bins.csv", 2, 2, "5", "non-contiguous"),
    ("genome/bins.csv", 4, 1, "chr2", "multiple blocks"),
])
def test_invalid_records_are_rejected_before_writing(run, relative, row, column, value, expected):
    path = run / relative
    rows = _rows(path)
    rows[row][column] = value
    _write(path, rows)
    source = _hashes(run)
    with pytest.raises(ValueError, match=expected):
        plot.plot_cell_cna(_config(run, chromosomes=["chr2"]))
    assert _hashes(run) == source
    assert not (run / "visualization").exists()


@pytest.mark.parametrize(("relative", "change", "sound"), [
    ("profile/cell_cna_profile.csv", "pop", "expected 4 matrix rows"),
    ("profile/cell_cna_profile.csv", "append", "extra matrix row"),
    ("tree/observed_cells.csv", "pop", "has .* cells, expected"),
])
def test_missing_and_extra_rows(run, relative, change, sound):
    path = run / relative
    rows = _rows(path)
    if change == "pop":
        rows.pop()
    else:
        rows.append(rows[-1])
    _write(path, rows)
    with pytest.raises(ValueError, match=sound):
        _load_plot_data(run, _config(run))


@pytest.mark.parametrize("path", ["tree/full_tree.newick", "tree/full_tree_nodes.csv", "profile/cell_cna_profile.csv"])
def test_missing_input_is_reported(run, path):
    (run / path).unlink()
    if path.startswith("tree/"):
        with pytest.raises(ValueError, match="--cell-order matrix"):
            _load_plot_data(run, _config(run))
        _load_plot_data(run, _config(run, cell_order="matrix"))
    else:
        with pytest.raises(FileNotFoundError, match="cell_cna_profile.csv"):
            _load_plot_data(run, _config(run))


def test_inconsistent_newick_tree_and_unknown_chromosome(run):
    with pytest.raises(ValueError, match="unknown chromosomes.*chr99"):
        _load_plot_data(run, _config(run, chromosomes=["chr99"]))
    tree = run / "tree/full_tree.newick"
    tree.write_bytes(tree.read_bytes().replace(b"(n2,n1)", b"(n2,(n1)somewhere)"))
    with pytest.raises(ValueError, match="node names do not match"):
        _load_plot_data(run, _config(run))


@pytest.mark.parametrize("value", [{}, True, 2.0, 1, 2147483648])
def test_invalid_max_cn(run, value):
    (run / "config.json").write_text(json.dumps({"cna_state": {"max_cna_value": value}}), encoding="utf-8")
    with pytest.raises(ValueError, match="cna_state.max_cna_value"):
        _load_plot_data(run, _config(run))


@pytest.mark.parametrize("settings", [
    {"dpi": True}, {"dpi": 0}, {"dpi": 1.5}, {"fig_width": True}, {"fig_width": float("inf")},
    {"fig_height": float("nan")}, {"fig_height": -1}, {"format": "svg"}, {"mode": "x"}, {"cell_order": "x"},
    {"chromosomes": []}, {"chromosomes": ["chr2", "chr2"]},
])
def test_invalid_config_settings(run, settings):
    with pytest.raises(ValueError):
        _config(run, **settings)


def test_palettes_match_fixed_absolute_cn_and_historical_clone_colors():
    expected_total = ["#244b87", "#83a9cf", "#f5f4ef", "#edb7a9", "#db8077", "#c75353",
                      "#a93842", "#852b36", "#67222e", "#501923", "#38121a"]
    expected_hap = ["#315b9b", "#f5f4ef", "#edb7a9", "#db8077", "#c75353", "#a93842",
                    "#852b36", "#67222e", "#501923", "#43141e", "#38121a"]
    for haplotype, expected in [(False, expected_total), (True, expected_hap)]:
        for limit in (4, 10, 11, 2147483647):
            cmap, norm, labels = plot._spectrum(haplotype, limit)
            assert [to_hex(color) for color in cmap(norm(np.arange(11)))] == expected
            if limit > 10:
                assert labels[-1] == ("11" if limit == 11 else "≥11")
                assert to_hex(cmap(norm([limit]))[0]) == "#1c0710"
    sparse_ids = [90, 19, 5, *range(100, 130)]
    colors = plot._clone_colors_for_ids(sparse_ids, 90)
    assert colors[90] == "#707070" and colors[5] == "#0072b2" and colors[19] == "#d55e00"
    assert len(set(colors.values())) < len(sparse_ids)
    assert colors == _clone_colors([TreeNode(f"clone-{i}", id=i) for i in sparse_ids], 90)


def test_actual_axes_order_colors_boundaries_and_pdf(run, tmp_path, monkeypatch):
    snapshots = []
    save = Figure.savefig

    def capture(figure, handle, **kwargs):
        panels = [ax for ax in figure.axes if ax.images]
        snapshots.append(panels)
        for ax in panels:
            artist, = ax.images
            assert artist.get_interpolation() == "nearest" and artist.get_rasterized()
            assert tuple(artist.get_extent()) == (-0.5, 3.5, 5.5, -0.5)
            horizontal, vertical = ax.collections
            assert [line[0, 1] for line in horizontal.get_segments()] == [1.5, 4.5]
            assert [line[0, 0] for line in vertical.get_segments()] == [1.5, 2.5]
        strips = [ax for ax in figure.axes if len(ax.patches) == 3 and not ax.images]
        assert any([to_hex(rect.get_facecolor()) for rect in strip.patches] == ["#707070", "#d55e00", "#0072b2"]
                   for strip in strips)
        assert any(r"O'Brien é\r\nline" in label.get_text().replace("\n", " ") for label in figure.texts)
        if len(panels) == 1:
            np.testing.assert_array_equal(panels[0].images[0].get_array(), MATERNAL + PATERNAL)
        else:
            np.testing.assert_array_equal(panels[0].images[0].get_array(), MATERNAL)
            np.testing.assert_array_equal(panels[1].images[0].get_array(), PATERNAL)
            assert panels[0].get_position().x0 == panels[1].get_position().x0
            assert panels[0].get_position().width == panels[1].get_position().width
            assert panels[0].images[0].norm is panels[1].images[0].norm
        return save(figure, handle, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture)
    before = _hashes(run)
    figures = pyplot.get_fignums()
    rcparams = mpl.rcParams.copy()
    rng = random.getstate()
    np_rng = np.random.get_state()
    result = plot.plot_cell_cna(_config(run, outdir=tmp_path / "pdf", format="pdf", dpi=45))
    assert [len(panels) for panels in snapshots] == [1, 2]
    for path in (result.total_heatmap, result.haplotype_heatmap):
        data = path.read_bytes()
        assert data.startswith(b"%PDF-") and data.rstrip().endswith(b"%%EOF") and b"/Subtype /Image" in data
    assert _rows(result.order_file) == [
        ["row_index", "cell_name", "node_id", "clone_id", "clone_name"],
        *([str(i), name, str(NODE_IDS[i]), str(owner), clone] for i, (name, owner, clone) in enumerate(zip(
            DFS, [90, 90, 19, 19, 19, 5], ["normal", "normal", CLONE_A, CLONE_A, CLONE_A, "B"], strict=True,
        ))),
    ]
    assert _hashes(run) == before and pyplot.get_fignums() == figures and mpl.rcParams.copy() == rcparams
    assert random.getstate() == rng
    current = np.random.get_state()
    assert current[0] == np_rng[0] and current[2:] == np_rng[2:]
    np.testing.assert_array_equal(current[1], np_rng[1])


def test_cli_defaults_and_api_only_haplotype(run, tmp_path):
    args = [sys.executable, "-B", "-m", "hcdsim_phylo.cli", "plot-cell-cna", "--input-dir", str(run), "--dpi", "35"]
    completed = subprocess.run(args, text=True, capture_output=True, check=True)
    assert "6 cells, 4 bins, tree order, PNG" in completed.stdout
    expected = run / "visualization"
    assert {path.name for path in expected.iterdir()} == {
        "cell_heatmap_order.csv", "cell_total_cn_heatmap.png", "cell_haplotype_cn_heatmap.png",
    }
    api = plot.plot_cell_cna(_config(run, outdir=tmp_path / "api", mode="haplotype", dpi=35))
    assert api.total_heatmap is None
    np.testing.assert_array_equal(image.imread(api.haplotype_heatmap), image.imread(expected / api.haplotype_heatmap.name))
    assert api.order_file.read_bytes() == (expected / api.order_file.name).read_bytes()
    failed = subprocess.run(args, text=True, capture_output=True, check=False)
    assert failed.returncode == 2 and "already exists" in failed.stderr


def test_layout_uses_complete_key_for_narrow_clone_groups(run, tmp_path, monkeypatch):
    save = Figure.savefig
    snapshots = []

    def capture(figure, handle, **kwargs):
        snapshots.extend(label.get_text() for label in figure.texts)
        return save(figure, handle, **kwargs)

    monkeypatch.setattr(plot, "_text_width", lambda text: len(text) * 3)
    monkeypatch.setattr(Figure, "savefig", capture)
    config = _config(run, outdir=tmp_path / "key", mode="total", dpi=35)
    plot.plot_cell_cna(config)
    assert sum("rows " in label.replace("\n", " ") for label in snapshots) == 3
    assert any("rows 6–6" in label.replace("\n", " ") for label in snapshots)
    assert any("n=3" in label for label in snapshots)


def test_oversized_figure_and_scientific_directory_are_rejected(run):
    with pytest.raises(ValueError, match="rendering size limit"):
        plot.plot_cell_cna(_config(run, dpi=50000))
    with pytest.raises(ValueError, match="too little room for heatmaps"):
        plot.plot_cell_cna(_config(run, fig_height=1))
    with pytest.raises(ValueError, match="outside the scientific input"):
        plot.plot_cell_cna(_config(run, outdir=run / "profile" / "plots"))
    assert not (run / "visualization").exists()


def test_save_failure_closes_figure_and_exclusive_handle(run, tmp_path, monkeypatch):
    output = tmp_path / "out"
    output.mkdir()
    kept = output / "other.png"
    kept.write_bytes(b"previous results")
    before = _hashes(run)
    captured = []

    def fail(figure, handle, **kwargs):
        captured.append((figure, handle))
        handle.write(b"partial")
        raise OSError("injected save error")

    monkeypatch.setattr(Figure, "savefig", fail)
    with pytest.raises(OSError, match="cell_total_cn_heatmap.png.*injected save error"):
        plot.plot_cell_cna(_config(run, outdir=output))
    (figure, handle), = captured
    assert handle.closed and not figure.axes
    assert kept.read_bytes() == b"previous results" and _hashes(run) == before
    assert not (output / "cell_heatmap_order.csv").exists()
    (output / "cell_total_cn_heatmap.png").rename(output / "partial.png")


def test_output_directory_cannot_be_a_file(run, tmp_path):
    destination = tmp_path / "out"
    destination.write_bytes(b"existing file")
    with pytest.raises(NotADirectoryError, match="expected an output directory"):
        plot.plot_cell_cna(_config(run, outdir=destination))
    assert destination.read_bytes() == b"existing file"
