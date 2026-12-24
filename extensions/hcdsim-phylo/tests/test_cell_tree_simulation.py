import csv
import hashlib
import json
import logging
import os
import subprocess
import sys
from collections import Counter

import numpy as np
import pytest
from pydantic import ValidationError

from hcdsim_phylo import simulation
from hcdsim_phylo.config import CellTreeSimulationConfig, SimulationConfig
from hcdsim_phylo.simulation import (
    CellTreeSimulationResult,
    simulate_cell_tree,
    simulate_clone_tree,
)
from hcdsim_phylo.tree import integration
from hcdsim_phylo.tree.clone_tree import validate_tree
from hcdsim_phylo.tree.io import load_tree_from_newick, tree_to_newick

LEGACY = ("tree/clone_tree.newick", "tree/clone_nodes.csv")
NEW = ("tree/full_tree.newick", "tree/full_tree_nodes.csv", "tree/observed_cells.csv")


def _config(outdir, seed=42, **fields):
    return CellTreeSimulationConfig(output={"outdir": outdir}, random_seed=seed, **fields)


def _json(outdir, file="metadata.json"):
    return json.loads((outdir / file).read_text(encoding="utf-8"))


def _rows(outdir, file):
    with (outdir / file).open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames, list(reader)


def _cli(tmp_path, *args):
    return subprocess.run(
        [sys.executable, "-m", "hcdsim_phylo.cli", *args],
        cwd=tmp_path, capture_output=True, text=True, encoding="utf-8",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"}, check=False, timeout=60,
    )


def _check_full_outputs(outdir, result, cell_no, *, pdf=False):
    files = {file.relative_to(outdir).as_posix() for file in outdir.rglob("*") if file.is_file()}
    expected = {"config.json", "metadata.json", "logs/simulation.log", "tree/clone_tree.pdf", *LEGACY, *NEW}
    if pdf:
        expected.add("tree/full_tree.pdf")
    assert files == expected
    for pdf_name in ("tree/clone_tree.pdf", "tree/full_tree.pdf") if pdf else ("tree/clone_tree.pdf",):
        content = (outdir / pdf_name).read_bytes()
        assert content.startswith(b"%PDF-") and content.rstrip().endswith(b"%%EOF")
    full_newick = (outdir / NEW[0]).read_text(encoding="utf-8")
    assert full_newick == tree_to_newick(result.full_tree) + "\n"
    restored = load_tree_from_newick(full_newick)
    assert tree_to_newick(restored) == tree_to_newick(result.full_tree)
    clone_nodes = validate_tree(result.clone_tree)
    full_nodes = sorted(validate_tree(result.full_tree), key=lambda node: node.id)
    clone_names = {node.id: node.name for node in clone_nodes}
    assert all(node.clone_id is None for node in clone_nodes)
    header, rows = _rows(outdir, NEW[1])
    assert header == [
        "node_id", "node_name", "parent_id", "node_type", "clone_id", "clone_name",
        "depth", "cell_no", "interval_start", "interval_end", "edge_length",
    ]
    for row, node in zip(rows, full_nodes, strict=True):
        assert row == {
            "node_id": str(node.id), "node_name": node.name, "node_type": node.node_type,
            "parent_id": str(node.parent.id) if node.parent is not None else "",
            "clone_id": str(node.clone_id), "clone_name": clone_names[node.clone_id],
            "depth": str(node.depth), "cell_no": str(node.cell_no), "edge_length": "",
            "interval_start": str(node.interval[0]), "interval_end": str(node.interval[1]),
        }
        assert node.edge_length is None
    cell_header, mappings = _rows(outdir, NEW[2])
    assert cell_header == ["cell_id", "cell_name", "clone_id", "clone_name"]
    assert mappings == [
        {"cell_id": row["node_id"], "cell_name": row["node_name"],
         "clone_id": row["clone_id"], "clone_name": row["clone_name"]}
        for row in rows if row["node_type"] == "observed_cell"
    ]
    assert len(mappings) == cell_no
    assert Counter(row["clone_name"] for row in mappings) == {n.name: n.cell_no for n in clone_nodes}
    metadata = _json(outdir)
    assert metadata["observed_cell_no"] == metadata["actual_cell_no"] == cell_no
    assert metadata["full_tree_node_no"] == len(full_nodes)
    assert metadata["full_tree_depth"] == max(n.depth for n in full_nodes)
    assert metadata["cell_ancestor_node_no"] == len(full_nodes) - cell_no - len(clone_nodes)
    assert metadata["full_tree_pdf_written"] is pdf
    assert metadata["tree_integration_strategy"] == "attach_local_trees_v1"
    assert metadata["local_tree_bit_generator"] == type(np.random.default_rng(0).bit_generator).__name__
    assert metadata["local_tree_seed_spawn_key"] == [2]
    assert metadata["local_tree_seed_mapping"] == [
        {"clone_id": clone_id, "spawn_key": [2, i]} for i, clone_id in enumerate(sorted(clone_names))
    ]
    assert "Cell tree simulation complete" in (outdir / "logs/simulation.log").read_text(encoding="utf-8")
    return metadata


def _assert_paired_output(first, second):
    for file in (*LEGACY, *NEW):
        assert (first / file).read_bytes() == (second / file).read_bytes(), file
    assert _json(first) == _json(second)
    left, right = (_json(path, "config.json") for path in (first, second))
    left["output"]["outdir"] = right["output"]["outdir"]
    assert left == right


def test_full_config_defaults_are_independent_of_clone_config(tmp_path):
    config = _config(tmp_path)
    assert config.cell_tree.tree_beta == config.clone_tree.tree_beta == 10
    assert config.render_full_tree_pdf is False
    assert config.full_tree_label_mode == "clone"
    config.cell_tree.tree_beta = 3
    assert config.clone_tree.tree_beta == _config(tmp_path).cell_tree.tree_beta == 10
    assert set(SimulationConfig().model_dump()) == {"output", "clone_tree", "random_seed"}
    with pytest.raises(ValidationError, match="Extra inputs"):
        SimulationConfig(cell_tree={})
    with pytest.raises(ValidationError, match="Extra inputs"):
        SimulationConfig(full_tree_label_mode="all")


@pytest.mark.parametrize("fields", [
    {"render_full_tree_pdf": "true"}, {"random_seed": True}, {"unknown": 1},
    {"full_tree_label_mode": "observed"}, {"full_tree_label_mode": True},
])
def test_full_config_rejects_invalid_fields(tmp_path, fields):
    with pytest.raises(ValidationError):
        CellTreeSimulationConfig(output={"outdir": tmp_path}, **fields)


def test_random_api_cli_and_clone_only_run_agree(tmp_path):
    api, cli, clone_only = (tmp_path / name for name in ("api", "cli", "clone"))
    cfg = _config(api, clone_tree={"clone_no": 4, "cell_no": 32}, cell_tree={"max_node_children": 2})
    result = simulate_cell_tree(cfg)
    assert isinstance(result, CellTreeSimulationResult)
    assert result.clone_tree is not result.full_tree
    assert len(validate_tree(result.full_tree)) == 64
    metadata = _check_full_outputs(api, result, 32)
    process = _cli(
        tmp_path, "cell-tree", "--outdir", str(cli), "--clone-no", "4", "--cell-no", "32",
        "--cell-max-node-children", "2", "--random-seed", "42",
    )
    assert process.returncode == 0, process.stderr
    _assert_paired_output(api, cli)
    clone_result = simulate_clone_tree(SimulationConfig(
        output={"outdir": clone_only}, clone_tree=cfg.clone_tree, random_seed=42,
    ))
    assert tree_to_newick(clone_result) == tree_to_newick(result.clone_tree)
    for file in LEGACY:
        assert (api / file).read_bytes() == (clone_only / file).read_bytes()
    clone_metadata = _json(clone_only)
    assert clone_metadata == {key: metadata[key] for key in clone_metadata}
    root = np.random.SeedSequence(42)
    np.testing.assert_array_equal(
        root.spawn(1)[0].generate_state(16), np.random.SeedSequence(42).spawn(3)[0].generate_state(16),
    )


def test_external_special_names_collisions_singletons_and_pdf(tmp_path):
    path = tmp_path / "input.newick"
    special = "é: clone, O'Brien=1"
    source = "(normal_cell1:2,normal_cell2,normal_ancestor1:0,'é: clone, O''Brien=1':.25)normal:4;".encode()
    path.write_bytes(source)
    proportions = {"normal": 0.5, "normal_cell1": 0.125, "normal_cell2": 0.125,
                   "normal_ancestor1": 0.125, special: 0.125}
    api, cli = tmp_path / "api", tmp_path / "cli"
    result = simulate_cell_tree(_config(
        api, clone_tree={"tree_newick": path, "cell_no": 8, "clone_proportions": proportions},
        cell_tree={"tree_alpha": 2, "tree_beta": 3, "max_node_children": 2},
        render_full_tree_pdf=True,
    ))
    metadata = _check_full_outputs(api, result, 8, pdf=True)
    assert metadata["source_tree_sha256"] == hashlib.sha256(source).hexdigest()
    assert metadata["actual_clone_no"] == 5 and metadata["tree_selection_strategy"] is None
    assert result.full_tree.children[-1].name == "normal_ancestor2"
    assert {n.name for n in validate_tree(result.full_tree) if n.clone_id == 0 and not n.children} == {
        "normal_cell3", "normal_cell4", "normal_cell5", "normal_cell6",
    }
    assert all(node.children[-1].node_type == "observed_cell" for node in result.full_tree.children[:-1])
    proportion_args = [arg for name, value in proportions.items() for arg in ("--clone-proportion", f"{name}={value}")]
    process = _cli(
        tmp_path, "cell-tree", "--outdir", str(cli), "--tree-newick", str(path), "--cell-no", "8",
        "--random-seed", "42", "--cell-tree-alpha", "2", "--cell-tree-beta", "3",
        "--cell-max-node-children", "2", "--render-full-tree-pdf", *proportion_args,
    )
    assert process.returncode == 0, process.stderr
    _assert_paired_output(api, cli)
    assert path.read_bytes() == source


def test_effective_seed_replays_full_tree(tmp_path):
    left, right = tmp_path / "generated", tmp_path / "replayed"
    simulate_cell_tree(_config(left, seed=None, clone_tree={"clone_no": 4, "cell_no": 32}))
    metadata = _json(left)
    seed = metadata["effective_random_seed"]
    assert metadata["requested_random_seed"] is None and _json(left, "config.json")["random_seed"] is None
    simulate_cell_tree(_config(right, seed=seed, clone_tree={"clone_no": 4, "cell_no": 32}))
    assert dict(metadata, requested_random_seed=seed) == _json(right)
    assert all((left / file).read_bytes() == (right / file).read_bytes() for file in (*LEGACY, *NEW))


def test_full_static_validation_and_nonempty_directory(tmp_path):
    path = tmp_path / "static"
    config = _config(path)
    invalid = config.model_copy(update={"cell_tree": config.cell_tree.model_copy(update={"tree_beta": 0})})
    with pytest.raises(ValidationError, match="tree_beta"):
        simulate_cell_tree(invalid)
    assert not path.exists()
    path.mkdir()
    (path / "keep.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError, match="not empty"):
        simulate_cell_tree(config)
    assert [file.name for file in path.iterdir()] == ["keep.txt"]


@pytest.mark.parametrize("failure", ["local", "PDF", "external", "zero"])
def test_failure_logs_and_never_writes_success_metadata(tmp_path, monkeypatch, failure):
    root_logger = logging.getLogger("hcdsim_phylo")
    initial = (root_logger.handlers[:], root_logger.level, root_logger.propagate)
    outdir = tmp_path / "failed"
    fields = {}
    error = ValueError
    if failure == "local":
        error = RuntimeError

        def broken_local(*args):
            raise ValueError("invalid local sample")

        monkeypatch.setattr(integration, "generate_cell_tree", broken_local)
        message = "normal.*invalid local sample"
    elif failure == "PDF":
        def failed_pdf(tree, path, *, label_mode):
            assert not (outdir / "metadata.json").exists()
            assert path.name == "full_tree.pdf"
            assert label_mode == "clone"
            assert all((outdir / file).exists() for file in (*LEGACY, *NEW, "tree/clone_tree.pdf"))
            raise OSError("full PDF failed")

        fields["render_full_tree_pdf"] = True
        monkeypatch.setattr(simulation, "draw_full_tree_to_pdf", failed_pdf)
        error, message = OSError, "full PDF failed"
    elif failure == "external":
        path = tmp_path / "bad.newick"
        path.write_text("(a,b)wrong;", encoding="utf-8")
        fields["clone_tree"] = {"tree_newick": path}
        message = "normal"
    else:
        fields["clone_tree"] = {"cell_no": 2, "clone_proportions": {"normal": 0.99, "clone1": 0.01}}
        message = "Zero observed cells"

    with pytest.raises(error, match=message):
        simulate_cell_tree(_config(outdir, **fields))
    assert not (outdir / "metadata.json").exists()
    assert (outdir / "config.json").exists()
    if failure != "PDF":
        assert not list((outdir / "tree").iterdir())
    log = outdir / "logs/simulation.log"
    assert "Cell tree simulation failed" in log.read_text(encoding="utf-8")
    assert "simulation complete" not in log.read_text(encoding="utf-8")
    log.rename(log.with_name("closed.log"))
    assert (root_logger.handlers, root_logger.level, root_logger.propagate) == initial


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["clone-tree", "--cell-max-node-children", "2"], "unrecognized arguments"),
        (["clone-tree", "--full-tree-label-mode", "all"], "unrecognized arguments"),
        (["cell-tree", "--full-tree-label-mode", "observed"], "invalid choice"),
        (["cell-tree", "--clone-proportion", "normal=.5", "--clone-proportion", "normal=.5"], "duplicate"),
        (["cell-tree", "--cell-max-node-children", "1"], "max_node_children"),
    ],
)
def test_cli_validation(tmp_path, arguments, message):
    process = _cli(tmp_path, *arguments, "--outdir", str(tmp_path / "invalid"))
    assert process.returncode != 0 and message in process.stderr
    assert not (tmp_path / "invalid").exists()


def test_full_cli_help_and_version(tmp_path):
    assert "cell-tree" in _cli(tmp_path, "--help").stdout
    detail = _cli(tmp_path, "cell-tree", "--help")
    assert detail.returncode == 0 and "--render-full-tree-pdf" in detail.stdout
    assert "--full-tree-label-mode {all,clone,none}" in detail.stdout
    assert _cli(tmp_path, "--version").returncode == 0


@pytest.mark.parametrize(("label_mode", "enabled"), [("all", True), ("none", True), ("all", False)])
def test_full_label_mode_api_and_cli_agree(tmp_path, monkeypatch, label_mode, enabled):
    baseline, api, cli = (tmp_path / name for name in ("baseline", "api", "cli"))
    fields = {"clone_tree": {"clone_no": 3, "cell_no": 10}}
    simulate_cell_tree(_config(baseline, **fields))
    original = simulation.draw_full_tree_to_pdf
    calls = []

    def capture_mode(tree, path, *, label_mode):
        calls.append(label_mode)
        original(tree, path, label_mode=label_mode)

    monkeypatch.setattr(simulation, "draw_full_tree_to_pdf", capture_mode)
    result = simulate_cell_tree(_config(
        api, **fields, render_full_tree_pdf=enabled, full_tree_label_mode=label_mode,
    ))
    assert calls == ([label_mode] if enabled else [])
    assert _json(api, "config.json")["full_tree_label_mode"] == label_mode
    _check_full_outputs(api, result, 10, pdf=enabled)

    flags = ["--render-full-tree-pdf"] if enabled else []
    process = _cli(
        tmp_path, "cell-tree", "--outdir", str(cli), "--clone-no", "3", "--cell-no", "10",
        "--random-seed", "42", "--full-tree-label-mode", label_mode, *flags,
    )
    assert process.returncode == 0, process.stderr
    assert (cli / "tree/full_tree.pdf").exists() is enabled
    _assert_paired_output(api, cli)
    assert all((baseline / file).read_bytes() == (api / file).read_bytes() for file in (*LEGACY, *NEW))
    assert dict(_json(baseline), full_tree_pdf_written=enabled) == _json(api)
