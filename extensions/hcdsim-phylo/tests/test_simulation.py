import csv
import hashlib
import json
import random
import subprocess
import sys

import numpy as np
import pytest
from pydantic import ValidationError

from hcdsim_phylo import __version__, simulation
from hcdsim_phylo.config import CloneTreeConfig, SimulationConfig
from hcdsim_phylo.simulation import simulate_clone_tree
from hcdsim_phylo.tree import clone_tree
from hcdsim_phylo.tree.clone_tree import (
    assign_cells_to_all_nodes,
    evaluate_tree_balance,
    generate_tree_beta,
    iter_nodes,
)
from hcdsim_phylo.tree.io import load_tree_from_newick, tree_to_newick

_SELECTION_FIELDS = {
    "tree_selection_strategy", "candidate_attempts", "selected_candidate_index",
    "pruning_candidate_count", "tree_depth_diff", "depth_target_met", "balance_criterion_met",
}


def _config(output, seed=42, **clone_fields):
    return SimulationConfig(
        output={"outdir": output}, clone_tree=clone_fields, random_seed=seed
    )


def _metadata(output):
    return json.loads((output / "metadata.json").read_text(encoding="utf-8"))


def _verify_outputs(output, expected_cells, root=None):
    assert {p.name for p in output.iterdir()} == {"config.json", "metadata.json", "logs", "tree"}
    tree_dir = output / "tree"
    assert {p.name for p in tree_dir.iterdir()} == {
        "clone_tree.newick", "clone_nodes.csv", "clone_tree.pdf",
    }
    assert {p.name for p in (output / "logs").iterdir()} == {"simulation.log"}
    log = (output / "logs" / "simulation.log").read_text(encoding="utf-8")
    assert "Clone tree simulation complete" in log
    assert "Effective random seed" in log
    serialized = (tree_dir / "clone_tree.newick").read_text(encoding="utf-8")
    from_file = load_tree_from_newick(serialized)
    if root is not None:
        assert serialized.strip() == tree_to_newick(root)
    pdf = (tree_dir / "clone_tree.pdf").read_bytes()
    assert pdf.startswith(b"%PDF-") and pdf.rstrip().endswith(b"%%EOF")

    with (tree_dir / "clone_nodes.csv").open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        assert reader.fieldnames == ["node", "parent", "depth", "cell_no", "edge_length"]
        rows = list(reader)
    from_file_nodes = list(iter_nodes(from_file))
    assert len(rows) == len(from_file_nodes)
    for row, node in zip(rows, from_file_nodes, strict=True):
        assert row["node"] == node.name
        assert row["parent"] == (node.parent.name if node.parent else "")
        assert int(row["depth"]) == node.depth
        assert row["edge_length"] == ""
        assert node.edge_length is None
    counts = [int(row["cell_no"]) for row in rows]
    assert all(count > 0 for count in counts)
    assert sum(counts) == expected_cells
    if root is not None:
        assert counts == [node.cell_no for node in iter_nodes(root)]

    metadata = _metadata(output)
    assert metadata["actual_clone_no"] == len(rows)
    assert metadata["actual_tree_depth"] == max(node.depth for node in from_file_nodes)
    assert metadata["requested_cell_no"] == metadata["actual_cell_no"] == expected_cells
    assert metadata["zero_cell_clone_no"] == 0
    assert metadata["branch_length_strategy"] == "topology_only"
    assert metadata["cell_allocation_strategy"] == "largest_remainder_v1"
    assert metadata["clone_cell_counts"] == dict(zip((row["node"] for row in rows), counts, strict=True))
    assert set(metadata["effective_clone_proportions"]) == {row["node"] for row in rows}
    assert sum(metadata["effective_clone_proportions"].values()) == pytest.approx(1)
    assert metadata["numpy_version"] == np.__version__
    assert metadata["bit_generator"] == type(np.random.default_rng(0).bit_generator).__name__
    assert metadata["hcdsim_phylo_version"] == __version__
    return metadata


def test_random_api_full_reproducibility_and_allocation_independence(tmp_path):
    random_state = random.getstate()
    numpy_state = np.random.get_state()
    first, second, changed = (tmp_path / name for name in ("first", "second", "changed"))
    first_config = _config(first, clone_no=6, cell_no=1000)
    before = first_config.model_dump()
    root = simulate_clone_tree(first_config)
    replay_root = simulate_clone_tree(_config(second, clone_no=6, cell_no=1000))
    values = dict(zip(
        ("normal", "clone1", "clone2", "clone3", "clone4", "clone5"),
        (0.2, 0.1, 0.15, 0.25, 0.1, 0.2), strict=True,
    ))
    changed_root = simulate_clone_tree(_config(changed, clone_no=6, cell_no=200, clone_proportions=values))

    assert first_config.model_dump() == before
    metadata = _verify_outputs(first, 1000, root)
    assert metadata["clone_proportion_source"] == "uniform"
    assert metadata["clone_cell_counts"] == {
        "normal": 167, "clone1": 167, "clone2": 167, "clone3": 167, "clone4": 166, "clone5": 166,
    }
    assert json.loads((first / "config.json").read_text(encoding="utf-8"))["clone_tree"]["clone_proportions"] is None
    assert metadata["tree_source"] == "random"
    assert metadata["requested_clone_no"] == metadata["actual_clone_no"] == 6
    assert metadata["tree_selection_strategy"] == "non_destructive_balance_v1"
    assert 1 <= metadata["selected_candidate_index"] <= metadata["candidate_attempts"] <= 20
    assert metadata["pruning_candidate_count"] == evaluate_tree_balance(root, 0.8)
    assert metadata["balance_criterion_met"] == (metadata["pruning_candidate_count"] == 0)
    assert metadata["tree_depth_diff"] == abs(metadata["actual_tree_depth"] - 4)
    assert metadata["depth_target_met"] == (metadata["tree_depth_diff"] <= 0.5)
    assert metadata["requested_random_seed"] == metadata["effective_random_seed"] == 42
    assert metadata["source_tree_sha256"] is None
    assert metadata == _metadata(second)
    topology_rng = np.random.default_rng(np.random.SeedSequence(42, spawn_key=(0,)))
    expected_root = generate_tree_beta(first_config.clone_tree, topology_rng)
    assign_cells_to_all_nodes(expected_root, first_config.clone_tree)
    assert tree_to_newick(root) == tree_to_newick(expected_root)
    assert [node.cell_no for node in iter_nodes(root)] == [
        node.cell_no for node in iter_nodes(expected_root)
    ]
    assert [(node.id, node.interval) for node in iter_nodes(root)] == [
        (node.id, node.interval) for node in iter_nodes(replay_root)
    ]
    for artifact in ("clone_tree.newick", "clone_nodes.csv"):
        assert (first / "tree" / artifact).read_bytes() == (second / "tree" / artifact).read_bytes()
    assert tree_to_newick(changed_root) == tree_to_newick(root)
    assert [node.id for node in iter_nodes(changed_root)] == [node.id for node in iter_nodes(root)]
    changed_metadata = _verify_outputs(changed, 200, changed_root)
    assert all(metadata[key] == changed_metadata[key] for key in _SELECTION_FIELDS)
    assert changed_metadata["clone_cell_counts"] == {name: int(value * 200) for name, value in values.items()}
    assert changed_metadata["clone_proportion_source"] == "user_defined"
    assert random.getstate() == random_state
    final_numpy = np.random.get_state()
    np.testing.assert_array_equal(numpy_state[1], final_numpy[1])
    assert (numpy_state[0], *numpy_state[2:]) == (final_numpy[0], *final_numpy[2:])


def test_factor_zero_uses_depth_only_and_emits_topology_without_lengths(tmp_path):
    output = tmp_path / "factor-zero"
    config = _config(
        output, clone_no=6, cell_no=23, max_tree_depth=3,
        tree_balance_factor=0,
    )
    root = simulate_clone_tree(config)
    nodes = list(iter_nodes(root))
    metadata = _verify_outputs(output, 23, root)
    assert [node.name for node in sorted(nodes, key=lambda node: node.id)] == [
        "normal", "clone1", "clone2", "clone3", "clone4", "clone5",
    ]
    assert all(node.edge_length is None for node in nodes)
    assert metadata["pruning_candidate_count"] == 0
    assert metadata["balance_criterion_met"] is None


def test_metadata_and_outputs_describe_selected_candidate(tmp_path, monkeypatch):
    best = load_tree_from_newick("(((a,b)c,d)e,f,g,h)normal;")
    other = load_tree_from_newick("((((a,b,c)d)e)f,g,h)normal;")
    assert evaluate_tree_balance(best, 1) == 2
    assert evaluate_tree_balance(other, 1) == 3
    candidates = iter([best, *[other] * 19])
    monkeypatch.setattr(clone_tree, "build_tree_beta_splitting", lambda *args: next(candidates))
    output = tmp_path / "soft-constraints"
    config = _config(output, clone_no=9, cell_no=15, max_tree_depth=4, tree_balance_factor=1)

    root = simulate_clone_tree(config)

    assert root is best
    assert all(node.cell_no == 0 for node in iter_nodes(other))
    metadata = _verify_outputs(output, 15, root)
    assert {key: metadata[key] for key in _SELECTION_FIELDS} == {
        "tree_selection_strategy": "non_destructive_balance_v1",
        "candidate_attempts": 20,
        "selected_candidate_index": 1,
        "pruning_candidate_count": 2,
        "tree_depth_diff": 1,
        "depth_target_met": False,
        "balance_criterion_met": False,
    }
    log = (output / "logs" / "simulation.log").read_text(encoding="utf-8")
    assert "selected candidate 1 of 20" in log
    assert "[WARNING] hcdsim_phylo.simulation: Tree depth difference 1 exceeds tolerance" in log
    assert "[WARNING] hcdsim_phylo.simulation: Selected tree has 2 leaves" in log


def test_depth_inside_tolerance_does_not_warn(tmp_path):
    output = tmp_path / "inside-tolerance"
    simulate_clone_tree(_config(output, clone_no=2, cell_no=2, max_tree_depth=2, tree_depth_sigma=1))

    metadata = _metadata(output)
    assert metadata["tree_depth_diff"] == 1
    assert metadata["depth_target_met"] is True
    assert metadata["candidate_attempts"] == 1
    assert "[WARNING]" not in (output / "logs" / "simulation.log").read_text(encoding="utf-8")


@pytest.mark.parametrize("clone_no", [2, 4])
def test_dispatch_rejects_wrong_random_count_before_allocation(tmp_path, monkeypatch, clone_no):
    def wrong_count(config, rng):
        root, stats = clone_tree._generate_tree_beta(CloneTreeConfig(clone_no=3, cell_no=3), rng)
        return root, stats

    def unexpected_allocation(*args):
        pytest.fail("Allocation should follow count validation")

    monkeypatch.setattr(simulation, "_generate_tree_beta", wrong_count)
    monkeypatch.setattr(simulation, "_assign_cells", unexpected_allocation)
    output = tmp_path / "invalid-count"
    with pytest.raises(ValueError, match=f"has 3 nodes, expected {clone_no} including normal"):
        simulate_clone_tree(_config(output, clone_no=clone_no, cell_no=clone_no))
    assert list((output / "tree").iterdir()) == []
    assert not (output / "metadata.json").exists()
    log = (output / "logs" / "simulation.log").read_text(encoding="utf-8")
    assert "Clone tree simulation failed" in log
    assert f"has 3 nodes, expected {clone_no} including normal" in log


def test_effective_seed_replays_unspecified_seed_run(tmp_path):
    original = tmp_path / "original"
    replay = tmp_path / "replay"
    simulate_clone_tree(_config(original, seed=None, clone_no=4, cell_no=12))
    metadata = _metadata(original)
    actual_seed = metadata["effective_random_seed"]
    assert 0 <= actual_seed < 2**128
    assert metadata["requested_random_seed"] is None
    assert json.loads((original / "config.json").read_text(encoding="utf-8"))["random_seed"] is None

    simulate_clone_tree(_config(replay, seed=actual_seed, clone_no=4, cell_no=12))
    for artifact in ("clone_tree.newick", "clone_nodes.csv"):
        assert (original / "tree" / artifact).read_bytes() == (replay / "tree" / artifact).read_bytes()


def test_external_api_uses_actual_size_and_hashes_input_bytes(tmp_path, monkeypatch):
    def unexpected_selection(*args):
        pytest.fail("An external tree bypasses random candidate selection")

    monkeypatch.setattr(simulation, "_generate_tree_beta", unexpected_selection)
    input_file = tmp_path / "input.newick"
    content = b"\xef\xbb\xbf((tip:0):0.25,other,$clone)normal:1.0;\r\n"
    input_file.write_bytes(content)
    output = tmp_path / "external"
    config = _config(
        output, tree_newick=input_file, clone_no=99, cell_no=100, max_node_children=2,
        clone_proportions={"normal": 0.1, "internal_1": 0.2, "other": 0.3, "$clone": 0.25, "tip": 0.15},
    )

    root = simulate_clone_tree(config)

    metadata = _verify_outputs(output, 100, root)
    assert metadata["tree_source"] == "newick"
    assert metadata["requested_clone_no"] == 99
    assert metadata["actual_clone_no"] == 5
    assert metadata["actual_tree_depth"] == 2
    assert {key: metadata[key] for key in _SELECTION_FIELDS} == dict.fromkeys(_SELECTION_FIELDS)
    assert metadata["source_tree_sha256"] == hashlib.sha256(content).hexdigest()
    assert len(root.children) == 3
    assert [child.name for child in root.children] == ["internal_1", "other", "$clone"]
    assert tree_to_newick(root) == "((tip)internal_1,other,$clone)normal;"
    assert all(node.edge_length is None for node in iter_nodes(root))
    assert input_file.read_bytes() == content
    assert metadata["clone_cell_counts"] == {"normal": 10, "internal_1": 20, "other": 30, "$clone": 25, "tip": 15}

    replay = config.model_copy(update={
        "random_seed": 99, "output": config.output.model_copy(update={"outdir": tmp_path / "new-seed"}),
    })
    replay_root = simulate_clone_tree(replay)
    assert tree_to_newick(replay_root) == tree_to_newick(root)
    assert _metadata(tmp_path / "new-seed")["clone_cell_counts"] == metadata["clone_cell_counts"]


@pytest.mark.parametrize(
    ("text", "cell_no", "proportions", "message"),
    [
        ("(a,b)bad;", 3, None, "named 'normal'"),
        ("(a,b)normal;", 2, None, "must be at least the number of nodes"),
        ("(a:-1,b)normal;", 3, None, "nonnegative Newick branch length"),
        ("((a)x)normal;", 3, {"a": 0.5, "normal": 0.5}, "Missing:.*x"),
        ("(a)normal;", 10, {"a": 0.01, "normal": 0.99}, "Zero observed cells.*a"),
    ],
)
def test_external_errors_leave_diagnostics_and_do_not_fall_back(tmp_path, text, cell_no, proportions, message):
    input_file = tmp_path / "input.newick"
    input_file.write_text(text, encoding="utf-8")
    output = tmp_path / "external"

    with pytest.raises(ValueError, match=message):
        simulate_clone_tree(_config(output, tree_newick=input_file, cell_no=cell_no, clone_proportions=proportions))

    assert (output / "config.json").is_file()
    assert not (output / "metadata.json").exists()
    assert list((output / "tree").iterdir()) == []
    log = output / "logs" / "simulation.log"
    text = log.read_text(encoding="utf-8")
    assert "Clone tree simulation failed" in text
    assert "Clone tree simulation complete" not in text
    log.rename(log.with_name("released.log"))


def test_modified_config_is_revalidated_before_output_creation(tmp_path):
    output = tmp_path / "invalid"
    original = _config(output, clone_no=5, cell_no=5)
    invalid = original.model_copy(
        update={"clone_tree": CloneTreeConfig().model_copy(update={"clone_no": 3})}
    )

    with pytest.raises(ValidationError, match="cell_no must be at least clone_no"):
        simulate_clone_tree(invalid)

    assert not output.exists()


def test_output_error_keeps_logs_and_prevents_success_metadata(tmp_path, monkeypatch):
    def failed_pdf(*args):
        raise OSError("PDF interrupted")

    monkeypatch.setattr(simulation, "draw_tree_to_pdf", failed_pdf)
    output = tmp_path / "run"
    with pytest.raises(OSError, match="PDF interrupted"):
        simulate_clone_tree(_config(output))
    log = output / "logs" / "simulation.log"
    assert "PDF interrupted" in log.read_text(encoding="utf-8")
    log.rename(log.with_name("released.log"))
    assert not (output / "metadata.json").exists()
    with pytest.raises(FileExistsError, match="not empty"):
        simulate_clone_tree(_config(output))


def _run_cli(tmp_path, *args):
    return subprocess.run(
        [sys.executable, "-m", "hcdsim_phylo.cli", *args],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=False,
        timeout=60,
    )


def test_cli_random_and_external_commands(tmp_path):
    random_run = _run_cli(
        tmp_path, "clone-tree", "--outdir", "random", "--clone-no", "6", "--cell-no", "10",
        "--random-seed", "42", "--tree-alpha", "2.0", "--tree-beta", "4.0",
        "--max-tree-depth", "3", "--tree-depth-sigma", "0", "--max-node-children", "2",
        "--tree-balance-factor", "0",
    )
    assert random_run.returncode == 0, random_run.stderr
    assert _verify_outputs(tmp_path / "random", 10)["actual_clone_no"] == 6

    (tmp_path / "input.newick").write_text("(clone1:0.2,clone2:0)normal;", encoding="utf-8")
    external_run = _run_cli(
        tmp_path, "clone-tree", "--outdir", "external", "--tree-newick", "input.newick",
        "--cell-no", "8", "--random-seed", "42",
    )
    assert external_run.returncode == 0, external_run.stderr
    assert _verify_outputs(tmp_path / "external", 8)["actual_clone_no"] == 3

    bad_run = _run_cli(tmp_path, "clone-tree", "--outdir", "bad", "--clone-no", "3")
    assert bad_run.returncode != 0
    assert "cell_no must be at least clone_no" in bad_run.stderr
    assert not (tmp_path / "bad").exists()


def test_cli_custom_proportions_match_api_and_normalize_only_effective_proportions(tmp_path):
    values = {"normal": 0.5, "clone1": 0.500000001}
    cli = _run_cli(
        tmp_path, "clone-tree", "--outdir", "cli", "--cell-no", "10", "--random-seed", "42",
        "--clone-proportion", "clone1=0.500000001", "--clone-proportion", "normal=0.5",
    )
    assert cli.returncode == 0, cli.stderr
    root = simulate_clone_tree(_config(tmp_path / "api", cell_no=10, clone_proportions=values))
    metadata = _verify_outputs(tmp_path / "cli", 10, root)
    assert metadata == _metadata(tmp_path / "api")
    snapshot = json.loads((tmp_path / "cli" / "config.json").read_text(encoding="utf-8"))
    assert snapshot["clone_tree"]["clone_proportions"] == values
    assert {"tree_mode", "jitter"}.isdisjoint(snapshot["clone_tree"])
    assert metadata["effective_clone_proportions"] == pytest.approx({
        name: value / 1.000000001 for name, value in values.items()
    }, rel=0, abs=1e-15)
    assert metadata["effective_clone_proportions"] != values
    assert metadata["clone_cell_counts"] == {"normal": 5, "clone1": 5}


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--clone-proportion", "normal=0.5", "--clone-proportion", "normal=0.5"], "duplicate"),
        (["--clone-proportion", "normal"], "expected NAME=VALUE"),
        (["--clone-proportion", "=0.5"], "expected NAME=VALUE"),
        (["--clone-proportion", "normal="], "expected NAME=VALUE"),
        (["--clone-proportion", "normal=text"], "invalid proportion value"),
        (["--clone-proportion", "normal=1"], "Missing:"),
        (["--tree-mode", "0"], "unrecognized arguments"),
        (["--jitter", "0"], "unrecognized arguments"),
    ],
)
def test_cli_rejects_malformed_and_legacy_arguments(tmp_path, args, message):
    result = _run_cli(tmp_path, "clone-tree", "--outdir", "invalid", *args)
    assert result.returncode != 0 and message in result.stderr
    assert not (tmp_path / "invalid").exists()


def test_cli_accepts_equal_sign_inside_external_name(tmp_path):
    (tmp_path / "input.newick").write_text("('clone = A':0.2)normal:0;", encoding="utf-8")
    result = _run_cli(
        tmp_path, "clone-tree", "--outdir", "external", "--tree-newick", "input.newick",
        "--cell-no", "10", "--clone-proportion", "clone = A=0.7", "--clone-proportion", "normal=0.3",
    )
    assert result.returncode == 0, result.stderr
    metadata = _verify_outputs(tmp_path / "external", 10)
    assert metadata["clone_cell_counts"] == {"normal": 3, "clone = A": 7}


def test_cli_help_and_version(tmp_path):
    help_result = _run_cli(tmp_path, "--help")
    assert help_result.returncode == 0 and "clone-tree" in help_result.stdout
    subcommand_help = _run_cli(tmp_path, "clone-tree", "--help")
    assert subcommand_help.returncode == 0 and "--tree-newick" in subcommand_help.stdout
    normalized_help = " ".join(subcommand_help.stdout.split())
    assert "--clone-proportion NAME=VALUE" in normalized_help
    assert "Largest remainder" in normalized_help and "then cleared" in normalized_help
    assert "--tree-mode" not in normalized_help and "--jitter" not in normalized_help
    version_result = _run_cli(tmp_path, "--version")
    assert version_result.returncode == 0
    assert version_result.stdout.strip() == f"hcdsim-phylo {__version__}"
