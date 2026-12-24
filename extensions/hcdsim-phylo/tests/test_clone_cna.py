import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from hcdsim_phylo import clone_evolution, simulation
from hcdsim_phylo.clone_evolution import CloneCNAState, simulate_clone_cna_states
from hcdsim_phylo.clone_profile import find_mirrored_clones, write_clone_profiles
from hcdsim_phylo.config import (
    CloneCNASimulationConfig,
    CloneTreeConfig,
    CNAEventConfig,
    CNAStateConfig,
    GenomeConfig,
    GenomeInitializationConfig,
    OutputConfig,
    SimulationConfig,
)
from hcdsim_phylo.genome.layout import build_layout
from hcdsim_phylo.tree.clone_tree import iter_nodes
from hcdsim_phylo.tree.io import load_tree_from_newick, tree_to_newick

GENOME_OPTIONS = {
    "chromosomes": ["z", "a"], "genome_version": "custom", "centromeres": {"z": 5, "a": 7},
    "bin_size": 2, "snp_ratio": 1.0, "heho_ratio": 1.0,
}
EVENT_OPTIONS = {"cna_prob": 0.8, "chrom_cna_no": 1, "loh_cna_no": 2, "weights": [1], "lambdas": [1]}
NO_EVENTS = {"cna_prob": 0, "chrom_cna_no": 0, "loh_cna_no": 0}
REPLAY = Path(__file__).with_name("clone_cna_replay.py")


@pytest.fixture
def genome(tmp_path):
    ref = tmp_path / "ref.fa"
    ref.write_text(">z\nACGTACGTACG\n>a\nTGACTGACTGACT\n", encoding="ascii")
    return GenomeConfig(ref_genome=ref, **GENOME_OPTIONS)


def _prepared_tree(topology="((x2,x1)z,(y)a)normal;"):
    root = load_tree_from_newick(topology)
    for node in iter_nodes(root):
        node.cell_no = 1
    return root


def _inputs(genome):
    layout = build_layout(genome, {"z": 11, "a": 13})
    return layout, np.ones((layout.n_bins, 2), dtype=np.int32), np.ones(layout.n_bins, dtype=np.bool_)


def _read(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.reader(handle))


@pytest.mark.parametrize("reverse", [False, True])
def test_ordered_bfs_wgd_and_empty_parent_tags(monkeypatch, genome, reverse):
    root = _prepared_tree()
    if reverse:
        root.children.reverse()
    snapshot = tree_to_newick(root)
    layout, initial, reference = _inputs(genome)
    rng = np.random.default_rng(42)
    before = rng.bit_generator.state
    config = CNAEventConfig(wgd=True, cna_prob=0.73)
    seen = []

    def wgd(layout, cn, config, limits, generator, *, identities):
        seen.append(("WGD", identities))
        assert generator is rng
        return cn.copy(), ["wgd"] * layout.n_bins, []

    def post_wgd(layout, cn, status, config, limits, generator, *, identities, probability):
        seen.append(("post-WGD", identities))
        assert generator is rng and probability == 0.1 * config.cna_prob
        assert all(tag == "wgd" for tag in status)
        return cn.copy(), status.copy(), []

    def ordinary(layout, cn, reference, config, limits, generator, *, identities, parent_status):
        assert generator is rng
        seen.append(("shallow" if parent_status is None else "deep", identities))
        assert parent_status is None or parent_status == [None] * layout.n_bins
        return cn.copy(), [None] * layout.n_bins, []

    monkeypatch.setattr(clone_evolution, "initialize_wgd", wgd)
    monkeypatch.setattr(clone_evolution, "simulate_post_wgd_clone_cnas", post_wgd)
    monkeypatch.setattr(clone_evolution, "simulate_ordinary_clone_cnas", ordinary)
    states = simulate_clone_cna_states(root, layout, initial, reference, config, CNAStateConfig(), rng)
    if reverse:
        assert seen == [
            ("WGD", ("normal", "a")), ("shallow", ("normal", "z")), ("post-WGD", ("a", "y")),
            ("deep", ("z", "x2")), ("deep", ("z", "x1")),
        ]
    else:
        assert seen == [
            ("WGD", ("normal", "z")), ("shallow", ("normal", "a")), ("post-WGD", ("z", "x2")),
            ("post-WGD", ("z", "x1")), ("deep", ("a", "y")),
        ]
    assert list(states) == [node.id for node in iter_nodes(root)]
    assert states[root.id].cna_status is None and states[root.id].changes == []
    assert not np.shares_memory(states[root.id].cn, initial)
    assert tree_to_newick(root) == snapshot and rng.bit_generator.state == before


@pytest.mark.parametrize(
    "violation", ["tree", "name", "name_type", "layout", "normal", "hetero", "chromosomes", "wgd_cap"],
)
def test_invalid_core_input_precedes_random_draws(genome, violation):
    root = _prepared_tree()
    layout, normal, hetero = _inputs(genome)
    config, limits = CNAEventConfig(), CNAStateConfig()
    if violation == "tree":
        root.children[0].node_type = "observed_cell"
    elif violation == "name":
        root.children[0].name = "Chromosome"
    elif violation == "name_type":
        root.children[-1].children[0].name = 42
    elif violation == "layout":
        layout = type(layout)(layout.chromosomes, layout.bins[1:])
    elif violation == "normal":
        normal[0, 0] = 0
    elif violation == "hetero":
        hetero = hetero.astype(np.int32)
    elif violation == "chromosomes":
        config = CNAEventConfig(chrom_cna_no=3, wgd=True)
    else:
        config, limits = CNAEventConfig(wgd=True), CNAStateConfig(max_cna_value=3)
    rng = np.random.default_rng(9)
    before = rng.bit_generator.state
    with pytest.raises(ValueError):
        simulate_clone_cna_states(root, layout, normal, hetero, config, limits, rng)
    assert rng.bit_generator.state == before


@pytest.mark.parametrize("scenario", ["ordinary", "wgd", "none", "external", "reservation"])
def test_full_tree_replay_and_state_isolation(tmp_path, genome, scenario, monkeypatch):
    tree_config = CloneTreeConfig(clone_no=5, cell_no=25)
    options = EVENT_OPTIONS.copy()
    if scenario == "wgd":
        options.update(wgd=True, max_ploidy=7)
    elif scenario == "none":
        options = NO_EVENTS.copy()
    elif scenario in {"external", "reservation"}:
        tree = tmp_path / "source.newick"
        tree.write_text("((z2,z1)'a,maternal_cnas',('父''本')c)normal;", encoding="utf-8")
        tree_config = CloneTreeConfig(tree_newick=tree, cell_no=25)
        if scenario == "reservation":
            options.update(chrom_arm_rate=0, cna_copy_param=1, del_prob=0, loh_cna_no=0, cna_prob=0)
    if scenario == "none":
        calls = []
        original = simulation.simulate_clone_cna_states

        def count_round(*args):
            calls.append(True)
            return original(*args)

        monkeypatch.setattr(simulation, "simulate_clone_cna_states", count_round)

    output = tmp_path / "run"
    config = CloneCNASimulationConfig(
        output=OutputConfig(outdir=output), clone_tree=tree_config, genome=genome,
        clone_cna=CNAEventConfig(**options), random_seed=42,
    )
    result = simulation.simulate_clone_cna(config)
    replay = subprocess.run(
        [sys.executable, "-B", str(REPLAY), str(output)], check=False, capture_output=True, text=True,
    )
    assert replay.returncode == 0, replay.stderr
    summary = json.loads(replay.stdout)
    metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["clone_cna_rounds"] == 1 and metadata["mirror_retry"] is False
    assert metadata["clone_cna_seed_spawn_key"] == [4]
    assert summary["change_rows"] == metadata["clone_change_rows"]
    assert summary["bins"] == result.genome.layout.n_bins
    assert all(Path(path).is_file() for path in metadata["artifacts"].values())
    assert {item.name for item in (output / "profile").iterdir()} == {
        "normal_cn.npy", "clone_cna_profile.csv", "clone_maternal_cna_matrix.csv",
        "clone_paternal_cna_matrix.csv", "clone_changes.csv", "mirrored_subclonal_cnas.csv",
    }
    nodes = list(iter_nodes(result.clone_tree))
    states = result.clone_states
    assert metadata["clone_bfs"] == [{"id": n.id, "name": n.name} for n in nodes]
    assert not np.shares_memory(states[nodes[0].id].cn, result.genome.normal_cn)
    assert len({id(s.cn) for s in states.values()}) == len(nodes)
    assert len({id(s.cna_status) for s in states.values()}) == len(nodes)
    assert len({id(s.changes) for s in states.values()}) == len(nodes)
    for node in nodes[1:]:
        assert all(row[:2] == [node.parent.name, node.name] for row in states[node.id].changes)
    if scenario == "wgd":
        wgd = result.clone_tree.children[0]
        assert metadata["initial_wgd"] == {"clone_id": wgd.id, "clone_name": wgd.name, "cn": [3, 3]}
        assert all(tag == "wgd" for tag in states[wgd.id].cna_status)
    if scenario == "none":
        assert calls == [True]
        assert summary["change_rows"] == metadata["mirrored_rows"] == 0
        assert len(_read(output / "profile/mirrored_subclonal_cnas.csv")) == 1
    if scenario == "reservation":
        shallow = result.clone_tree.children[0]
        assert any(states[shallow.id].cna_status)
        assert summary["change_rows"] == 0
        for child in shallow.children:
            assert states[child.id].cna_status == states[shallow.id].cna_status

    rng = np.random.default_rng(np.random.SeedSequence(42, spawn_key=(4,)))
    other = simulate_clone_cna_states(
        result.clone_tree, result.genome.layout, result.genome.normal_cn, result.genome.reference_heterozygous,
        config.clone_cna, config.cna_state, rng,
    )
    for key in states:
        np.testing.assert_array_equal(states[key].cn, other[key].cn)
        assert not np.shares_memory(states[key].cn, other[key].cn)
        assert states[key].cna_status == other[key].cna_status
        assert states[key].changes == other[key].changes


def test_mirrors_pair_direction_sorting_and_intervals(tmp_path, genome):
    root = _prepared_tree("(z,'a,x',b)normal;")
    nodes = list(iter_nodes(root))
    layout, initial, _ = _inputs(genome)
    states = {n.id: CloneCNAState(initial.copy(), None, []) for n in nodes}
    left = states[nodes[1].id].cn
    left[0:2], left[2], left[4:7] = (2, 1), (3, 0), (0, 2)
    for node in nodes[2:]:
        states[node.id].cn[:] = left[:, ::-1]
    snapshot = [state.cn.copy() for state in states.values()]
    mirrors = find_mirrored_clones(layout, nodes, states)
    assert [row[:3] for row in mirrors] == [
        ("a", 1, 2), ("a", 1, 2),
        ("z", 1, 4), ("z", 5, 6), ("z", 9, 11),
        ("z", 1, 4), ("z", 5, 6), ("z", 9, 11),
    ]
    assert {row[3:5] for row in mirrors} == {("z", "a,x"), ("z", "b")}
    assert mirrors[0][5:] == ("0|2", "2|0")
    assert len({row[:3] for row in mirrors}) == 4
    paths = write_clone_profiles(tmp_path, layout, nodes, states, mirrors)
    assert _read(Path(paths["clone_cna_profile"]))[0] == ["Chromosome", "Start", "End", "normal", "z", "a,x", "b"]
    assert _read(Path(paths["mirrored_subclonal_cnas"]))[1] == ["a", "1", "2", "z", "a,x", "0|2", "2|0"]
    for state, before in zip(states.values(), snapshot, strict=True):
        np.testing.assert_array_equal(state.cn, before)


def _scientific(directory):
    return {
        path.relative_to(directory).as_posix(): path.read_bytes()
        for path in directory.rglob("*") if path.suffix in {".newick", ".csv", ".fasta", ".npy"}
    }


def test_cli_api_and_stage_independence(tmp_path, genome):
    api_path, cli_path, tree_path, genome_path, changed_path = (
        tmp_path / name for name in ("api", "cli", "tree", "genome", "changed")
    )
    tree_config = CloneTreeConfig(clone_no=5, cell_no=25)
    config = CloneCNASimulationConfig(
        output=OutputConfig(outdir=api_path), clone_tree=tree_config, genome=genome,
        clone_cna=CNAEventConfig(**EVENT_OPTIONS, wgd=True, max_ploidy=6),
    )
    simulation.simulate_clone_cna(config)
    metadata = json.loads((api_path / "metadata.json").read_text(encoding="utf-8"))
    replay_seed = metadata["effective_random_seed"]
    assert metadata["requested_random_seed"] is None
    run = subprocess.run([
        sys.executable, "-B", "-m", "hcdsim_phylo.cli", "clone-cna", "--outdir", str(cli_path),
        "--ref-genome", str(genome.ref_genome), "--chromosomes", "z", "a", "--genome-version", "custom",
        "--centromere", "z=5", "--centromere", "a=7", "--bin-size", "2", "--snp-ratio", "1", "--heho-ratio", "1",
        "--clone-no", "5", "--cell-no", "25", "--random-seed", str(replay_seed), "--wgd", "--max-ploidy", "6",
        "--cna-prob", "0.8", "--chrom-cna-no", "1", "--loh-cna-no", "2", "--weights", "1", "--lambdas", "1",
    ], check=False, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    api = _scientific(api_path)
    assert _scientific(cli_path) == api

    simulation.simulate_clone_tree(SimulationConfig(
        output=OutputConfig(outdir=tree_path), clone_tree=tree_config, random_seed=replay_seed,
    ))
    simulation.initialize_genome(GenomeInitializationConfig(
        output=OutputConfig(outdir=genome_path), genome=genome, random_seed=replay_seed,
    ))
    common = _scientific(tree_path) | _scientific(genome_path)
    assert {key: api[key] for key in common} == common
    simulation.simulate_clone_cna(config.model_copy(update={
        "output": OutputConfig(outdir=changed_path), "clone_cna": CNAEventConfig(**NO_EVENTS),
        "random_seed": replay_seed,
    }))
    changed = _scientific(changed_path)
    assert {key: changed[key] for key in common} == common
    assert changed["profile/clone_cna_profile.csv"] != api["profile/clone_cna_profile.csv"]


def test_failed_run_protects_content_and_omits_success_metadata(tmp_path, genome, monkeypatch):
    out = tmp_path / "run"
    config = CloneCNASimulationConfig(output=OutputConfig(outdir=out), genome=genome)
    invalid = config.model_copy(update={"clone_cna": CNAEventConfig(wgd=True, max_ploidy=12)})
    with pytest.raises(ValueError, match="incompatible"):
        simulation.simulate_clone_cna(invalid)
    assert not out.exists()

    def fail_write(*args):
        raise OSError("write failed")

    monkeypatch.setattr(simulation, "write_clone_profiles", fail_write)
    with pytest.raises(OSError, match="write failed"):
        simulation.simulate_clone_cna(config)
    assert (out / "config.json").is_file() and not (out / "metadata.json").exists()
    with pytest.raises(FileExistsError):
        simulation.simulate_clone_cna(config)


@pytest.mark.parametrize("option,value", [("--weights", "1,"), ("--lambdas", "1.5"), ("--chrom-cna-no", "3")])
def test_invalid_cli_options(tmp_path, genome, option, value):
    out = tmp_path / "invalid"
    run = subprocess.run([
        sys.executable, "-B", "-m", "hcdsim_phylo.cli", "clone-cna", "--ref-genome", str(genome.ref_genome),
        "--chromosomes", "a", "z", "--genome-version", "custom", "--centromere", "a=7", "--centromere", "z=5",
        "--outdir", str(out), option, value,
    ], check=False, capture_output=True, text=True)
    assert run.returncode == 2 and option.lstrip("-").split("-")[0] in run.stderr
    assert not out.exists()
