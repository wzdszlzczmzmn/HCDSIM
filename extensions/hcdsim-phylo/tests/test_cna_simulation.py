import copy
import csv
import hashlib
import json
import logging
import random
import subprocess
import sys
import weakref
from pathlib import Path

import numpy as np
import pytest
from cna_simulation_replay import replay_simulation
from pydantic import ValidationError

from hcdsim_phylo import simulation
from hcdsim_phylo.config import (
    CellTreeSimulationConfig,
    CloneCNASimulationConfig,
    CNASimulationConfig,
    GenomeInitializationConfig,
)
from hcdsim_phylo.genome import initialization
from hcdsim_phylo.tree.clone_tree import iter_nodes
from hcdsim_phylo.truth import write_ancestor_cn

_SCIENCE = {".csv", ".fasta", ".newick", ".npy"}
_HAPLOTYPE_FILES = {"genome/reference_maternal.fasta", "genome/reference_paternal.fasta"}


@pytest.fixture
def config(tmp_path):
    reference = tmp_path / "input.fa"
    reference.write_text(">a\n" + "ACGT" * 127 + "\n>b\n" + "TGCA" * 173 + "\n", encoding="ascii")
    return CNASimulationConfig(
        output={"outdir": tmp_path / "run"},
        clone_tree={"clone_no": 4, "cell_no": 24},
        cell_tree={"max_node_children": 2},
        genome={
            "ref_genome": reference, "chromosomes": ["a", "b"], "genome_version": "custom",
            "centromeres": {"a": 250, "b": 340}, "bin_size": 5, "snp_ratio": 0.3, "heho_ratio": 1,
        },
        clone_cna={"cna_prob": 0.1, "chrom_cna_no": 1, "loh_cna_no": 3, "weights": [1], "lambdas": [3]},
        cell_cna={"cna_prob": 0.5, "weights": [1], "lambdas": [2]},
        random_seed=42,
    )


def _rerun(config, name, **changes):
    return config.model_copy(update={"output": {"outdir": config.output.outdir.with_name(name)}, **changes})


def _science_files(directory):
    return {
        path.relative_to(directory).as_posix(): path.read_bytes()
        for path in directory.rglob("*") if path.suffix in _SCIENCE
    }


def _metadata(outdir):
    return json.loads((outdir / "metadata.json").read_text(encoding="utf-8"))


def _digest_states(states):
    return {
        key: (hashlib.sha256(state.cn.tobytes()).hexdigest(), repr(state.cna_status), repr(state.changes))
        for key, state in states.items()
    }


@pytest.mark.parametrize(
    ("scores", "enabled", "reason"),
    [
        ([3], True, "threshold_reached"),
        ([1, 3], True, "threshold_reached"),
        ([0, 1, 2, 3], True, "threshold_reached"),
        ([2, 1, 0, 1], True, "max_rounds_reached"),
        ([2, 0, 0, 0], True, "max_rounds_reached"),
        ([1], False, "retry_disabled"),
        ([3], False, "retry_disabled"),
    ],
)
def test_controlled_rounds_release_candidates_and_write_final(config, monkeypatch, scores, enabled, reason):
    config.mirror_retry = enabled
    calls = []
    held = {"clone": [], "cell": []}
    streams = {"clone": [], "cell": []}
    real_clone = simulation.simulate_clone_cna_states
    real_cell = simulation.simulate_cell_cna_states
    root = config.output.outdir

    def wrap_setup(name):
        original = getattr(simulation, name)

        def run(*args, **kwargs):
            calls.append(name)
            return original(*args, **kwargs)

        monkeypatch.setattr(simulation, name, run)

    for method in ("_prepare_clone_tree", "_integrate_cell_trees", "initialize_genome_data"):
        wrap_setup(method)

    def track(name, simulate, *args):
        rng = args[-1]
        before = copy.deepcopy(rng.bit_generator.state)
        if streams[name]:
            previous_rng, previous_state = streams[name][-1]
            assert rng is previous_rng and before == previous_state
        states = simulate(*args)
        after = copy.deepcopy(rng.bit_generator.state)
        assert before != after
        streams[name].append((rng, after))
        held[name].append([weakref.ref(state) for state in states.values()])
        return states

    def clone(*args):
        assert all(ref() is None for prior in held.values() for run in prior for ref in run)
        assert not (root / "profile/cell_cna_profile.csv").exists()
        assert not (root / "profile/clone_cna_profile.csv").exists()
        assert not (root / "truth/full_tree_changes.csv").exists()
        calls.append("clone")
        return track("clone", real_clone, *args)

    def cell(*args):
        calls.append("cell")
        return track("cell", real_cell, *args)

    # Some pairs share exact coordinates and other regions overlap physically.
    coords = [("a", 1, 10), ("a", 6, 15), ("b", 1, 10)]
    rows = []

    def mirror(_layout, nodes, _states):
        calls.append("mirror")
        n = scores[len(rows)]
        hits = [(*coord, nodes[1].name, nodes[2].name, "2|1", "1|2") for coord in coords[:n]]
        if hits:
            hits.append((*coords[0], nodes[1].name, nodes[3].name, "2|1", "1|2"))
        rows.append(hits)
        return hits

    monkeypatch.setattr(simulation, "simulate_clone_cna_states", clone)
    monkeypatch.setattr(simulation, "simulate_cell_cna_states", cell)
    monkeypatch.setattr(simulation, "find_mirrored_clones", mirror)
    result = simulation.simulate_cna(config)
    assert calls == [
        "_prepare_clone_tree", "_integrate_cell_trees", "initialize_genome_data",
    ] + ["clone", "cell", "mirror"] * len(scores)
    for name, states in [("clone", result.clone_states), ("cell", result.cell_states)]:
        for ref, state in zip(held[name][-1], states.values(), strict=True):
            assert ref() is state
    assert result.mirrors is rows[-1]
    assert result.retry.acceptance_reason == reason and result.retry.accepted_round == len(scores)
    assert [entry.unique_mirror_regions for entry in result.retry.rounds] == scores

    metadata = _metadata(root)
    assert [entry["unique_mirror_regions"] for entry in metadata["rounds"]] == scores
    assert metadata["accepted_round"] == metadata["completed_rounds"] == len(scores)
    assert metadata["acceptance_reason"] == reason and metadata["mirrored_rows"] == len(rows[-1])
    with (root / "profile/mirrored_subclonal_cnas.csv").open(newline="", encoding="utf-8") as handle:
        assert list(csv.reader(handle))[1:] == [[str(x) for x in row] for row in rows[-1]]
    with (root / "profile/cell_cna_profile.csv").open(newline="", encoding="utf-8") as handle:
        header, first, *_ = csv.reader(handle)
    ids = {node.name: node.id for node in iter_nodes(result.full_tree)}
    assert first[3:] == [f"{m}|{p}" for name in header[3:] for m, p in [result.cell_states[ids[name]].cn[0]]]


@pytest.mark.parametrize("scenario", ["ordinary", "mixed", "zero_ancestors", "no_ancestor_file", "no_mirrors"])
def test_real_candidates_and_complete_file_replay(config, tmp_path, scenario):
    if scenario == "zero_ancestors":
        config.clone_tree.cell_no = 4
    if scenario == "no_ancestor_file":
        config.write_ancestor_cn = False
    if scenario == "mixed":
        newick = tmp_path / "tree.newick"
        newick.write_bytes("((branch)'tumor , O''Brien [text] \\ é\r\nline',sibling)normal;".encode())
        config.clone_tree.tree_newick = newick
        config.clone_cna.wgd = True
        config.clone_cna.max_ploidy = 7
    if scenario == "no_mirrors":
        config.clone_cna.cna_prob = config.clone_cna.chrom_cna_no = config.clone_cna.loh_cna_no = 0
        config.cell_cna.cna_prob = 0
    result = simulation.simulate_cna(config)
    outdir = config.output.outdir
    replay = replay_simulation(outdir)
    assert replay["observed"] == config.clone_tree.cell_no
    assert replay["founders"] == len(result.clone_states)
    assert not result.clone_states.keys() & result.cell_states.keys()
    assert len(result.cell_states) == replay["ancestors"] + replay["observed"]
    assert all(node.edge_length is None for node in iter_nodes(result.full_tree))
    meta = _metadata(outdir)
    assert all(outdir.joinpath(path).is_file() for path in meta["artifacts"].values())
    assert len(list(outdir.rglob("config.json"))) == len(list(outdir.rglob("metadata.json"))) == 1
    if scenario == "zero_ancestors":
        assert np.load(outdir / "truth/ancestor_cn.npy", allow_pickle=False).shape == (0, replay["bins"], 2)
    if scenario == "mixed":
        assert meta["initial_wgd"]["cn"] == [3, 3] and replay["change_rows"] > 0
    if scenario == "no_ancestor_file":
        assert replay["ancestors"] > replay["ancestors_compared"] == 0
    elif config.write_ancestor_cn:
        # Successful Windows rename verifies all writer/replay handles are closed.
        path = outdir / "truth/ancestor_cn.npy"
        renamed = path.rename(path.with_suffix(".moved"))
        renamed.rename(path)
    if scenario == "no_mirrors":
        assert result.retry.accepted_round == 4 and replay["change_rows"] == 0
        assert all(entry.unique_mirror_regions == 0 for entry in result.retry.rounds)


def test_cli_api_seedless_replay_and_historical_common_outputs(config, tmp_path):
    config.clone_cna.wgd = True
    config.clone_cna.max_ploidy = 7
    config.clone_cna.del_prob = 0.3
    config.clone_cna.cna_copy_param = 0.4
    config.clone_cna.chrom_arm_rate = 0.6
    config.cell_cna.del_prob = 0.9
    config.cell_cna.cna_copy_param = 0.8
    config.render_full_tree_pdf = True
    config.full_tree_label_mode = "none"
    config.write_ancestor_cn = False
    config.write_haplotype_fasta = True
    config.random_seed = None
    config.mirror_retry = False
    api = simulation.simulate_cna(config)
    cli_path = tmp_path / "cli"
    call = subprocess.run([
        sys.executable, "-B", "-m", "hcdsim_phylo.cli", "simulate",
        "--outdir", str(cli_path), "--random-seed", str(api.effective_seed), "--clone-no", "4", "--cell-no", "24",
        "--cell-max-node-children", "2", "--ref-genome", str(config.genome.ref_genome), "--chromosomes", "a", "b",
        "--genome-version", "custom", "--centromere", "a=250", "--centromere", "b=340", "--bin-size", "5",
        "--snp-ratio", "0.3", "--heho-ratio", "1", "--clone-chrom-cna-no", "1", "--clone-loh-cna-no", "3",
        "--clone-cna-prob", "0.1", "--clone-del-prob", "0.3", "--clone-cna-copy-param", "0.4",
        "--clone-chrom-arm-rate", "0.6", "--clone-weights", "1", "--clone-lambdas", "3", "--clone-wgd",
        "--clone-max-ploidy", "7", "--cell-cna-prob", "0.5", "--cell-del-prob", "0.9", "--cell-cna-copy-param", "0.8",
        "--cell-weights", "1", "--cell-lambdas", "2", "--no-mirror-retry", "--no-ancestor-cn",
        "--render-full-tree-pdf", "--full-tree-label-mode", "none", "--write-haplotype-fasta",
    ], capture_output=True, check=False)
    assert call.returncode == 0, call.stderr
    expected = _science_files(config.output.outdir)
    assert _science_files(cli_path) == expected
    assert (cli_path / "tree/full_tree.pdf").is_file()
    assert (config.output.outdir / "tree/full_tree.pdf").is_file()
    request = json.loads((config.output.outdir / "config.json").read_text(encoding="utf-8"))
    cli_config = json.loads((cli_path / "config.json").read_text(encoding="utf-8"))
    assert request["random_seed"] is None and _metadata(config.output.outdir)["effective_random_seed"] == api.effective_seed
    assert {**cli_config, "output": request["output"], "random_seed": None} == request
    assert cli_config["write_haplotype_fasta"] is True
    assert _HAPLOTYPE_FILES <= expected.keys()
    assert _metadata(cli_path)["haplotype_fasta_written"] is True

    for command, model, run in [
        ("clone-cna", CloneCNASimulationConfig, simulation.simulate_clone_cna),
        ("cell-tree", CellTreeSimulationConfig, simulation.simulate_cell_tree),
        ("genome-init", GenomeInitializationConfig, simulation.initialize_genome),
    ]:
        shared = {key: request[key] for key in model.model_fields if key in request}
        output = tmp_path / command
        run(model.model_validate({**shared, "output": {"outdir": output}, "random_seed": api.effective_seed}))
        files = _science_files(output)
        assert files and files == {name: expected[name] for name in files}


def test_event_and_output_options_preserve_rng_isolation(config, monkeypatch):
    config.clone_cna.cna_prob = config.clone_cna.chrom_cna_no = config.clone_cna.loh_cna_no = 0
    clone_history, cell_history = [], []
    global_numpy = np.random.get_state()
    global_python = random.getstate()

    def remember(name, history):
        simulate = getattr(simulation, name)

        def tracking(*args):
            states = simulate(*args)
            history.append(_digest_states(states))
            return states

        monkeypatch.setattr(simulation, name, tracking)

    remember("simulate_clone_cna_states", clone_history)
    remember("simulate_cell_cna_states", cell_history)
    original = simulation.simulate_cna(config)
    assert original.retry.accepted_round == 4
    clone_rounds = clone_history.copy()
    cell_rounds = cell_history.copy()
    original_files = _science_files(config.output.outdir)

    altered_cells = simulation.simulate_cna(_rerun(config, "different-cell", cell_cna={"cna_prob": 0}))
    assert clone_rounds == clone_history[4:] and cell_rounds != cell_history[4:]
    assert [r.unique_mirror_regions for r in original.retry.rounds] == [
        r.unique_mirror_regions for r in altered_cells.retry.rounds
    ]
    assert altered_cells.retry.accepted_round == original.retry.accepted_round

    simulation.simulate_cna(_rerun(config, "no-retry", mirror_retry=False))
    assert clone_history[-1] == clone_rounds[0] and cell_history[-1] == cell_rounds[0]

    options = simulation.simulate_cna(_rerun(
        config, "other-outputs", render_full_tree_pdf=True, full_tree_label_mode="none", write_ancestor_cn=False,
    ))
    assert clone_history[-4:] == clone_rounds and cell_history[-4:] == cell_rounds
    assert _digest_states(options.cell_states) == _digest_states(original.cell_states)
    assert _science_files(config.output.outdir.with_name("other-outputs")) == {
        key: value for key, value in original_files.items() if not key.startswith("truth/ancestor_")
    }

    simulation.simulate_cna(_rerun(config, "different-clone", clone_cna={"cna_prob": 0.3}))
    modified = _science_files(config.output.outdir.with_name("different-clone"))
    fixed = [key for key in original_files if key.startswith(("tree/", "genome/")) or key == "profile/normal_cn.npy"]
    assert {key: original_files[key] for key in fixed} == {key: modified[key] for key in fixed}
    np.testing.assert_equal(np.random.get_state(), global_numpy)
    assert random.getstate() == global_python


def test_static_validation_and_independent_defaults(config):
    defaults = CNASimulationConfig(genome=config.genome)
    assert defaults.mirror_retry and defaults.write_ancestor_cn and not defaults.render_full_tree_pdf
    assert defaults.write_haplotype_fasta is False
    assert defaults.clone_cna.weights == defaults.cell_cna.weights
    assert defaults.clone_cna.lambdas is not defaults.cell_cna.lambdas
    defaults.clone_cna.weights[0] = -1
    assert defaults.cell_cna.weights[0] == 0.3
    for update, message in [
        ({"clone_cna": {"chrom_cna_no": 3}}, "chrom_cna_no"),
        ({"clone_cna": {"wgd": True, "max_ploidy": 7}, "cna_state": {"max_cna_value": 5}}, "WGD"),
        ({"cell_cna": {"weights": [-1]}}, "weights"),
        ({"write_ancestor_cn": 1}, "write_ancestor_cn"),
        ({"write_haplotype_fasta": 1}, "write_haplotype_fasta"),
    ]:
        with pytest.raises(ValidationError, match=message):
            simulation.simulate_cna(config.model_copy(update=update))
        assert not config.output.outdir.exists()
    config.cell_cna.lambdas[0] = -1
    with pytest.raises(ValidationError, match="lambdas"):
        simulation.simulate_cna(config)


def test_conflicting_names_bad_reference_and_existing_directory(config, tmp_path, monkeypatch):
    newick = tmp_path / "bad.newick"
    newick.write_text("(Start,tumor)normal;", encoding="utf-8")
    bad_tree = config.clone_tree.model_copy(update={"tree_newick": newick})
    with pytest.raises(ValueError, match="coordinate column"):
        simulation.simulate_cna(_rerun(config, "bad-name", clone_tree=bad_tree))

    bad = config.genome.model_copy(update={
        "chromosomes": ["missing", "a"], "centromeres": {"missing": 1, "a": 250},
    })

    def unexpected(*_args):
        pytest.fail("CNA sampling started with an invalid reference")

    monkeypatch.setattr(simulation, "simulate_clone_cna_states", unexpected)
    with pytest.raises(ValueError, match="missing"):
        simulation.simulate_cna(_rerun(config, "bad-reference", genome=bad))

    config.output.outdir.mkdir()
    sentinel = config.output.outdir / "existing.txt"
    sentinel.write_bytes(b"untouched")
    with pytest.raises(FileExistsError, match="not empty"):
        simulation.simulate_cna(config)
    assert sentinel.read_bytes() == b"untouched"
    assert not (config.output.outdir / "metadata.json").exists()


@pytest.mark.parametrize(
    ("method", "expected_calls"),
    [
        ("simulate_clone_cna_states", ["clone"]),
        ("simulate_cell_cna_states", ["clone", "cell"]),
        ("find_mirrored_clones", ["clone", "cell", "mirror"]),
        ("write_ancestor_cn", ["clone", "cell", "mirror", "pdf", "ancestor"]),
        ("_write_full_outputs", ["clone", "cell", "mirror", "pdf"]),
    ],
)
def test_error_is_not_retried_and_closes_logs(config, monkeypatch, method, expected_calls):
    calls = []
    config.render_full_tree_pdf = True
    for label, name in [
        ("clone", "simulate_clone_cna_states"), ("cell", "simulate_cell_cna_states"),
        ("mirror", "find_mirrored_clones"), ("ancestor", "write_ancestor_cn"), ("pdf", "_write_full_outputs"),
    ]:
        original = getattr(simulation, name)

        def tracking(*args, saved=original, attr=name, kind=label):
            calls.append(kind)
            if attr == method:
                raise OSError("injected failure")
            result = saved(*args)
            if kind == "mirror":
                return [("a", i, i, "clone1", "clone2", "2|1", "1|2") for i in (1, 2, 3)]
            return result

        monkeypatch.setattr(simulation, name, tracking)

    with pytest.raises(OSError, match="injected failure"):
        simulation.simulate_cna(config)
    assert calls == expected_calls
    outdir = config.output.outdir
    assert not (outdir / "metadata.json").exists()
    assert not any(isinstance(handler, logging.FileHandler) for handler in logging.getLogger("hcdsim_phylo").handlers)
    assert b"injected failure" in (outdir / "logs/simulation.log").read_bytes()
    (outdir / "logs/simulation.log").rename(outdir / "logs/closed.log")


def test_ancestor_writer_exclusive_creation_and_failure_handle_release(config, tmp_path):
    result = simulation.simulate_cna(config)
    ancestors = [node for node in iter_nodes(result.full_tree) if node.node_type == "cell_ancestor"]
    array, mapping = tmp_path / "test.npy", tmp_path / "test.csv"
    array.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        write_ancestor_cn(array, mapping, ancestors, result.cell_states, result.genome.layout.n_bins)
    assert array.read_bytes() == b"existing" and not mapping.exists()

    array = tmp_path / "partial.npy"
    result.cell_states[ancestors[0].id].cn = np.empty((0, 2), dtype=np.int32)
    with pytest.raises(ValueError, match="Invalid CN shape"):
        write_ancestor_cn(array, mapping, ancestors, result.cell_states, result.genome.layout.n_bins)
    array.rename(array.with_suffix(".moved"))
    mapping.rename(mapping.with_suffix(".moved"))


def test_cli_external_newick_and_input_failure(config, tmp_path):
    tree = tmp_path / "tree.newick"
    tree.write_text("(left:3,right:4)normal;", encoding="ascii")
    outdir = config.output.outdir
    command = [
        sys.executable, "-B", "-m", "hcdsim_phylo.cli", "simulate", "--ref-genome", str(config.genome.ref_genome),
        "--chromosomes", "a", "b", "--genome-version", "custom", "--centromere", "a=250", "--centromere", "b=340",
        "--tree-newick", str(tree), "--cell-no", "10", "--random-seed", "13", "--outdir", str(outdir),
        "--no-mirror-retry",
    ]
    valid = subprocess.run(command, capture_output=True, check=False)
    assert valid.returncode == 0, valid.stderr
    assert _metadata(outdir)["tree_source"] == "newick"
    assert _metadata(outdir)["haplotype_fasta_written"] is False
    assert not any((outdir / name).exists() for name in _HAPLOTYPE_FILES)
    assert replay_simulation(outdir)["founders"] == 3
    blocked = subprocess.run(command, capture_output=True, check=False)
    assert blocked.returncode != 0 and b"not empty" in blocked.stderr
    invalid = subprocess.run([*command, "--cell-wgd"], capture_output=True, check=False)
    assert invalid.returncode != 0 and b"unrecognized arguments" in invalid.stderr


def test_replay_rejects_corrupt_persisted_truth(config):
    simulation.simulate_cna(config)
    path = config.output.outdir / "truth/ancestor_cn.npy"
    array = np.load(path, allow_pickle=False)
    array[0, 0, 0] += 1
    np.save(path, array, allow_pickle=False)
    with pytest.raises(AssertionError):
        replay_simulation(config.output.outdir)


@pytest.mark.parametrize("snp_source", ["random", "external"])
def test_haplotype_fasta_switch_preserves_genome_and_cna(config, tmp_path, monkeypatch, snp_source):
    if snp_source == "external":
        candidates = tmp_path / "snps.tsv"
        candidates.write_bytes(b"a\t1\tC\tT\nb\t20\tA\tG\na\t507\tA\tC\n")
        config.genome.snp_list = candidates
    # WGD changes clone CN while symmetrical clone profiles force a real four-round run.
    config.clone_cna.wgd = True
    config.clone_cna.max_ploidy = 6
    config.clone_cna.cna_prob = config.clone_cna.chrom_cna_no = config.clone_cna.loh_cna_no = 0

    rng_states, sequences, opened, writes = [], [], [], []
    init_genome = simulation.initialize_genome_data
    build_haplotypes = initialization.build_haplotypes
    write_fasta = initialization.write_fasta_record
    open_path = Path.open

    def capture_genome(settings, paths, rng, **kwargs):
        before = copy.deepcopy(rng.bit_generator.state)
        result = init_genome(settings, paths, rng, **kwargs)
        rng_states.append((before, copy.deepcopy(rng.bit_generator.state)))
        return result

    def capture_sequences(maternal, candidates, chromosome, *args):
        paternal, counts = build_haplotypes(maternal, candidates, chromosome, *args)
        sequences.append((chromosome.name, bytes(maternal), bytes(paternal), counts))
        return paternal, counts

    def capture_open(path, mode="r", *args, **kwargs):
        if path.parent.name == "genome" and path.name.startswith("reference_"):
            opened.append((path, mode))
        return open_path(path, mode, *args, **kwargs)

    def capture_write(handle, name, sequence):
        writes.append((Path(handle.name).name, name))
        write_fasta(handle, name, sequence)

    monkeypatch.setattr(simulation, "initialize_genome_data", capture_genome)
    monkeypatch.setattr(initialization, "build_haplotypes", capture_sequences)
    monkeypatch.setattr(initialization, "write_fasta_record", capture_write)
    monkeypatch.setattr(Path, "open", capture_open)

    off = simulation.simulate_cna(config)
    assert off.genome.maternal_fasta is None and off.genome.paternal_fasta is None
    assert opened == writes == []
    offdir = config.output.outdir

    ondir = tmp_path / "with-fasta"
    on = simulation.simulate_cna(_rerun(config, ondir.name, write_haplotype_fasta=True))
    assert on.genome.maternal_fasta == ondir / "genome/reference_maternal.fasta"
    assert on.genome.paternal_fasta == ondir / "genome/reference_paternal.fasta"
    assert opened == [(on.genome.maternal_fasta, "xb"), (on.genome.paternal_fasta, "xb")]
    assert writes == [
        (filename, chromosome)
        for chromosome in config.genome.chromosomes
        for filename in ("reference_maternal.fasta", "reference_paternal.fasta")
    ]
    assert len(sequences) == 4 and sequences[:2] == sequences[2:]
    assert len(rng_states) == 2 and rng_states[0] == rng_states[1]
    assert rng_states[0][0] != rng_states[0][1]

    offmeta, onmeta = _metadata(offdir), _metadata(ondir)
    for root, metadata, enabled in ((offdir, offmeta, False), (ondir, onmeta, True)):
        request = json.loads((root / "config.json").read_text(encoding="utf-8"))
        assert request["write_haplotype_fasta"] is enabled
        assert metadata["haplotype_fasta_requested"] is enabled
        assert metadata["haplotype_fasta_written"] is enabled
        paths = metadata["artifacts"]
        for side in ("maternal", "paternal"):
            name = f"{side}_fasta"
            if enabled:
                path = root / f"genome/reference_{side}.fasta"
                assert paths[name] == str(path) and path.stat().st_size > 0
            else:
                assert name not in paths
    assert offmeta["genome"] == onmeta["genome"]
    assert offmeta["genome"]["snp_source"] == snp_source
    assert offmeta["genome"]["snp_totals"]["actual_heterozygous_site_count"] > 0
    assert off.genome.layout == on.genome.layout
    np.testing.assert_array_equal(off.genome.reference_heterozygous, on.genome.reference_heterozygous)
    np.testing.assert_array_equal(off.genome.normal_cn, on.genome.normal_cn)
    for left, right in ((off.clone_states, on.clone_states), (off.cell_states, on.cell_states)):
        assert left.keys() == right.keys() and any(state.changes for state in left.values())
        for node_id, state in left.items():
            other = right[node_id]
            np.testing.assert_array_equal(state.cn, other.cn)
            assert state.cna_status == other.cna_status and state.changes == other.changes
    assert off.effective_seed == on.effective_seed == 42
    assert off.retry.accepted_round == on.retry.accepted_round == 4
    assert off.retry.acceptance_reason == on.retry.acceptance_reason == "max_rounds_reached"
    assert [entry.unique_mirror_regions for entry in off.retry.rounds] == [
        entry.unique_mirror_regions for entry in on.retry.rounds
    ]
    assert off.mirrors == on.mirrors

    off_science, on_science = _science_files(offdir), _science_files(ondir)
    assert on_science.keys() - off_science.keys() == _HAPLOTYPE_FILES
    assert off_science == {path: content for path, content in on_science.items() if path not in _HAPLOTYPE_FILES}
    assert replay_simulation(offdir) == replay_simulation(ondir)


@pytest.mark.parametrize("write_fasta", [False, True])
def test_haplotype_failure_closes_reference_and_output_files(config, monkeypatch, write_fasta):
    config.write_haplotype_fasta = write_fasta
    expected_paths = {"input.fa", "snp_phases.csv"}
    if write_fasta:
        expected_paths.update(("reference_maternal.fasta", "reference_paternal.fasta"))
    open_path = Path.open
    file_handles = {}

    def capture_open(path, *args, **kwargs):
        handle = open_path(path, *args, **kwargs)
        if path.name in expected_paths:
            file_handles[path.name] = handle
        return handle

    monkeypatch.setattr(Path, "open", capture_open)

    if write_fasta:
        original_write = initialization.write_fasta_record

        def fail_paternal_write(handle, name, sequence):
            if Path(handle.name).name == "reference_paternal.fasta":
                raise OSError("injected FASTA write failure")
            original_write(handle, name, sequence)

        monkeypatch.setattr(initialization, "write_fasta_record", fail_paternal_write)
    else:
        original_build = initialization.build_haplotypes

        def fail_after_build(*args):
            original_build(*args)
            raise OSError("injected haplotype generation failure")

        monkeypatch.setattr(initialization, "build_haplotypes", fail_after_build)

    with pytest.raises(OSError, match="injected"):
        simulation.simulate_cna(config)
    assert file_handles.keys() == expected_paths
    assert all(handle.closed for handle in file_handles.values())
    assert not (config.output.outdir / "metadata.json").exists()
    assert not any(isinstance(handler, logging.FileHandler) for handler in logging.getLogger("hcdsim_phylo").handlers)
