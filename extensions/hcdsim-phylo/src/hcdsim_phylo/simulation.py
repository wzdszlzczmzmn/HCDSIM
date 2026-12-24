"""Run tree, genome and clone CNA simulations."""

import hashlib
import json
import logging
import platform
import secrets
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
from numpy.random import Generator, SeedSequence

from . import __version__
from .clone_evolution import (
    CloneCNAState,
    _validate_clone_cna_tree,
    simulate_clone_cna_states,
)
from .clone_profile import find_mirrored_clones, write_clone_profiles
from .config import (
    CellTreeSimulationConfig,
    CloneCNASimulationConfig,
    CloneTreeConfig,
    GenomeInitializationConfig,
    SimulationConfig,
)
from .config.simulation import FullTreeLabelMode
from .genome.initialization import GenomeInitializationResult, initialize_genome_data
from .log_config import cleanup_logging, configure_logging
from .paths import (
    OutputPaths,
    initialize_clone_cna_output,
    initialize_genome_output,
    initialize_output,
    save_config,
)
from .tree.clone_tree import (
    TreeNode,
    _assign_cells,
    _generate_tree_beta,
    iter_nodes,
    validate_tree,
)
from .tree.full_tree_visualization import draw_full_tree_to_pdf
from .tree.integration import _integrate_cell_trees
from .tree.io import (
    load_tree_from_newick,
    tree_to_newick,
    write_clone_nodes,
    write_full_tree_tables,
)
from .tree.visualization import draw_tree_to_pdf

logger = logging.getLogger(__name__)
_TREE_SELECTION_STRATEGY = "non_destructive_balance_v1"
_BRANCH_LENGTH_STRATEGY = "topology_only"
_CELL_ALLOCATION_STRATEGY = "largest_remainder_v1"


@dataclass
class CellTreeSimulationResult:
    """Independent clone and full trees produced by one simulation."""

    clone_tree: TreeNode
    full_tree: TreeNode


@dataclass
class CloneCNASimulationResult:
    """Clone tree, shared genome and the independent CNA state of each clone."""

    clone_tree: TreeNode
    genome: GenomeInitializationResult
    clone_states: dict[int, CloneCNAState]


def _effective_seed(requested_seed: int | None) -> int:
    return requested_seed if requested_seed is not None else secrets.randbits(128)


def _write_success_metadata(path: Path, metadata: dict[str, object]) -> None:
    contents = json.dumps(metadata, ensure_ascii=False, indent=2) + "\n"
    handle = path.open("x", encoding="utf-8")
    try:
        with handle:
            handle.write(contents)
    except BaseException:
        with suppress(OSError):
            path.unlink()
        raise


def _prepare_clone_tree(
    clone_config: CloneTreeConfig, topology_rng: Generator, requested_seed: int | None, effective_seed: int,
) -> tuple[TreeNode, dict[str, object]]:
    tree_source = "random" if clone_config.tree_newick is None else "newick"
    logger.info("Tree source: %s. Effective random seed: %d", tree_source, effective_seed)
    source_tree_sha256 = None
    selection = None
    if clone_config.tree_newick is None:
        root, selection = _generate_tree_beta(clone_config, topology_rng)
    else:
        logger.info("Reading external Newick tree from %s", clone_config.tree_newick)
        source_bytes = clone_config.tree_newick.read_bytes()
        source_tree_sha256 = hashlib.sha256(source_bytes).hexdigest()
        root = load_tree_from_newick(source_bytes.decode("utf-8-sig"))

    nodes = validate_tree(root)
    actual_clone_no = len(nodes)
    actual_depth = max(node.depth for node in nodes)
    if tree_source == "random" and actual_clone_no != clone_config.clone_no:
        raise ValueError(
            f"Selected random tree has {actual_clone_no} nodes, "
            f"expected {clone_config.clone_no} including normal"
        )
    selection_metadata = dict.fromkeys((
        "tree_selection_strategy", "candidate_attempts", "selected_candidate_index",
        "pruning_candidate_count", "tree_depth_diff", "depth_target_met", "balance_criterion_met",
    ))
    if selection is not None:
        depth_target_met = selection.tree_depth_diff <= clone_config.tree_depth_sigma
        balance_criterion_met = None
        if clone_config.tree_balance_factor > 0:
            balance_criterion_met = selection.pruning_candidate_count == 0
        selection_metadata.update(
            tree_selection_strategy=_TREE_SELECTION_STRATEGY,
            candidate_attempts=selection.candidate_attempts,
            selected_candidate_index=selection.selected_candidate_index,
            pruning_candidate_count=selection.pruning_candidate_count,
            tree_depth_diff=selection.tree_depth_diff,
            depth_target_met=depth_target_met,
            balance_criterion_met=balance_criterion_met,
        )
        logger.info(
            "Strategy %s selected candidate %d of %d. Clones: %d/%d including normal. "
            "Actual/target depth: %d/%d. Pruning candidates: %d. "
            "Depth target met: %s. Balance criterion met: %s",
            _TREE_SELECTION_STRATEGY,
            selection.selected_candidate_index,
            selection.candidate_attempts,
            actual_clone_no,
            clone_config.clone_no,
            actual_depth,
            clone_config.max_tree_depth,
            selection.pruning_candidate_count,
            depth_target_met,
            balance_criterion_met if balance_criterion_met is not None else "disabled",
        )
        if not depth_target_met:
            logger.warning(
                "Tree depth difference %d exceeds tolerance %g",
                selection.tree_depth_diff, clone_config.tree_depth_sigma,
            )
        if balance_criterion_met is False:
            logger.warning(
                "Selected tree has %d leaves meeting the original pruning criterion",
                selection.pruning_candidate_count,
            )

    if tree_source == "newick":
        logger.info("Clearing branch lengths from the validated external Newick tree")
        for node in nodes:
            node.edge_length = None
    if any(node.edge_length is not None for node in nodes):
        raise RuntimeError("Simulated clone trees must have no numeric branch lengths")
    logger.info("Branch length strategy: %s", _BRANCH_LENGTH_STRATEGY)

    proportion_source = "uniform" if clone_config.clone_proportions is None else "user_defined"
    logger.info(
        "Allocating %d observed cells to %d clones using %s with %s proportions",
        clone_config.cell_no, actual_clone_no, _CELL_ALLOCATION_STRATEGY, proportion_source,
    )
    effective_proportions = _assign_cells(nodes, clone_config)
    cell_counts = {node.name: node.cell_no for node in nodes}
    actual_cell_no = sum(cell_counts.values())
    if actual_cell_no != clone_config.cell_no or any(
        type(count) is not int or count < 1 for count in cell_counts.values()
    ):
        raise RuntimeError("Cell allocation must preserve cell_no with at least one cell per clone")
    logger.info(
        "Allocated %d observed cells. Every clone has at least one cell",
        actual_cell_no,
    )

    metadata = {
        "tree_source": tree_source,
        "requested_random_seed": requested_seed,
        "effective_random_seed": effective_seed,
        "requested_clone_no": clone_config.clone_no,
        "actual_clone_no": actual_clone_no,
        "target_tree_depth": clone_config.max_tree_depth,
        "actual_tree_depth": actual_depth,
        "requested_cell_no": clone_config.cell_no,
        "actual_cell_no": actual_cell_no,
        "zero_cell_clone_no": 0,
        "branch_length_strategy": _BRANCH_LENGTH_STRATEGY,
        "cell_allocation_strategy": _CELL_ALLOCATION_STRATEGY,
        "clone_proportion_source": proportion_source,
        "effective_clone_proportions": {
            name: float(proportion) for name, proportion in effective_proportions.items()
        },
        "clone_cell_counts": cell_counts,
        "numpy_version": np.__version__,
        "bit_generator": type(topology_rng.bit_generator).__name__,
        "python_version": platform.python_version(),
        "hcdsim_phylo_version": __version__,
        "source_tree_sha256": source_tree_sha256,
        **selection_metadata,
    }
    return root, metadata


def _write_clone_outputs(root: TreeNode, paths: OutputPaths) -> None:
    logger.info("Writing Newick tree to %s", paths.clone_tree_file)
    with paths.clone_tree_file.open("x", encoding="utf-8") as handle:
        handle.write(tree_to_newick(root) + "\n")
    logger.info("Writing clone counts to %s", paths.clone_nodes_file)
    write_clone_nodes(root, paths.clone_nodes_file)
    logger.info("Drawing clone tree PDF to %s", paths.clone_tree_pdf)
    draw_tree_to_pdf(root, paths.clone_tree_pdf)


def _write_full_outputs(
    root: TreeNode, paths: OutputPaths, render_pdf: bool, label_mode: FullTreeLabelMode,
) -> None:
    logger.info("Writing full cell tree to %s", paths.full_tree_file)
    with paths.full_tree_file.open("x", encoding="utf-8") as handle:
        handle.write(tree_to_newick(root) + "\n")
    logger.info("Writing full tree nodes to %s and observed cells to %s",
                paths.full_tree_nodes_file, paths.observed_cells_file)
    write_full_tree_tables(root, paths.full_tree_nodes_file, paths.observed_cells_file)
    logger.info("Full tree PDF requested: %s", render_pdf)
    if render_pdf:
        logger.info("Drawing full tree PDF to %s", paths.full_tree_pdf)
        draw_full_tree_to_pdf(root, paths.full_tree_pdf, label_mode=label_mode)


def _run_tree_simulation(
    config: SimulationConfig | CellTreeSimulationConfig,
) -> tuple[TreeNode, TreeNode | None]:
    paths = initialize_output(config.output.outdir)
    mode = "Cell" if isinstance(config, CellTreeSimulationConfig) else "Clone"
    configure_logging(paths.log_file)
    try:
        logger.info("Saving input configuration to %s", paths.config_file)
        save_config(config, paths.config_file)
        effective_seed = _effective_seed(config.random_seed)
        seed_sequence = SeedSequence(effective_seed)
        if isinstance(config, CellTreeSimulationConfig):
            topology_seed, _, local_seed = seed_sequence.spawn(3)
        else:
            topology_seed, = seed_sequence.spawn(1)
        clone_root, metadata = _prepare_clone_tree(
            config.clone_tree, np.random.default_rng(topology_seed), config.random_seed, effective_seed,
        )

        full_root = None
        if isinstance(config, CellTreeSimulationConfig):
            logger.info("Integrating local cell trees for %d clones", metadata["actual_clone_no"])
            full_root, streams = _integrate_cell_trees(clone_root, config.cell_tree, local_seed)
            nodes = list(iter_nodes(full_root))
            full_depth = max(node.depth for node in nodes)
            observed_count = sum(node.node_type == "observed_cell" for node in nodes)
            metadata.update(
                tree_integration_strategy="attach_local_trees_v1",
                full_tree_node_no=len(nodes),
                full_tree_depth=full_depth,
                cell_ancestor_node_no=sum(node.node_type == "cell_ancestor" for node in nodes),
                observed_cell_no=observed_count,
                local_tree_seed_spawn_key=list(local_seed.spawn_key),
                local_tree_seed_mapping=[
                    {"clone_id": clone_id, "spawn_key": list(key)}
                    for clone_id, key in streams.spawn_keys.items()
                ],
                local_tree_bit_generator=streams.bit_generator,
            )
            logger.info("Full cell tree has %d nodes, depth %d and %d observed cells",
                        len(nodes), full_depth, observed_count)

        _write_clone_outputs(clone_root, paths)
        if full_root is not None:
            assert isinstance(config, CellTreeSimulationConfig)
            _write_full_outputs(full_root, paths, config.render_full_tree_pdf, config.full_tree_label_mode)
            metadata["full_tree_pdf_written"] = config.render_full_tree_pdf

        logger.info("Writing run metadata to %s", paths.metadata_file)
        with paths.metadata_file.open("x", encoding="utf-8") as handle:
            handle.write(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
        logger.info("%s tree simulation complete", mode)
        return clone_root, full_root
    except Exception:
        logger.exception("%s tree simulation failed", mode)
        raise
    finally:
        cleanup_logging()


def simulate_clone_tree(config: SimulationConfig) -> TreeNode:
    """Generate or load a clone tree, allocate cells and save a single run."""
    config = SimulationConfig.model_validate(config.model_dump(mode="python", warnings=False))
    root, _ = _run_tree_simulation(config)
    return root


def simulate_cell_tree(config: CellTreeSimulationConfig) -> CellTreeSimulationResult:
    """Allocate cells, integrate local trees and save both tree artifacts."""
    config = CellTreeSimulationConfig.model_validate(config.model_dump(mode="python", warnings=False))
    clone_root, full_root = _run_tree_simulation(config)
    assert full_root is not None
    return CellTreeSimulationResult(clone_tree=clone_root, full_tree=full_root)


def initialize_genome(config: GenomeInitializationConfig) -> GenomeInitializationResult:
    """Build reference haplotypes and the diploid CN state in a standalone run."""
    config = GenomeInitializationConfig.model_validate(config.model_dump(mode="python", warnings=False))
    started = perf_counter()
    paths = initialize_genome_output(config.output.outdir)
    configure_logging(paths.log_file)
    try:
        save_config(config, paths.config_file)
        effective_seed = _effective_seed(config.random_seed)
        seed = SeedSequence(effective_seed, spawn_key=(3,))
        rng = np.random.default_rng(seed)
        logger.info("Initializing genome from %s. Effective seed: %d", config.genome.ref_genome, effective_seed)
        result, metadata = initialize_genome_data(config, paths, rng)
        metadata.update(
            run_mode="genome-init",
            requested_random_seed=config.random_seed,
            effective_random_seed=effective_seed,
            genome_seed_spawn_key=list(seed.spawn_key),
            bit_generator=type(rng.bit_generator).__name__,
            numpy_version=np.__version__,
            python_version=platform.python_version(),
            hcdsim_phylo_version=__version__,
            elapsed_seconds=perf_counter() - started,
        )
        _write_success_metadata(paths.metadata_file, metadata)
        logger.info("Genome initialization complete. Outputs: %s", paths.root)
        return result
    except Exception:
        logger.exception("Genome initialization failed")
        raise
    finally:
        cleanup_logging()


def simulate_clone_cna(config: CloneCNASimulationConfig) -> CloneCNASimulationResult:
    """Generate a clone tree, initialize its reference, then simulate one CNA round."""
    config = CloneCNASimulationConfig.model_validate(config.model_dump(mode="python", warnings=False))
    started = perf_counter()
    paths = initialize_clone_cna_output(config.output.outdir)
    configure_logging(paths.log_file)
    try:
        save_config(config, paths.config_file)
        effective_seed = _effective_seed(config.random_seed)
        topology_seed = SeedSequence(effective_seed, spawn_key=(0,))
        genome_seed = SeedSequence(effective_seed, spawn_key=(3,))
        cna_seed = SeedSequence(effective_seed, spawn_key=(4,))

        stage = perf_counter()
        root, metadata = _prepare_clone_tree(
            config.clone_tree, np.random.default_rng(topology_seed), config.random_seed, effective_seed,
        )
        nodes = _validate_clone_cna_tree(root)
        timings = {"clone_tree": perf_counter() - stage}

        stage = perf_counter()
        genome, genome_metadata = initialize_genome_data(config, paths, np.random.default_rng(genome_seed))
        timings["genome"] = perf_counter() - stage

        stage = perf_counter()
        logger.info("Evolving %d clones across %d bins in one round", len(nodes), genome.layout.n_bins)
        cna_rng = np.random.default_rng(cna_seed)
        states = simulate_clone_cna_states(
            root, genome.layout, genome.normal_cn, genome.reference_heterozygous,
            config.clone_cna, config.cna_state, cna_rng,
        )
        timings["clone_cna"] = perf_counter() - stage
        wgd = None
        if config.clone_cna.wgd:
            node = root.children[0]
            initial_cn = states[node.id].cn[0].tolist()
            wgd = {"clone_id": node.id, "clone_name": node.name, "cn": initial_cn}
            logger.info("Initial WGD at %s with maternal/paternal CN %s", node.name, initial_cn)

        stage = perf_counter()
        mirrors = find_mirrored_clones(genome.layout, nodes, states)
        unique_regions = len({row[:3] for row in mirrors})
        timings["mirror_detection"] = perf_counter() - stage
        logger.info("Mirror detection yielded %d pair regions and %d distinct coordinates", len(mirrors), unique_regions)

        stage = perf_counter()
        _write_clone_outputs(root, paths)
        logger.info("Writing clone CNA tables to %s", paths.profile_dir)
        profile_artifacts = write_clone_profiles(paths.profile_dir, genome.layout, nodes, states, mirrors)
        timings["output"] = perf_counter() - stage
        genome_artifacts = genome_metadata.pop("artifacts")

        metadata.update(
            run_mode="clone-cna",
            topology_seed_spawn_key=list(topology_seed.spawn_key),
            topology_rng_used=config.clone_tree.tree_newick is None,
            genome_seed_spawn_key=list(genome_seed.spawn_key),
            clone_cna_seed_spawn_key=list(cna_seed.spawn_key),
            clone_cna_bit_generator=type(cna_rng.bit_generator).__name__,
            clone_bfs=[{"id": node.id, "name": node.name} for node in nodes],
            normal_clone_id=root.id,
            genome=genome_metadata,
            wgd_enabled=config.clone_cna.wgd,
            initial_wgd=wgd,
            clone_cna_rounds=1,
            mirror_retry=False,
            mirrored_rows=len(mirrors),
            unique_mirrored_regions=unique_regions,
            clone_change_rows=sum(len(state.changes) for state in states.values()),
            artifacts={
                **genome_artifacts,
                "clone_tree": str(paths.clone_tree_file),
                "clone_nodes": str(paths.clone_nodes_file),
                "clone_tree_pdf": str(paths.clone_tree_pdf),
                **profile_artifacts,
            },
            stage_seconds=timings,
            elapsed_seconds=perf_counter() - started,
        )
        _write_success_metadata(paths.metadata_file, metadata)
        logger.info("Clone CNA simulation complete. Outputs: %s", paths.root)
        return CloneCNASimulationResult(root, genome, states)
    except Exception:
        logger.exception("Clone CNA simulation failed")
        raise
    finally:
        cleanup_logging()
