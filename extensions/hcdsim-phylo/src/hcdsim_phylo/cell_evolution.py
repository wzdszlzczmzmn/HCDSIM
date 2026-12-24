"""Inherited cell CNA evolution using HCDSIM's original single-cell events.

Event mechanics come from src/hcdsim/main.py:1418–1701 at
c0925e771d9075837b9521670b132e61d63071aa. The lineage scheduler and label
inheritance are extension logic. See the package LICENSE.
"""

from collections import Counter

import numpy as np
from numpy.random import Generator

from .clone_evolution import CloneCNAState
from .config import CellCNAEventConfig, CNAEventConfig, CNAStateConfig
from .events import CNAStatus, is_wgd_lineage, next_event_id, simulate_cell_cnas
from .events.cna import _check_reference, _check_wgd_labels
from .events.placement import EventLabel, _check_layout, _check_status
from .genome.layout import Chromosome, GenomeLayout
from .genome.state import validate_cn_state
from .tree.clone_tree import TreeNode, validate_tree
from .tree.integration import _validate_local_node

CellCNAState = CloneCNAState


def _compatible_cell_config(config: CellCNAEventConfig) -> CNAEventConfig:
    if not isinstance(config, CellCNAEventConfig):
        raise TypeError("cell_event_config must be a CellCNAEventConfig")
    return CNAEventConfig.model_validate(
        config.model_dump(mode="python", include=set(CellCNAEventConfig.model_fields), warnings=False),
    )


def _validate_full_tree(full_root: TreeNode, clone_states: dict[int, CloneCNAState]) -> list[TreeNode]:
    nodes = validate_tree(full_root)
    founders = {node.id: node for node in nodes if node.node_type == "clone_founder"}
    if full_root.id not in founders:
        raise ValueError("Full tree root must be the normal clone founder")
    if any(type(key) is not int or key < 0 for key in clone_states) or clone_states.keys() != founders.keys():
        raise ValueError("clone_states keys must match the complete set of founder IDs")

    observed = Counter()
    for node in nodes:
        if not isinstance(node.name, str) or type(node.id) is not int or node.id < 0:
            raise ValueError(f"Invalid full-tree node name or ID at {node.name!r}")
        if node.edge_length is not None:
            raise ValueError(f"Numeric branch length on full-tree node {node.name!r}")
        parent = node.parent
        if node.node_type == "clone_founder":
            if (type(node.clone_id) is not int or node.clone_id != node.id
                    or type(node.cell_no) is not int or node.cell_no < 1
                    or (parent is not None and parent.node_type != "clone_founder")):
                raise ValueError(f"Invalid clone founder identity, parent or quota at {node.name!r}")
            if (not node.children or node.children[-1].node_type == "clone_founder"
                    or node.children[-1].interval != (0.0, 1.0)
                    or any(child.node_type != "clone_founder" for child in node.children[:-1])):
                raise ValueError(f"Expected one local root as the last child of founder {node.name!r}")
        else:
            if (type(node.clone_id) is not int or node.clone_id not in founders
                    or parent is None or parent.clone_id != node.clone_id
                    or parent.node_type not in {"clone_founder", "cell_ancestor"}):
                raise ValueError(f"Invalid local ownership or parent at {node.name!r}")
            _validate_local_node(node)
            observed[node.clone_id] += node.node_type == "observed_cell"

    for founder in founders.values():
        if observed[founder.id] != founder.cell_no:
            raise ValueError(
                f"Expected {founder.cell_no} observed cells in {founder.name!r}, got {observed[founder.id]}"
            )
    return nodes


def _check_founder_state(
    node: TreeNode, state: CloneCNAState, layout: GenomeLayout, chromosomes: dict[str, Chromosome], limit: int,
) -> None:
    validate_cn_state(state.cn, layout.n_bins, limit)
    status = state.cna_status
    if node.parent is None:
        if status is not None or state.changes != [] or np.any(state.cn != 1):
            raise ValueError("Normal founder requires diploid CN, no label table and no changes")
        return
    if status is None:
        raise ValueError(f"Missing CNA status for tumor founder {node.name!r}")
    _check_status(layout, chromosomes, status)
    identities = [node.parent.name, node.name]
    if not isinstance(state.changes, list) or any(
        not isinstance(row, list) or len(row) != 7
        or not all(isinstance(value, str) for value in row) or row[:2] != identities
        for row in state.changes
    ):
        raise ValueError(f"Invalid incoming change records for founder {node.name!r}")

    wgd = is_wgd_lineage(status)
    baseline: int | None = None
    if wgd:
        _check_wgd_labels(status)
        if np.any(state.cn < 2):
            raise ValueError(f"WGD founder {node.name!r} has fewer than two copies on a haplotype")
    i = 0
    while i < len(status):
        label = status[i]
        if isinstance(label, tuple):
            stop = i + label[1]
            if np.any(state.cn[i:stop] != state.cn[i]):
                raise ValueError(f"Inconsistent CN within an occupied span of founder {node.name!r} at bin {i}")
            i = stop
        else:
            maternal, paternal = map(int, state.cn[i])
            if label == "wgd" and baseline is None:
                baseline = maternal
            expected = baseline if label == "wgd" else 1
            if maternal != expected or paternal != expected:
                raise ValueError(f"Unexpected baseline CN for founder {node.name!r} at bin {i}")
            i += 1
    if baseline is not None and np.any(state.cn < baseline):
        raise ValueError(f"Post-WGD founder {node.name!r} has CN below its initial WGD baseline")


def _merge_cell_status(
    layout: GenomeLayout, parent_status: list[CNAStatus], temporary_status: list[CNAStatus], wgd: bool,
) -> list[CNAStatus]:
    if not isinstance(temporary_status, list) or len(temporary_status) != layout.n_bins:
        raise ValueError(f"Temporary CNA status must have {layout.n_bins} entries")
    chromosome_ends = {chrom.name: chrom.bin_stop for chrom in layout.chromosomes}
    events: dict[int, tuple[int, int]] = {}
    open_label = "wgd" if wgd else None
    i = 0
    while i < len(temporary_status):
        label = temporary_status[i]
        if label is None:
            i += 1
            continue
        if not isinstance(label, tuple) or len(label) != 3 or label[0] != "cna":
            raise ValueError(f"Invalid temporary cell CNA label at bin {i}: {label!r}")
        _, span, event_id = label
        chrom_stop = chromosome_ends[layout.bins[i].chromosome]
        if (type(span) is not int or not 1 <= span <= chrom_stop - i
                or type(event_id) is not int or event_id < 0 or event_id in events):
            raise ValueError(f"Invalid temporary CNA span or event ID at bin {i}: {label!r}")
        stop = i + span
        for offset, temp in enumerate(temporary_status[i:stop], start=i):
            if not isinstance(temp, tuple) or temp != label or type(temp[1]) is not int or type(temp[2]) is not int:
                raise ValueError(f"Inconsistent temporary CNA label at bin {offset}")
        if any(parent != open_label for parent in parent_status[i:stop]):
            raise ValueError(f"Temporary CNA overlaps a frozen parent region at bin {i}")
        events[event_id] = i, stop
        i = stop

    inherited = parent_status.copy()
    if events:
        kind: EventLabel = "post-wgd-dup" if wgd else "cna"
        for event_id, local_id in enumerate(sorted(events), start=next_event_id(parent_status)):
            start, stop = events[local_id]
            span = stop - start
            inherited[start:stop] = [(kind, span, event_id)] * span
    return inherited


def merge_cell_status(
    layout: GenomeLayout, parent_status: list[CNAStatus], temporary_status: list[CNAStatus],
) -> list[CNAStatus]:
    """Merge legal temporary reservations with an independent copy of parent history."""
    _check_status(layout, _check_layout(layout), parent_status)
    wgd = is_wgd_lineage(parent_status)
    if wgd:
        _check_wgd_labels(parent_status)
    return _merge_cell_status(layout, parent_status, temporary_status, wgd)


def simulate_inherited_cell_cnas(
    parent: CellCNAState, layout: GenomeLayout, reference_heterozygous: np.ndarray,
    event_config: CNAEventConfig, state_config: CNAStateConfig, rng: Generator, *,
    identities: tuple[str, str],
) -> CellCNAState:
    """Apply one tumor cell edge using an already adapted event configuration."""
    status = parent.cna_status
    if status is None:
        raise ValueError("Tumor cell evolution requires a complete parent CNA status list")
    wgd = is_wgd_lineage(status)
    cn, temporary, changes = simulate_cell_cnas(
        layout, parent.cn, status, reference_heterozygous, event_config, state_config, rng,
        identities=identities, probability=(0.02 if wgd else 0.1) * event_config.cna_prob,
    )
    # The original entry validated the parent. Only its new temporary reservations need checking here.
    return CellCNAState(cn, _merge_cell_status(layout, status, temporary, wgd), changes)


def simulate_cell_cna_states(
    full_tree: TreeNode,
    clone_states: dict[int, CloneCNAState],
    layout: GenomeLayout,
    reference_heterozygous: np.ndarray,
    cell_event_config: CellCNAEventConfig,
    state_config: CNAStateConfig,
    rng: Generator,
) -> dict[int, CellCNAState]:
    """Return independent states for all local nodes in full-tree BFS order.

    Use the same clone skeleton and layout for these inputs. The caller owns
    the Generator, normally derived from seed key (5,).
    """
    nodes = _validate_full_tree(full_tree, clone_states)
    chromosomes = _check_layout(layout)
    _check_reference(layout, reference_heterozygous)
    event_config = _compatible_cell_config(cell_event_config)
    for node in nodes:
        if node.node_type == "clone_founder":
            _check_founder_state(node, clone_states[node.id], layout, chromosomes, state_config.max_cna_value)

    states: dict[int, CellCNAState] = {}
    for node in nodes:
        if node.node_type == "clone_founder":
            continue
        parent = node.parent
        assert parent is not None  # Validated for every local node.
        attached = parent.node_type == "clone_founder"
        prior = clone_states[parent.id] if attached else states[parent.id]
        if attached or node.clone_id == full_tree.id:
            labels = prior.cna_status
            states[node.id] = CellCNAState(prior.cn.copy(), None if labels is None else labels.copy(), [])
        else:
            states[node.id] = simulate_inherited_cell_cnas(
                prior, layout, reference_heterozygous, event_config, state_config, rng,
                identities=(parent.name, node.name),
            )
    return states
