"""Local event combinations adapted from fixed HCDSIM c0925e771d9075837b9521670b132e61d63071aa.

Source: src/hcdsim/main.py:_generate_cna_profile_for_each_clone (650–1416),
_generate_cell_cna_profiles (1461–1687), _out_clone_cna_profile (1895–1899)
and _out_cell_cna_profile (1945–1952). See the package LICENSE.
"""

from numbers import Real

import numpy as np
from numpy.random import Generator

from ..config import CNAEventConfig, CNAStateConfig
from ..genome.layout import Chromosome, GenomeLayout
from ..genome.state import validate_cn_state
from .placement import (
    CNAStatus,
    EventLabel,
    _check_layout,
    _check_status,
    _is_post_wgd,
    _reserve,
    _reserve_chromosome_cnas,
    _reserve_loh,
    _reserve_ordinary_fragments,
    _stop_at_chromosome,
    empty_cna_status,
    is_wgd_lineage,
    next_event_id,
)
from .sampling import (
    _geometric_cn,
    _sample_absolute_cn,
    _sample_initial_wgd,
    _sample_post_wgd_cn,
    sample_event_length,
)

# Each returned tuple is an independent working CN, local status list, and the
# original seven-string changes rows for this operation.
CNAResult = tuple[np.ndarray, list[CNAStatus], list[list[str]]]
_DIPLOID = (1, 1)


def _validate_inputs(
    layout: GenomeLayout, cn: np.ndarray, status: list[CNAStatus] | None,
    config: CNAEventConfig, state_config: CNAStateConfig, identities: tuple[str, str],
) -> tuple[dict[str, Chromosome], CNAEventConfig, int]:
    if not isinstance(identities, tuple) or len(identities) != 2 or not all(isinstance(name, str) for name in identities):
        raise ValueError("identities must contain the two names for the changes columns")
    config = CNAEventConfig.model_validate(config.model_dump(mode="python", warnings=False))
    chromosomes = _check_layout(layout)
    limit = state_config.max_cna_value
    validate_cn_state(cn, layout.n_bins, limit)
    if status is not None:
        _check_status(layout, chromosomes, status)
    return chromosomes, config, limit


def _check_reference(layout: GenomeLayout, reference: np.ndarray) -> None:
    if (not isinstance(reference, np.ndarray) or np.ma.isMaskedArray(reference)
            or reference.shape != (layout.n_bins,) or reference.dtype != np.bool_):
        raise ValueError("reference_heterozygous must be a boolean array aligned with the layout")


def _check_probability(probability: float) -> None:
    if isinstance(probability, bool) or not isinstance(probability, Real) or not 0 <= probability <= 1:
        raise ValueError("candidate probability must be a finite number in [0, 1]")


def _check_wgd_labels(status: list[CNAStatus]) -> None:
    if not is_wgd_lineage(status) or any(label != "wgd" and not _is_post_wgd(label) for label in status):
        raise ValueError("A WGD clone requires only original wgd or post-wgd-dup labels")


def _diploid_span(cn: np.ndarray, start: int, stop: int) -> None:
    if np.any(cn[start:stop] != 1):
        raise ValueError(f"Expected a diploid baseline in bins [{start}, {stop})")


def _wgd_span(cn: np.ndarray, start: int, stop: int) -> tuple[int, int]:
    maternal, paternal = map(int, cn[start])
    if maternal < 2 or maternal != paternal or np.any(cn[start:stop] != maternal):
        raise ValueError(f"Expected a uniform symmetric WGD baseline in bins [{start}, {stop})")
    return maternal, paternal


def _add_changes(
    layout: GenomeLayout, start: int, stop: int, before: tuple[int, int], after: tuple[int, int],
    kinds: tuple[str, str], identities: tuple[str, str], changes: list[list[str]],
) -> None:
    if before == after:
        return
    head, tail = layout.bins[start], layout.bins[stop - 1]
    segment = f"{head.chromosome}:{head.start}-{tail.end}"
    length = str(tail.end - head.start + 1)
    for side, kind, old, new in zip(("maternal", "paternal"), kinds, before, after, strict=True):
        if old != new:
            changes.append([*identities, side, kind, segment, length, f"{old}->{new}"])


def _loh_kind(copies: int) -> str:
    if copies == 1:
        return "CNL_LOH"
    if copies == 2:
        return "CNN_LOH"
    return "CNG_LOH"


def _apply_ordinary_span(
    layout: GenomeLayout, cn: np.ndarray, start: int, stop: int, kind: EventLabel,
    reference: np.ndarray, config: CNAEventConfig, limit: int, rng: Generator,
    identities: tuple[str, str], changes: list[list[str]],
) -> None:
    _diploid_span(cn, start, stop)
    if kind in ("cnl", "cnn"):
        # The reservation persists if the two reference sequences agree.
        if not reference[start:stop].any():
            return
        copies = 1 if kind == "cnl" else min(max(2, _geometric_cn(config, rng)), limit)
        after = (copies, 0) if rng.binomial(1, 0.5) else (0, copies)
        loss = gain = _loh_kind(copies)
    else:
        after = _sample_absolute_cn(config, limit, rng)
        if kind == "chrom-arm-cna":
            loss, gain = "ARM_DEL", "ARM_DUP"
        elif kind == "whole-chrom-cna":
            loss, gain = "WCL", "WCD"
        elif (after[0] == 0) != (after[1] == 0) and reference[start:stop].any():
            loss = gain = _loh_kind(sum(after))
        else:
            loss, gain = "DEL", "DUP"

    cn[start:stop] = after
    kinds = (loss if after[0] == 0 else gain, loss if after[1] == 0 else gain)
    _add_changes(layout, start, stop, _DIPLOID, after, kinds, identities, changes)


def simulate_ordinary_clone_cnas(
    layout: GenomeLayout, parent_cn: np.ndarray, reference_heterozygous: np.ndarray,
    config: CNAEventConfig, state_config: CNAStateConfig, rng: Generator, *,
    identities: tuple[str, str], parent_status: list[CNAStatus] | None = None,
) -> CNAResult:
    """Reserve and execute original ordinary clone events on independent copies.

    A missing parent list selects the shallow diploid path (chromosome or arm
    reservations first). A supplied non-WGD parent list selects the inherited
    path. Identities give the Parent and Child columns.
    """
    chromosomes, config, limit = _validate_inputs(layout, parent_cn, parent_status, config, state_config, identities)
    _check_reference(layout, reference_heterozygous)
    if is_wgd_lineage(parent_status):
        raise ValueError("Ordinary clone events require a non-WGD baseline")

    cn = parent_cn.copy()
    if parent_status is None:
        _diploid_span(parent_cn, 0, layout.n_bins)
        status = empty_cna_status(layout.n_bins)
        event_id = _reserve_chromosome_cnas(layout, status, 1, config, rng)
    else:
        status = parent_status.copy()
        event_id = next_event_id(parent_status)
    event_id = _reserve_loh(layout, chromosomes, status, parent_status, event_id, config, rng, identities[1])
    _reserve_ordinary_fragments(layout, chromosomes, status, parent_status, event_id, config, rng)

    changes: list[list[str]] = []
    i = 0
    while i < layout.n_bins:
        label = status[i]
        if not isinstance(label, tuple):
            i += 1
            continue
        kind, span, _ = label
        stop = i + span
        if parent_status is None or label != parent_status[i]:
            _apply_ordinary_span(layout, cn, i, stop, kind, reference_heterozygous,
                                 config, limit, rng, identities, changes)
        i = stop
    return cn, status, changes


def initialize_wgd(
    layout: GenomeLayout, parent_cn: np.ndarray, config: CNAEventConfig,
    state_config: CNAStateConfig, rng: Generator, *, identities: tuple[str, str],
) -> CNAResult:
    """Apply the explicitly requested initial symmetric WGD to a diploid baseline."""
    _, config, limit = _validate_inputs(layout, parent_cn, None, config, state_config, identities)
    _diploid_span(parent_cn, 0, layout.n_bins)
    copies = _sample_initial_wgd(config, limit, rng)
    cn = np.full_like(parent_cn, copies)
    status = ["wgd"] * layout.n_bins
    changes: list[list[str]] = []
    for chrom in layout.chromosomes:
        _add_changes(layout, chrom.bin_start, chrom.bin_stop, _DIPLOID, (copies, copies),
                     ("WGD", "WGD"), identities, changes)
    return cn, status, changes


def simulate_post_wgd_clone_cnas(
    layout: GenomeLayout, parent_cn: np.ndarray, parent_status: list[CNAStatus],
    config: CNAEventConfig, state_config: CNAStateConfig, rng: Generator, *,
    identities: tuple[str, str], probability: float,
) -> CNAResult:
    """Draw at every bin and immediately apply eligible post-WGD clone gains.

    The caller supplies the already scaled candidate probability. Child work
    buffers are independent, and inherited post-WGD labels are unavailable.
    """
    chromosomes, config, limit = _validate_inputs(layout, parent_cn, parent_status, config, state_config, identities)
    _check_wgd_labels(parent_status)
    _check_probability(probability)
    cn, status = parent_cn.copy(), parent_status.copy()
    event_id = next_event_id(parent_status)
    changes: list[list[str]] = []
    for start in range(layout.n_bins):
        if not rng.binomial(1, probability):
            continue
        stop = _stop_at_chromosome(layout, chromosomes, start, sample_event_length(config, rng))
        if any(status[i] != parent_status[i] or _is_post_wgd(status[i]) for i in range(start, stop)):
            continue
        before = _wgd_span(parent_cn, start, stop)
        after = _sample_post_wgd_cn(before, config, limit, rng)
        _reserve(status, start, stop, "post-wgd-dup", event_id)
        cn[start:stop] = after
        _add_changes(layout, start, stop, before, after, ("DUP", "DUP"), identities, changes)
        event_id += 1
    return cn, status, changes


def simulate_cell_cnas(
    layout: GenomeLayout, clone_cn: np.ndarray, clone_status: list[CNAStatus] | None,
    reference_heterozygous: np.ndarray, config: CNAEventConfig, state_config: CNAStateConfig, rng: Generator, *,
    identities: tuple[str, str], probability: float,
) -> CNAResult:
    """Apply the original additional CNA operations to one independent cell.

    The caller supplies the effective candidate probability and Clone/Cell
    columns. The returned list is this cell's temporary cna_status (IDs start
    at zero); it is not a clonally inherited or reusable parent label list.
    """
    chromosomes, config, limit = _validate_inputs(layout, clone_cn, clone_status, config, state_config, identities)
    _check_reference(layout, reference_heterozygous)
    _check_probability(probability)
    wgd = is_wgd_lineage(clone_status)
    if clone_status is None:
        _diploid_span(clone_cn, 0, layout.n_bins)
        eligible = [True] * layout.n_bins
    elif wgd:
        _check_wgd_labels(clone_status)
        eligible = [not _is_post_wgd(label) for label in clone_status]
    else:
        eligible = [label is None and m == p == 1 for label, (m, p) in zip(clone_status, clone_cn, strict=True)]

    cn = clone_cn.copy()
    status = empty_cna_status(layout.n_bins)
    changes: list[list[str]] = []
    available = [i for i, allowed in enumerate(eligible) if allowed]
    if not available:
        return cn, status, changes
    rng.shuffle(available)
    event_id = 0
    for start in available:
        if not rng.binomial(1, probability):
            continue
        stop = _stop_at_chromosome(layout, chromosomes, start, sample_event_length(config, rng))
        if any(status[i] is not None or not eligible[i] for i in range(start, stop)):
            continue
        _reserve(status, start, stop, "cna", event_id)
        if wgd:
            before = _wgd_span(clone_cn, start, stop)
            after = _sample_post_wgd_cn(before, config, limit, rng)
            cn[start:stop] = after
            _add_changes(layout, start, stop, before, after, ("DUP", "DUP"), identities, changes)
        else:
            _apply_ordinary_span(layout, cn, start, stop, "cna", reference_heterozygous,
                                 config, limit, rng, identities, changes)
        event_id += 1
    return cn, status, changes
