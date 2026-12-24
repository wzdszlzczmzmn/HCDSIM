"""HCDSIM's local CNA labels and interval reservations.

Adapted from src/hcdsim/main.py:557–618, 713–783 and 1160–1214 at
c0925e771d9075837b9521670b132e61d63071aa. See the package LICENSE.
"""

import logging
from collections.abc import Sequence
from typing import Literal

from numpy.random import Generator

from ..config import CNAEventConfig
from ..genome.layout import Chromosome, GenomeLayout
from .sampling import sample_event_length

logger = logging.getLogger(__name__)

EventLabel = Literal["cna", "chrom-arm-cna", "whole-chrom-cna", "cnl", "cnn", "post-wgd-dup"]
CNAStatus = tuple[EventLabel, int, int] | Literal["wgd"] | None
_EVENT_LABELS = ("cna", "chrom-arm-cna", "whole-chrom-cna", "cnl", "cnn", "post-wgd-dup")


def empty_cna_status(n_bins: int) -> list[CNAStatus]:
    """Create an independent, unoccupied list aligned with the genome bins."""
    if type(n_bins) is not int or n_bins < 1:
        raise ValueError("n_bins must be a positive integer")
    return [None] * n_bins


def is_wgd_lineage(status: Sequence[CNAStatus] | None) -> bool:
    """Read the original WGD or post-WGD labels to determine lineage membership."""
    return status is not None and any(
        (label[0] if isinstance(label, tuple) else label) in ("wgd", "post-wgd-dup")
        for label in status if label is not None
    )


def next_event_id(status: Sequence[CNAStatus]) -> int:
    """Continue clone-local IDs from the parent's largest tuple ID, or start at 1."""
    return max((label[2] for label in status if isinstance(label, tuple)), default=0) + 1


def _is_post_wgd(label: CNAStatus) -> bool:
    return isinstance(label, tuple) and label[0] == "post-wgd-dup"


def _check_layout(layout: GenomeLayout) -> dict[str, Chromosome]:
    """Check the shared Phase 04.1 coordinates once per local operation."""
    if not isinstance(layout, GenomeLayout):
        raise TypeError("layout must be a GenomeLayout")
    chromosomes: dict[str, Chromosome] = {}
    offset = 0
    for chrom in layout.chromosomes:
        if not chrom.name or chrom.name in chromosomes:
            raise ValueError(f"Empty or duplicate chromosome name {chrom.name!r}")
        if not (chrom.bin_start == offset < chrom.bin_stop <= layout.n_bins):
            raise ValueError(f"Invalid bin range for chromosome {chrom.name!r}")
        if not 1 <= chrom.centromere <= chrom.length:
            raise ValueError(f"Invalid centromere in chromosome {chrom.name!r}")
        start = 1
        for i in range(offset, chrom.bin_stop):
            entry = layout.bins[i]
            arm = "p" if entry.start + entry.end < 2 * chrom.centromere else "q"
            if (entry.bin_id != i or entry.chromosome != chrom.name
                    or entry.start != start or not start <= entry.end <= chrom.length or entry.arm != arm):
                raise ValueError(f"Invalid coordinates or arm for bin {i} on {chrom.name!r}")
            start = entry.end + 1
        if start != chrom.length + 1:
            raise ValueError(f"Incomplete coverage for chromosome {chrom.name!r}")
        chromosomes[chrom.name] = chrom
        offset = chrom.bin_stop
    if not chromosomes or offset != layout.n_bins:
        raise ValueError("Layout must contain a chromosome range for every bin")
    return chromosomes


def _check_status(
    layout: GenomeLayout, chromosomes: dict[str, Chromosome], status: list[CNAStatus],
) -> None:
    if not isinstance(status, list) or len(status) != layout.n_bins:
        raise ValueError(f"cna_status must be a list with {layout.n_bins} entries")
    used_ids: set[int] = set()
    i = 0
    while i < layout.n_bins:
        label = status[i]
        if label is None or label == "wgd":
            i += 1
            continue
        if not isinstance(label, tuple) or len(label) != 3:
            raise ValueError(f"Invalid CNA label at bin {i}: {label!r}")
        kind, span, event_id = label
        chrom = chromosomes[layout.bins[i].chromosome]
        if (kind not in _EVENT_LABELS or type(span) is not int or not 1 <= span <= chrom.bin_stop - i
                or type(event_id) is not int or event_id < 0 or event_id in used_ids
                or any(status[j] != label for j in range(i + 1, i + span))):
            raise ValueError(f"Invalid CNA label span or event ID at bin {i}: {label!r}")
        if kind == "whole-chrom-cna" and (i != chrom.bin_start or i + span != chrom.bin_stop):
            raise ValueError(f"Whole-chromosome label does not cover {chrom.name!r}")
        if kind == "chrom-arm-cna":
            arm = layout.bins[i].arm
            if (layout.bins[i + span - 1].arm != arm
                    or (i > chrom.bin_start and layout.bins[i - 1].arm == arm)
                    or (i + span < chrom.bin_stop and layout.bins[i + span].arm == arm)):
                raise ValueError(f"Arm-level label does not cover one entire arm of {chrom.name!r}")
        used_ids.add(event_id)
        i += span


def _stop_at_chromosome(
    layout: GenomeLayout, chromosomes: dict[str, Chromosome], start: int, span: int,
) -> int:
    return min(start + span, chromosomes[layout.bins[start].chromosome].bin_stop)


def _reserve(status: list[CNAStatus], start: int, stop: int, kind: EventLabel, event_id: int) -> None:
    span = stop - start
    status[start:stop] = [(kind, span, event_id)] * span


def _reserve_chromosome_cnas(
    layout: GenomeLayout, status: list[CNAStatus], event_id: int, config: CNAEventConfig, rng: Generator,
) -> int:
    count = config.chrom_cna_no
    if count > len(layout.chromosomes):
        raise ValueError("chrom_cna_no exceeds the number of reference chromosomes")
    if not count:
        return event_id
    for index in rng.choice(len(layout.chromosomes), size=count, replace=False):
        chrom = layout.chromosomes[index]
        start, stop = chrom.bin_start, chrom.bin_stop
        if rng.binomial(1, config.chrom_arm_rate):
            arm = "p" if rng.binomial(1, 0.5) else "q"
            split = next((i for i in range(start, stop) if layout.bins[i].arm == "q"), stop)
            if arm == "p":
                stop = split
            else:
                start = split
            if start < stop:
                _reserve(status, start, stop, "chrom-arm-cna", event_id)
        else:
            _reserve(status, start, stop, "whole-chrom-cna", event_id)
        # A sampled empty arm consumes its ID even when no bin is marked.
        event_id += 1
    return event_id


def _reserve_loh(
    layout: GenomeLayout, chromosomes: dict[str, Chromosome], status: list[CNAStatus],
    parent_status: list[CNAStatus] | None, event_id: int, config: CNAEventConfig, rng: Generator, child: str,
) -> int:
    requested = config.loh_cna_no
    if not requested:
        return event_id
    cnl_count = requested // 3
    kinds: list[Literal["cnl", "cnn"]] = ["cnl"] * cnl_count + ["cnn"] * (requested - cnl_count)
    free = [i for i, label in enumerate(status) if label is None and (parent_status is None or parent_status[i] is None)]
    placed = {"cnl": 0, "cnn": 0}
    rng.shuffle(kinds)
    for kind in kinds:
        available = [i for i in free if status[i] is None]
        if not available:
            break
        rng.shuffle(available)
        for start in available:
            stop = _stop_at_chromosome(layout, chromosomes, start, sample_event_length(config, rng))
            if any(status[i] is not None or (parent_status is not None and parent_status[i] is not None)
                   for i in range(start, stop)):
                continue
            _reserve(status, start, stop, kind, event_id)
            event_id += 1
            placed[kind] += 1
            break
    if sum(placed.values()) < requested:
        logger.warning(
            "%s: LOH placed/requested: cnl: %d/%d, cnn: %d/%d. Some requests had no eligible free span.",
            child, placed["cnl"], cnl_count, placed["cnn"], requested - cnl_count,
        )
    return event_id


def _reserve_ordinary_fragments(
    layout: GenomeLayout, chromosomes: dict[str, Chromosome], status: list[CNAStatus],
    parent_status: list[CNAStatus] | None, event_id: int, config: CNAEventConfig, rng: Generator,
) -> None:
    i = 0
    while i < layout.n_bins:
        if (status[i] is None and (parent_status is None or parent_status[i] is None)
                and rng.binomial(1, config.cna_prob)):
            stop = _stop_at_chromosome(layout, chromosomes, i, sample_event_length(config, rng))
            if all(status[j] is None and (parent_status is None or parent_status[j] is None)
                   for j in range(i, stop)):
                _reserve(status, i, stop, "cna", event_id)
                event_id += 1
                i = stop
                continue
        i += 1
