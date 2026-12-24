"""Sample candidate SNPs and construct phased reference haplotypes."""

import hashlib
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.random import Generator

from .layout import Chromosome

ALLELES = b"ATCG"
Candidate = tuple[int, int, int]
PhaseRow = tuple[str, int, str, str, str]


@dataclass(frozen=True, slots=True)
class SNPStatistics:
    candidate_snp_count: int
    ambiguous_candidate_count: int
    eligible_candidate_count: int
    heterozygosity_draw_hits: int
    actual_heterozygous_site_count: int


def random_candidates(length: int, ratio: float, rng: Generator) -> Iterator[Candidate]:
    """Sample distinct 1-based positions and ordered pairs of distinct bases."""
    # Sampling and allele model from HCDSIM utils.randomSNPList(),
    # commit c0925e771d9075837b9521670b132e61d63071aa, utils.py lines 122–126.
    count = round(length * ratio)
    if not count:
        return
    positions = rng.choice(length, size=count, replace=False, shuffle=False)
    positions.sort()
    first = rng.integers(0, 4, size=count, dtype=np.uint8)
    second = rng.integers(0, 3, size=count, dtype=np.uint8)
    second += second >= first
    for pos, first_index, second_index in zip(positions, first, second, strict=True):
        yield int(pos) + 1, ALLELES[first_index], ALLELES[second_index]


def load_candidate_snps(
    path: Path, lengths: Mapping[str, int],
) -> tuple[dict[str, dict[int, tuple[int, int]]], int, str]:
    """Read valid external candidates for selected chromosomes and hash the full input."""
    candidates: dict[str, dict[int, tuple[int, int]]] = {name: {} for name in lengths}
    digest = hashlib.sha256()
    ignored = 0
    with path.open("rb") as handle:
        for line_no, raw in enumerate(handle, start=1):
            digest.update(raw)
            try:
                line = raw.decode("utf-8").rstrip("\r\n")
            except UnicodeDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: candidate SNP file must be UTF-8") from exc
            if not line.strip():
                continue
            fields = line.split("\t")
            if len(fields) != 4:
                raise ValueError(f"{path}:{line_no}: expected four tab-separated SNP columns")
            name, coord, *bases = fields
            if not name or any(char.isspace() or char == "\0" for char in name):
                raise ValueError(f"{path}:{line_no}: invalid SNP chromosome name")
            try:
                position = int(coord)
            except ValueError as exc:
                raise ValueError(f"{path}:{line_no}: invalid SNP position {coord!r}") from exc
            if not coord.isascii() or not coord.isdecimal() or position < 1:
                raise ValueError(f"{path}:{line_no}: SNP position must be a positive integer")
            a1, a2 = (base.upper() for base in bases)
            if any(len(base) != 1 or base not in "ACGT" for base in (a1, a2)):
                raise ValueError(f"{path}:{line_no}: SNP alleles must each be one of A/C/G/T")
            if name not in lengths:
                ignored += 1
                continue
            if position > lengths[name]:
                raise ValueError(
                    f"{path}:{line_no}: SNP position {position} on {name!r} is outside [1, {lengths[name]}]"
                )
            if position in candidates[name]:
                raise ValueError(f"{path}:{line_no}: duplicate SNP position {name}:{position}")
            candidates[name][position] = (ord(a1), ord(a2))
    return candidates, ignored, digest.hexdigest()


def build_haplotypes(
    maternal: bytearray,
    candidates: Iterable[Candidate],
    chromosome: Chromosome,
    bin_size: int,
    heho_ratio: float,
    rng: Generator,
    reference_heterozygous: np.ndarray,
    write_phase: Callable[[PhaseRow], object],
) -> tuple[bytearray, SNPStatistics]:
    """Turn an owned reference buffer into maternal DNA and return paternal DNA and counts.

    Candidates occupy distinct, valid positions. The maternal buffer still
    contains the reference base at each position when that candidate is processed.
    """
    paternal = maternal.copy()
    total = ambiguous = hits = actual = 0
    for position, a1, a2 in candidates:
        total += 1
        index = position - 1
        ref = maternal[index]
        if ref not in ALLELES:
            ambiguous += 1
            continue
        if rng.random() >= heho_ratio:
            continue
        hits += 1

        # HCDSIM _buildGenome() lines 370–391, same fixed commit as above.
        if rng.random() < 0.5:
            paternal[index] = a1 if a1 != ref else a2
            phase = "0|1"
        else:
            maternal[index] = a2 if a2 != ref else a1
            phase = "1|0"
        if maternal[index] == paternal[index]:
            continue

        actual += 1
        reference_heterozygous[chromosome.bin_start + index // bin_size] = True
        write_phase((chromosome.name, position, chr(maternal[index]), chr(paternal[index]), phase))

    return paternal, SNPStatistics(total, ambiguous, total - ambiguous, hits, actual)
