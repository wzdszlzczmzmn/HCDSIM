"""Shared coordinates for the selected reference chromosomes."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..config import GenomeConfig

# Approximations used by HCDSIM _split_chr_to_bins(), commit
# c0925e771d9075837b9521670b132e61d63071aa, main.py lines 465–485.
# See the repository LICENSE for the original notice.
CENTROMERES = {
    "hg19": {
        "chr1": 125200000, "chr2": 93650000, "chr3": 90900000,
        "chr4": 50450000, "chr5": 48400000, "chr6": 61000000,
        "chr7": 59850000, "chr8": 45600000, "chr9": 49000000,
        "chr10": 40150000, "chr11": 53650000, "chr12": 35750000,
        "chr13": 17900000, "chr14": 17600000, "chr15": 18250000,
        "chr16": 36600000, "chr17": 24000000, "chr18": 17200000,
        "chr19": 26500000, "chr20": 27500000, "chr21": 12600000,
        "chr22": 15050000, "chrX": 60550000, "chrY": 12500000,
    },
    "hg38": {
        "chr1": 123400000, "chr2": 93900000, "chr3": 90900000,
        "chr4": 50000000, "chr5": 48750000, "chr6": 60550000,
        "chr7": 60100000, "chr8": 45200000, "chr9": 43850000,
        "chr10": 39800000, "chr11": 53400000, "chr12": 35500000,
        "chr13": 17700000, "chr14": 17150000, "chr15": 19000000,
        "chr16": 36850000, "chr17": 25050000, "chr18": 18450000,
        "chr19": 26150000, "chr20": 28050000, "chr21": 11950000,
        "chr22": 15550000, "chrX": 60950000, "chrY": 10450000,
    },
}


@dataclass(frozen=True, slots=True)
class Chromosome:
    """Chromosome metadata and its half-open range of global bin indices."""

    name: str
    length: int
    centromere: int
    centromere_source: str
    bin_start: int
    bin_stop: int


@dataclass(frozen=True, slots=True)
class Bin:
    """One bin with a global ID and 1-based inclusive physical coordinates."""

    bin_id: int
    chromosome: str
    start: int
    end: int
    arm: str


@dataclass(frozen=True, slots=True)
class GenomeLayout:
    """Ordered coordinates shared by the reference and all CN states."""

    chromosomes: tuple[Chromosome, ...]
    bins: tuple[Bin, ...]

    @property
    def n_bins(self) -> int:
        return len(self.bins)


def build_layout(config: "GenomeConfig", lengths: Mapping[str, int]) -> GenomeLayout:
    """Resolve centromeres and tile every selected chromosome in config order."""
    missing = [name for name in config.chromosomes if name not in lengths]
    if missing:
        raise ValueError(f"Reference FASTA {config.ref_genome} is missing selected chromosomes: {missing!r}")

    chromosomes: list[Chromosome] = []
    bins: list[Bin] = []
    for name in config.chromosomes:
        length = lengths[name]
        if name in config.centromeres:
            position = config.centromeres[name]
            source = "user"
        else:
            position = CENTROMERES[config.genome_version][name]
            source = f"builtin_{config.genome_version}"
        if not 1 <= position <= length:
            raise ValueError(
                f"Centromere {position} for {name!r} ({source}) is outside [1, {length}]"
            )

        bin_start = len(bins)
        for start in range(1, length + 1, config.bin_size):
            end = min(start + config.bin_size - 1, length)
            arm = "p" if start + end < 2 * position else "q"
            bins.append(Bin(len(bins), name, start, end, arm))
        chromosomes.append(Chromosome(name, length, position, source, bin_start, len(bins)))

    return GenomeLayout(tuple(chromosomes), tuple(bins))
