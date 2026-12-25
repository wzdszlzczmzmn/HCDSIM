"""Build and write one genome without running tree simulation."""

import csv
import logging
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np
from numpy.random import Generator

from ..config import CloneCNASimulationConfig, GenomeInitializationConfig
from ..paths import CloneCNAOutputPaths, GenomeOutputPaths
from .fasta import FastaRecord, read_chromosome, scan_fasta, write_fasta_record
from .haplotype import build_haplotypes, load_candidate_snps, random_candidates
from .layout import GenomeLayout, build_layout
from .state import initialize_normal_cn, validate_cn_state

logger = logging.getLogger(__name__)


@dataclass
class GenomeInitializationResult:
    """The shared layout, reference heterozygosity, normal CN and optional FASTA paths."""

    layout: GenomeLayout
    reference_heterozygous: np.ndarray
    normal_cn: np.ndarray
    maternal_fasta: Path | None
    paternal_fasta: Path | None
    snp_phases_file: Path


def _prepare_reference_haplotypes(
    handle: BinaryIO,
    ref_path: Path,
    records: dict[str, FastaRecord],
    layout: GenomeLayout,
    config: GenomeInitializationConfig | CloneCNASimulationConfig,
    paths: GenomeOutputPaths | CloneCNAOutputPaths,
    rng: Generator,
    reference_heterozygous: np.ndarray,
    external: dict[str, dict[int, tuple[int, int]]] | None,
    *,
    write_haplotype_fasta: bool,
) -> tuple[Path | None, Path | None, Path, list[dict]]:
    maternal_path = paternal_path = None
    phases_path = paths.genome_dir / "snp_phases.csv"
    genome = config.genome
    summaries = []
    with ExitStack() as stack:
        fasta_files = None
        if write_haplotype_fasta:
            maternal_path = paths.genome_dir / "reference_maternal.fasta"
            paternal_path = paths.genome_dir / "reference_paternal.fasta"
            fasta_files = (
                stack.enter_context(maternal_path.open("xb")),
                stack.enter_context(paternal_path.open("xb")),
            )
        phases_file = stack.enter_context(phases_path.open("x", encoding="utf-8", newline=""))
        phases = csv.writer(phases_file, lineterminator="\n")
        phases.writerow(("chromosome", "position", "maternal", "paternal", "phase"))
        for chrom in layout.chromosomes:
            maternal = read_chromosome(handle, ref_path, chrom.name, records[chrom.name])
            if external is None:
                candidates = random_candidates(chrom.length, genome.snp_ratio, rng)
            else:
                sites = external[chrom.name]
                candidates = ((pos, *sites[pos]) for pos in sorted(sites))
            paternal, counts = build_haplotypes(
                maternal, candidates, chrom, genome.bin_size, genome.heho_ratio,
                rng, reference_heterozygous, phases.writerow,
            )
            if fasta_files is not None:
                maternal_file, paternal_file = fasta_files
                write_fasta_record(maternal_file, chrom.name, maternal)
                write_fasta_record(paternal_file, chrom.name, paternal)
            del maternal, paternal

            snp_stats = asdict(counts)
            snp_stats["reference_heterozygous_bin_count"] = int(
                np.count_nonzero(reference_heterozygous[chrom.bin_start:chrom.bin_stop])
            )
            summaries.append({
                "chromosome": chrom.name,
                "length": chrom.length,
                "centromere": chrom.centromere,
                "centromere_source": chrom.centromere_source,
                "bin_count": chrom.bin_stop - chrom.bin_start,
                "snp": snp_stats,
            })
            logger.info(
                "Processed %s: %d bp, %d bins, %d candidates, %d actual heterozygous sites",
                chrom.name, chrom.length, chrom.bin_stop - chrom.bin_start,
                counts.candidate_snp_count, counts.actual_heterozygous_site_count,
            )
    return maternal_path, paternal_path, phases_path, summaries


def _write_layout(
    layout: GenomeLayout, heterozygous: np.ndarray, chromosomes_path: Path, bins_path: Path,
) -> None:
    with chromosomes_path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("chromosome", "length", "centromere", "centromere_source", "bin_start", "bin_stop"))
        for chrom in layout.chromosomes:
            writer.writerow((chrom.name, chrom.length, chrom.centromere, chrom.centromere_source,
                             chrom.bin_start, chrom.bin_stop))

    with bins_path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("bin_id", "chromosome", "start", "end", "arm", "reference_heterozygous"))
        for bin_record, marked in zip(layout.bins, heterozygous, strict=True):
            writer.writerow((bin_record.bin_id, bin_record.chromosome, bin_record.start, bin_record.end,
                             bin_record.arm, int(marked)))


def initialize_genome_data(
    config: GenomeInitializationConfig | CloneCNASimulationConfig,
    paths: GenomeOutputPaths | CloneCNAOutputPaths,
    rng: Generator,
    *,
    write_haplotype_fasta: bool = True,
) -> tuple[GenomeInitializationResult, dict[str, object]]:
    """Build genome data and phases with an explicit RNG and optionally save both FASTAs."""
    genome = config.genome
    ref_path = genome.ref_genome.resolve()
    snp_path = None if genome.snp_list is None else genome.snp_list.resolve()
    with ref_path.open("rb") as handle:
        records, ref_digest = scan_fasta(handle, ref_path, set(genome.chromosomes))
        layout = build_layout(genome, {name: record.length for name, record in records.items()})
        external, ignored, snp_digest = None, 0, None
        if snp_path is not None:
            external, ignored, snp_digest = load_candidate_snps(
                snp_path, {chrom.name: chrom.length for chrom in layout.chromosomes},
            )
        heterozygous = np.zeros(layout.n_bins, dtype=np.bool_)
        maternal_path, paternal_path, phases_path, summaries = _prepare_reference_haplotypes(
            handle, ref_path, records, layout, config, paths, rng, heterozygous, external,
            write_haplotype_fasta=write_haplotype_fasta,
        )

    cn = initialize_normal_cn(layout.n_bins)
    max_cn = config.cna_state.max_cna_value
    validate_cn_state(cn, layout.n_bins, max_cn)

    chromosomes_path = paths.genome_dir / "chromosomes.csv"
    bins_path = paths.genome_dir / "bins.csv"
    cn_path = paths.profile_dir / "normal_cn.npy"
    _write_layout(layout, heterozygous, chromosomes_path, bins_path)
    with cn_path.open("xb") as handle:
        np.save(handle, cn, allow_pickle=False)
    heterozygous.setflags(write=False)

    result = GenomeInitializationResult(layout, heterozygous, cn, maternal_path, paternal_path, phases_path)
    fasta_artifacts = {}
    if maternal_path is not None and paternal_path is not None:
        fasta_artifacts = {"maternal_fasta": str(maternal_path), "paternal_fasta": str(paternal_path)}
    metadata = {
        "reference_fasta_path": str(ref_path),
        "reference_fasta_sha256": ref_digest,
        "snp_source": "random" if snp_path is None else "external",
        "snp_list_path": None if snp_path is None else str(snp_path),
        "snp_list_sha256": snp_digest,
        "ignored_snp_records": ignored,
        "chromosome_order": genome.chromosomes,
        "chromosome_count": len(layout.chromosomes),
        "total_bp": sum(chrom.length for chrom in layout.chromosomes),
        "bin_size": genome.bin_size,
        "bin_count": layout.n_bins,
        "chromosome_stats": summaries,
        "snp_totals": {
            key: sum(summary["snp"][key] for summary in summaries) for key in summaries[0]["snp"]
        },
        "normal_cn": {
            "shape": list(cn.shape), "dtype": str(cn.dtype),
            "haplotypes": ["maternal", "paternal"], "max_cna_value": max_cn,
        },
        "artifacts": {
            "chromosomes": str(chromosomes_path), "bins": str(bins_path),
            **fasta_artifacts,
            "snp_phases": str(phases_path), "normal_cn": str(cn_path),
            "config": str(paths.config_file), "log": str(paths.log_file),
        },
    }
    return result, metadata
