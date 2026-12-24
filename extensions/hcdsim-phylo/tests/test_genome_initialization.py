import csv
import hashlib
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from hcdsim_phylo.config import (
    CNAStateConfig,
    GenomeConfig,
    GenomeInitializationConfig,
    OutputConfig,
)
from hcdsim_phylo.simulation import GenomeInitializationResult, initialize_genome

ARTIFACTS = (
    "genome/chromosomes.csv",
    "genome/bins.csv",
    "genome/reference_maternal.fasta",
    "genome/reference_paternal.fasta",
    "genome/snp_phases.csv",
    "profile/normal_cn.npy",
)


@pytest.fixture
def genome_input(tmp_path):
    path = tmp_path / "reference.fa"
    path.write_bytes(b">chrA another label\nacg\nTAnT\n>chrSkip\nAC\n>chrB first result\r\nTNRAC\r\nGACGT")
    return path


def _config(reference, outdir, snp_list=None, *, seed=42, ratio=1.0):
    return GenomeInitializationConfig(
        output=OutputConfig(outdir=outdir),
        genome=GenomeConfig(
            ref_genome=reference, chromosomes=["chrB", "chrA"], genome_version="custom",
            centromeres={"chrB": 6, "chrA": 2}, bin_size=3, snp_ratio=ratio,
            heho_ratio=1, snp_list=snp_list,
        ),
        cna_state=CNAStateConfig(max_cna_value=8),
        random_seed=seed,
    )


def _metadata(root):
    return json.loads((root / "metadata.json").read_text(encoding="utf-8"))


def _read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _read_fasta(path):
    sequences = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith(">"):
            name = line[1:].split()[0]
            assert name not in sequences
            sequences[name] = ""
        else:
            assert 0 < len(line) <= 80
            sequences[name] += line.strip().upper()
    return sequences


def _check_outputs(output, reference, result):
    assert {p.relative_to(output).as_posix() for p in output.rglob("*") if p.is_file()} == {
        *ARTIFACTS, "config.json", "metadata.json", "logs/simulation.log",
    }
    ref = _read_fasta(reference)
    maternal = _read_fasta(result.maternal_fasta)
    paternal = _read_fasta(result.paternal_fasta)
    chromosomes = _read_csv(output / ARTIFACTS[0])
    bins = _read_csv(output / ARTIFACTS[1])
    phases = _read_csv(result.snp_phases_file)

    expected_phases = []
    expected_heterozygous = []
    assert [r["chromosome"] for r in chromosomes] == list(maternal) == list(paternal) == ["chrB", "chrA"]
    assert [r["bin_id"] for r in bins] == list(map(str, range(len(result.layout.bins))))
    for chrom_record, chrom in zip(chromosomes, result.layout.chromosomes, strict=True):
        name = chrom_record["chromosome"]
        assert chrom_record["centromere_source"] == "user"
        assert chrom_record["centromere"] == str(chrom.centromere)
        assert len(maternal[name]) == len(paternal[name]) == len(ref[name]) == int(chrom_record["length"])
        for i, (r, m, p) in enumerate(zip(ref[name], maternal[name], paternal[name], strict=True), start=1):
            if m != p:
                assert r in "ACGT" and r in (m, p)
                phase = "0|1" if m == r else "1|0"
                expected_phases.append(
                    {"chromosome": name, "position": str(i), "maternal": m, "paternal": p, "phase": phase},
                )
            else:
                assert r == m == p

        start, stop = int(chrom_record["bin_start"]), int(chrom_record["bin_stop"])
        assert (start, stop) == (chrom.bin_start, chrom.bin_stop)
        next_base = 1
        for b, row in zip(result.layout.bins[start:stop], bins[start:stop], strict=True):
            assert (row["chromosome"], row["start"], row["end"], row["arm"]) == (
                b.chromosome, str(b.start), str(b.end), b.arm,
            )
            assert row["chromosome"] == name and b.start == next_base
            next_base = b.end + 1
            marked = maternal[name][b.start - 1:b.end] != paternal[name][b.start - 1:b.end]
            expected_heterozygous.append(marked)
            assert row["reference_heterozygous"] == str(int(marked))
        assert next_base == len(ref[name]) + 1

        for lo in range(start, stop):
            for hi in range(lo + 1, stop + 1):
                left = result.layout.bins[lo].start - 1
                right = result.layout.bins[hi - 1].end
                assert bool(result.reference_heterozygous[lo:hi].any()) == (
                    maternal[name][left:right] != paternal[name][left:right]
                )
    assert phases == expected_phases
    assert result.reference_heterozygous.tolist() == expected_heterozygous
    assert result.reference_heterozygous.dtype == np.bool_
    assert not result.reference_heterozygous.flags.writeable
    cn = np.load(output / ARTIFACTS[-1], allow_pickle=False)
    assert cn.shape == (len(bins), 2) and cn.dtype == np.int32
    assert np.array_equal(cn, result.normal_cn)
    assert np.all(cn == 1)
    assert result.maternal_fasta.is_absolute()
    assert result.paternal_fasta.is_absolute()
    assert result.snp_phases_file.is_absolute()

    metadata = _metadata(output)
    assert metadata["run_mode"] == "genome-init"
    assert metadata["genome_seed_spawn_key"] == [3] and metadata["bit_generator"] == "PCG64"
    assert metadata["reference_fasta_sha256"] == hashlib.sha256(reference.read_bytes()).hexdigest()
    assert metadata["reference_fasta_path"] == str(reference.resolve())
    assert metadata["chromosome_count"] == 2 and metadata["chromosome_order"] == ["chrB", "chrA"]
    assert metadata["total_bp"] == 17 and metadata["bin_count"] == len(bins)
    assert metadata["normal_cn"] == {
        "shape": [len(bins), 2], "dtype": "int32", "haplotypes": ["maternal", "paternal"], "max_cna_value": 8,
    }
    assert all(Path(p).is_file() for p in metadata["artifacts"].values())
    assert metadata["snp_totals"]["actual_heterozygous_site_count"] == len(phases)
    assert metadata["snp_totals"]["reference_heterozygous_bin_count"] == sum(expected_heterozygous)
    for chrom_stats, chrom in zip(metadata["chromosome_stats"], result.layout.chromosomes, strict=True):
        assert chrom_stats["chromosome"] == chrom.name and chrom_stats["length"] == chrom.length
        assert chrom_stats["snp"]["actual_heterozygous_site_count"] == sum(
            row["chromosome"] == chrom.name for row in expected_phases
        )
        assert chrom_stats["snp"]["reference_heterozygous_bin_count"] == sum(
            expected_heterozygous[chrom.bin_start:chrom.bin_stop],
        )


def _cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "hcdsim_phylo.cli", "genome-init", *map(str, args)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
    )


def _compare_artifacts(first, second):
    for relative in ARTIFACTS:
        assert (first / relative).read_bytes() == (second / relative).read_bytes(), relative


@pytest.mark.parametrize("source", ["random", "external"])
def test_genome_api_cli_consistency_and_reference_truth(tmp_path, monkeypatch, genome_input, source):
    monkeypatch.chdir(tmp_path)
    snp_argument = []
    snp_input = None
    if source == "external":
        snp_input = Path("candidates.tsv")
        snp_input.write_text(
            "chrB\t10\tT\tT\nchrA\t7\tA\tG\nchrSkip\t99\tA\tC\n"
            "chrB\t2\tG\tT\nchrB\t4\tA\tT\nchrB\t1\tA\tT\n",
            encoding="utf-8",
        )
        snp_argument = ["--snp-list", snp_input]

    api_output = tmp_path / "api"
    config = _config(Path("reference.fa"), api_output, snp_input)
    result = initialize_genome(config)
    assert isinstance(result, GenomeInitializationResult)
    _check_outputs(api_output, genome_input, result)
    snapshot = json.loads((api_output / "config.json").read_text(encoding="utf-8"))
    assert snapshot["genome"]["ref_genome"] == str(genome_input)
    assert snapshot["genome"]["snp_list"] == (None if snp_input is None else str(snp_input.resolve()))
    assert config.genome.ref_genome == Path("reference.fa")

    metadata = _metadata(api_output)
    assert metadata["snp_source"] == source
    if snp_input is None:
        assert metadata["snp_list_sha256"] is None
        assert metadata["ignored_snp_records"] == 0
        assert list(metadata["snp_totals"].values())[:5] == [17, 3, 14, 14, 14]
    else:
        assert metadata["snp_list_sha256"] == hashlib.sha256(snp_input.read_bytes()).hexdigest()
        assert metadata["ignored_snp_records"] == 1
        assert list(metadata["snp_totals"].values())[:5] == [5, 1, 4, 4, 3]
        reversed_input = Path("reversed.tsv")
        reversed_input.write_text(
            "\n".join(reversed(snp_input.read_text(encoding="utf-8").splitlines())) + "\n",
            encoding="utf-8",
        )
        sorted_output = tmp_path / "reversed"
        initialize_genome(_config(genome_input, sorted_output, reversed_input, ratio=0))
        _compare_artifacts(api_output, sorted_output)
        assert _metadata(sorted_output)["snp_list_sha256"] != metadata["snp_list_sha256"]

    cli_output = tmp_path / "cli"
    completed = _cli(
        "--ref-genome", genome_input, "--chromosomes", "chrB", "chrA", "--genome-version", "CUSTOM",
        "--centromere", "chrB=6", "--centromere", "chrA=2", "--bin-size", 3, "--snp-ratio", 1,
        "--heho-ratio", 1, "--random-seed", 42, "--max-cna-value", 8, "--outdir", cli_output, *snp_argument,
    )
    assert completed.returncode == 0, completed.stderr
    _compare_artifacts(api_output, cli_output)


def test_seedless_replays_and_leaves_global_rngs_unchanged(tmp_path, genome_input):
    python_before = random.getstate()
    numpy_before = np.random.get_state()
    first = tmp_path / "first"
    initialize_genome(_config(genome_input, first, seed=None))
    metadata = _metadata(first)
    effective_seed = metadata["effective_random_seed"]
    assert metadata["requested_random_seed"] is None and 0 <= effective_seed < 2**128
    assert json.loads((first / "config.json").read_text(encoding="utf-8"))["random_seed"] is None

    replay = tmp_path / "replay"
    initialize_genome(_config(genome_input, replay, seed=effective_seed))
    _compare_artifacts(first, replay)
    assert random.getstate() == python_before
    numpy_after = np.random.get_state()
    assert numpy_after[0] == numpy_before[0] and numpy_after[2:] == numpy_before[2:]
    assert np.array_equal(numpy_after[1], numpy_before[1])


def test_zero_candidates_has_header_and_identical_haplotypes(tmp_path, genome_input):
    output = tmp_path / "output"
    result = initialize_genome(_config(genome_input, output, ratio=0))
    assert result.maternal_fasta.read_bytes() == result.paternal_fasta.read_bytes()
    assert result.snp_phases_file.read_bytes() == b"chromosome,position,maternal,paternal,phase\n"
    assert not result.reference_heterozygous.any()


@pytest.mark.parametrize("invalid_update", [True, -1])
def test_runtime_revalidates_bypassed_genome_model(tmp_path, genome_input, invalid_update):
    output = tmp_path / "output"
    config = _config(genome_input, output)
    config.genome = config.genome.model_copy(update={"bin_size": invalid_update})
    with pytest.raises(ValidationError, match="bin_size"):
        initialize_genome(config)
    assert not output.exists()


def test_rejects_nonempty_output_without_overwriting(tmp_path, genome_input):
    output = tmp_path / "output"
    output.mkdir()
    existing = output / "config.json"
    existing.write_bytes(b"existing")
    with pytest.raises(FileExistsError, match="not empty"):
        initialize_genome(_config(genome_input, output))
    assert list(output.iterdir()) == [existing]
    assert existing.read_bytes() == b"existing"


@pytest.mark.parametrize("invalid_input", ["FASTA", "SNP", "centromere"])
def test_invalid_content_does_not_publish_metadata(tmp_path, genome_input, invalid_input):
    output = tmp_path / "output"
    snps = None
    if invalid_input == "FASTA":
        genome_input.write_bytes(b">chrA\nAGC\n>chrB\nAZ\n")
    elif invalid_input == "SNP":
        snps = tmp_path / "invalid.tsv"
        snps.write_bytes(b"chrA\t100\tA\tT\n")
    config = _config(genome_input, output, snps)
    if invalid_input == "centromere":
        config.genome.centromeres["chrA"] = 8
    before = genome_input.read_bytes()
    with pytest.raises(ValueError, match="invalid DNA|outside"):
        initialize_genome(config)
    assert not (output / "metadata.json").exists()
    assert genome_input.read_bytes() == before


@pytest.mark.parametrize("filename", ["bins.csv", "metadata.json"])
def test_io_failure_does_not_publish_metadata(tmp_path, monkeypatch, genome_input, filename):
    output = tmp_path / "output"
    real_open = Path.open

    class FailingMetadata:
        def __init__(self, file):
            self.file = file

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.file.close()

        def write(self, content):
            self.file.write(content[:20])
            raise OSError("injected write failure")

    def failing_open(path, mode="r", *args, **kwargs):
        if mode == "x" and path.name == filename:
            if filename == "metadata.json":
                return FailingMetadata(real_open(path, mode, *args, **kwargs))
            raise OSError("injected write failure")
        return real_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", failing_open)
    with pytest.raises(OSError, match="injected write failure"):
        initialize_genome(_config(genome_input, output))
    assert not (output / "metadata.json").exists()
    assert "injected write failure" in (output / "logs/simulation.log").read_text(encoding="utf-8")


def test_cli_reports_repeated_centromere_before_creating_outputs(tmp_path, genome_input):
    output = tmp_path / "output"
    completed = _cli(
        "--ref-genome", genome_input, "--outdir", output, "--centromere", "chrB=1", "--centromere", "chrB=2",
    )
    assert completed.returncode == 2
    assert "duplicate --centromere" in completed.stderr
    assert not output.exists()
