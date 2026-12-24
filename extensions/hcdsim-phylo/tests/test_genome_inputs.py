import hashlib
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest

from hcdsim_phylo.genome.fasta import read_chromosome, scan_fasta, write_fasta_record
from hcdsim_phylo.genome.haplotype import (
    build_haplotypes,
    load_candidate_snps,
    random_candidates,
)
from hcdsim_phylo.genome.layout import Chromosome


def test_fasta_mixed_newlines_uppercase_and_random_access():
    data = b"\r\n >chrB a description\r\n aC\n\nGT \r\n>chrA\nnRYswkmbdhv"
    source = BytesIO(data)
    path = Path("test.fa")
    records, digest = scan_fasta(source, path, {"chrA", "chrB"})
    assert list(records) == ["chrB", "chrA"]
    assert digest == hashlib.sha256(data).hexdigest()
    assert read_chromosome(source, path, "chrA", records["chrA"]) == b"NRYSWKMBDHV"
    assert read_chromosome(source, path, "chrB", records["chrB"]) == b"ACGT"


def test_fasta_uses_utf8_names_and_80_base_wrapping():
    handle = BytesIO()
    write_fasta_record(handle, "染色体", bytearray(b"A" * 161))
    lines = handle.getvalue().split(b"\n")
    assert lines[0].decode() == ">染色体"
    assert list(map(len, lines[1:])) == [80, 80, 1, 0]


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (b"", "no records"), (b"ACGT\n>chrA\nAC", "sequence before"),
        (b">   \nAC", "identifier"), (b">chrA\nAC\n>chrA description\nAC", "duplicate"),
        (b">chrA\n\n>chrB\nAC", "empty FASTA record"), (b">chrA\nAC\n>chrB", "empty FASTA record"),
        (b">chrA\nA G", "invalid DNA"), (b">chrA\nAU", "invalid DNA"),
        (b">\xff\nAG", "must be UTF-8"),
    ],
)
def test_fasta_invalid_records(data, message):
    with pytest.raises(ValueError, match=rf"test\.fa.*{message}"):
        scan_fasta(BytesIO(data), Path("test.fa"), {"chrA"})


@pytest.mark.parametrize("changed", [b">chrB\nAC", b">chrA\nA", b">chrA\nACT"])
def test_fasta_detects_record_changed_during_run(changed):
    path = Path("test.fa")
    original, _ = scan_fasta(BytesIO(b">chrA\nAC"), path, {"chrA"})
    with pytest.raises(ValueError, match="changed since scanning"):
        read_chromosome(BytesIO(changed), path, "chrA", original["chrA"])


@pytest.mark.parametrize(("length", "ratio", "n_expected"), [(10, 0, 0), (1, 0.5, 0), (5, 0.5, 2), (7, 0.5, 4), (7, 1, 7)])
def test_random_candidates_count_order_uniqueness_and_replay(length, ratio, n_expected):
    one = list(random_candidates(length, ratio, np.random.default_rng(42)))
    assert one == list(random_candidates(length, ratio, np.random.default_rng(42)))
    assert len(one) == n_expected
    positions = [pos for pos, _, _ in one]
    assert positions == sorted(set(positions))
    assert all(1 <= pos <= length and a != b and a in b"ACGT" and b in b"ACGT" for pos, a, b in one)
    if ratio == 1:
        assert positions == list(range(1, length + 1))


def test_external_candidates_ignores_unselected_and_allows_identical_bases(tmp_path):
    path = tmp_path / "candidates.tsv"
    content = b"chrB\t9000\tT\tC\r\nchrA\t2\ta\ta\n\t\nchrA\t1\tc\tg"
    path.write_bytes(content)
    result, ignored, digest = load_candidate_snps(path, {"chrA": 2, "chrC": 1})
    assert result == {"chrA": {1: (ord("C"), ord("G")), 2: (ord("A"), ord("A"))}, "chrC": {}}
    assert ignored == 1
    assert digest == hashlib.sha256(content).hexdigest()


def test_empty_external_candidates(tmp_path):
    path = tmp_path / "empty.tsv"
    path.touch()
    assert load_candidate_snps(path, {"chrA": 2})[:2] == ({"chrA": {}}, 0)


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("chrZ\t99\tA", "four tab-separated"), ("\t1\tA\tT", "chromosome name"),
        ("chrZ\t0\tA\tT", "positive integer"), ("chrA\t-1\tA\tT", "positive integer"),
        ("chrA\tx\tA\tT", "invalid SNP position"), ("chrA\t1.0\tA\tT", "invalid SNP position"),
        ("chrA\t3\tA\tT", "outside"), ("chrA\t1\tA\tT", "duplicate"),
        ("chrZ\t999\tA\tN", "must each be"), ("chrA\t2\tGA\tT", "must each be"),
    ],
)
def test_invalid_external_candidates_have_context(tmp_path, line, message):
    path = tmp_path / "candidates.tsv"
    path.write_text("chrA\t1\tC\tG\n" + line, encoding="utf-8")
    with pytest.raises(ValueError, match=rf"candidates\.tsv:2:.*{message}"):
        load_candidate_snps(path, {"chrA": 2})


class Draws:
    def __init__(self, values):
        self.values = iter(values)

    def random(self):
        return next(self.values)


@pytest.mark.parametrize(
    ("base", "pair", "ratio", "draws", "expected", "phase", "hits", "ambiguous"),
    [
        ("A", "GT", 1, [0.4, 0.4], ("A", "G"), "0|1", 1, 0),
        ("A", "AT", 1, [0.4, 0.4], ("A", "T"), "0|1", 1, 0),
        ("A", "GT", 1, [0.4, 0.5], ("T", "A"), "1|0", 1, 0),
        ("A", "GA", 1, [0.4, 0.5], ("G", "A"), "1|0", 1, 0),
        ("A", "AA", 1, [0.4, 0.4], ("A", "A"), None, 1, 0),
        ("A", "CC", 1, [0.4, 0.4], ("A", "C"), "0|1", 1, 0),
        ("A", "GT", 0, [0.0], ("A", "A"), None, 0, 0),
        ("A", "GT", 0.5, [0.5], ("A", "A"), None, 0, 0),
        ("N", "GT", 1, [], ("N", "N"), None, 0, 1),
        ("R", "GT", 1, [], ("R", "R"), None, 0, 1),
    ],
)
def test_haplotype_candidate_preference_and_actual_phasing(base, pair, ratio, draws, expected, phase, hits, ambiguous):
    maternal = bytearray(base.encode())
    heterozygous = np.zeros(4, dtype=np.bool_)
    phases = []
    chrom = Chromosome("chrOther", 1, 1, "user", 3, 4)
    paternal, stats = build_haplotypes(
        maternal, [(1, *pair.encode())], chrom, 3, ratio, Draws(draws), heterozygous, phases.append,
    )
    assert (maternal.decode(), paternal.decode()) == expected
    assert heterozygous.tolist() == [False, False, False, phase is not None]
    assert phases == ([] if phase is None else [("chrOther", 1, *expected, phase)])
    assert stats.candidate_snp_count == 1
    assert stats.ambiguous_candidate_count == ambiguous
    assert stats.eligible_candidate_count == 1 - ambiguous
    assert stats.heterozygosity_draw_hits == hits
    assert stats.actual_heterozygous_site_count == (phase is not None)
