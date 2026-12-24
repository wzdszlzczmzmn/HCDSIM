import numpy as np
import pytest
from pydantic import ValidationError

from hcdsim_phylo.config import (
    CNAStateConfig,
    GenomeConfig,
    GenomeInitializationConfig,
)
from hcdsim_phylo.genome.layout import CENTROMERES, build_layout
from hcdsim_phylo.genome.state import initialize_normal_cn, validate_cn_state


@pytest.fixture
def reference(tmp_path):
    path = tmp_path / "reference.fa"
    path.write_bytes(b">chr1\nACGT\n")
    return path


def test_genome_defaults_and_independent_config_objects(reference):
    config = GenomeInitializationConfig(genome=GenomeConfig(ref_genome=reference))
    other = GenomeInitializationConfig(genome=GenomeConfig(ref_genome=reference))
    assert config.genome.chromosomes == [f"chr{i}" for i in range(1, 23)]
    assert config.genome.genome_version == "hg38"
    assert config.genome.bin_size == 100_000
    assert config.genome.snp_list is None
    assert config.genome.snp_ratio == 0.001
    assert config.genome.heho_ratio == 0.67
    assert config.genome.centromeres == {}
    assert config.cna_state.max_cna_value == 10
    assert config.random_seed is None
    assert config.output.outdir.name == "output"

    config.genome.chromosomes.pop()
    config.genome.centromeres["chr1"] = 2
    config.cna_state.max_cna_value = 2
    assert len(other.genome.chromosomes) == 22
    assert other.genome.centromeres == {}
    assert other.cna_state.max_cna_value == 10


@pytest.mark.parametrize(
    "fields",
    [
        {"chromosomes": []}, {"chromosomes": ["chr1", "chr1"]},
        {"chromosomes": [""]}, {"chromosomes": ["chr 1"]},
        {"chromosomes": [b"chr1"]}, {"chromosomes": ["1"]},
        {"chromosomes": ["chr1"], "genome_version": "custom"},
        {"genome_version": "hg37"}, {"centromeres": {"other": 1}},
        {"centromeres": {"chr1": 0}}, {"centromeres": {"chr1": True}},
        {"centromeres": {"chr1": "2"}}, {"centromeres": {"chr1": 2.0}},
        {"bin_size": 0}, {"bin_size": True}, {"bin_size": "100kb"},
        {"bin_size": 12.0}, {"snp_ratio": -0.1}, {"snp_ratio": float("nan")},
        {"snp_ratio": True}, {"heho_ratio": "0.5"}, {"heho_ratio": float("inf")},
        {"heho_ratio": 1.1}, {"unknown_option": 1},
    ],
)
def test_invalid_genome_parameters(reference, fields):
    with pytest.raises(ValidationError):
        GenomeConfig(ref_genome=reference, **fields)


def test_configuration_requires_input_files(reference):
    missing = reference.with_name("absent.fa")
    with pytest.raises(ValidationError, match="ref_genome"):
        GenomeConfig(ref_genome=missing)
    with pytest.raises(ValidationError, match="snp_list"):
        GenomeConfig(ref_genome=reference, snp_list=reference.parent)


@pytest.mark.parametrize("value", [1, 2**31, True, 10.0, "10"])
def test_invalid_copy_limit(value):
    with pytest.raises(ValidationError, match="max_cna_value"):
        CNAStateConfig(max_cna_value=value)


@pytest.mark.parametrize("seed", [-1, True, 1.0, "1"])
def test_invalid_random_seed(reference, seed):
    with pytest.raises(ValidationError, match="random_seed"):
        GenomeInitializationConfig(genome=GenomeConfig(ref_genome=reference), random_seed=seed)


@pytest.mark.parametrize(
    ("length", "bounds"),
    [
        (1, [(1, 1)]), (99, [(1, 99)]), (100, [(1, 100)]),
        (101, [(1, 100), (101, 101)]), (200, [(1, 100), (101, 200)]),
        (201, [(1, 100), (101, 200), (201, 201)]),
    ],
)
def test_bin_endpoint_coverage(reference, length, bounds):
    config = GenomeConfig(
        ref_genome=reference, chromosomes=["chr1"], centromeres={"chr1": 1}, bin_size=100,
    )
    layout = build_layout(config, {"chr1": length})
    assert [(b.start, b.end) for b in layout.bins] == bounds
    assert all(b.arm == "q" for b in layout.bins)
    assert [b.bin_id for b in layout.bins] == list(range(len(bounds)))


def test_bin_ids_order_and_centromere_midpoint(reference):
    config = GenomeConfig(
        ref_genome=reference, chromosomes=["scaffold", "chr1"], genome_version="CUSTOM",
        centromeres={"scaffold": 3, "chr1": 4}, bin_size=5,
    )
    layout = build_layout(config, {"chr1": 5, "scaffold": 6})
    assert [(c.name, c.bin_start, c.bin_stop, c.centromere_source) for c in layout.chromosomes] == [
        ("scaffold", 0, 2, "user"), ("chr1", 2, 3, "user"),
    ]
    assert [(b.bin_id, b.chromosome, b.start, b.end, b.arm) for b in layout.bins] == [
        (0, "scaffold", 1, 5, "q"), (1, "scaffold", 6, 6, "q"), (2, "chr1", 1, 5, "p"),
    ]
    with pytest.raises(ValueError, match="missing selected chromosomes.*scaffold"):
        build_layout(config, {"chr1": 5})
    with pytest.raises(ValueError, match=r"Centromere 3.*outside \[1, 2\]"):
        build_layout(config, {"chr1": 5, "scaffold": 2})


@pytest.mark.parametrize(("version", "expected"), [("HG19", 125200000), ("hg38", 123400000)])
def test_builtin_centromere_and_user_override(reference, version, expected):
    config = GenomeConfig(ref_genome=reference, chromosomes=["chr1"], genome_version=version, bin_size=20**7)
    layout = build_layout(config, {"chr1": 200_000_000})
    assert layout.chromosomes[0].centromere == expected
    assert layout.chromosomes[0].centromere_source == f"builtin_{version.lower()}"
    assert set(CENTROMERES[version.lower()]) == {*(f"chr{i}" for i in range(1, 23)), "chrX", "chrY"}

    config.centromeres = {"chr1": 4}
    override = build_layout(config, {"chr1": 5})
    assert (override.chromosomes[0].centromere, override.chromosomes[0].centromere_source) == (4, "user")


def test_normal_state_independent_and_allows_total_endpoints():
    first = initialize_normal_cn(2)
    second = initialize_normal_cn(2)
    assert first.shape == (2, 2) and first.dtype == np.int32
    assert first.flags.owndata and first.flags.writeable
    assert not np.shares_memory(first, second)
    first[0] = (0, 0)
    first[1] = (4, 6)
    validate_cn_state(first, 2, 10)
    assert second.tolist() == [[1, 1], [1, 1]]
    assert first.tolist() == [[0, 0], [4, 6]]


@pytest.mark.parametrize("n_bins", [0, -1, 1.0, True])
def test_invalid_bin_count(n_bins):
    with pytest.raises(ValueError, match="n_bins"):
        initialize_normal_cn(n_bins)


@pytest.mark.parametrize(
    ("cn", "error", "match"),
    [
        ([[1, 1]], TypeError, "NumPy array"),
        (np.ones(2, dtype=np.int32), ValueError, "shape"),
        (np.ones((2, 2), dtype=np.int32), ValueError, "shape"),
        (np.ones((1, 2), dtype=np.int64), ValueError, "dtype"),
        (np.ones((1, 2), dtype=np.float64), ValueError, "dtype"),
        (np.array([[1, -1]], dtype=np.int32), ValueError, "non-negative"),
        (np.array([[6, 5]], dtype=np.int32), ValueError, "Total CN"),
        (np.array([[2**31 - 1, 2**31 - 1]], dtype=np.int32), ValueError, "Total CN"),
    ],
)
def test_validate_cn_state_rejects_invalid_array(cn, error, match):
    with pytest.raises(error, match=match):
        validate_cn_state(cn, 1, 10)


def test_copy_limit_allows_largest_int32_sum():
    limit = 2**31 - 1
    assert CNAStateConfig(max_cna_value=limit).max_cna_value == limit
    validate_cn_state(np.array([[limit - 1, 1]], dtype=np.int32), 1, limit)
    with pytest.raises(ValueError, match="Total CN"):
        validate_cn_state(np.array([[limit, 1]], dtype=np.int32), 1, limit)
