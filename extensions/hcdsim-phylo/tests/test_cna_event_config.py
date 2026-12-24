import numpy as np
import pytest
from pydantic import ValidationError

from hcdsim_phylo.config import CNAEventConfig
from hcdsim_phylo.events import sample_event_length


def test_original_defaults_and_independent_mixtures():
    first = CNAEventConfig()
    assert first.model_dump() == {
        "cna_prob": 0.02, "del_prob": 0.2, "cna_copy_param": 0.5,
        "weights": [0.3, 0.4, 0.2, 0.1], "lambdas": [5, 20, 100, 300],
        "chrom_cna_no": 2, "chrom_arm_rate": 0.75, "loh_cna_no": 15,
        "wgd": False, "max_ploidy": None,
    }
    first.weights[0] = 0
    first.lambdas[0] = 0
    assert CNAEventConfig().weights[0] == 0.3
    assert CNAEventConfig().lambdas[0] == 5


@pytest.mark.parametrize(
    "fields",
    [
        {"cna_prob": -0.01}, {"cna_prob": 1.1}, {"cna_prob": True}, {"cna_prob": "0.5"},
        {"del_prob": float("inf")}, {"del_prob": float("nan")},
        {"chrom_arm_rate": -0.1}, {"chrom_arm_rate": np.bool_(True)},
        {"cna_copy_param": 0}, {"cna_copy_param": -1}, {"cna_copy_param": 1.1},
        {"weights": []}, {"lambdas": []}, {"weights": [1.0]},
        {"weights": [0.2, 0.2, 0.2, 0.2]}, {"weights": [1.0, 0, 0.1, -0.1]},
        {"weights": [True, 0, 0, 0]}, {"weights": [float("nan"), 0, 0, 0]},
        {"lambdas": [1, 2, 3, -1]}, {"lambdas": [1, 2, 3, 4.0]},
        {"lambdas": [1, 2, 3, True]}, {"lambdas": [1, 2, 3, 2**63 - 1]},
        {"chrom_cna_no": -1}, {"chrom_cna_no": True}, {"loh_cna_no": 1.0}, {"loh_cna_no": -1},
        {"wgd": 1}, {"max_ploidy": False}, {"max_ploidy": 0}, {"wgd": True, "max_ploidy": 3},
        {"max_cna_value": 10}, {"unique_ratio": 1},
    ],
)
def test_rejects_invalid_event_configuration(fields):
    with pytest.raises(ValidationError):
        CNAEventConfig(**fields)


def test_poisson_component_uses_configured_weights_and_zero_becomes_one():
    chosen = CNAEventConfig(weights=[0, 1], lambdas=[40, 0])
    assert sample_event_length(chosen, np.random.default_rng(9)) == 1
    config = CNAEventConfig(weights=[0.3, 0.7], lambdas=[0, 15])

    def draws():
        rng = np.random.default_rng(42)
        return [sample_event_length(config, rng) for _ in range(30)]

    one = draws()
    assert one == draws()
    rng = np.random.default_rng(42)
    expected = [max(1, int(rng.poisson(config.lambdas[rng.choice(2, p=config.weights)]))) for _ in range(30)]
    assert one == expected and all(type(n) is int and n >= 1 for n in one)
