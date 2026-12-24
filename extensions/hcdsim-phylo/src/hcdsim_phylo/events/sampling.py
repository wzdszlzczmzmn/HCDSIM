"""Sampling rules from fixed HCDSIM c0925e771d9075837b9521670b132e61d63071aa.

Source: src/hcdsim/utils.py:522–529 and src/hcdsim/main.py:671–677,
857–868, 913–1012, 1115–1127 and 1566–1594. See the package LICENSE.
"""

from numpy.random import Generator

from ..config import CNAEventConfig


def sample_event_length(config: CNAEventConfig, rng: Generator) -> int:
    """Draw the span in bins from a validated mixture, with a minimum of one bin."""
    component = rng.choice(len(config.lambdas), p=config.weights)
    return max(1, int(rng.poisson(config.lambdas[component])))


def _geometric_cn(config: CNAEventConfig, rng: Generator) -> int:
    copies = int(rng.geometric(config.cna_copy_param))
    if copies < 1:
        raise ValueError("Geometric copy-number draw exceeded the RNG integer range")
    return copies


def _sample_absolute_cn(config: CNAEventConfig, limit: int, rng: Generator) -> tuple[int, int]:
    maternal = 0 if rng.binomial(1, config.del_prob) else min(_geometric_cn(config, rng), limit)
    if rng.binomial(1, config.del_prob):
        return maternal, 0
    remaining = limit - maternal
    if maternal == 1:
        remaining = min(remaining, 2)
    return maternal, min(_geometric_cn(config, rng), remaining)


def _sample_initial_wgd(config: CNAEventConfig, limit: int, rng: Generator) -> int:
    if limit < 4:
        raise ValueError("Initial WGD requires max_cna_value >= 4")
    if config.max_ploidy is None:
        return min(max(2, _geometric_cn(config, rng)), limit // 2)
    copies = config.max_ploidy // 2
    if not 2 <= copies <= limit // 2:
        raise ValueError("Initial WGD max_ploidy is incompatible with max_cna_value")
    return copies


def _sample_post_wgd_cn(
    before: tuple[int, int], config: CNAEventConfig, limit: int, rng: Generator,
) -> tuple[int, int]:
    maternal, paternal = before
    choice = rng.choice(("maternal", "paternal", "both"))
    if choice != "paternal":
        maternal = min(maternal + _geometric_cn(config, rng), limit - paternal)
    if choice != "maternal":
        paternal = min(paternal + _geometric_cn(config, rng), limit - maternal)
    return maternal, paternal
