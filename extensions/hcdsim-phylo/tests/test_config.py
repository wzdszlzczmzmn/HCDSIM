from pathlib import Path

import pytest
from pydantic import Field, ValidationError

from hcdsim_phylo.config import (
    BaseConfig,
    CellTreeConfig,
    CloneTreeConfig,
    OutputConfig,
    SimulationConfig,
)


class ExampleConfig(BaseConfig):
    cell_no: int = Field(default=100, ge=1)


def test_valid_config():
    config = ExampleConfig(cell_no=200)
    assert config.cell_no == 200


def test_invalid_config():
    with pytest.raises(ValidationError):
        ExampleConfig(cell_no=0)


def test_extra_parameter():
    with pytest.raises(ValidationError):
        ExampleConfig(unknown_parameter=100)


def test_invalid_assignment():
    config = ExampleConfig()

    with pytest.raises(ValidationError):
        config.cell_no = -1


def test_invalid_default():
    class InvalidConfig(BaseConfig):
        cell_no: int = Field(default=0, ge=1)

    with pytest.raises(ValidationError):
        InvalidConfig()


def test_simulation_defaults():
    config = SimulationConfig()

    assert config.output.outdir == Path("output")
    assert config.random_seed is None
    assert config.clone_tree.model_dump() == {
        "clone_no": 2,
        "cell_no": 2,
        "tree_alpha": 10.0,
        "tree_beta": 10.0,
        "max_tree_depth": 4,
        "tree_depth_sigma": 0.5,
        "max_node_children": 4,
        "tree_balance_factor": 0.8,
        "clone_proportions": None,
        "tree_newick": None,
    }
    assert config.output is not SimulationConfig().output
    assert config.clone_tree is not SimulationConfig().clone_tree


@pytest.mark.parametrize("outdir", [Path("output/trial"), "output/trial"])
def test_output_config_does_not_check_or_create_directory(outdir, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    config = OutputConfig(outdir=outdir)

    assert config.outdir == Path("output/trial")
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("outdir", ["", "bad\0path", 123])
def test_invalid_output_path(outdir):
    with pytest.raises(ValidationError, match="outdir"):
        OutputConfig(outdir=outdir)


@pytest.mark.parametrize(
    ("config_type", "parameters"),
    [
        (SimulationConfig, {"seed": 1}),
        (OutputConfig, {"output_dir": "output"}),
        (CloneTreeConfig, {"tree_newwick": "input.newick"}),
        (CloneTreeConfig, {"tree_mode": 0}),
        (CloneTreeConfig, {"jitter": 0}),
        (SimulationConfig, {"clone_tree": {"unknown_parameter": 1}}),
    ],
)
def test_unknown_configuration_fields(config_type, parameters):
    with pytest.raises(ValidationError, match="Extra inputs"):
        config_type(**parameters)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("clone_no", 1),
        ("cell_no", 0),
        ("tree_alpha", 0),
        ("tree_beta", -1),
        ("max_tree_depth", 0),
        ("tree_depth_sigma", -0.1),
        ("max_node_children", 1),
        ("tree_balance_factor", -0.1),
        ("tree_balance_factor", 1.1),
    ],
)
def test_clone_tree_ranges(field, value):
    with pytest.raises(ValidationError, match=field):
        CloneTreeConfig(**{field: value})


@pytest.mark.parametrize("value", [True, 2.0, "2"])
@pytest.mark.parametrize(
    "field", ["clone_no", "cell_no", "max_tree_depth", "max_node_children"]
)
def test_clone_tree_requires_strict_integers(field, value):
    with pytest.raises(ValidationError) as exc_info:
        CloneTreeConfig(**{field: value})

    error = exc_info.value.errors()[0]
    assert error["loc"] == (field,)
    assert error["type"] == "int_type"


@pytest.mark.parametrize("value", [True, float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize(
    "field", ["tree_alpha", "tree_beta", "tree_depth_sigma", "tree_balance_factor"]
)
def test_clone_tree_requires_finite_non_boolean_floats(field, value):
    with pytest.raises(ValidationError, match=field):
        CloneTreeConfig(**{field: value})


@pytest.mark.parametrize("seed", [0, 42, None])
def test_valid_seed(seed):
    assert SimulationConfig(random_seed=seed).random_seed == seed


@pytest.mark.parametrize("seed", [-1, False, 0.0, "42"])
def test_invalid_seed(seed):
    with pytest.raises(ValidationError, match="random_seed"):
        SimulationConfig(random_seed=seed)


def test_clone_tree_legal_boundaries():
    config = CloneTreeConfig(
        clone_no=6,
        cell_no=6,
        tree_alpha=0.1,
        tree_beta=0.1,
        max_tree_depth=1,
        tree_depth_sigma=0,
        max_node_children=2,
        tree_balance_factor=0,
    )

    assert config.cell_no == config.clone_no
    assert CloneTreeConfig(tree_balance_factor=1).tree_balance_factor == 1


@pytest.mark.parametrize("bad_value", [True, "0.5", 0, -0.5, float("nan"), float("inf"), 10**400])
def test_rejects_invalid_proportion_values(bad_value):
    with pytest.raises(ValidationError, match="finite positive number"):
        CloneTreeConfig(clone_proportions={"normal": bad_value, "clone1": 0.5})


@pytest.mark.parametrize("invalid", [{}, [("normal", 1)], "normal=1", {"": 1}, {"  ": 1}, {1: 1}])
def test_rejects_invalid_proportion_mappings(invalid):
    with pytest.raises(ValidationError, match="clone_proportions"):
        CloneTreeConfig(clone_proportions=invalid)


@pytest.mark.parametrize("value", [0.5, 0.499999999, 0.5000000009, 0.500000001])
def test_proportion_sum_is_validated_without_changing_inputs(value):
    values = {"normal": 0.5, "clone1": value}
    assert CloneTreeConfig(clone_proportions=values).clone_proportions == values


@pytest.mark.parametrize("value", [0.4999999989, 0.5000000011, 60])
def test_proportion_sum_outside_absolute_tolerance(value):
    with pytest.raises(ValidationError, match="sum to 1"):
        CloneTreeConfig(clone_proportions={"normal": 0.5, "clone1": value})


def test_proportion_names_are_exact():
    with pytest.raises(ValidationError, match=r"Missing: \['normal'\]. Extra: \[' normal'\]"):
        CloneTreeConfig(clone_proportions={" normal": 0.5, "clone1": 0.5})
    with pytest.raises(ValidationError, match="Missing:.*clone1"):
        CloneTreeConfig(clone_proportions={"normal": 1})


def test_random_tree_cell_total():
    with pytest.raises(ValidationError, match="cell_no must be at least clone_no"):
        CloneTreeConfig(clone_no=3, cell_no=2)


def test_rejected_assignment_keeps_clone_tree_config_valid():
    config = CloneTreeConfig()
    explicit_fields = config.model_fields_set

    with pytest.raises(ValidationError, match="cell_no must be at least clone_no"):
        config.clone_no = 3

    assert config.clone_no == 2
    assert config.model_fields_set == set()
    assert explicit_fields == set()
    config.cell_no = 3
    config.clone_no = 3
    assert config.clone_no == 3


def test_external_tree_only_checks_that_path_is_a_file(tmp_path):
    tree = tmp_path / "input.newick"
    tree.write_text("This content is not parsed.", encoding="utf-8")

    config = CloneTreeConfig(clone_no=10, cell_no=1, tree_newick=str(tree))

    assert config.tree_newick == tree
    assert config.cell_no == 1
    with pytest.raises(ValidationError, match="cell_no must be at least clone_no"):
        config.tree_newick = None
    assert config.tree_newick == tree


def test_external_tree_rejects_directory_and_missing_file(tmp_path):
    for invalid_path in (tmp_path, tmp_path / "missing.newick"):
        with pytest.raises(ValidationError, match="tree_newick"):
            CloneTreeConfig(tree_newick=invalid_path)


def test_cell_tree_config_defaults_and_independence():
    current = CellTreeConfig()
    assert current.model_dump() == {"tree_alpha": 10.0, "tree_beta": 10.0, "max_node_children": 4}
    assert "cell_tree" not in SimulationConfig.model_fields
    current.tree_alpha = "0.1"
    current.tree_beta = b"100"
    current.max_node_children = 2
    assert (current.tree_alpha, current.tree_beta, current.max_node_children) == (0.1, 100.0, 2)
    assert CellTreeConfig().tree_alpha == CloneTreeConfig().tree_alpha == 10.0
    with pytest.raises(ValidationError, match="tree_beta"):
        current.tree_beta = 0
    assert current.tree_beta == 100.0


@pytest.mark.parametrize("field", ["tree_alpha", "tree_beta"])
@pytest.mark.parametrize("value", [0, -1, True, [], None, "bad", float("nan"), float("inf")])
def test_cell_tree_config_rejects_invalid_beta_inputs(field, value):
    with pytest.raises(ValidationError, match=field):
        CellTreeConfig(**{field: value})


@pytest.mark.parametrize("value", [1, -1, True, "2", 2.0])
def test_cell_tree_config_requires_strict_maximum_degree(value):
    with pytest.raises(ValidationError, match="max_node_children"):
        CellTreeConfig(max_node_children=value)


def test_cell_tree_config_rejects_unknown_fields():
    with pytest.raises(ValidationError, match="Extra inputs"):
        CellTreeConfig(max_tree_depth=4)
