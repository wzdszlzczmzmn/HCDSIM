import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from hcdsim_phylo.config import SimulationConfig
from hcdsim_phylo.log_config import cleanup_logging, configure_logging
from hcdsim_phylo.paths import initialize_output, save_config


@pytest.mark.parametrize("create_root", [False, True])
def test_initialize_output(create_root, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    relative_root = Path("nested/run")
    root = tmp_path.resolve() / relative_root
    if create_root:
        root.mkdir(parents=True)

    paths = initialize_output(relative_root)

    assert paths.root == root
    assert paths.tree_dir == root / "tree"
    assert paths.logs_dir == root / "logs"
    assert paths.config_file == root / "config.json"
    assert paths.log_file == paths.logs_dir / "simulation.log"
    assert set(root.iterdir()) == {paths.tree_dir, paths.logs_dir}
    for directory in (paths.tree_dir, paths.logs_dir):
        assert list(directory.iterdir()) == []


def test_nonempty_directory_is_rejected_without_changes(tmp_path):
    existing = tmp_path / ".existing"
    existing.write_text("keep the results", encoding="utf-8")

    with pytest.raises(FileExistsError, match="not empty"):
        initialize_output(tmp_path)

    assert list(tmp_path.iterdir()) == [existing]
    assert existing.read_text(encoding="utf-8") == "keep the results"


def test_file_is_rejected_as_output_root(tmp_path):
    existing = tmp_path / "file"
    existing.write_text("keep the file", encoding="utf-8")

    with pytest.raises(NotADirectoryError, match="not a directory"):
        initialize_output(existing)

    assert existing.read_text(encoding="utf-8") == "keep the file"


@pytest.mark.parametrize("use_external_tree", [False, True])
def test_save_config_snapshot(use_external_tree, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config_file = tmp_path / "config.json"
    input_tree = Path("输入.newick")
    if use_external_tree:
        input_tree.touch()
        config = SimulationConfig(
            output={"outdir": "结果/run"},
            clone_tree={"clone_no": 6, "cell_no": 1, "tree_newick": input_tree},
            random_seed=42,
        )
    else:
        config = SimulationConfig()
    original = config.model_dump(mode="json")

    save_config(config, config_file)

    contents = config_file.read_text(encoding="utf-8")
    snapshot = json.loads(contents)
    assert '\n  "output": {' in contents
    assert snapshot["output"] == {"outdir": str(config.output.outdir.resolve())}
    assert snapshot["clone_tree"] == {
        **original["clone_tree"],
        "tree_newick": str(input_tree.resolve()) if use_external_tree else None,
    }
    assert snapshot["random_seed"] == original["random_seed"]
    assert config.model_dump(mode="json") == original
    assert not config.output.outdir.exists()


def test_existing_snapshot_is_preserved(tmp_path):
    config_file = tmp_path / "config.json"
    config_file.write_text('{"from": "earlier run"}', encoding="utf-8")

    with pytest.raises(FileExistsError):
        save_config(SimulationConfig(), config_file)

    assert json.loads(config_file.read_text(encoding="utf-8")) == {"from": "earlier run"}


def test_simulation_initialization(tmp_path, capsys):
    config = SimulationConfig(
        output={"outdir": tmp_path / "run"},
        clone_tree={"clone_no": 3, "cell_no": 10},
        random_seed=42,
    )
    paths = initialize_output(config.output.outdir)
    logger = configure_logging(paths.log_file)
    try:
        save_config(config, paths.config_file)
        logger.info("Initialization complete")
    finally:
        cleanup_logging()

    assert set(paths.root.iterdir()) == {paths.tree_dir, paths.logs_dir, paths.config_file}
    assert set(paths.logs_dir.iterdir()) == {paths.log_file}
    assert list(paths.tree_dir.iterdir()) == []
    assert "[INFO] hcdsim_phylo: Initialization complete" in capsys.readouterr().err
    assert "Initialization complete" in paths.log_file.read_text(encoding="utf-8")
    assert json.loads(paths.config_file.read_text(encoding="utf-8")) == config.model_dump(
        mode="json"
    )


def test_invalid_simulation_does_not_create_output(tmp_path):
    root = tmp_path / "run"

    with pytest.raises(ValidationError, match="cell_no"):
        SimulationConfig(output={"outdir": root}, clone_tree={"clone_no": 3, "cell_no": 2})

    assert not root.exists()
