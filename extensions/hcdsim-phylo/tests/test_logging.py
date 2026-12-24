import io
import logging
import re

import pytest

from hcdsim_phylo.log_config import cleanup_logging, configure_logging


@pytest.fixture(autouse=True)
def clean_package_logging():
    yield
    cleanup_logging()


def test_logs_to_stderr_and_utf8_file(tmp_path, capsys):
    log_file = tmp_path / "simulation.log"
    logger = configure_logging(log_file)
    module_logger = logging.getLogger("hcdsim_phylo.example")

    assert logger.name == "hcdsim_phylo"
    assert log_file.is_file()
    module_logger.debug("debug message")
    module_logger.info("初始化完成")

    console = capsys.readouterr()
    file_contents = log_file.read_text(encoding="utf-8")
    assert console.out == ""
    assert console.err == file_contents
    assert re.fullmatch(
        r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3} \[INFO\] "
        r"hcdsim_phylo\.example: 初始化完成\n",
        file_contents,
    )


def test_repeated_configuration_does_not_duplicate_messages(tmp_path, capsys):
    log_file = tmp_path / "simulation.log"
    logger = configure_logging(log_file)
    logger.info("before reconfiguration")
    first_file_stream = next(
        handler.stream for handler in logger.handlers if isinstance(handler, logging.FileHandler)
    )

    assert configure_logging(log_file) is logger
    logger.info("after reconfiguration")

    assert first_file_stream.closed
    assert capsys.readouterr().err.count("after reconfiguration") == 1
    contents = log_file.read_text(encoding="utf-8")
    assert contents.count("before reconfiguration") == 1
    assert contents.count("after reconfiguration") == 1


def test_cleanup_only_removes_owned_handlers_and_releases_file(tmp_path):
    log_file = tmp_path / "simulation.log"
    root_logger = logging.getLogger()
    root_configuration = (root_logger.level, root_logger.handlers[:], root_logger.propagate)
    package_logger = logging.getLogger("hcdsim_phylo")
    package_configuration = (package_logger.level, package_logger.propagate)
    caller_stream = io.StringIO()
    caller_handler = logging.StreamHandler(caller_stream)
    package_logger.addHandler(caller_handler)
    try:
        logger = configure_logging(log_file)
        owned_file_stream = next(
            handler.stream
            for handler in logger.handlers
            if isinstance(handler, logging.FileHandler)
        )
        logger.info("caller still receives messages")
        assert "caller still receives messages" in caller_stream.getvalue()
        assert (root_logger.level, root_logger.handlers, root_logger.propagate) == root_configuration

        cleanup_logging()
        cleanup_logging()

        assert caller_handler in logger.handlers
        assert not caller_stream.closed
        assert owned_file_stream.closed
        assert (logger.level, logger.propagate) == package_configuration
        assert (root_logger.level, root_logger.handlers, root_logger.propagate) == root_configuration
        log_file.rename(tmp_path / "released.log")
    finally:
        package_logger.removeHandler(caller_handler)
        caller_handler.close()


def test_failed_reconfiguration_preserves_working_log(tmp_path):
    log_file = tmp_path / "simulation.log"
    logger = configure_logging(log_file)
    original_handlers = logger.handlers[:]

    with pytest.raises(FileNotFoundError):
        configure_logging(tmp_path / "missing" / "simulation.log")

    assert logger.handlers == original_handlers
    logger.info("still logging")
    assert "still logging" in log_file.read_text(encoding="utf-8")
