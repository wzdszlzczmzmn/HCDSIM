import logging
from pathlib import Path
from threading import Lock

_lock = Lock()
_handlers: tuple[logging.Handler, ...] = ()
_previous_settings: tuple[int, bool] | None = None


def configure_logging(log_file: Path) -> logging.Logger:
    """Send package logs to stderr and append them to a UTF-8 log file."""
    global _handlers, _previous_settings

    logger = logging.getLogger("hcdsim_phylo")
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    with _lock:
        # Leave the active logging configuration intact if opening the new file fails.
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        console_handler = logging.StreamHandler()
        for handler in (file_handler, console_handler):
            handler.setLevel(logging.INFO)
            handler.setFormatter(formatter)

        if _previous_settings is None:
            _previous_settings = (logger.level, logger.propagate)
        for handler in _handlers:
            logger.removeHandler(handler)
            handler.close()
        _handlers = (file_handler, console_handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
        for handler in _handlers:
            logger.addHandler(handler)

    return logger


def cleanup_logging() -> None:
    """Remove and close the package-owned handlers and restore logger settings."""
    global _handlers, _previous_settings

    logger = logging.getLogger("hcdsim_phylo")
    with _lock:
        for handler in _handlers:
            logger.removeHandler(handler)
            handler.close()
        _handlers = ()
        if _previous_settings is not None:
            level, propagate = _previous_settings
            logger.setLevel(level)
            logger.propagate = propagate
            _previous_settings = None
