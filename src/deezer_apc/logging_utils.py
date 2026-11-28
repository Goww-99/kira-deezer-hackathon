"""Logging helpers: timestamped logger, timing blocks with memory usage."""

from __future__ import annotations

import logging
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager

_FORMAT = "%(asctime)s %(levelname)-5s %(name)s | %(message)s"
_configured = False


class _CurrentStdoutHandler(logging.StreamHandler):
    """Writes to whatever ``sys.stdout`` is at emit time (survives notebooks / pytest swapping it)."""

    def emit(self, record: logging.LogRecord) -> None:
        self.stream = sys.stdout
        super().emit(record)


def setup_logging(level: int = logging.INFO) -> None:
    """Configure the root ``deezer_apc`` logger once (stdout, timestamps)."""
    global _configured
    if _configured:
        return
    handler = _CurrentStdoutHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(_FORMAT, datefmt="%H:%M:%S"))
    root = logging.getLogger("deezer_apc")
    root.addHandler(handler)
    root.setLevel(level)
    root.propagate = False
    _configured = True


def get_logger(name: str) -> logging.Logger:
    """Return a logger under the ``deezer_apc`` namespace (pass ``__name__``)."""
    return logging.getLogger(name if name.startswith("deezer_apc") else f"deezer_apc.{name}")


def memory_mb() -> float:
    """Resident memory of the current process in MB (0.0 if psutil is unavailable)."""
    try:
        import psutil
    except ImportError:  # pragma: no cover - psutil is a core dependency
        return 0.0
    return psutil.Process().memory_info().rss / 1e6


@contextmanager
def timed(logger: logging.Logger, label: str) -> Iterator[None]:
    """Log duration and resident memory of a block: ``with timed(log, "load train"): ...``."""
    start = time.perf_counter()
    logger.info("%s ...", label)
    try:
        yield
    finally:
        logger.info("%s done in %.1fs (RSS %.0f MB)", label, time.perf_counter() - start, memory_mb())
