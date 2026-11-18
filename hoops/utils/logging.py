"""File-based experiment logger (CSV or JSONL)."""

from __future__ import annotations

from pathlib import Path
from typing import Any


class FileLogger:
    """Append-only logger that writes scalar metrics to CSV or JSONL."""

    def __init__(
        self,
        log_dir: str | Path,
        *,
        filename: str = "metrics.jsonl",
        fmt: str = "jsonl",
    ) -> None:
        """Create a logger writing under ``log_dir``.

        Args:
            log_dir: Directory for log files (created if missing).
            filename: Log file name inside ``log_dir``.
            fmt: ``\"jsonl\"`` or ``\"csv\"``.
        """
        raise NotImplementedError

    def log(self, step: int, metrics: dict[str, Any]) -> None:
        """Append one metrics record.

        Args:
            step: Global training or evaluation step.
            metrics: Flat dict of scalar (or JSON-serializable) values.
        """
        raise NotImplementedError

    def close(self) -> None:
        """Flush and close the underlying file handle."""
        raise NotImplementedError
