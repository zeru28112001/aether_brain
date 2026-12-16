from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path


def setup_logging(log_dir: str = ".data/logs") -> Path:
    """Configure file + console logging. Returns the error log path."""
    path = Path(log_dir)
    path.mkdir(parents=True, exist_ok=True)
    app_log = path / "aether.log"
    err_log = path / "aether.error.log"

    fmt = logging.Formatter(
        "%(asctime)s %(levelname)s [%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    root = logging.getLogger()
    root.setLevel(logging.INFO)

    # Avoid duplicate handlers when reloaded.
    existing = {getattr(h, "_aether_log", None) for h in root.handlers}
    if "app" not in existing:
        fh = RotatingFileHandler(app_log, maxBytes=2_000_000, backupCount=3, encoding="utf-8")
        fh.setLevel(logging.INFO)
        fh.setFormatter(fmt)
        fh._aether_log = "app"  # type: ignore[attr-defined]
        root.addHandler(fh)

    if "err" not in existing:
        eh = RotatingFileHandler(err_log, maxBytes=2_000_000, backupCount=5, encoding="utf-8")
        eh.setLevel(logging.ERROR)
        eh.setFormatter(fmt)
        eh._aether_log = "err"  # type: ignore[attr-defined]
        root.addHandler(eh)

    if "console" not in existing:
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)
        ch.setFormatter(fmt)
        ch._aether_log = "console"  # type: ignore[attr-defined]
        root.addHandler(ch)

    # Make uvicorn loggers propagate to root handlers.
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        logger = logging.getLogger(name)
        logger.handlers.clear()
        logger.propagate = True
        logger.setLevel(logging.INFO)

    logging.getLogger(__name__).info("Logging initialized (error_log=%s)", err_log)
    return err_log
