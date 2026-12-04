"""Console + rotating file logging for Li Ei Home.

Two separate files on purpose:
  * data/logs/li_ei.log   - human-readable application log (this module)
  * data/logs/actions.log - JSON-lines audit trail of device actions
                            (written by modules/security.py)
Both rotate, so neither can grow without limit on a small SD card.
"""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .config import Config


def setup_logger(cfg: "Config", name: str = "li_ei_home") -> logging.Logger:
    level_name = str(cfg.get("logging.level", "INFO")).upper()
    level = getattr(logging, level_name, logging.INFO)

    logger = logging.getLogger(name)
    logger.setLevel(level)
    for handler in list(logger.handlers):
        handler.close()
    logger.handlers.clear()
    logger.propagate = False

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console = logging.StreamHandler()
    console.setFormatter(fmt)
    logger.addHandler(console)

    app_log = cfg.path(str(cfg.get("logging.app_file", "data/logs/li_ei.log")))
    try:
        app_log.parent.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            app_log,
            maxBytes=int(cfg.get("logging.max_bytes", 2_000_000)),
            backupCount=int(cfg.get("logging.backups", 3)),
            encoding="utf-8",
        )
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)
    except OSError as exc:  # read-only disk etc. must not stop the assistant
        logger.warning("File logging disabled: %s", exc)

    return logger
