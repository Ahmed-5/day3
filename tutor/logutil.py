"""Central logging setup for the tutor stack.

Environment:

* ``MTUT_LOG_LEVEL`` — ``INFO`` (default), ``DEBUG``, ``WARNING``, ``ERROR``.
* ``MTUT_LOG_HTTP`` — if ``1``, also show ``httpx`` / ``httpcore`` DEBUG lines
  (Gradio / HF downloads). Default: off.

Call ``configure_logging()`` once at process entry (e.g. ``demo.py`` main).
"""
from __future__ import annotations

import logging
import os
import sys


def configure_logging(service: str = "math_tutor") -> logging.Logger:
    """Configure root logging once; return the service logger."""
    level_name = os.environ.get("MTUT_LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)

    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=level,
            format=f"%(asctime)s | %(levelname)-7s | {service} | %(name)s | %(message)s",
            datefmt="%H:%M:%S",
            stream=sys.stderr,
        )

    root = logging.getLogger()
    root.setLevel(level)

    for noisy in ("httpx", "httpcore", "urllib3"):
        logging.getLogger(noisy).setLevel(
            logging.DEBUG if os.environ.get("MTUT_LOG_HTTP") == "1" else logging.WARNING
        )

    return logging.getLogger(service)
