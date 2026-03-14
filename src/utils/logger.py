"""
Centralized logging configuration for the Rossmann ML pipeline.
"""

import logging
import os

LOG_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "logs")
PIPELINE_LOG = os.path.join(LOG_DIR, "pipeline.log")
DEBUG_LOG = os.path.join(LOG_DIR, "debug.log")


def get_logger(name: str) -> logging.Logger:
    """Return a logger that writes INFO+ to pipeline.log and ERROR+ to debug.log."""
    logger = logging.getLogger(name)

    if logger.handlers:
        return logger

    logger.setLevel(logging.DEBUG)

    fmt = logging.Formatter("[%(asctime)s] [%(name)s] [%(levelname)s] %(message)s")

    # Pipeline log — INFO and above
    pipeline_handler = logging.FileHandler(PIPELINE_LOG, encoding="utf-8")
    pipeline_handler.setLevel(logging.INFO)
    pipeline_handler.setFormatter(fmt)

    # Debug log — ERROR and above
    debug_handler = logging.FileHandler(DEBUG_LOG, encoding="utf-8")
    debug_handler.setLevel(logging.ERROR)
    debug_handler.setFormatter(fmt)

    # Console — INFO and above
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(fmt)

    logger.addHandler(pipeline_handler)
    logger.addHandler(debug_handler)
    logger.addHandler(console_handler)

    return logger
