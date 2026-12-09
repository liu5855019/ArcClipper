# logger/__init__.py
import sys
from loguru import logger as _logger

LOG = _logger


def configure(level: str = "DEBUG"):
    _logger.remove()
    _logger.add(
        sys.stderr,
        level=level.upper(),
        format="<green>{time:HH:mm:ss.SSS}</green> | <level>{level:<5}</level> | <level>{message}</level>",
        colorize=True,
    )


configure()
