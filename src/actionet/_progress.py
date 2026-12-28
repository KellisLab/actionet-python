"""Progress messages of the pipeline.

Messages go to the ``actionet.progress`` logger at level INFO. If the application has
set up logging (a handler on ``actionet.progress``, ``actionet``, or the root logger),
they are routed through standard Python logging and respect configured log levels.
Otherwise they are printed to stdout unless an explicit level above INFO was set on
``actionet.progress`` or ``actionet``.
"""

import logging

_logger = logging.getLogger("actionet.progress")


def _explicit_level_suppresses_info() -> bool:
    if _logger.manager.disable >= logging.INFO:
        return True
    if _logger.level != logging.NOTSET:
        return _logger.level > logging.INFO
    parent = logging.getLogger("actionet")
    if parent.level != logging.NOTSET:
        return parent.level > logging.INFO
    return False


def report_progress(message: str, verbose: bool = True) -> None:
    """Report ``message`` if ``verbose``."""
    if not verbose:
        return
    if _logger.hasHandlers():
        _logger.info(message)
        return
    if _explicit_level_suppresses_info():
        return
    # print() finds the current sys.stdout (Jupyter replaces it). Flushing keeps the
    # order with the messages of the C++ core.
    print(message, flush=True)
