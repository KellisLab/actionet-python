"""Progress messages of the pipeline.

Messages go to the ``actionet.progress`` logger at level INFO. If the application has
set up logging (a handler on the root or the ``actionet`` logger), they appear there.
Otherwise they are printed to stdout.
"""

import logging


class _PrintIfUnconfigured(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        if logging.getLogger().handlers or logging.getLogger("actionet").handlers:
            return
        # print() finds the current sys.stdout (Jupyter replaces it). Flushing keeps the
        # order with the messages of the C++ core.
        print(self.format(record), flush=True)


_logger = logging.getLogger("actionet.progress")
_logger.setLevel(logging.INFO)
if not _logger.handlers:
    _logger.addHandler(_PrintIfUnconfigured())


def report_progress(message: str, verbose: bool = True) -> None:
    """Report ``message`` if ``verbose``."""
    if verbose:
        _logger.info(message)
