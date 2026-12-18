"""Plan bounded tiles using the available memory, not nominal machine RAM."""
from math import floor, log2

import psutil


def prefill_tile(limit, hidden, *, available=None, streams=1, ceiling=1024):
    """Estimate transient room for projections, attention and FFN buffers.

    The caller accounts for retained activations and weights separately.
    Use at most a quarter of free/reclaimable memory for scratch space.
    """
    if available is None:
        available = psutil.virtual_memory().available
    if min(limit, hidden, streams, ceiling) < 1:
        raise ValueError("Budget non valido")
    scratch = min(limit, max(0, available) // 4)
    tokens = min(ceiling, scratch // (hidden * streams * 2 * 64))
    if tokens < 1:
        raise BufferError("Spazio temporaneo insufficiente per un token")
    return 1 << floor(log2(tokens))
