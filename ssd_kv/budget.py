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


GIB = 1 << 30


def give_back_freed_memory():
    """Start this program again, once, with macOS told not to keep the large
    blocks it frees. It holds on to about 600 MiB of them, dirty: they count
    in the footprint of the process, and in a budget they take the place of
    experts (docs/qwen4.md). malloc reads the variable only when a process
    starts. Same process number, arguments and standard streams."""
    import os
    import sys
    if sys.platform == "darwin" and "MallocLargeCache" not in os.environ:
        os.environ["MallocLargeCache"] = "0"
        try:
            os.execv(sys.executable, [sys.executable, *sys.orig_argv[1:]])
        except OSError:
            pass    # only slower


def pressure_level():
    """Kernel memory pressure on macOS: 1 normal, 2 warning, 4 critical.

    psutil's available memory counts compressible and inactive pages, so it
    stays high while macOS compresses and swaps out other programs. The
    kernel level reacts to that. Returns 1 where it cannot be read."""
    import ctypes
    import ctypes.util
    import sys
    if sys.platform != "darwin":
        return 1
    global _libc
    if _libc is None:
        _libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
    value, size = ctypes.c_int(0), ctypes.c_size_t(ctypes.sizeof(ctypes.c_int))
    if _libc.sysctlbyname(b"kern.memorystatus_vm_pressure_level", ctypes.byref(value),
                          ctypes.byref(size), None, ctypes.c_size_t(0)):
        return 1
    return value.value or 1


_libc = None


def auto_workspace(context, kv_token_bytes, hidden_bytes, *, reuse=0, available=None,
                   lookahead=False):
    """Workspace from free RAM: enough for layer-first prefill and fused decode
    of the whole context, if it fits. Returns (bytes, spill_hidden).

    Keeps a quarter of free memory (at least 1.5 GiB) for MLX temporaries,
    the tile scratch of prefill_tile and the rest of the system. When one
    full layer does not fit, hidden tiles go to the SSD instead of re-reading
    the KV file once per page; below that the stream path remains.

    With lookahead a quarter of what reuse leaves is the next layer's read
    window, so fused decode needs 4x one layer's KV plus the reuse budget.
    """
    if available is None:
        available = psutil.virtual_memory().available
    layer = context * (kv_token_bytes + hidden_bytes)
    fused = 4 * context * kv_token_bytes + reuse if lookahead else 3 * context * kv_token_bytes
    need = max(layer, fused, 2 * reuse)
    room = max(0, available - max(GIB * 3 // 2, available // 4))
    workspace = min(need, room)
    return workspace, workspace < layer


def auto_disk(context, page, layers, record_bytes, hidden_bytes, *, free, elastic=False):
    """SSD space for the whole KV file plus hidden spill, checked against free space."""
    need = (context + page - 1) // page * layers * record_bytes + context * hidden_bytes
    if elastic:
        # A native window is a ceiling, not a promise to fill the whole SSD.
        return min(need, max(0, free - 2 * GIB))
    if need > max(0, free - 2 * GIB):
        raise ValueError(f"Spazio SSD insufficiente: servono {need/GIB:.1f} GiB "
                         f"più 2 GiB di margine, liberi {free/GIB:.1f} GiB")
    return need
