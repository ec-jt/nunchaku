"""Consumer-context CUDA IPC mappings for native remote loads.

PyTorch's tensor-sharing allocation cache is keyed by the exported allocation,
not this extra consumer context. Keep native mappings separate from its tensor
copies; the retained imported tensors continue to own IPC reference counters.
"""

import ctypes
import os
from pathlib import Path

import torch


class Handle(ctypes.Structure):
    _fields_ = [("bytes", ctypes.c_char * 64)]


_runtime = None
_mappings = {}


def runtime():
    global _runtime
    if _runtime is None:
        _runtime = ctypes.CDLL(str(Path(os.environ.get("CUDA_HOME", "/usr/local/cuda")) / "lib64/libcudart.so"))
        _runtime.cudaIpcOpenMemHandle.argtypes = [ctypes.POINTER(ctypes.c_void_p), Handle, ctypes.c_uint]
        _runtime.cudaIpcCloseMemHandle.argtypes = [ctypes.c_void_p]
        _runtime.cudaGetErrorString.restype = ctypes.c_char_p
    return _runtime


def check(status):
    if status:
        raise RuntimeError(runtime().cudaGetErrorString(status).decode())


def acquire(args, consumer):
    key = (consumer, bytes(args[7]))
    if key not in _mappings:
        # Pinned PyTorch serializes [version=2, cudaMalloc kind='c'] before
        # cudaIpcMemHandle_t. Expandable-segment handles use a different ABI.
        if len(key[1]) != 66 or key[1][:2] != b"\x02c":
            raise RuntimeError("Native peer pulls require pinned PyTorch cudaMalloc IPC handles")
        pointer = ctypes.c_void_p()
        with torch.cuda.device(consumer):
            check(runtime().cudaIpcOpenMemHandle(ctypes.byref(pointer), Handle.from_buffer_copy(key[1][2:]), 1))
        _mappings[key] = [pointer.value, 0]
    _mappings[key][1] += 1
    # This helper is only used for byte packets, so tensor_offset is in bytes.
    return _mappings[key][0] + args[9] + args[3], key


def release(key):
    entry = _mappings[key]
    entry[1] -= 1
    if entry[1] == 0:
        with torch.cuda.device(key[0]):
            check(runtime().cudaIpcCloseMemHandle(ctypes.c_void_p(entry[0])))
        del _mappings[key]
