"""Small CUDA driver adapter for the bundled kernels. Requires no C++ or CUDA SDK."""

from __future__ import annotations
import ctypes as C
import os
from functools import lru_cache
from pathlib import Path

import torch

Ptr = C.c_void_p
Int = C.c_int
Str = C.c_char_p
UInt = C.c_uint


def _function(lib, name, args):
    f = getattr(lib, name)
    f.argtypes = args
    f.restype = Int
    return f


def _check(status, where):
    if status:
        raise RuntimeError(f"CUDA {where} error {status}")


@lru_cache(maxsize=1)
def _monitor():
    # NVML init and shutdown are reference-counted and can each stall a WDDM
    # render thread. Hold one reference, never cache the free-memory reading.
    import atexit

    nvml = C.WinDLL("nvml.dll", winmode=0x800)
    init = _function(nvml, "nvmlInit_v2", [])
    shutdown = _function(nvml, "nvmlShutdown", [])
    by_uuid = _function(nvml, "nvmlDeviceGetHandleByUUID", [Str, C.POINTER(Ptr)])
    query = _function(nvml, "nvmlDeviceGetMemoryInfo", [Ptr, Ptr])
    get_count = _function(nvml, "nvmlDeviceGetCount_v2", [C.POINTER(UInt)])
    by_index = _function(nvml, "nvmlDeviceGetHandleByIndex_v2", [UInt, C.POINTER(Ptr)])
    if init():
        return None
    atexit.register(shutdown)
    return by_uuid, query, get_count, by_index


def _physical_free(uuid):
    api = _monitor()
    if api is None:
        return None
    by_uuid, query, get_count, by_index = api
    handle = Ptr()
    if not uuid or by_uuid(("GPU-" + uuid).encode("ascii"), C.byref(handle)):
        # CUDA ordinal zero need not be NVML ordinal zero on multi-GPU hosts.
        count = UInt()
        if get_count(C.byref(count)) or count.value != 1 or by_index(0, C.byref(handle)):
            return None
    physical = (C.c_ulonglong * 3)()  # nvmlMemory_t: total, free, used
    if not query(handle, C.byref(physical)) and physical[0] and physical[1] <= physical[0]:
        return physical[1]
    return None


def memory_info(device):
    """Limit CUDA's WDDM process budget by the card's actual free physical VRAM."""
    free, total = torch.cuda.mem_get_info(device)
    if os.name != "nt" or torch.version.hip:
        return free, total
    try:
        uuid = str(getattr(torch.cuda.get_device_properties(device), "uuid", "")).removeprefix("GPU-")
        physical = _physical_free(uuid)
        if physical is not None:
            free = min(free, physical)
    except (AttributeError, RuntimeError, OSError, ValueError, TypeError, C.ArgumentError):
        pass
    return free, total


def _libraries():
    folder = Path(torch.__file__).resolve().parent / "lib"
    if os.name == "nt":
        driver = C.WinDLL("nvcuda.dll", winmode=0x800)
        candidates = [p for p in folder.glob("nvrtc64_*.dll") if ".alt." not in p.name]
        if not candidates:
            raise RuntimeError("当前 PyTorch 没有 NVRTC，SPZ 投影需要带 CUDA 的官方 PyTorch 运行库")
        nvrtc = C.WinDLL(str(sorted(candidates)[-1]))
    else:
        driver = C.CDLL("libcuda.so.1")
        candidates = [
            *folder.glob("libnvrtc.so*"),
            *(folder.parent.parent / "nvidia" / "cuda_nvrtc" / "lib").glob("libnvrtc.so*"),
        ]
        nvrtc = C.CDLL(
            str(sorted(candidates)[-1])
            if candidates
            else "libnvrtc.so." + str(torch.version.cuda).split(".")[0]
        )
    return driver, nvrtc


def _compile(nvrtc, name, source):
    prog = Ptr()
    create = _function(nvrtc, "nvrtcCreateProgram", [C.POINTER(Ptr), Str, Str, Int, Ptr, Ptr])
    _check(create(C.byref(prog), source, name.encode("ascii"), 0, None, None), "NVRTC create")
    try:
        # PTX 8.0 target is supported by all BF16-capable GPUs, including RTX 50.
        opts = [b"--gpu-architecture=compute_80", b"--std=c++14", b"--use_fast_math"]
        flags = (Str * len(opts))(*opts)
        compile_cuda = _function(nvrtc, "nvrtcCompileProgram", [Ptr, Int, C.POINTER(Str)])
        status = compile_cuda(prog, len(opts), flags)

        def data(which):
            get_size = _function(nvrtc, "nvrtcGet" + which + "Size", [Ptr, C.POINTER(C.c_size_t)])
            get_data = _function(nvrtc, "nvrtcGet" + which, [Ptr, Ptr])
            amount = C.c_size_t()
            _check(get_size(prog, C.byref(amount)), "NVRTC size")
            buffer = C.create_string_buffer(amount.value)
            _check(get_data(prog, buffer), "NVRTC data")
            return buffer

        if status:
            raise RuntimeError("NVRTC 编译失败\n" + data("ProgramLog").value.decode("utf8", "replace"))
        return data("PTX")
    finally:
        _function(nvrtc, "nvrtcDestroyProgram", [C.POINTER(Ptr)])(C.byref(prog))


class Module:
    def __init__(self, name, index):
        if name not in ("splat", "quant", "history"):
            raise ValueError("Unknown bundled kernel")
        self.device = torch.device("cuda", index)
        self.index = index
        self.functions = {}
        self.driver, nvrtc = _libraries()
        src = (Path(__file__).parent / "data" / (name + ".cu")).read_bytes()
        ptx = _compile(nvrtc, name + ".cu", src)
        self.module = Ptr()
        load = _function(self.driver, "cuModuleLoadData", [C.POINTER(Ptr), Ptr])
        self.lookup = _function(self.driver, "cuModuleGetFunction", [C.POINTER(Ptr), Ptr, Str])
        self.launch = _function(
            self.driver,
            "cuLaunchKernel",
            [Ptr, UInt, UInt, UInt, UInt, UInt, UInt, UInt, Ptr, C.POINTER(Ptr), Ptr],
        )
        with torch.cuda.device(self.device):
            torch.cuda.current_stream(self.device)
            _check(load(C.byref(self.module), ptx), "module load")

    def run(self, func, n, *args, block=256):
        if n <= 0:
            return
        with torch.cuda.device(self.device):
            if func not in self.functions:
                f = Ptr()
                _check(self.lookup(C.byref(f), self.module, func.encode("ascii")), "kernel lookup")
                self.functions[func] = f

            def param(v):
                if isinstance(v, torch.Tensor):
                    if v.device != self.device or not v.is_contiguous():
                        raise ValueError("CUDA kernel needs contiguous tensors on the selected GPU")
                    return Ptr(v.data_ptr())
                return C.c_float(v) if type(v) == float else Int(int(v))

            values = [param(v) for v in args]
            params = (Ptr * len(values))(*(C.addressof(v) for v in values))
            stream = torch.cuda.current_stream(self.device).cuda_stream
            _check(
                self.launch(
                    self.functions[func],
                    (n + block - 1) // block,
                    1,
                    1,
                    block,
                    1,
                    1,
                    0,
                    Ptr(stream),
                    params,
                    None,
                ),
                func,
            )


@lru_cache(maxsize=16)
def _load(name, index):
    return Module(name, index)


def kernel(name, device):
    dev = torch.device(device)
    if dev.type != "cuda":
        raise ValueError("SPZ 在线投影需要 NVIDIA CUDA。预渲染场景可以在 CPU 上检查")
    return _load(name, dev.index if dev.index is not None else torch.cuda.current_device())
