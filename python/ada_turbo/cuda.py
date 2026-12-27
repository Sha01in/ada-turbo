"""NVRTC and CUDA driver binding for Ada INT4 projections. Linux only."""
import ctypes as ct
import ctypes.util
from pathlib import Path
import sys

import torch


def _nvrtc():
    try:
        from nvidia import cuda_nvrtc
        lib = Path(cuda_nvrtc.__file__).parent / "lib"
        return ct.CDLL(str(next(lib.glob("libnvrtc.so.*"))))
    except (ImportError, StopIteration, TypeError):
        return ct.CDLL(ctypes.util.find_library("nvrtc") or "libnvrtc.so")


def _compile(source, arch):
    lib = _nvrtc()
    # NVRTC programs and CUDA handles are pointers. Use the headers' widths
    # at the FFI boundary even when a Python argument happens to fit in int.
    ptr = ct.c_void_p
    strings = ct.POINTER(ct.c_char_p)
    lib.nvrtcCreateProgram.argtypes = [ct.POINTER(ptr), ct.c_char_p, ct.c_char_p, ct.c_int, strings, strings]
    lib.nvrtcCompileProgram.argtypes = [ptr, ct.c_int, strings]
    lib.nvrtcDestroyProgram.argtypes = [ct.POINTER(ptr)]
    lib.nvrtcGetErrorString.argtypes = [ct.c_int]
    lib.nvrtcGetErrorString.restype = ct.c_char_p
    lib.nvrtcGetProgramLogSize.argtypes = lib.nvrtcGetCUBINSize.argtypes = [ptr, ct.POINTER(ct.c_size_t)]
    lib.nvrtcGetProgramLog.argtypes = lib.nvrtcGetCUBIN.argtypes = [ptr, ct.POINTER(ct.c_char)]
    program = ct.c_void_p()

    def check(rc):
        if rc:
            raise RuntimeError(lib.nvrtcGetErrorString(rc).decode())

    check(lib.nvrtcCreateProgram(ct.byref(program), source, b"w4a16.cu", 0, None, None))
    try:
        options = (ct.c_char_p * 2)(b"--std=c++17", f"--gpu-architecture={arch}".encode())
        rc = lib.nvrtcCompileProgram(program, len(options), options)
        size = ct.c_size_t()
        if rc:
            check(lib.nvrtcGetProgramLogSize(program, ct.byref(size)))
            log = ct.create_string_buffer(size.value)
            check(lib.nvrtcGetProgramLog(program, log))
            raise RuntimeError(log.value.decode())
        check(lib.nvrtcGetCUBINSize(program, ct.byref(size)))
        image = ct.create_string_buffer(size.value)
        check(lib.nvrtcGetCUBIN(program, image))
        return image.raw
    finally:
        check(lib.nvrtcDestroyProgram(ct.byref(program)))


class W4A16:
    """Single-device vector or small matrix projection with 128-weight groups."""

    _types = {torch.float16: "fp16", torch.bfloat16: "bf16"}
    _widths = (8, 16, 24)

    def __init__(self, source: Path):
        if not sys.platform.startswith("linux"):
            raise RuntimeError("The Ada CUDA binding requires Linux or WSL2")
        torch.cuda.init()
        self.device = torch.device("cuda", torch.cuda.current_device())
        if torch.cuda.get_device_capability(self.device) != (8, 9):
            raise RuntimeError("This experiment targets Ada sm_89")
        self.driver = ct.CDLL("libcuda.so.1")
        ptr = ct.c_void_p
        self.driver.cuModuleLoadData.argtypes = [ct.POINTER(ptr), ptr]
        self.driver.cuModuleGetFunction.argtypes = [ct.POINTER(ptr), ptr, ct.c_char_p]
        self.driver.cuModuleUnload.argtypes = [ptr]
        self.driver.cuGetErrorName.argtypes = [ct.c_int, ct.POINTER(ct.c_char_p)]
        # Function, grid xyz, block xyz, shared bytes, stream, parameters, extra.
        self.driver.cuLaunchKernel.argtypes = [ptr] + [ct.c_uint] * 7 + [ptr, ct.POINTER(ptr), ct.POINTER(ptr)]
        self.module = ct.c_void_p()
        self.kernels = {}
        # Establish the PyTorch primary context before loading the cubin.
        torch.cuda.current_stream(self.device)
        image = _compile(source.read_bytes(), "sm_89")
        self._check(self.driver.cuModuleLoadData(ct.byref(self.module), image))
        try:
            for dtype, suffix in self._types.items():
                for width in (0, *self._widths):
                    name = f"w4a16_{suffix}" + (f"_{width}" if width else "")
                    kernel = ct.c_void_p()
                    self._check(self.driver.cuModuleGetFunction(ct.byref(kernel), self.module, name.encode()))
                    self.kernels[dtype, width] = kernel
        except Exception:
            self.close()
            raise

    def _check(self, rc):
        if rc:
            name = ct.c_char_p()
            self.driver.cuGetErrorName(rc, ct.byref(name))
            raise RuntimeError(f"CUDA error {rc}: {name.value!r}")

    def close(self):
        if self.module.value:
            with torch.cuda.device(self.device):
                torch.cuda.synchronize(self.device)
                self._check(self.driver.cuModuleUnload(self.module))
                self.module = ct.c_void_p()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __call__(self, weights, scales, x, out):
        """Project [K] to [N] or [positions, K] to [positions, N] on the current stream.

        Matrix inputs use Tensor Cores, including when positions is one.
        Keep the module and buffers alive through graph replay.
        """
        if not self.module.value:
            raise RuntimeError("Kernel module is closed")
        if torch.cuda.current_device() != self.device.index:
            raise ValueError("Input and current CUDA device must match the module")
        if weights.ndim != 2 or x.ndim not in (1, 2) or not x.numel() or x.shape[-1] % 128:
            raise ValueError("Expected packed weights and a nonempty vector or matrix in groups of 128")
        rows, groups = weights.shape[0], x.shape[-1] // 128
        if not rows or rows * groups * 32 > 2**31 - 1:
            raise ValueError("Packed matrix must fit signed 32-bit kernel indexing")
        if x.dtype not in self._types:
            raise ValueError("Activations must be FP16 or BF16")
        width, grid_y = 0, 1
        rows_per_block, threads = 4, 128
        if x.ndim == 2:
            positions = x.shape[0]
            width = next((w for w in self._widths if positions <= w), self._widths[-1])
            grid_y = (positions + width - 1) // width
            if grid_y > 65535:
                raise ValueError("Too many positions for the CUDA grid's y dimension")
            rows_per_block, threads = 16, 256
        specs = ((weights, torch.uint8, (rows, groups * 64), 16 if width else 2),
                 (scales, x.dtype, (rows, groups), 2),
                 (x, x.dtype, x.shape, 16 if width else 8),
                 (out, x.dtype, (*x.shape[:-1], rows), 2))
        for t, dtype, shape, alignment in specs:
            if (t.device != self.device or t.dtype != dtype or tuple(t.shape) != shape or
                    not t.is_contiguous() or t.is_neg() or t.data_ptr() % alignment):
                raise ValueError(f"Expected {alignment}-byte aligned, contiguous {shape} {dtype} on {self.device}")
            if t.requires_grad:
                raise ValueError("W4A16 is inference-only. Pass detached tensors.")
        for t in (weights, scales, x):
            if (out.data_ptr() < t.data_ptr() + t.nbytes and
                    t.data_ptr() < out.data_ptr() + out.nbytes):
                raise ValueError("Output must not overlap an input")
        args = [ct.c_void_p(t.data_ptr()) for t in (weights, scales, x, out)]
        args.extend((ct.c_int(rows), ct.c_int(groups)))
        if width:
            args.append(ct.c_int(positions))
        params = (ct.c_void_p * len(args))(*(ct.addressof(v) for v in args))
        stream = torch.cuda.current_stream(self.device)
        for tensor in (weights, scales, x, out):
            tensor.record_stream(stream)
        grid_x = (rows + rows_per_block - 1) // rows_per_block
        self._check(self.driver.cuLaunchKernel(self.kernels[x.dtype, width], grid_x, grid_y, 1,
                                               threads, 1, 1, 0, ct.c_void_p(stream.cuda_stream), params, None))
        torch.autograd.graph.increment_version(out)
        return out
