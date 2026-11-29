#!/usr/bin/env python3
"""Exercise the packed CUDA kernels with NVRTC and the NVIDIA driver, independently of the C++ host compiler."""

import argparse
import ctypes as ct
import os
from pathlib import Path
import struct
from contextlib import ExitStack


def call(api, name, *args):
    status = getattr(api, name)(*args)
    if status:
        raise RuntimeError(f"{name} returned {status}")


def compile_ptx(nvrtc, source, architecture, name):
    program = ct.c_void_p()
    call(nvrtc, "nvrtcCreateProgram", ct.byref(program), source, name.encode(), 0, None, None)
    try:
        option = (ct.c_char_p * 1)(f"--gpu-architecture={architecture}".encode())
        status = nvrtc.nvrtcCompileProgram(program, 1, option)
        if status:
            size = ct.c_size_t()
            call(nvrtc, "nvrtcGetProgramLogSize", program, ct.byref(size))
            log = ct.create_string_buffer(size.value)
            call(nvrtc, "nvrtcGetProgramLog", program, log)
            raise RuntimeError(log.value.decode(errors="replace"))
        size = ct.c_size_t()
        call(nvrtc, "nvrtcGetPTXSize", program, ct.byref(size))
        ptx = ct.create_string_buffer(size.value)
        call(nvrtc, "nvrtcGetPTX", program, ptx)
        return ptx
    finally:
        call(nvrtc, "nvrtcDestroyProgram", ct.byref(program))


def pack_weights(rows, width):
    # First positive byte encodes [+1,-1,0,0,0] at 0/16/32/48/64; byte 127 clears 120/122/124/126 of the negative group.
    block = bytes([185] + [255] * 23 + [0] * 24 + [253, 253, 127, 0])
    return b"".join(
        block + struct.pack("<ee", row % 7 + 1, (block_index % 3 + 1) / 2)
        for row in range(rows) for block_index in range(width // 256)
    )


def check_shape(driver, module, width, rows, columns):
    weights = pack_weights(rows, width)
    values = [((column * 3 + k * 7 + k // 128) % 19 - 9) / 4 for column in range(columns) for k in range(width)]
    data = struct.pack(f"<{len(values)}f", *values)
    with ExitStack() as stack:
        def allocate(size, initial=None):
            ptr = ct.c_uint64()
            call(driver, "cuMemAlloc_v2", ct.byref(ptr), ct.c_size_t(size))
            stack.callback(call, driver, "cuMemFree_v2", ptr)
            if initial is not None:
                call(driver, "cuMemcpyHtoD_v2", ptr, ct.c_char_p(initial), ct.c_size_t(size))
            return ptr

        a = allocate(len(weights), weights)
        b = allocate(len(data), data)
        c = allocate(rows * columns * 4)
        matvec = columns == 1
        function = ct.c_void_p()
        name = b"tq1_g128_matvec" if matvec else b"tq1_g128_matmul"
        call(driver, "cuModuleGetFunction", ct.byref(function), module, name)
        grid = ((rows + 7) // 8, 1) if matvec else ((rows + 15) // 16, (columns + 15) // 16)
        block = (32, 8) if matvec else (16, 16)
        width_arg, rows_arg, cols_arg = ct.c_int(width), ct.c_int(rows), ct.c_int(columns)
        params = (ct.c_void_p * 6)(*(ct.addressof(arg) for arg in (a, b, c, width_arg, rows_arg, cols_arg)))
        call(driver, "cuLaunchKernel", function, *grid, 1, *block, 1, 0, None, params, None)
        actual = (ct.c_float * (rows * columns))()
        call(driver, "cuMemcpyDtoH_v2", actual, c, ct.c_size_t(ct.sizeof(actual)))
        returned = ct.create_string_buffer(len(weights))
        call(driver, "cuMemcpyDtoH_v2", returned, a, ct.c_size_t(len(weights)))
        if returned.raw != weights:
            raise AssertionError("CUDA kernel changed the packed weight bytes")
    for column in range(columns):
        positive = negative = 0.0
        for index in range(width // 256):
            k = column * width + index * 256
            group = values[k:k + 256]
            positive += sum(group[:128]) - 2 * group[16] - group[32] - group[48] - group[64]
            negative -= (sum(group[128:]) - sum(group[248:256:2])) * (index % 3 + 1) / 2
        for row in range(rows):
            want = positive * (row % 7 + 1) + negative
            if actual[column * rows + row] != want:
                raise AssertionError(f"CUDA K/M/N={width}/{rows}/{columns} [{row},{column}]: {actual[column * rows + row]} != {want}")
    print(f"CUDA K/M/N={width}/{rows}/{columns}: dot products and packed bytes verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="tq1-g128-kernels.cuh in the patched ggml build tree")
    parser.add_argument("--nvrtc", required=True, type=Path, help="installed NVRTC shared-library path")
    parser.add_argument("--device", default=0, type=int)
    args = parser.parse_args()
    source = args.source.read_bytes()
    with ExitStack() as stack:
        if os.name == "nt":
            stack.enter_context(os.add_dll_directory(str(args.nvrtc.resolve().parent)))
            driver = ct.WinDLL("nvcuda.dll")
        else:
            driver = ct.CDLL("libcuda.so.1")
        nvrtc = ct.CDLL(str(args.nvrtc.resolve()))
        call(driver, "cuInit", 0)
        device, major, minor = ct.c_int(), ct.c_int(), ct.c_int()
        call(driver, "cuDeviceGet", ct.byref(device), args.device)
        call(driver, "cuDeviceGetAttribute", ct.byref(major), 75, device)
        call(driver, "cuDeviceGetAttribute", ct.byref(minor), 76, device)
        ptx = compile_ptx(nvrtc, source, f"compute_{major.value}{minor.value}", args.source.name)
        context, module = ct.c_void_p(), ct.c_void_p()
        call(driver, "cuDevicePrimaryCtxRetain", ct.byref(context), device)
        stack.callback(call, driver, "cuDevicePrimaryCtxRelease_v2", device)
        call(driver, "cuCtxSetCurrent", context)
        stack.callback(call, driver, "cuCtxSetCurrent", None)
        call(driver, "cuModuleLoadData", ct.byref(module), ptx)
        stack.callback(call, driver, "cuModuleUnload", module)
        for width, rows, columns in ((1024, 37, 1), (512, 37, 19), (4096, 64, 65)):
            check_shape(driver, module, width, rows, columns)


if __name__ == "__main__":
    main()
