#!/usr/bin/env python3
"""Compile compact Redux shaders and check that their SPIR-V preserves the on-disk block ABI."""

import argparse
from pathlib import Path
import re
import subprocess
import tempfile


def assert_layout(assembly, shader):
    members = re.findall(r"OpMemberDecorate\s+(%\S+)\s+(\d+)\s+Offset\s+(\d+)", assembly)
    offsets = {}
    for struct, index, offset in members:
        offsets.setdefault(struct, {})[int(index)] = int(offset)
    arrays = re.findall(r"(%\S+)\s+=\s+OpTypeRuntimeArray\s+(%\S+)", assembly)
    strides = dict(re.findall(r"OpDecorate\s+(%\S+)\s+ArrayStride\s+(\d+)", assembly))
    if not any(offsets.get(struct) == {0: 0, 1: 48, 2: 52} and strides.get(array) == "56"
               for array, struct in arrays):
        raise ValueError(f"{shader}: no packed array with member offsets 0/48/52 and stride 56")


def compile_shaders(shader_dir, glslc, disassembler, validator):
    common = {"FLOAT_TYPE": "float", "FLOAT_TYPEV2": "vec2", "FLOAT_TYPEV4": "vec4", "D_TYPE": "float"}
    matvec = {**common, "DATA_A_TQ1_G128": "1", "B_TYPE": "float", "B_TYPEV2": "vec2", "B_TYPEV4": "vec4"}
    matmul = {**common, "MULMAT_QUANT": "1", "LOAD_VEC_B": "1", "B_TYPE": "float",
              "B_TYPE_SCALAR": "float", "B_TYPEV4": "vec4", "FLOAT_TYPEV8": "mat2x4",
              "ACC_TYPE": "float", "ACC_TYPEV2": "vec2", "ACC_TYPE_VEC4": "vec4"}
    variants = (
        ("mul_mat_vec_tq1_g128.comp", matvec),
        ("mul_mat_vec_tq1_g128.comp", {**matvec, "USE_SUBGROUP_ADD": "1"}),
        ("mul_mat_vec_tq1_g128.comp", {**matvec, "USE_SUBGROUP_ADD_NO_SHMEM": "1"}),
        ("mul_mm.comp", matmul),
    )
    with tempfile.TemporaryDirectory(prefix="crispasr-redux-shaders-") as tmp:
        out = Path(tmp) / "packed.spv"
        for shader, definitions in variants:
            source = shader_dir / shader
            flags = [f"-D{key}={value}" for key, value in definitions.items()]
            subprocess.run([glslc, "--target-env=vulkan1.3", "-fshader-stage=compute", f"-I{shader_dir}",
                            *flags, source, "-o", out], check=True)
            subprocess.run([validator, "--target-env", "vulkan1.3", out], check=True)
            assembly = subprocess.check_output([disassembler, out], text=True, encoding="utf-8")
            assert_layout(assembly, shader)
    print(f"Validated {len(variants)} Vulkan SPIR-V variants with 56-byte TQ1_G128 blocks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shader-dir", required=True, type=Path)
    parser.add_argument("--glslc", required=True, type=Path)
    parser.add_argument("--spirv-dis", required=True, type=Path)
    parser.add_argument("--spirv-val", required=True, type=Path)
    args = parser.parse_args()
    compile_shaders(args.shader_dir.resolve(), args.glslc.resolve(), args.spirv_dis.resolve(), args.spirv_val.resolve())
