"""Exercise the converter's real tensor loop using tiny IEEE-float mocks.

The default path imports no array framework. CRISPASR_TEST_REAL_NUMPY=1 also
exercises the same loop using real NumPy arrays/file writes. Neither path uses
Torch, a model, a conversion job or a native build. Expected output bytes are
checked independently with struct's IEEE binary16/binary32 formats.
"""
import ast
import io
import math
import os
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest

SOURCE = Path(__file__).resolve().parents[1] / 'models/convert-h5-to-ggml.py'
NUMPY = None
if os.environ.get('CRISPASR_TEST_REAL_NUMPY') == '1':
    import numpy as NUMPY


class Array:
    def __init__(self, values, shape, dtype='f'):
        self.values = tuple(struct.unpack('<'+dtype, struct.pack('<'+dtype, x))[0] for x in values)
        self.shape, self.dtype = tuple(shape), dtype
        assert math.prod(self.shape) == len(self.values)

    def squeeze(self):
        return Array(self.values, [n for n in self.shape if n != 1], self.dtype)

    def float(self):
        return self.astype('f')

    def numpy(self):
        if NUMPY is not None:
            return NUMPY.asarray(self.values, dtype=NUMPY.float32).reshape(self.shape)
        return self

    def astype(self, dtype):
        return Array(self.values, self.shape, dtype)

    def reshape(self, *shape):
        return Array(self.values, shape, self.dtype)

    def tofile(self, stream):
        stream.write(struct.pack('<'+self.dtype*len(self.values), *self.values))


def convert(tensors, use_f16):
    tree = ast.parse(SOURCE.read_text())
    mapping = next(n for n in tree.body if isinstance(n, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == 'conv_map' for t in n.targets))
    loop = next(n for n in tree.body if isinstance(n, ast.For) and isinstance(n.target, ast.Name)
                and n.target.id == 'name' and ast.unparse(n.iter) == 'list_vars.keys()')
    # NumPy.tofile requires a real descriptor. Callers can select a task-local
    # scratch filesystem with TMPDIR; ordinary pure controls remain in memory.
    with (tempfile.TemporaryFile() if NUMPY is not None else io.BytesIO()) as output:
        namespace = {'list_vars': tensors, 'use_f16': use_f16, 'fout': output,
                     'conv_map': ast.literal_eval(mapping.value), 'struct': struct,
                     'np': NUMPY if NUMPY is not None else SimpleNamespace(float16='e', float32='f'),
                     'print': lambda *a: None}
        exec(compile(ast.Module(body=[loop], type_ignores=[]), str(SOURCE), 'exec'), namespace)
        output.flush()
        output.seek(0)
        records = {}
        while header := output.read(12):
            ndim, name_len, ftype = struct.unpack('<3i', header)
            shape = struct.unpack('<'+'i'*ndim, output.read(4*ndim))
            name = output.read(name_len).decode()
            payload = output.read(math.prod(shape)*(4 if ftype == 0 else 2))
            records[name] = (ftype, shape, payload)
        return records


class ConverterPrecision(unittest.TestCase):
    def test_requested_f32_preserves_original_small_and_matrix_values(self):
        small = Array([1.0001, -2.0003], (2,))
        matrix = Array([1.0001, -2.0003, .1234567, 3.45678], (2, 2))
        records = convert({'model.encoder.layer_norm.weight': small,
                           'model.encoder.layers.0.self_attn.q_proj.weight': matrix}, False)
        self.assertEqual(set(records), {'encoder.ln_post.weight', 'encoder.blocks.0.attn.query.weight'})
        for name, array in (('encoder.ln_post.weight', small),
                            ('encoder.blocks.0.attn.query.weight', matrix)):
            self.assertEqual(records[name][0], 0)
            self.assertEqual(records[name][2], struct.pack('<'+'f'*len(array.values), *array.values))

    def test_default_f16_keeps_f32_norm_position_and_conv_bias_values(self):
        tensors = {'model.encoder.layer_norm.weight': Array([1.0001, -2.0003], (2,)),
                   'model.encoder.conv1.bias': Array([1.0001, -2.0003], (2,)),
                   'model.encoder.embed_positions.weight': Array([1.0001]*4, (2, 2))}
        expected = ('encoder.ln_post.weight', 'encoder.conv1.bias', 'encoder.positional_embedding')
        records = convert(tensors, True)
        self.assertEqual(set(records), set(expected))
        for name, array in zip(expected, tensors.values()):
            self.assertEqual(records[name][0], 0)
            self.assertEqual(records[name][2], struct.pack('<'+'f'*len(array.values), *array.values))
        self.assertEqual(records['encoder.conv1.bias'][1], (1, 2))

    def test_default_matrix_is_intentionally_written_as_f16(self):
        values = [1.0001, -2.0003, .1234567, 3.45678]
        result = convert({'model.encoder.layers.0.self_attn.q_proj.weight': Array(values, (2, 2))}, True)
        ftype, shape, payload = result['encoder.blocks.0.attn.query.weight']
        self.assertEqual((ftype, shape), (1, (2, 2)))
        self.assertEqual(payload, struct.pack('<4e', *values))

    def test_existing_f16_input_keeps_the_same_values_in_both_output_modes(self):
        tensor = Array([1.0001, -2.0003, .1234567, 3.45678], (2, 2), 'e')
        for use_f16 in (True, False):
            with self.subTest(use_f16=use_f16):
                result = convert({'model.encoder.layers.0.self_attn.q_proj.weight': tensor}, use_f16)
                ftype, _, payload = result['encoder.blocks.0.attn.query.weight']
                self.assertEqual(ftype, int(use_f16))
                fmt = 'e' if use_f16 else 'f'
                self.assertEqual(payload, struct.pack('<'+fmt*4, *tensor.values))


if __name__ == '__main__':
    unittest.main()
