"""
Tests for numeric local labels and automatic RVC compression.

COMPRESSION_GOLDEN was produced with ``llvm-mc -triple=riscv32 -mattr=+m,+c
-show-encoding`` (LLVM compresses by default).  tests/samples/rvc.expected.bin
is tests/samples/rvc.s assembled with ``llvm-mc -mattr=+m,+c,-relax``, linked
with ``ld.lld --no-relax -T rvc_link.ld`` (.text at 0x80000000) and converted
with ``llvm-objcopy -O binary``.  When llvm-mc is installed an extra test
compares thousands of operand combinations against it directly.
"""

import itertools
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rvassembler import RvAssembler, RvAssemblerError
from rvassembler.rvc import compress


SAMPLES_DIR = os.path.join(os.path.dirname(__file__), 'samples')


def text(source, compress=False, base_address=0):
    a = RvAssembler(base_address=base_address, compress=compress)
    a.assemble_string(source)
    return bytes(a._sections['.text'].data)


def assemble(source, **kwargs):
    a = RvAssembler(**kwargs)
    a.assemble_string(source)
    return a


def words(data):
    return list(struct.unpack(f'<{len(data) // 4}I', data))


COMPRESSION_GOLDEN = [
    ('addi zero, zero, 0', '0100'),
    ('addi a0, a0, 1', '0505'),
    ('addi sp, sp, 16', '4101'),
    ('addi sp, sp, -512', '0171'),
    ('addi sp, sp, 32', '0561'),
    ('addi a0, sp, 16', '0808'),
    ('addi s0, sp, 1020', 'e01f'),
    ('addi a0, zero, -32', '0155'),
    ('addi a0, zero, 32', '13050002'),
    ('addi a0, a1, 0', '2e85'),
    ('addi a0, a0, 0', '2a85'),
    ('addi t0, t0, 0', '9682'),
    ('andi s0, s0, -1', '7d98'),
    ('andi t0, t0, 1', '93f21200'),
    ('slli a0, a0, 1', '0605'),
    ('slli a0, a0, 0', '13150500'),
    ('srli s1, s1, 31', 'fd80'),
    ('srai a5, a5, 4', '9187'),
    ('srai t0, t0, 4', '93d24240'),
    ('add a0, a0, a1', '2e95'),
    ('add a0, a1, a0', '2e95'),
    ('add a0, zero, a1', '2e85'),
    ('add a0, a1, zero', '2e85'),
    ('add a0, a1, a2', '3385c500'),
    ('sub s0, s0, a5', '1d8c'),
    ('sub s0, a5, s0', '33848740'),
    ('xor a0, a1, a0', '2d8d'),
    ('or s0, s1, s0', '458c'),
    ('and a5, a5, a4', 'f98f'),
    ('and t0, t0, a4', 'b3f2e200'),
    ('lui a0, 1', '0565'),
    ('lui a0, 31', '7d65'),
    ('lui a0, 32', '37050200'),
    ('lui a0, 0xfffe0', '0175'),
    ('lui sp, 1', '37110000'),
    ('lui zero, 1', '37100000'),
    ('lw a0, 0(sp)', '0245'),
    ('lw zero, 4(sp)', '03204100'),
    ('lw s0, 252(sp)', '7e54'),
    ('lw s0, 256(sp)', '03240110'),
    ('lw a0, 124(s0)', '685c'),
    ('lw a0, 2(s0)', '03252400'),
    ('lw t0, 4(s0)', '83224400'),
    ('sw zero, 4(sp)', '02c2'),
    ('sw a0, 252(sp)', 'aadf'),
    ('sw a5, 64(a4)', '3cc3'),
    ('sw t0, 64(a4)', '23205704'),
    ('jalr zero, 0(ra)', '8280'),
    ('jalr ra, 0(a0)', '0295'),
    ('jalr ra, 4(a0)', 'e7004500'),
    ('jalr t0, 0(a0)', 'e7020500'),
    ('jal zero, 2046', 'fdaf'),
    ('jal zero, 2048', '6f001000'),
    ('jal ra, -2048', '0130'),
    ('jal t0, 8', 'ef028000'),
    ('beq s0, zero, 254', '7dcc'),
    ('beq zero, a5, -256', '81d3'),
    ('beq s0, zero, 256', '63000410'),
    ('bne a0, zero, 8', '01e5'),
    ('bne t0, zero, 8', '63940200'),
    ('ebreak', '0290'),
    ('ecall', '73000000'),
    ('nop', '0100'),
    ('ret', '8280'),
    ('mv a0, a1', '2e85'),
    ('li a0, 5', '1545'),
    ('li a0, 0x1000', '0565'),
    ('li a0, -2049', '7d751305f57f'),
    ('li a0, 0x12345678', '3755341213058567'),
    ('not a0, a0', '1345f5ff'),
    ('j 100', '95a0'),
    ('jr t0', '8282'),
]


class TestLocalLabels(unittest.TestCase):

    def test_backward_and_forward(self):
        src = """
1:  addi a0, a0, -1
    bnez a0, 1b
    beqz a1, 1f
    nop
1:  j 1b
"""
        beqz_target = words(text(src))
        self.assertEqual(beqz_target[1], 0xFE051EE3)       # bnez a0, -4
        self.assertEqual(beqz_target[2], 0x00058463)       # beqz a1, +8
        self.assertEqual(beqz_target[4], 0x0000006F)       # j 1b -> itself (latest 1:)

    def test_reference_on_the_defining_line(self):
        self.assertEqual(words(text('nop\n2: j 2b\n2: j 2f\n2: nop\n')),
                         [0x00000013, 0x0000006F, 0x0040006F, 0x00000013])

    def test_multi_digit_and_data(self):
        a = assemble('.data\n10: .word 10f, 10b\n10: .word 0\n', base_address=0x100)
        self.assertEqual(words(bytes(a._sections['.data'].data)), [0x108, 0x100, 0])

    def test_inside_macros_and_rept(self):
        src = '.macro spin\n1: addi t0, t0, -1\nbnez t0, 1b\n.endm\nspin\nspin\n'
        w = words(text(src))
        self.assertEqual(w[1], w[3])
        self.assertEqual(len(text('.rept 3\n1: j 1b\n.endr\n')), 12)

    def test_numbers_are_not_label_references(self):
        self.assertEqual(words(text('addi a0, a0, 0x1f\naddi a0, a0, 0b11\n')),
                         [0x01F50513, 0x00350513])

    def test_errors(self):
        with self.assertRaises(RvAssemblerError) as cm:
            text('j 1b\n')
        self.assertIn('no previous definition of local label 1', str(cm.exception))
        with self.assertRaises(RvAssemblerError) as cm:
            text('1: j 1f\n')
        self.assertIn('no later definition of local label 1', str(cm.exception))

    def test_hidden_from_elf_symbol_table(self):
        a = assemble('1: j 1b\nnamed: j 1f\n1: nop\n')
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'o.o')
            a.write_elf(path)
            with open(path, 'rb') as f:
                data = f.read()
        self.assertIn(b'named\0', data)
        self.assertNotIn(b'.L1\x02', data)


class TestCompression(unittest.TestCase):

    def test_golden(self):
        for line, expected in COMPRESSION_GOLDEN:
            with self.subTest(line=line):
                self.assertEqual(text(line, compress=True).hex(), expected)

    def test_disabled_by_default(self):
        self.assertEqual(text('addi a0, a0, 1\nret\n').hex(), '1305150067800000')

    def test_option_directives(self):
        src = """
    addi a0, a0, 1
    .option rvc
    addi a0, a0, 1
    .option push
    .option norvc
    addi a0, a0, 1
    .option pop
    addi a0, a0, 1
"""
        self.assertEqual(text(src).hex(), '13051500' '0505' '13051500' '0505')
        with self.assertRaises(RvAssemblerError):
            text('.option pop\n')

    def test_relaxation_threshold(self):
        # c.beqz reaches -256..254: at 254 it stays compressed, at 256 it is a beq
        short = text('beqz a0, L\n.space 252\nL: nop\n', compress=True)
        self.assertEqual(short[:2].hex(), '7dcd')
        long = text('beqz a0, L\n.space 254\nL: nop\n', compress=True)
        self.assertEqual(words(long[:4]), [0x10050163])     # beq a0, zero, +258

    def test_relaxation_cascade(self):
        # Initially L is 254 bytes away from the first branch (fits), but the
        # second branch cannot reach M, grows to 4 bytes and pushes L to 256:
        # a second relaxation round must also expand the first branch.
        src = 'beqz a0, L\nbeqz s1, M\n.space 250\nL: nop\n.space 300\nM: nop\n'
        out = text(src, compress=True)
        self.assertEqual(words(out[:8]), [0x10050163,     # beq a0, zero, +0x102 (llvm-mc)
                                          0x22048663])    # beq s1, zero, +0x22c
        self.assertEqual(len(out), 4 + 4 + 250 + 2 + 300 + 2)

    def test_cross_section_and_external_branches_stay_long(self):
        a = assemble('.extern ext\nj ext\nbeqz a0, other\n.section .text.b, "ax"\nother: ret\n',
                     compress=True)
        self.assertEqual(len(a._sections['.text'].data), 8)
        self.assertEqual(len(a.relocations), 2)

    def test_label_addresses_follow_compression(self):
        a = assemble('li a0, 1\nmv a1, a0\nL: ret\n', compress=True, base_address=0x100)
        self.assertEqual(a._symbols['L'].value, 0x104)

    def test_forward_constant_is_not_compressed(self):
        # The value is unknown in pass 1, so the long form is kept in both passes
        out = text('addi a0, a0, LATER\n.equ LATER, 1\n', compress=True)
        self.assertEqual(out.hex(), '13051500')

    def test_layout_sample_unchanged_without_compression(self):
        a = RvAssembler(base_address=0x80000000)
        a.assemble_file(os.path.join(SAMPLES_DIR, 'layout.s'))
        with open(os.path.join(SAMPLES_DIR, 'layout.expected.bin'), 'rb') as f:
            expected = f.read()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'out.bin')
            a.write_binary(path)
            with open(path, 'rb') as f:
                self.assertEqual(f.read(), expected)

    def test_program_matches_llvm(self):
        a = RvAssembler(base_address=0x80000000)
        a.assemble_file(os.path.join(SAMPLES_DIR, 'rvc.s'))
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'out.bin')
            a.write_binary(path)
            with open(path, 'rb') as f:
                ours = f.read()
        with open(os.path.join(SAMPLES_DIR, 'rvc.expected.bin'), 'rb') as f:
            expected = f.read()
        self.assertEqual(ours.hex(), expected.hex())

    def test_compress_function(self):
        self.assertEqual(compress('addi', [10, 10, 1]), ('c.addi', [10, 1]))
        self.assertIsNone(compress('addi', [10, 11, 1]))
        self.assertEqual(compress('beq', [0, 8, 4]), ('c.beqz', [8, 4]))
        self.assertIsNone(compress('beq', [8, 0, 256]))

    def test_cli_flag(self):
        from rvassembler.cli import main
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, 'p.s')
            with open(src, 'w') as f:
                f.write('ret\n')
            out = os.path.join(tmp, 'p.bin')
            self.assertEqual(main(['--rvc', '--binary', src, '-o', out]), 0)
            with open(out, 'rb') as f:
                self.assertEqual(f.read().hex(), '8280')

    @unittest.skipUnless(shutil.which('llvm-mc'), 'llvm-mc not installed')
    def test_against_llvm_sweep(self):
        regs = ['zero', 'ra', 'sp', 's0', 'a5', 't0']
        imms = [0, 1, -1, 4, 16, 31, -32, 32, 64, 124, 128, 252, 256, 496, -512, 1020, 2047]
        lines = []
        for mn in ('addi', 'andi', 'xori'):
            lines += [f'{mn} {d}, {s}, {i}' for d, s in itertools.product(regs, repeat=2)
                      for i in imms]
        for mn in ('slli', 'srli', 'srai'):
            lines += [f'{mn} {d}, {s}, {i}' for d, s in itertools.product(regs, repeat=2)
                      for i in (0, 1, 5, 31)]
        for mn in ('add', 'sub', 'xor', 'or', 'and', 'mul'):
            lines += [f'{mn} {d}, {a}, {b}' for d, a, b in
                      itertools.product(['zero', 'sp', 's0', 'a5', 't0'], repeat=3)]
        for mn in ('lw', 'sw', 'lh'):
            lines += [f'{mn} {r}, {o}({b})' for r, b in
                      itertools.product(['zero', 'ra', 's0', 'a5', 't0'], ['sp', 's0', 'a5', 't0'])
                      for o in (0, 4, 2, 124, 128, 252, 256)]
        lines += [f'lui {r}, {i}' for r in regs for i in (1, 31, 32, 0xFFFE0, 0x80000)]
        lines += [f'jalr {r}, {o}(a0)' for r in regs for o in (0, 4)]
        lines += [f'{mn} {a}, {b}, {o}' for mn in ('beq', 'bne')
                  for a, b in (('s0', 'zero'), ('zero', 's0'), ('t0', 'zero'))
                  for o in (0, 8, -256, 254, 256)]
        lines += [f'jal {r}, {o}' for r in ('zero', 'ra', 't0') for o in (0, 2046, 2048, -2048)]
        p = subprocess.run(['llvm-mc', '-triple=riscv32', '-mattr=+m,+c', '-show-encoding'],
                           input='\n'.join(lines) + '\n', capture_output=True, text=True,
                           check=True)
        encodings = [''.join(b.strip()[2:] for b in e.split(','))
                     for e in re.findall(r'encoding: \[([^\]]*)\]', p.stdout)]
        self.assertEqual(len(encodings), len(lines))
        for line, expected in zip(lines, encodings):
            with self.subTest(line=line):
                self.assertEqual(text(line, compress=True).hex(), expected)


if __name__ == '__main__':
    unittest.main(verbosity=2)
