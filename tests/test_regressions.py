"""
Regression tests for encoding and layout bugs.

The expected encodings in GOLDEN_ENCODINGS were produced with LLVM::

    llvm-mc -triple=riscv32 -mattr=+m,+zicsr,+zifencei[,+c] \
            -show-encoding -riscv-no-aliases

and tests/samples/layout.expected.bin with::

    llvm-mc -triple=riscv32 -mattr=+m,+c,-relax -filetype=obj layout.s -o ref.o
    ld.lld --no-relax -T link.ld ref.o -o ref.elf     # .text at 0x80000000,
    llvm-objcopy -O binary ref.elf layout.expected.bin  # .data ALIGN(16), .rodata ALIGN(4)

(with ``.option norvc`` around the non-compressed code so LLVM does not
compress it automatically).  When llvm-mc is installed an extra test also
cross-checks every RVC immediate against it.
"""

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
from rvassembler.instructions import encode_instruction


SAMPLES_DIR = os.path.join(os.path.dirname(__file__), 'samples')


def assemble(source, base_address=0):
    a = RvAssembler(base_address=base_address)
    a.assemble_string(source)
    return a


def text(source):
    return bytes(assemble(source)._sections['.text'].data)


def words(data):
    return list(struct.unpack(f'<{len(data) // 4}I', data))


GOLDEN_ENCODINGS = [
    ('add a0, a1, a2', '3385c500'),
    ('sub t0, t1, t2', 'b3027340'),
    ('sll s0, s1, s2', '33942401'),
    ('slt a0, a1, a2', '33a5c500'),
    ('sltu a0, a1, a2', '33b5c500'),
    ('xor a0, a1, a2', '33c5c500'),
    ('srl a0, a1, a2', '33d5c500'),
    ('sra a0, a1, a2', '33d5c540'),
    ('or a0, a1, a2', '33e5c500'),
    ('and a0, a1, a2', '33f5c500'),
    ('mul a0, a1, a2', '3385c502'),
    ('mulh a0, a1, a2', '3395c502'),
    ('mulhsu a0, a1, a2', '33a5c502'),
    ('mulhu a0, a1, a2', '33b5c502'),
    ('div a0, a1, a2', '33c5c502'),
    ('divu a0, a1, a2', '33d5c502'),
    ('rem a0, a1, a2', '33e5c502'),
    ('remu s0, s1, a5', '33f4f402'),
    ('addi a0, a1, -2048', '13850580'),
    ('addi a0, a1, 2047', '1385f57f'),
    ('slti a0, a1, -1', '13a5f5ff'),
    ('sltiu a0, a1, 1', '13b51500'),
    ('xori a0, a1, -1', '13c5f5ff'),
    ('ori a0, a1, 0x7ff', '13e5f57f'),
    ('andi a0, a1, 0xff', '13f5f50f'),
    ('slli a0, a1, 31', '1395f501'),
    ('srli a0, a1, 3', '13d53500'),
    ('srai a0, a1, 7', '13d57540'),
    ('lb a0, -2048(sp)', '03050180'),
    ('lh a0, (a1)', '03950500'),
    ('lw a0, 8(sp)', '03258100'),
    ('lw a0, -4(s0)', '0325c4ff'),
    ('lbu t1, 0(t0)', '03c30200'),
    ('lhu t1, 2047(t0)', '03d3f27f'),
    ('sb t1, -1(a0)', 'a30f65fe'),
    ('sh a2, 6(a3)', '2393c600'),
    ('sw a0, 8(sp)', '2324a100'),
    ('sw ra, 12(sp)', '23261100'),
    ('sw t6, -2048(x31)', '23a0ff81'),
    ('jalr ra, 0(a0)', 'e7000500'),
    ('jalr ra, 8(a0)', 'e7008500'),
    ('jalr a0', 'e7000500'),
    ('lui a0, 0x12345', '37553412'),
    ('lui a0, 0xfffff', '37f5ffff'),
    ('auipc a0, 1', '17150000'),
    ('ecall', '73000000'),
    ('ebreak', '73001000'),
    ('mret', '73002030'),
    ('sret', '73002010'),
    ('wfi', '73005010'),
    ('fence', '0f00f00f'),
    ('fence rw, rw', '0f003003'),
    ('fence i, o', '0f004008'),
    ('fence.i', '0f100000'),
    ('csrrw a0, mstatus, a1', '73950530'),
    ('csrrs a0, 0x300, zero', '73250030'),
    ('csrrc t0, mie, t1', 'f3324330'),
    ('csrrwi zero, mstatus, 5', '73d00230'),
    ('csrrsi a0, mip, 0', '73654034'),
    ('csrrci a0, mie, 31', '73f54f30'),
    ('c.nop', '0100'),
    ('c.ebreak', '0290'),
    ('c.addi a0, -32', '0115'),
    ('c.addi a0, 31', '7d05'),
    ('c.li a0, -32', '0155'),
    ('c.li a0, 31', '7d45'),
    ('c.lui a0, 1', '0565'),
    ('c.lui a0, 31', '7d65'),
    ('c.lui a0, 0xfffe0', '0175'),
    ('c.lui a0, 0xfffff', '7d75'),
    ('c.slli a0, 1', '0605'),
    ('c.slli a0, 31', '7e05'),
    ('c.mv a0, a1', '2e85'),
    ('c.add a0, a1', '2e95'),
    ('c.jr ra', '8280'),
    ('c.jalr a0', '0295'),
    ('c.sub s0, a5', '1d8c'),
    ('c.xor a0, a1', '2d8d'),
    ('c.or a0, a1', '4d8d'),
    ('c.and a0, a1', '6d8d'),
    ('c.srli a0, 1', '0581'),
    ('c.srai a5, 31', 'fd87'),
    ('c.andi s0, -32', '0198'),
    ('c.andi a0, 31', '7d89'),
    ('c.lw a0, 0(a1)', '8841'),
    ('c.lw a0, 4(a1)', 'c841'),
    ('c.lw a0, 64(a1)', 'a841'),
    ('c.lw a0, 124(a1)', 'e85d'),
    ('c.sw a0, 4(a1)', 'c8c1'),
    ('c.sw a0, 64(s0)', '28c0'),
    ('c.sw a5, 124(s0)', '7cdc'),
    ('c.lwsp a0, 0(sp)', '0245'),
    ('c.lwsp a0, 4(sp)', '1245'),
    ('c.lwsp a0, 252(sp)', '7e55'),
    ('c.swsp a0, 4(sp)', '2ac2'),
    ('c.swsp a0, 252(sp)', 'aadf'),
    ('c.addi4spn a0, sp, 4', '4800'),
    ('c.addi4spn a0, sp, 1020', 'e81f'),
    ('c.addi16sp sp, 16', '4161'),
    ('c.addi16sp sp, -512', '0171'),
    ('c.addi16sp sp, 496', '7d61'),
    ('c.beqz a0, -256', '01d1'),
    ('c.beqz a0, 254', '7dcd'),
    ('c.beqz s1, 64', 'a1c0'),
    ('c.bnez s0, 254', '7dec'),
    ('c.bnez a5, -2', 'fdff'),
    ('c.j -2048', '01b0'),
    ('c.j 2046', 'fdaf'),
    ('c.j 512', '01a4'),
    ('c.j -2', 'fdbf'),
    ('c.jal 1024', '0121'),
    ('c.jal -2048', '0130'),
    ('nop', '13000000'),
    ('mv a0, a1', '13850500'),
    ('not a0, a1', '13c5f5ff'),
    ('neg a0, a1', '3305b040'),
    ('seqz a0, a1', '13b51500'),
    ('snez a0, a1', '3335b000'),
    ('sltz a0, a1', '33a50500'),
    ('sgtz a0, a1', '3325b000'),
    ('li a0, 0', '13050000'),
    ('li a0, -1', '1305f0ff'),
    ('li a0, 2047', '1305f07f'),
    ('li a0, -2048', '13050080'),
    ('li a0, 0x12345678', '3755341213058567'),
    ('li a0, 0x7ffff800', '3705008013050580'),
    ('li a0, -2049', '37f5ffff1305f57f'),
    ('li a0, 0x80000000', '37050080'),
    ('li a0, 0x1000', '37150000'),
    ('ret', '67800000'),
    ('jr a0', '67000500'),
    ('csrr a0, mstatus', '73250030'),
    ('csrw mstatus, a0', '73100530'),
    ('csrs mie, a0', '73204530'),
    ('csrc mie, a0', '73304530'),
    ('csrwi mstatus, 8', '73500430'),
    ('csrsi mie, 1', '73e04030'),
    ('csrci mie, 2', '73704130'),
    ('rdcycle a0', '732500c0'),
    ('rdcycleh a0', '732500c8'),
    ('rdtime a0', '732510c0'),
    ('rdtimeh a0', '732510c8'),
    ('rdinstret a0', '732520c0'),
    ('rdinstreth a0', '732520c8'),
]


class TestGoldenEncodings(unittest.TestCase):
    """Every encoding must match LLVM byte for byte."""

    def test_golden_encodings(self):
        for line, expected in GOLDEN_ENCODINGS:
            with self.subTest(line=line):
                self.assertEqual(text(line).hex(), expected)


class TestStores(unittest.TestCase):
    """``sw rs2, off(rs1)``: rs2 is the value, rs1 the base address."""

    def test_sw_operand_order(self):
        w, = words(text('sw a0, 8(sp)'))
        self.assertEqual((w >> 15) & 0x1F, 2)    # rs1 = sp
        self.assertEqual((w >> 20) & 0x1F, 10)   # rs2 = a0

    def test_all_store_widths(self):
        for mn, funct3 in (('sb', 0), ('sh', 1), ('sw', 2)):
            w, = words(text(f'{mn} t1, -4(a5)'))
            self.assertEqual((w >> 12) & 7, funct3)
            self.assertEqual((w >> 15) & 0x1F, 15)   # rs1 = a5
            self.assertEqual((w >> 20) & 0x1F, 6)    # rs2 = t1
            imm = ((w >> 25) << 5) | ((w >> 7) & 0x1F)
            self.assertEqual(imm, 0xFFC)

    def test_encode_instruction_store_order(self):
        # encode_instruction takes operands in assembly order: rs2, rs1, imm
        self.assertEqual(encode_instruction('sw', [10, 2, 8]), 0x00A12423)

    def test_c_sw_operand_order(self):
        self.assertEqual(text('c.sw a0, 4(a1)').hex(), 'c8c1')


class TestSectionLayout(unittest.TestCase):

    SRC = """
        .text
start:  nop
        la   a0, value
        .data
value:  .word 0xdeadbeef
ptr:    .word start
"""

    def test_sections_do_not_overlap(self):
        a = assemble(self.SRC)
        text_sec, data_sec = a._sections['.text'], a._sections['.data']
        self.assertEqual(text_sec.base, 0)
        self.assertGreaterEqual(data_sec.base, text_sec.base + text_sec.size)

    def test_cross_section_la(self):
        a = assemble(self.SRC)
        value = a._symbols['value'].value
        self.assertEqual(value, 12)
        auipc, addi = words(bytes(a._sections['.text'].data))[1:3]
        # auipc at pc=4: 4 + (hi << 12) + lo must be the address of value
        hi = auipc >> 12
        lo = (addi >> 20) - (0x1000 if addi >> 31 else 0)
        self.assertEqual(4 + (hi << 12) + lo, value)

    def test_base_address_applies_to_labels(self):
        a = assemble(self.SRC, base_address=0x80000000)
        self.assertEqual(a._symbols['start'].value, 0x80000000)
        self.assertEqual(a._symbols['value'].value, 0x8000000C)
        data = bytes(a._sections['.data'].data)
        self.assertEqual(words(data), [0xDEADBEEF, 0x80000000])

    def test_section_alignment_is_respected(self):
        a = assemble('nop\n.data\n.align 4\nx: .word 1\n', base_address=0x100)
        self.assertEqual(a._symbols['x'].value, 0x110)

    def test_bss_after_initialised_sections(self):
        a = assemble('.bss\nbuf: .space 8\n.data\nd: .word 1\n.text\nnop\n')
        self.assertLess(a._symbols['d'].value, a._symbols['buf'].value)

    def test_binary_output_with_base_address(self):
        a = assemble(self.SRC, base_address=0x80000000)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'out.bin')
            a.write_binary(path)
            with open(path, 'rb') as f:
                image = f.read()
        self.assertEqual(len(image), 20)
        self.assertEqual(image[:4], bytes.fromhex('13000000'))
        self.assertEqual(image[12:], bytes.fromhex('efbeadde00000080'))

    def test_org_is_section_relative(self):
        a = assemble('nop\n.data\n.byte 1\n.org 4\nx: .byte 2\n')
        self.assertEqual(a._symbols['x'].value - a._sections['.data'].base, 4)

    def test_layout_matches_llvm_and_lld(self):
        a = RvAssembler(base_address=0x80000000)
        a.assemble_file(os.path.join(SAMPLES_DIR, 'layout.s'))
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'out.bin')
            a.write_binary(path)
            with open(path, 'rb') as f:
                ours = f.read()
        with open(os.path.join(SAMPLES_DIR, 'layout.expected.bin'), 'rb') as f:
            expected = f.read()
        self.assertEqual(ours.hex(), expected.hex())


class TestPassConsistency(unittest.TestCase):
    """Pass 1 and pass 2 must agree on every size."""

    def test_li_with_low_bits_zero(self):
        for value in ('0x1000', '0x80000000', '0x7ffff000'):
            with self.subTest(value=value):
                a = assemble(f'li a0, {value}\nL: j L\n')
                self.assertEqual(a._symbols['L'].value, 4)
                self.assertEqual(words(bytes(a._sections['.text'].data))[1], 0x0000006F)

    def test_li_unsigned_spelling_of_negative(self):
        self.assertEqual(text('li a0, 0xffffffff').hex(), '1305f0ff')

    def test_li_out_of_range(self):
        with self.assertRaises(RvAssemblerError):
            text('li a0, 0x100000000')

    def test_li_with_equ_defined_before(self):
        a = assemble('.equ SMALL, 5\nli a0, SMALL\nL: nop\n')
        self.assertEqual(a._symbols['L'].value, 4)

    def test_li_with_large_equ(self):
        a = assemble('.equ BIG, 0x12345\nli a0, BIG\nL: nop\n')
        self.assertEqual(a._symbols['L'].value, 8)
        lui, addi = words(bytes(a._sections['.text'].data))[:2]
        self.assertEqual(((lui >> 12) << 12) + ((addi >> 20) - 0x1000 * (addi >> 31)), 0x12345)

    def test_li_with_forward_symbol_keeps_reserved_size(self):
        a = assemble('li a0, LATER\nL: nop\n.equ LATER, 3\n')
        self.assertEqual(a._symbols['L'].value, 8)
        lui, addi, nop = words(bytes(a._sections['.text'].data))
        self.assertEqual(lui, 0x00000537)          # lui a0, 0
        self.assertEqual(addi, 0x00350513)         # addi a0, a0, 3

    def test_li_with_label_address(self):
        a = assemble('li a0, target\ntarget: nop\n', base_address=0x2000)
        self.assertEqual(a._symbols['target'].value, 0x2008)

    def test_space_with_equ(self):
        a = assemble('.equ N, 16\n.data\nbuf: .space N\nafter: .word 1\n')
        self.assertEqual(a._symbols['after'].value - a._symbols['buf'].value, 16)

    def test_space_with_forward_equ_is_an_error(self):
        with self.assertRaises(RvAssemblerError):
            assemble('.data\n.space N\n.equ N, 4\n')

    def test_fill_and_align_with_equ(self):
        a = assemble('.equ C, 3\n.equ A, 3\n.data\n.fill C, 1, 0xAA\n.align A\nx: .byte 1\n')
        self.assertEqual(a._symbols['x'].value - a._sections['.data'].base, 8)

    def test_asciz_multiple_strings(self):
        a = assemble('.data\ns: .asciz "a", "b"\nt: .byte 1\n')
        self.assertEqual(a._symbols['t'].value - a._symbols['s'].value, 4)
        self.assertEqual(bytes(a._sections['.data'].data), b'a\x00b\x00\x01')

    def test_ifdef_sees_only_symbols_defined_so_far(self):
        a = assemble('.ifdef FOO\nnop\n.endif\nFOO: j FOO\n')
        self.assertEqual(a._symbols['FOO'].value, 0)
        self.assertEqual(bytes(a._sections['.text'].data).hex(), '6f000000')

    def test_nested_conditional_inside_false_block(self):
        src = """
        .ifdef UNDEFINED
          .ifndef ALSO_UNDEFINED
            nop
          .endif
        .else
          addi a0, a0, 1
        .endif
"""
        self.assertEqual(words(text(src)), [0x00150513])

    def test_elseif(self):
        src = """
        .equ MODE, 2
        .if 0
          addi a0, a0, 1
        .elseif MODE
          addi a0, a0, 2
        .else
          addi a0, a0, 3
        .endif
"""
        self.assertEqual(words(text(src)), [0x00250513])

    def test_unbalanced_conditionals(self):
        with self.assertRaises(RvAssemblerError):
            assemble('.endif\n')
        with self.assertRaises(RvAssemblerError):
            assemble('.if 1\nnop\n')

    def test_duplicate_label_is_an_error(self):
        with self.assertRaises(RvAssemblerError) as cm:
            assemble('L: nop\nL: nop\n')
        self.assertIn("'L' is already defined", str(cm.exception))


class TestCompressedWithLabels(unittest.TestCase):

    def test_c_j_backwards(self):
        self.assertEqual(text('L: c.nop\nc.j L\n').hex(), '0100fdbf')

    def test_c_beqz_forwards(self):
        self.assertEqual(text('c.beqz a0, L\nL: c.nop\n').hex(), '09c10100')

    def test_c_jal_and_bnez(self):
        a = assemble('c.jal f\nc.bnez s1, f\nnop\nf: c.nop\n')
        data = bytes(a._sections['.text'].data)
        self.assertEqual(data[:2].hex(), '2120')   # c.jal +8
        self.assertEqual(data[2:4].hex(), '99e0')  # c.bnez s1, +6

    def test_out_of_range(self):
        bad = ['c.addi a0, 32', 'c.addi a0, 0', 'c.li a0, -33', 'c.lui a0, 0',
               'c.lui a0, 32', 'c.lui sp, 1', 'c.slli a0, 0', 'c.lw a0, 128(a1)',
               'c.lw a0, 2(a1)', 'c.lwsp a0, 256(sp)', 'c.lwsp zero, 0(sp)',
               'c.addi4spn a0, sp, 0', 'c.addi16sp sp, 8', 'c.beqz a0, 256',
               'c.j 2048', 'c.j 1', 'c.mv a0, zero', 'c.add a0, zero',
               'c.lw a0, 0(t0)', 'c.lwsp a0, 4(a1)']
        for line in bad:
            with self.subTest(line=line):
                with self.assertRaises(RvAssemblerError):
                    text(line)

    def test_sp_forms_without_explicit_sp(self):
        self.assertEqual(text('c.lwsp a0, 4').hex(), text('c.lwsp a0, 4(sp)').hex())
        self.assertEqual(text('c.addi16sp 16').hex(), text('c.addi16sp sp, 16').hex())
        self.assertEqual(text('c.addi4spn a0, 4').hex(), text('c.addi4spn a0, sp, 4').hex())


class TestOperandValidation(unittest.TestCase):

    def test_register_where_immediate_expected(self):
        for line in ('addi a0, a1, t0', 'lui a0, a1', 'li a0, a1', 'beq a0, a1, a2',
                     'slli a0, a1, t1', 'csrrwi a0, mstatus, a1'):
            with self.subTest(line=line):
                with self.assertRaises(RvAssemblerError):
                    text(line)

    def test_immediate_where_register_expected(self):
        for line in ('add a0, a1, 5', 'mv a0, 1', 'jr 4', 'sw a0, 8', 'lw a0, 4(8)',
                     'csrrw a0, mstatus, 5'):
            with self.subTest(line=line):
                with self.assertRaises(RvAssemblerError):
                    text(line)

    def test_wrong_operand_count(self):
        for line in ('nop a0', 'add a0, a1', 'ret ra', 'addi a0, a1, 1, 2', 'add a0, a1,'):
            with self.subTest(line=line):
                with self.assertRaises(RvAssemblerError):
                    text(line)

    def test_error_message_names_expected_operands(self):
        with self.assertRaises(RvAssemblerError) as cm:
            text('addi a0, a1, t0')
        self.assertIn('expected (register, register, immediate)', str(cm.exception))

    def test_optional_operand_forms(self):
        self.assertEqual(text('jalr a0').hex(), text('jalr ra, 0(a0)').hex())
        self.assertEqual(text('jalr t0, a0').hex(), text('jalr t0, 0(a0)').hex())
        self.assertEqual(text('lw a0, (a1)').hex(), text('lw a0, 0(a1)').hex())
        self.assertEqual(text('L: jal L').hex(), text('L: jal ra, L').hex())

    def test_lo_as_memory_offset(self):
        a = assemble('lw a0, %lo(x)(a1)\n.data\n.word 0\nx: .word 1\n')
        w, = words(bytes(a._sections['.text'].data))
        self.assertEqual(w >> 20, a._symbols['x'].value)
        self.assertEqual((w >> 15) & 0x1F, 11)

    def test_hi_lo_with_offset(self):
        a = assemble('lui a0, %hi(x+4)\naddi a0, a0, %lo(x+4)\n.data\nx: .word 0\n',
                     base_address=0x10000FFC)
        lui, addi = words(bytes(a._sections['.text'].data))
        target = a._symbols['x'].value + 4
        lo = (addi >> 20) - (0x1000 if addi >> 31 else 0)
        self.assertEqual((((lui >> 12) << 12) + lo) & 0xFFFFFFFF, target)

    def test_expressions_are_rejected_not_miscompiled(self):
        for src in ('addi a0, a0, 4+4', '.equ X, 1\naddi a0, a0, X-1',
                    '.data\nx: .word x+4'):
            with self.subTest(src=src):
                with self.assertRaises(RvAssemblerError) as cm:
                    assemble(src)
                self.assertIn('not supported', str(cm.exception))

    def test_negative_immediates_still_work(self):
        self.assertEqual(words(text('addi a0, a0, -1')), [0xFFF50513])
        self.assertEqual(bytes(assemble('.data\n.byte -1, -2\n')._sections['.data'].data),
                         b'\xff\xfe')


class TestStringsAndComments(unittest.TestCase):

    def data(self, src):
        return bytes(assemble('.data\n' + src)._sections['.data'].data)

    def test_comment_characters_inside_strings(self):
        self.assertEqual(self.data('.asciz "a#b;c"  # real comment\n'), b'a#b;c\x00')

    def test_comma_string(self):
        self.assertEqual(self.data('.ascii ",", ".x"\n'), b',.x')

    def test_character_constants(self):
        self.assertEqual(self.data(".byte 'A', '#', '\\n'\n"), b'A#\n')
        self.assertEqual(words(text("li a0, 'A'")), [0x04100513])

    def test_label_followed_by_string_with_colon(self):
        a = assemble('.data\nmsg: .ascii "a:b"\n')
        self.assertEqual(bytes(a._sections['.data'].data), b'a:b')


class TestMacros(unittest.TestCase):

    def test_parameter_does_not_replace_inside_words(self):
        src = '.macro m a\naddi ra, ra, \\a\n.endm\nm 5\n'
        self.assertEqual(words(text(src)), [0x00508093])

    def test_gas_header_with_comma_after_name(self):
        src = '.macro setreg, reg, val\naddi \\reg, zero, \\val\n.endm\nsetreg a0, 7\n'
        self.assertEqual(words(text(src)), [0x00700513])

    def test_default_argument(self):
        src = '.macro inc reg, n=1\naddi \\reg, \\reg, \\n\n.endm\ninc a0\ninc a0, 4\n'
        self.assertEqual(words(text(src)), [0x00150513, 0x00450513])

    def test_concatenation_separator(self):
        src = '.macro lbl n\nlab\\n\\():\nnop\n.endm\nlbl 3\nj lab3\n'
        a = assemble(src)
        self.assertIn('lab3', a._symbols)

    def test_label_before_macro_call_is_kept(self):
        src = '.macro two\nnop\nnop\n.endm\nnop\nentry: two\n'
        a = assemble(src)
        self.assertEqual(a._symbols['entry'].value, 4)

    def test_too_many_arguments(self):
        with self.assertRaises(RvAssemblerError):
            assemble('.macro one a\nnop\n.endm\none 1, 2\n')


class TestSamples(unittest.TestCase):

    def test_hello_sample_assembles(self):
        a = RvAssembler()
        a.assemble_file(os.path.join(SAMPLES_DIR, 'hello.s'))
        self.assertGreater(len(a._sections['.text'].data), 0)


@unittest.skipUnless(shutil.which('llvm-mc'), 'llvm-mc not installed')
class TestAgainstLLVM(unittest.TestCase):
    """Exhaustive cross-check of RVC immediates against llvm-mc (if available)."""

    @staticmethod
    def _llvm(lines, compressed):
        attr = '+m,+zicsr,+zifencei' + (',+c' if compressed else '')
        p = subprocess.run(
            ['llvm-mc', '-triple=riscv32', f'-mattr={attr}', '-show-encoding',
             '-riscv-no-aliases'],
            input='\n'.join(lines) + '\n', capture_output=True, text=True, check=True)
        encs = re.findall(r'encoding: \[([^\]]*)\]', p.stdout)
        return [''.join(b.strip()[2:] for b in e.split(',')) for e in encs]

    def test_rvc_immediate_sweep(self):
        lines = []
        lines += [f'c.j {o}' for o in range(-2048, 2047, 2)]
        lines += [f'c.jal {o}' for o in range(-2048, 2047, 34)]
        lines += [f'c.beqz s1, {o}' for o in range(-256, 255, 2)]
        lines += [f'c.bnez a5, {o}' for o in range(-256, 255, 6)]
        lines += [f'c.lw a2, {o}(s0)' for o in range(0, 125, 4)]
        lines += [f'c.sw a3, {o}(a4)' for o in range(0, 125, 4)]
        lines += [f'c.lwsp t0, {o}(sp)' for o in range(0, 253, 4)]
        lines += [f'c.swsp t6, {o}(sp)' for o in range(0, 253, 4)]
        lines += [f'c.addi4spn a1, sp, {o}' for o in range(4, 1021, 4)]
        lines += [f'c.addi16sp sp, {o}' for o in range(-512, 497, 16) if o]
        lines += [f'c.lui t1, {o}' for o in list(range(1, 32)) + list(range(0xFFFE0, 0x100000))]
        lines += [f'c.li s2, {o}' for o in range(-32, 32)]
        lines += [f'c.addi s3, {o}' for o in range(-32, 32) if o]
        lines += [f'c.andi a0, {o}' for o in range(-32, 32)]
        lines += [f'c.{op} a0, {o}' for op in ('slli', 'srli', 'srai') for o in range(1, 32)]
        expected = self._llvm(lines, compressed=True)
        self.assertEqual(len(expected), len(lines))
        for line, exp in zip(lines, expected):
            with self.subTest(line=line):
                self.assertEqual(text(line).hex(), exp)

    def test_golden_table_is_up_to_date(self):
        # One llvm-mc run per line: pseudo-instructions may expand to
        # several encodings.
        for line, enc in GOLDEN_ENCODINGS:
            with self.subTest(line=line):
                expected = ''.join(self._llvm([line], compressed=line.startswith('c.')))
                self.assertEqual(enc, expected)


if __name__ == '__main__':
    unittest.main(verbosity=2)
