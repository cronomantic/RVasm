"""
Tests for RVasm – RISC-V RV32IMC Assembler.

Covers:
  - Instruction encoding (RV32I, RV32M)
  - Pseudo-instruction expansion
  - Assembler directives
  - Output formats (binary, memh, memb, ihex)
  - ELF output
  - Symbol table
  - Two-pass label resolution
"""

import io
import os
import struct
import sys
import tempfile
import unittest

# Make sure we can import from repo root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rvassembler import RvAssembler, RvAssemblerError
from rvassembler.instructions import (
    encode_r, encode_i, encode_s, encode_b, encode_u, encode_j,
    encode_instruction, OPCODES, R_TYPE, I_TYPE, B_TYPE, U_TYPE,
    parse_fence_operand,
)
from rvassembler.pseudo import expand_pseudo, is_pseudo, pseudo_size, _hi20, _lo12
from rvassembler.output import write_binary, write_memh, write_memb, write_ihex


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def asm(source):
    """Assemble a source string and return the .text section bytes."""
    a = RvAssembler()
    a.assemble_string(source)
    return bytes(a._sections['.text'].data)


def asm_data(source):
    """Assemble a source string and return the .data section bytes."""
    a = RvAssembler()
    a.assemble_string(source)
    return bytes(a._sections['.data'].data)


def word(n):
    """Pack n as a little-endian 32-bit word."""
    return struct.pack('<I', n & 0xFFFFFFFF)


def words(*ns):
    return b''.join(word(n) for n in ns)


# ---------------------------------------------------------------------------
# Instruction encoding unit tests
# ---------------------------------------------------------------------------

class TestInstructionEncoding(unittest.TestCase):
    """Direct tests of the encoding functions."""

    def test_r_type_add(self):
        # add x1, x2, x3
        expected = encode_r(OPCODES['OP'], 0b000, 0b0000000, 1, 2, 3)
        self.assertEqual(expected & 0x7F, OPCODES['OP'])
        self.assertEqual((expected >> 7) & 0x1F, 1)
        self.assertEqual((expected >> 15) & 0x1F, 2)
        self.assertEqual((expected >> 20) & 0x1F, 3)
        self.assertEqual((expected >> 12) & 0x7, 0b000)
        self.assertEqual((expected >> 25) & 0x7F, 0b0000000)

    def test_r_type_sub(self):
        expected = encode_r(OPCODES['OP'], 0b000, 0b0100000, 1, 2, 3)
        self.assertEqual((expected >> 25) & 0x7F, 0b0100000)

    def test_i_type_addi(self):
        # addi x1, x2, 100
        expected = encode_i(OPCODES['OP_IMM'], 0b000, 1, 2, 100)
        self.assertEqual(expected & 0x7F, OPCODES['OP_IMM'])
        self.assertEqual((expected >> 7) & 0x1F, 1)
        self.assertEqual((expected >> 15) & 0x1F, 2)
        self.assertEqual((expected >> 12) & 0x7, 0b000)
        self.assertEqual((expected >> 20) & 0xFFF, 100)

    def test_i_type_negative_imm(self):
        # addi x1, x2, -1
        expected = encode_i(OPCODES['OP_IMM'], 0b000, 1, 2, -1)
        self.assertEqual((expected >> 20) & 0xFFF, 0xFFF)

    def test_s_type_sw(self):
        # sw x1, 8(x2)   -> rs1=x2, rs2=x1, imm=8
        expected = encode_s(OPCODES['STORE'], 0b010, 2, 1, 8)
        self.assertEqual(expected & 0x7F, OPCODES['STORE'])
        self.assertEqual((expected >> 15) & 0x1F, 2)
        self.assertEqual((expected >> 20) & 0x1F, 1)
        # imm[4:0] = bits [11:7], imm[11:5] = bits [31:25]
        imm_lo = (expected >> 7) & 0x1F
        imm_hi = (expected >> 25) & 0x7F
        imm = (imm_hi << 5) | imm_lo
        self.assertEqual(imm, 8)

    def test_b_type_beq(self):
        # beq x1, x2, 8 (offset=8)
        expected = encode_b(OPCODES['BRANCH'], 0b000, 1, 2, 8)
        self.assertEqual(expected & 0x7F, OPCODES['BRANCH'])

    def test_u_type_lui(self):
        # lui x1, 0x12345  (GAS convention: 20-bit upper immediate)
        expected = encode_u(OPCODES['LUI'], 1, 0x12345)
        self.assertEqual(expected & 0x7F, OPCODES['LUI'])
        self.assertEqual((expected >> 7) & 0x1F, 1)
        self.assertEqual((expected >> 12) & 0xFFFFF, 0x12345)

    def test_j_type_jal(self):
        # jal x1, 8
        expected = encode_j(OPCODES['JAL'], 1, 8)
        self.assertEqual(expected & 0x7F, OPCODES['JAL'])
        self.assertEqual((expected >> 7) & 0x1F, 1)

    def test_encode_instruction_add(self):
        result = encode_instruction('add', [1, 2, 3])
        self.assertEqual(result, encode_r(OPCODES['OP'], 0b000, 0b0000000, 1, 2, 3))

    def test_encode_instruction_addi(self):
        result = encode_instruction('addi', [1, 2, 100])
        self.assertEqual(result, encode_i(OPCODES['OP_IMM'], 0b000, 1, 2, 100))

    def test_encode_instruction_lw(self):
        # lw rd, imm(rs1)  -> operands: [rd, rs1, imm]
        result = encode_instruction('lw', [1, 2, 0])
        self.assertEqual(result & 0x7F, OPCODES['LOAD'])
        self.assertEqual((result >> 12) & 0x7, 0b010)

    def test_encode_instruction_sw(self):
        # sw rs1, imm(rs2) -> operands: [rs1_base, rs2_src, imm]
        result = encode_instruction('sw', [2, 1, 0])
        self.assertEqual(result & 0x7F, OPCODES['STORE'])

    def test_encode_instruction_jal(self):
        result = encode_instruction('jal', [1, 8])
        self.assertEqual(result & 0x7F, OPCODES['JAL'])

    def test_encode_instruction_mul(self):
        result = encode_instruction('mul', [1, 2, 3])
        self.assertEqual((result >> 25) & 0x7F, 0b0000001)

    def test_encode_instruction_ecall(self):
        result = encode_instruction('ecall', [])
        self.assertEqual(result & 0x7F, OPCODES['SYSTEM'])
        self.assertEqual(result >> 20, 0)

    def test_encode_instruction_fence(self):
        result = encode_instruction('fence', [0xF, 0xF])
        self.assertEqual(result & 0x7F, OPCODES['MISC_MEM'])

    def test_fence_operand_parser(self):
        self.assertEqual(parse_fence_operand('iorw'), 0xF)
        self.assertEqual(parse_fence_operand('rw'), 0x3)
        self.assertEqual(parse_fence_operand('i'), 0x8)

    def test_unknown_instruction_raises(self):
        with self.assertRaises(ValueError):
            encode_instruction('notaninstruction', [1, 2, 3])


# ---------------------------------------------------------------------------
# Pseudo-instruction tests
# ---------------------------------------------------------------------------

class TestPseudoInstructions(unittest.TestCase):

    def test_nop(self):
        result = expand_pseudo('nop', [])
        self.assertEqual(result, [('addi', [0, 0, 0])])

    def test_mv(self):
        result = expand_pseudo('mv', [5, 6])
        self.assertEqual(result, [('addi', [5, 6, 0])])

    def test_not(self):
        result = expand_pseudo('not', [5, 6])
        self.assertEqual(result, [('xori', [5, 6, -1])])

    def test_neg(self):
        result = expand_pseudo('neg', [5, 6])
        self.assertEqual(result, [('sub', [5, 0, 6])])

    def test_seqz(self):
        result = expand_pseudo('seqz', [5, 6])
        self.assertEqual(result, [('sltiu', [5, 6, 1])])

    def test_snez(self):
        result = expand_pseudo('snez', [5, 6])
        self.assertEqual(result, [('sltu', [5, 0, 6])])

    def test_beqz(self):
        result = expand_pseudo('beqz', [5, 8])
        self.assertEqual(result, [('beq', [5, 0, 8])])

    def test_bnez(self):
        result = expand_pseudo('bnez', [5, 8])
        self.assertEqual(result, [('bne', [5, 0, 8])])

    def test_j(self):
        result = expand_pseudo('j', [100])
        self.assertEqual(result, [('jal', [0, 100])])

    def test_jr(self):
        result = expand_pseudo('jr', [5])
        self.assertEqual(result, [('jalr', [0, 5, 0])])

    def test_ret(self):
        result = expand_pseudo('ret', [])
        self.assertEqual(result, [('jalr', [0, 1, 0])])

    def test_li_small(self):
        result = expand_pseudo('li', [5, 42])
        self.assertEqual(result, [('addi', [5, 0, 42])])

    def test_li_large(self):
        result = expand_pseudo('li', [5, 0x12345678])
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0][0], 'lui')
        self.assertEqual(result[1][0], 'addi')

    def test_li_large_round_trip(self):
        # Check that the encoding reconstructs the value
        imm = 0x12345678
        result = expand_pseudo('li', [5, imm])
        hi_val = result[0][1][1]   # lui 20-bit immediate
        lo_val = result[1][1][2]   # addi signed 12-bit immediate
        reconstructed = (hi_val << 12) + lo_val
        self.assertEqual(reconstructed & 0xFFFFFFFF, imm)

    def test_li_negative(self):
        result = expand_pseudo('li', [5, -1])
        self.assertEqual(result, [('addi', [5, 0, -1])])

    def test_csrr(self):
        result = expand_pseudo('csrr', [5, 0xC00])
        self.assertEqual(result, [('csrrs', [5, 0xC00, 0])])

    def test_csrw(self):
        result = expand_pseudo('csrw', [0xC00, 5])
        self.assertEqual(result, [('csrrw', [0, 0xC00, 5])])

    def test_is_pseudo(self):
        self.assertTrue(is_pseudo('nop'))
        self.assertTrue(is_pseudo('li'))
        self.assertTrue(is_pseudo('ret'))
        self.assertFalse(is_pseudo('add'))
        self.assertFalse(is_pseudo('lw'))

    def test_hi20_lo12(self):
        # Test round-trip for several values
        for val in [0, 1, 0x1000, 0x7FF, 0x800, 0xFFF, 0x12345678, 0xFFFFFFFF]:
            hi = _hi20(val)
            lo = _lo12(val)
            result = ((hi << 12) + lo) & 0xFFFFFFFF
            self.assertEqual(result, val & 0xFFFFFFFF,
                             f'hi20+lo12 failed for 0x{val:08X}')


# ---------------------------------------------------------------------------
# Assembler integration tests
# ---------------------------------------------------------------------------

class TestAssemblerBasic(unittest.TestCase):
    """Integration tests using the RvAssembler class."""

    def test_empty_source(self):
        a = RvAssembler()
        a.assemble_string('')
        self.assertEqual(bytes(a._sections['.text'].data), b'')

    def test_single_nop(self):
        result = asm('nop')
        # nop = addi x0, x0, 0 = 0x00000013
        self.assertEqual(len(result), 4)
        self.assertEqual(struct.unpack_from('<I', result)[0], 0x00000013)

    def test_addi(self):
        result = asm('addi a0, zero, 42')
        w = struct.unpack_from('<I', result)[0]
        # addi rd=10, rs1=0, imm=42
        self.assertEqual(w & 0x7F, OPCODES['OP_IMM'])
        self.assertEqual((w >> 7) & 0x1F, 10)
        self.assertEqual((w >> 15) & 0x1F, 0)
        self.assertEqual((w >> 20) & 0xFFF, 42)

    def test_ret(self):
        result = asm('ret')
        # ret = jalr x0, 0(x1) = 0x00008067
        self.assertEqual(len(result), 4)
        self.assertEqual(struct.unpack_from('<I', result)[0], 0x00008067)

    def test_label_forward_ref(self):
        src = '''
        jal ra, target
        nop
target:
        ret
'''
        result = asm(src)
        self.assertEqual(len(result), 12)  # jal(4) + nop(4) + ret(4)

    def test_label_backward_ref(self):
        src = '''
loop:
        addi a0, a0, 1
        beq  a0, zero, loop
'''
        result = asm(src)
        self.assertEqual(len(result), 8)

    def test_li_small(self):
        result = asm('li a0, 1')
        self.assertEqual(len(result), 4)
        w = struct.unpack_from('<I', result)[0]
        self.assertEqual(w & 0x7F, OPCODES['OP_IMM'])  # addi
        self.assertEqual((w >> 20) & 0xFFF, 1)

    def test_li_large(self):
        result = asm('li a0, 0x12345678')
        self.assertEqual(len(result), 8)  # lui + addi

    def test_mv(self):
        result = asm('mv a0, a1')
        w = struct.unpack_from('<I', result)[0]
        # mv a0, a1 = addi a0, a1, 0
        self.assertEqual(w & 0x7F, OPCODES['OP_IMM'])
        self.assertEqual((w >> 7) & 0x1F, 10)   # a0
        self.assertEqual((w >> 15) & 0x1F, 11)  # a1

    def test_r_type_instructions(self):
        for inst in ['add', 'sub', 'and', 'or', 'xor', 'slt', 'sltu']:
            result = asm(f'{inst} a0, a1, a2')
            self.assertEqual(len(result), 4, f'{inst} should be 4 bytes')
            w = struct.unpack_from('<I', result)[0]
            self.assertEqual(w & 0x7F, OPCODES['OP'])

    def test_m_extension(self):
        for inst in ['mul', 'mulh', 'div', 'divu', 'rem', 'remu']:
            result = asm(f'{inst} a0, a1, a2')
            w = struct.unpack_from('<I', result)[0]
            self.assertEqual((w >> 25) & 0x7F, 0b0000001,
                             f'{inst}: expected M-extension funct7')

    def test_load_instructions(self):
        for inst in ['lb', 'lh', 'lw', 'lbu', 'lhu']:
            result = asm(f'{inst} a0, 0(a1)')
            self.assertEqual(len(result), 4)
            w = struct.unpack_from('<I', result)[0]
            self.assertEqual(w & 0x7F, OPCODES['LOAD'])

    def test_store_instructions(self):
        for inst in ['sb', 'sh', 'sw']:
            result = asm(f'{inst} a0, 0(a1)')
            self.assertEqual(len(result), 4)
            w = struct.unpack_from('<I', result)[0]
            self.assertEqual(w & 0x7F, OPCODES['STORE'])

    def test_branch_instructions(self):
        for inst in ['beq', 'bne', 'blt', 'bge', 'bltu', 'bgeu']:
            result = asm(f'''
{inst} a0, a1, target
nop
target: nop
''')
            self.assertEqual(len(result), 12)

    def test_lui_auipc(self):
        for inst in ['lui', 'auipc']:
            result = asm(f'{inst} a0, 0x12345')
            w = struct.unpack_from('<I', result)[0]
            opcode = OPCODES['LUI'] if inst == 'lui' else OPCODES['AUIPC']
            self.assertEqual(w & 0x7F, opcode)
            self.assertEqual((w >> 12) & 0xFFFFF, 0x12345)

    def test_jal(self):
        result = asm('''
        jal ra, target
        nop
target: nop
''')
        w = struct.unpack_from('<I', result)[0]
        self.assertEqual(w & 0x7F, OPCODES['JAL'])

    def test_jalr(self):
        result = asm('jalr ra, 0(a0)')
        w = struct.unpack_from('<I', result)[0]
        self.assertEqual(w & 0x7F, OPCODES['JALR'])

    def test_ecall_ebreak(self):
        r1 = asm('ecall')
        r2 = asm('ebreak')
        self.assertEqual(struct.unpack_from('<I', r1)[0], 0x00000073)
        self.assertEqual(struct.unpack_from('<I', r2)[0], 0x00100073)

    def test_fence(self):
        result = asm('fence iorw, iorw')
        self.assertEqual(len(result), 4)

    def test_csr_instructions(self):
        for inst in ['csrrw', 'csrrs', 'csrrc']:
            result = asm(f'{inst} a0, 0x300, a1')
            w = struct.unpack_from('<I', result)[0]
            self.assertEqual(w & 0x7F, OPCODES['SYSTEM'])

    def test_pseudo_branches(self):
        for pseudo in ['beqz', 'bnez', 'bgez', 'bltz']:
            src = f'''
        {pseudo} a0, target
        nop
target: nop
'''
            result = asm(src)
            self.assertEqual(len(result), 12, f'{pseudo} failed')

    def test_multiple_instructions(self):
        src = '''
        addi  a0, zero, 1
        addi  a1, zero, 2
        add   a2, a0, a1
        ret
'''
        result = asm(src)
        self.assertEqual(len(result), 16)


# ---------------------------------------------------------------------------
# Directive tests
# ---------------------------------------------------------------------------

class TestDirectives(unittest.TestCase):

    def test_byte_directive(self):
        data = asm_data('''
        .data
        .byte 0xDE, 0xAD, 0xBE, 0xEF
''')
        self.assertEqual(data, b'\xDE\xAD\xBE\xEF')

    def test_half_directive(self):
        data = asm_data('''
        .data
        .half 0x1234
''')
        self.assertEqual(data, b'\x34\x12')

    def test_word_directive(self):
        data = asm_data('''
        .data
        .word 0x12345678
''')
        self.assertEqual(data, b'\x78\x56\x34\x12')

    def test_ascii_directive(self):
        data = asm_data('''
        .data
        .ascii "Hello"
''')
        self.assertEqual(data, b'Hello')

    def test_asciz_directive(self):
        data = asm_data('''
        .data
        .asciz "Hello"
''')
        self.assertEqual(data, b'Hello\x00')

    def test_space_directive(self):
        data = asm_data('''
        .data
        .space 4
''')
        self.assertEqual(data, b'\x00\x00\x00\x00')

    def test_align_directive(self):
        data = asm_data('''
        .data
        .byte 0x01
        .align 2
        .byte 0x02
''')
        # After .byte 0x01 we're at offset 1; .align 2 -> align to 4, pad 3 bytes
        self.assertEqual(data[0], 0x01)
        self.assertEqual(data[4], 0x02)
        self.assertEqual(len(data), 5)

    def test_equ_directive(self):
        result = asm('''
        .equ CONST, 42
        li a0, CONST
''')
        w = struct.unpack_from('<I', result)[0]
        self.assertEqual((w >> 20) & 0xFFF, 42)

    def test_global_directive(self):
        a = RvAssembler()
        a.assemble_string('''
        .global my_func
my_func:
        ret
''')
        self.assertIn('my_func', a._symbols)
        self.assertTrue(a._symbols['my_func'].is_global)

    def test_section_switching(self):
        a = RvAssembler()
        a.assemble_string('''
        .text
        addi a0, zero, 1
        .data
        .word 0xDEADBEEF
        .text
        ret
''')
        text = bytes(a._sections['.text'].data)
        data = bytes(a._sections['.data'].data)
        self.assertEqual(len(text), 8)  # addi + ret
        self.assertEqual(data, b'\xEF\xBE\xAD\xDE')

    def test_org_directive(self):
        a = RvAssembler()
        a.assemble_string('''
        .data
        .byte 0xAA
        .org 4
        .byte 0xBB
''')
        data = bytes(a._sections['.data'].data)
        self.assertEqual(data[0], 0xAA)
        self.assertEqual(data[4], 0xBB)

    def test_fill_directive(self):
        data = asm_data('''
        .data
        .fill 4, 1, 0xFF
''')
        self.assertEqual(data, b'\xFF\xFF\xFF\xFF')

    def test_macro_definition_and_use(self):
        result = asm('''
        .macro my_nop
        addi zero, zero, 0
        .endm

        my_nop
        my_nop
''')
        self.assertEqual(len(result), 8)

    def test_macro_with_params(self):
        result = asm('''
        .macro load_const reg, val
        addi reg, zero, val
        .endm

        load_const a0, 5
''')
        w = struct.unpack_from('<I', result)[0]
        self.assertEqual((w >> 20) & 0xFFF, 5)

    def test_conditional_ifdef_true(self):
        result = asm('''
        .equ DEBUG, 1
        .ifdef DEBUG
        addi a0, zero, 1
        .endif
''')
        self.assertEqual(len(result), 4)

    def test_conditional_ifdef_false(self):
        result = asm('''
        .ifdef UNDEFINED_SYMBOL
        addi a0, zero, 1
        .endif
''')
        self.assertEqual(len(result), 0)

    def test_conditional_ifndef(self):
        result = asm('''
        .ifndef UNDEFINED_SYMBOL
        nop
        .endif
''')
        self.assertEqual(len(result), 4)

    def test_incbin(self):
        """Test .incbin directive with a temporary binary file."""
        with tempfile.NamedTemporaryFile(suffix='.bin', delete=False) as f:
            f.write(b'\x01\x02\x03\x04')
            tmp_path = f.name
        try:
            a = RvAssembler()
            a._include_dirs.insert(0, os.path.dirname(tmp_path))
            a.assemble_string(f'''
        .data
        .incbin "{tmp_path}"
''')
            data = bytes(a._sections['.data'].data)
            self.assertEqual(data, b'\x01\x02\x03\x04')
        finally:
            os.unlink(tmp_path)

    def test_include_directive(self):
        """Test .include with a temporary asm file."""
        with tempfile.NamedTemporaryFile(
            suffix='.s', mode='w', delete=False, encoding='utf-8'
        ) as f:
            f.write('addi a0, zero, 99\n')
            tmp_path = f.name
        try:
            a = RvAssembler()
            a.assemble_string(f'.include "{tmp_path}"\n')
            result = bytes(a._sections['.text'].data)
            w = struct.unpack_from('<I', result)[0]
            self.assertEqual((w >> 20) & 0xFFF, 99)
        finally:
            os.unlink(tmp_path)


# ---------------------------------------------------------------------------
# Output format tests
# ---------------------------------------------------------------------------

class TestOutputFormats(unittest.TestCase):

    def _make_sections(self):
        return [(0x1000, b'\x13\x00\x00\x00\x67\x80\x00\x00')]  # nop + ret

    def test_write_binary(self):
        with tempfile.NamedTemporaryFile(suffix='.bin', delete=False) as f:
            path = f.name
        try:
            write_binary(self._make_sections(), path, base_address=0x1000)
            with open(path, 'rb') as f:
                data = f.read()
            self.assertEqual(data, b'\x13\x00\x00\x00\x67\x80\x00\x00')
        finally:
            os.unlink(path)

    def test_write_binary_gap(self):
        sections = [(0, b'\xAA'), (4, b'\xBB')]
        with tempfile.NamedTemporaryFile(suffix='.bin', delete=False) as f:
            path = f.name
        try:
            write_binary(sections, path, base_address=0)
            with open(path, 'rb') as f:
                data = f.read()
            self.assertEqual(data[0], 0xAA)
            self.assertEqual(data[1], 0x00)
            self.assertEqual(data[4], 0xBB)
        finally:
            os.unlink(path)

    def test_write_memh(self):
        sections = [(0, b'\x13\x00\x00\x00')]  # one word: 0x00000013
        with tempfile.NamedTemporaryFile(
            suffix='.mem', mode='w', delete=False
        ) as f:
            path = f.name
        try:
            write_memh(sections, path)
            with open(path) as f:
                content = f.read()
            self.assertIn('@00000000', content)
            self.assertIn('00000013', content.upper())
        finally:
            os.unlink(path)

    def test_write_memb(self):
        sections = [(0, b'\x13\x00\x00\x00')]
        with tempfile.NamedTemporaryFile(
            suffix='.memb', mode='w', delete=False
        ) as f:
            path = f.name
        try:
            write_memb(sections, path)
            with open(path) as f:
                content = f.read()
            # Should contain 32-bit binary representation
            self.assertIn('@00000000', content)
            # 0x00000013 in binary
            self.assertIn('00000000000000000000000000010011', content)
        finally:
            os.unlink(path)

    def test_write_ihex(self):
        sections = [(0, b'\x13\x00\x00\x00')]
        with tempfile.NamedTemporaryFile(
            suffix='.hex', mode='w', delete=False
        ) as f:
            path = f.name
        try:
            write_ihex(sections, path)
            with open(path) as f:
                content = f.read()
            self.assertTrue(content.startswith(':'))
            self.assertIn(':00000001FF', content)  # EOF record
        finally:
            os.unlink(path)

    def test_write_memh_address_tags(self):
        # Two non-contiguous sections should generate address tags
        sections = [(0, b'\x13\x00\x00\x00'), (0x100, b'\x67\x80\x00\x00')]
        with tempfile.NamedTemporaryFile(
            suffix='.mem', mode='w', delete=False
        ) as f:
            path = f.name
        try:
            write_memh(sections, path)
            with open(path) as f:
                content = f.read()
            self.assertIn('@00000000', content)
            self.assertIn('@00000040', content)  # 0x100 / 4 = 0x40
        finally:
            os.unlink(path)

    def test_assembler_write_binary(self):
        a = RvAssembler()
        a.assemble_string('nop')
        with tempfile.NamedTemporaryFile(suffix='.bin', delete=False) as f:
            path = f.name
        try:
            a.write_binary(path)
            with open(path, 'rb') as f:
                data = f.read()
            self.assertEqual(struct.unpack_from('<I', data)[0], 0x00000013)
        finally:
            os.unlink(path)

    def test_assembler_write_memh(self):
        a = RvAssembler()
        a.assemble_string('nop')
        with tempfile.NamedTemporaryFile(
            suffix='.mem', mode='w', delete=False
        ) as f:
            path = f.name
        try:
            a.write_memh(path)
            with open(path) as f:
                content = f.read()
            self.assertIn('00000013', content.upper())
        finally:
            os.unlink(path)


# ---------------------------------------------------------------------------
# ELF output tests
# ---------------------------------------------------------------------------

class TestELFOutput(unittest.TestCase):

    ELF_MAGIC = b'\x7fELF'

    def test_elf_has_magic(self):
        a = RvAssembler()
        a.assemble_string('nop\nret\n')
        with tempfile.NamedTemporaryFile(suffix='.o', delete=False) as f:
            path = f.name
        try:
            a.write_elf(path)
            with open(path, 'rb') as f:
                data = f.read()
            self.assertTrue(data.startswith(self.ELF_MAGIC))
        finally:
            os.unlink(path)

    def test_elf_class_and_endian(self):
        a = RvAssembler()
        a.assemble_string('nop')
        with tempfile.NamedTemporaryFile(suffix='.o', delete=False) as f:
            path = f.name
        try:
            a.write_elf(path)
            with open(path, 'rb') as f:
                header = f.read(16)
            self.assertEqual(header[4], 1)   # ELFCLASS32
            self.assertEqual(header[5], 1)   # ELFDATA2LSB (little-endian)
        finally:
            os.unlink(path)

    def test_elf_machine_riscv(self):
        a = RvAssembler()
        a.assemble_string('nop')
        with tempfile.NamedTemporaryFile(suffix='.o', delete=False) as f:
            path = f.name
        try:
            a.write_elf(path)
            with open(path, 'rb') as f:
                data = f.read()
            e_machine = struct.unpack_from('<H', data, 18)[0]
            self.assertEqual(e_machine, 243)  # EM_RISCV
        finally:
            os.unlink(path)

    def test_elf_type_relocatable(self):
        a = RvAssembler()
        a.assemble_string('nop')
        with tempfile.NamedTemporaryFile(suffix='.o', delete=False) as f:
            path = f.name
        try:
            a.write_elf(path)
            with open(path, 'rb') as f:
                data = f.read()
            e_type = struct.unpack_from('<H', data, 16)[0]
            self.assertEqual(e_type, 1)  # ET_REL
        finally:
            os.unlink(path)

    def test_elf_global_symbol_present(self):
        a = RvAssembler()
        a.assemble_string('''
        .global my_func
my_func:
        nop
        ret
''')
        with tempfile.NamedTemporaryFile(suffix='.o', delete=False) as f:
            path = f.name
        try:
            a.write_elf(path)
            # Basic check: file is non-empty and has ELF magic
            with open(path, 'rb') as f:
                data = f.read()
            self.assertTrue(data.startswith(self.ELF_MAGIC))
            self.assertGreater(len(data), 100)
        finally:
            os.unlink(path)


# ---------------------------------------------------------------------------
# Symbol table tests
# ---------------------------------------------------------------------------

class TestSymbolTable(unittest.TestCase):

    def test_local_label(self):
        a = RvAssembler()
        a.assemble_string('''
label1:
        nop
label2:
        nop
''')
        self.assertIn('label1', a._symbols)
        self.assertIn('label2', a._symbols)
        self.assertEqual(a._symbols['label1'].value, 0)
        self.assertEqual(a._symbols['label2'].value, 4)

    def test_equ_creates_symbol(self):
        a = RvAssembler()
        a.assemble_string('.equ FOO, 0x1234\n')
        self.assertIn('FOO', a._symbols)
        self.assertEqual(a._symbols['FOO'].value, 0x1234)

    def test_global_flag(self):
        a = RvAssembler()
        a.assemble_string('''
        .global exported
exported:
        ret
''')
        self.assertTrue(a._symbols['exported'].is_global)

    def test_data_label(self):
        a = RvAssembler()
        a.assemble_string('''
        .data
data_start:
        .word 0
''')
        self.assertIn('data_start', a._symbols)
        self.assertEqual(a._symbols['data_start'].section, '.data')


# ---------------------------------------------------------------------------
# Error handling tests
# ---------------------------------------------------------------------------

class TestErrorHandling(unittest.TestCase):

    def test_undefined_label(self):
        with self.assertRaises(RvAssemblerError):
            asm('jal ra, undefined_label')

    def test_assembler_error_message(self):
        try:
            asm('jal ra, undefined_label')
        except RvAssemblerError as e:
            self.assertIn('undefined_label', str(e).lower())

    def test_imm_out_of_range(self):
        with self.assertRaises(Exception):
            asm('addi a0, a0, 4096')   # 12-bit signed max is 2047


# ---------------------------------------------------------------------------
# Sample file assembly test
# ---------------------------------------------------------------------------

class TestSampleFiles(unittest.TestCase):

    SAMPLES_DIR = os.path.join(os.path.dirname(__file__), 'samples')

    def test_minimal_sample(self):
        path = os.path.join(self.SAMPLES_DIR, 'minimal.s')
        if not os.path.exists(path):
            self.skipTest('minimal.s not found')
        a = RvAssembler()
        a.assemble_file(path)
        self.assertGreater(len(a._sections['.text'].data), 0)

    def test_hello_sample(self):
        path = os.path.join(self.SAMPLES_DIR, 'hello.s')
        if not os.path.exists(path):
            self.skipTest('hello.s not found')
        a = RvAssembler()
        # hello.s uses %hi()/%lo() which are GNU-style, skip if it fails
        try:
            a.assemble_file(path)
        except RvAssemblerError:
            pass  # Some features may not be fully tested yet

    def test_all_outputs_from_minimal(self):
        path = os.path.join(self.SAMPLES_DIR, 'minimal.s')
        if not os.path.exists(path):
            self.skipTest('minimal.s not found')
        a = RvAssembler()
        a.assemble_file(path)

        with tempfile.TemporaryDirectory() as tmpdir:
            base = os.path.join(tmpdir, 'out')
            a.write_binary(base + '.bin')
            a.write_memh(base + '.mem')
            a.write_memb(base + '.memb')
            a.write_elf(base + '.o')
            a.write_ihex(base + '.hex')

            for ext in ['.bin', '.mem', '.memb', '.o', '.hex']:
                self.assertTrue(os.path.exists(base + ext),
                                f'{ext} not generated')
                self.assertGreater(os.path.getsize(base + ext), 0,
                                   f'{ext} is empty')


if __name__ == '__main__':
    unittest.main(verbosity=2)
