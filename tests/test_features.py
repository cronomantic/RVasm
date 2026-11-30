"""
Tests for expressions, ELF relocations / external symbols, the preprocessor
(.rept/.irp/.irpc, nested macros) and assorted directives.

RELOC_MAIN_EXPECTED was produced from tests/samples/reloc_main.s with::

    llvm-mc -triple=riscv32 -mattr=+m,+c,-relax -riscv-asm-relax-branches=0 \\
            -filetype=obj reloc_main.s     # with '.option norvc' prepended
    llvm-readelf -r

When llvm-mc and ld.lld are installed, an extra test links the RVasm object
and the LLVM object against tests/samples/reloc_lib.s and compares the images.
"""

import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rvassembler import RvAssembler, RvAssemblerError
from rvassembler.expr import Val, evaluate, ExprError


SAMPLES_DIR = os.path.join(os.path.dirname(__file__), 'samples')


def assemble(source, base_address=0):
    a = RvAssembler(base_address=base_address)
    a.assemble_string(source)
    return a


def section(a, name='.text'):
    return bytes(a._sections[name].data)


def words(data):
    return list(struct.unpack(f'<{len(data) // 4}I', data))


def data_words(src, base_address=0):
    return words(section(assemble('.data\n' + src, base_address), '.data'))


# ---------------------------------------------------------------------------
# Minimal ELF32 reader (enough to inspect what RVasm writes)
# ---------------------------------------------------------------------------

class Elf:
    def __init__(self, data):
        self.data = data
        (self.e_type, self.e_machine, _, _, _, shoff, self.e_flags, _, _, _,
         shentsize, shnum, shstrndx) = struct.unpack_from('<HHIIIIIHHHHHH', data, 16)
        self.sections = []
        for i in range(shnum):
            fields = struct.unpack_from('<IIIIIIIIII', data, shoff + i * shentsize)
            self.sections.append(dict(zip(
                ('name', 'type', 'flags', 'addr', 'offset', 'size', 'link', 'info',
                 'align', 'entsize'), fields)))
        shstr = self.sections[shstrndx]
        for s in self.sections:
            s['name'] = self._str(shstr, s['name'])
        self.by_name = {s['name']: s for s in self.sections}

        symtab = self.by_name['.symtab']
        strtab = self.sections[symtab['link']]
        self.symbols = []
        for i in range(symtab['size'] // 16):
            name, value, size, info, other, shndx = struct.unpack_from(
                '<IIIBBH', data, symtab['offset'] + i * 16)
            if shndx == 0:
                sec = 'UND'
            elif shndx == 0xFFF1:
                sec = 'ABS'
            else:
                sec = self.sections[shndx]['name']
            self.symbols.append({'name': self._str(strtab, name), 'value': value,
                                 'size': size, 'bind': info >> 4, 'type': info & 0xF,
                                 'section': sec})

    def _str(self, strsec, off):
        start = strsec['offset'] + off
        end = self.data.index(b'\0', start)
        return self.data[start:end].decode()

    def symbol(self, name):
        return next(s for s in self.symbols if s['name'] == name)

    def relocations(self):
        """List of (section, offset, type, target) with target 'sym+addend'."""
        result = []
        for s in self.sections:
            if s['type'] != 4:      # SHT_RELA
                continue
            target_sec = self.sections[s['info']]['name']
            for i in range(s['size'] // 12):
                off, info, addend = struct.unpack_from('<IIi', self.data, s['offset'] + i * 12)
                sym = self.symbols[info >> 8]
                if sym['type'] == 3 or not sym['name']:     # section / unnamed symbol
                    target = f"{sym['section']}+{sym['value'] + addend}"
                else:
                    target = f"{sym['name']}+{addend}"
                result.append((target_sec, off, info & 0xFF, target))
        return result

    def section_bytes(self, name):
        s = self.by_name[name]
        return self.data[s['offset']:s['offset'] + s['size']]


def elf_of(a):
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'out.o')
        a.write_elf(path)
        with open(path, 'rb') as f:
            return Elf(f.read())


R_32, R_BRANCH, R_JAL, R_CALL_PLT = 1, 16, 17, 19
R_PCREL_HI20, R_PCREL_LO12_I, R_PCREL_LO12_S = 23, 24, 25
R_HI20, R_LO12_I, R_LO12_S = 26, 27, 28
R_RVC_BRANCH, R_RVC_JUMP = 44, 45

RELOC_MAIN_EXPECTED = [
    ('.text', 0x00, R_CALL_PLT, 'ext_func+0'),
    ('.text', 0x10, R_PCREL_HI20, 'ext_data+0'),
    ('.text', 0x14, R_PCREL_LO12_I, '.Lpcrel_hi0+0'),
    ('.text', 0x18, R_PCREL_HI20, 'table+0'),
    ('.text', 0x1c, R_PCREL_LO12_I, '.Lpcrel_hi1+0'),
    ('.text', 0x20, R_HI20, 'ext_data+8'),
    ('.text', 0x24, R_LO12_I, 'ext_data+8'),
    ('.text', 0x28, R_HI20, 'table+0'),
    ('.text', 0x2c, R_LO12_S, 'table+0'),
    ('.text', 0x30, R_LO12_I, 'table+0'),
    ('.text', 0x34, R_PCREL_HI20, 'buffer+4'),
    ('.text', 0x38, R_PCREL_LO12_I, '.Lhi0+0'),
    ('.text', 0x3c, R_PCREL_LO12_S, '.Lhi0+0'),
    ('.text', 0x40, R_BRANCH, 'ext_func+0'),
    ('.text', 0x44, R_JAL, 'ext_far+0'),
    ('.text', 0x4c, R_RVC_JUMP, 'ext_func+0'),
    ('.text', 0x4e, R_RVC_BRANCH, 'ext_func+0'),
    ('.data', 0x00, R_32, 'ext_data+0'),
    ('.data', 0x04, R_32, 'ext_data+4'),
    ('.data', 0x08, R_32, 'table+0'),
    ('.data', 0x0c, R_32, 'local_func+0'),
    ('.data', 0x10, R_32, '.data+16'),
]


# ---------------------------------------------------------------------------
# Expressions
# ---------------------------------------------------------------------------

class TestExpressions(unittest.TestCase):

    def test_precedence_and_operators(self):
        # GNU as precedence: '&' binds tighter than '+'; comparisons give -1
        self.assertEqual(
            data_words('.word 1 + 2 & 3, (1 == 1), (2 < 1), 1 && 2, !0, -7/2, -7%2, 2*3+1, '
                       '1 << 4 | 1, ~0, (3 > 2) + 5, 0x10 >> 2, 10 - 2 - 3'),
            [3, 0xFFFFFFFF, 0, 1, 1, 0xFFFFFFFD, 0xFFFFFFFF, 7, 17, 0xFFFFFFFF, 4, 4, 5])

    def test_parentheses_and_char_constants(self):
        self.assertEqual(data_words(".word (1 + 2) * 3, 'A' + 1, ~('a' ^ 0x20)"),
                         [9, 66, 0xFFFFFFBE])

    def test_symbols(self):
        self.assertEqual(data_words('.equ A, 4\n.equ B, A * 2 + 1\n.word B, -B'),
                         [9, 0xFFFFFFF7])

    def test_assignment_syntax(self):
        self.assertEqual(data_words('A = 3\nB = A << 2\n.word B'), [12])

    def test_set_redefinition_is_progressive(self):
        self.assertEqual(data_words('.set X, 1\n.word X\n.set X, X + 1\n.word X'), [1, 2])

    def test_label_difference_and_forward_equ(self):
        a = assemble('.equ LEN, end - start\n.data\nstart: .byte 1, 2, 3\nend:\n'
                     '.align 2\n.word LEN, end - start\n')
        self.assertEqual(words(section(a, '.data')[4:]), [3, 3])

    def test_location_counter(self):
        a = assemble('nop\nhere: .word . - here, ., here + 8\n', base_address=0x100)
        self.assertEqual(words(section(a)[4:]), [0, 0x108, 0x10C])

    def test_branch_to_location_counter(self):
        self.assertEqual(words(section(assemble('nop\nj . + 8\nnop\nnop\n')))[1], 0x0080006F)

    def test_expressions_in_operands(self):
        a = assemble('.equ OFF, 8\nlw a0, OFF*2(sp)\naddi a1, a1, -(OFF + 1)\n'
                     'L: beq a0, a1, L + 8\nnop\nnop\n')
        lw, addi, beq = words(section(a))[:3]
        self.assertEqual(lw >> 20, 16)
        self.assertEqual(addi >> 20, 0xFF7)
        self.assertEqual(beq, 0x00B50463)

    def test_label_arithmetic_for_flat_output_only(self):
        a = assemble('li a0, end >> 2\nnop\nend:\n', base_address=0x1000)
        # end is defined later, so li reserved lui + addi; end = 0x100C
        self.assertEqual(words(section(a))[:2], [0x00000537, 0x40350513])
        with self.assertRaises(RvAssemblerError) as cm:
            elf_of(a)
        self.assertIn('<string>:1', str(cm.exception))

    def test_errors(self):
        for src in ('.word 1/0', '.word (1 + 2', '.word 1 +', '.word a0 + 1',
                    '.word "ab" + 1', '.extern e\n.word e * 2', '.word undefined_sym'):
            with self.subTest(src=src):
                with self.assertRaises(RvAssemblerError):
                    assemble('.data\n' + src + '\n')

    def test_evaluator_api(self):
        class Env:
            def lookup(self, name):
                return Val(0, name)

            def section_of(self, sym):
                return '.text'

            def address_of(self, sym):
                return {'a': 0x10, 'b': 0x4}[sym]

            def absolute(self, val):
                raise ExprError('no')

            def is_register(self, tok):
                return False

            def char_value(self, tok):
                return None

        self.assertEqual(evaluate(['a', '+', 4], Env()), Val(4, 'a'))
        self.assertEqual(evaluate(['a', '-', 'b'], Env()), Val(0xC))
        with self.assertRaises(ExprError):
            evaluate(['a', '*', 2], Env())


# ---------------------------------------------------------------------------
# ELF relocations and external symbols
# ---------------------------------------------------------------------------

class TestRelocations(unittest.TestCase):

    def main_object(self):
        a = RvAssembler()
        a.assemble_file(os.path.join(SAMPLES_DIR, 'reloc_main.s'))
        return a, elf_of(a)

    def test_relocations_match_llvm(self):
        _, elf = self.main_object()
        self.assertEqual(elf.relocations(), RELOC_MAIN_EXPECTED)

    def test_symbols(self):
        _, elf = self.main_object()
        for name in ('ext_func', 'ext_data', 'ext_far'):
            sym = elf.symbol(name)
            self.assertEqual((sym['section'], sym['bind']), ('UND', 1))
        start = elf.symbol('_start')
        self.assertEqual((start['section'], start['bind']), ('.text', 1))
        self.assertEqual(elf.symbol('table')['section'], '.data')
        self.assertEqual(elf.symbol('buffer')['section'], '.bss')

    def test_relocated_fields_are_cleared(self):
        _, elf = self.main_object()
        text = elf.section_bytes('.text')
        call_auipc, call_jalr = struct.unpack_from('<II', text, 0)
        self.assertEqual(call_auipc, 0x00000097)     # auipc ra, 0
        self.assertEqual(call_jalr, 0x000080E7)      # jalr ra, 0(ra)
        self.assertEqual(elf.section_bytes('.data')[:4], b'\0\0\0\0')

    def test_header_flags(self):
        _, elf = self.main_object()
        self.assertEqual(elf.e_machine, 243)
        self.assertEqual(elf.e_flags, 0x1)           # RVC, soft-float ABI

    def test_flat_outputs_refused_with_externals(self):
        a, _ = self.main_object()
        self.assertEqual(a.undefined_symbols, ['ext_data', 'ext_far', 'ext_func'])
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(RvAssemblerError) as cm:
                a.write_binary(os.path.join(tmp, 'x.bin'))
        self.assertIn('ext_func', str(cm.exception))

    def test_undeclared_symbol_is_an_error(self):
        with self.assertRaises(RvAssemblerError) as cm:
            assemble('call printf\n')
        self.assertIn('Undefined symbol: printf', str(cm.exception))

    def test_global_and_weak_declarations_allow_externals(self):
        for decl in ('.global', '.globl', '.weak', '.extern'):
            with self.subTest(decl=decl):
                a = assemble(f'{decl} f\ncall f\n')
                self.assertEqual(a.undefined_symbols, ['f'])
        elf = elf_of(assemble('.weak f\ncall f\n'))
        self.assertEqual(elf.symbol('f')['bind'], 2)

    def test_external_needs_modifier_in_immediates(self):
        with self.assertRaises(RvAssemblerError):
            assemble('.extern e\naddi a0, a0, e\n')

    def test_local_references_need_no_relocation(self):
        a = assemble('call f\nla a0, f\nbeq a0, a1, f\nc.j f\nf: ret\n')
        self.assertEqual(a.relocations, [])

    def test_absolute_symbols_and_types(self):
        elf = elf_of(assemble('.equ MAGIC, 42\n.global f, obj\n.type f, @function\n'
                              'f: nop\nret\n.size f, . - f\n.data\n.type obj, %object\n'
                              'obj: .word 1\n.size obj, 4\n'))
        magic = elf.symbol('MAGIC')
        self.assertEqual((magic['section'], magic['value']), ('ABS', 42))
        f = elf.symbol('f')
        self.assertEqual((f['type'], f['size'], f['bind']), (2, 8, 1))
        obj = elf.symbol('obj')
        self.assertEqual((obj['type'], obj['size']), (1, 4))

    def test_li_with_symbol_uses_hi_lo(self):
        a = assemble('.extern e\nli a0, e + 4\n')
        self.assertEqual([(r.reloc_type, r.sym_name, r.addend) for r in a.relocations],
                         [(R_HI20, 'e', 4), (R_LO12_I, 'e', 4)])

    def test_pcrel_lo_errors(self):
        for src in ('addi a0, a0, %pcrel_lo(x)\nx: nop\n',
                    'L: nop\naddi a0, a0, %pcrel_lo(L)\n',
                    'lui a0, %lo(4)\n', 'addi a0, a0, %hi(4)\n'):
            with self.subTest(src=src):
                with self.assertRaises(RvAssemblerError):
                    assemble(src)

    def test_section_alignment_in_elf(self):
        elf = elf_of(assemble('nop\n.data\n.byte 1\n.bss\n.space 3\n.section .r,"a"\n'
                              '.align 3\n.word 1\n'))
        self.assertEqual(elf.by_name['.text']['align'], 4)
        self.assertEqual(elf.by_name['.data']['align'], 1)
        self.assertEqual(elf.by_name['.r']['align'], 8)

    @unittest.skipUnless(shutil.which('llvm-mc') and shutil.which('ld.lld'),
                         'llvm-mc / ld.lld not installed')
    def test_links_like_llvm(self):
        with tempfile.TemporaryDirectory() as tmp:
            def run(*cmd, stdin=None):
                subprocess.run(cmd, check=True, cwd=tmp, input=stdin,
                               capture_output=True, text=stdin is not None)

            with open(os.path.join(SAMPLES_DIR, 'reloc_main.s')) as f:
                src = '.option norvc\n' + f.read()
            with open(os.path.join(tmp, 'ref.s'), 'w') as f:
                f.write(src)
            mc = ['llvm-mc', '-triple=riscv32', '-mattr=+m,+c,-relax', '-filetype=obj']
            run(*mc, '-riscv-asm-relax-branches=0', 'ref.s', '-o', 'ref.o')
            run(*mc, os.path.join(SAMPLES_DIR, 'reloc_lib.s'), '-o', 'lib.o')
            a = RvAssembler()
            a.assemble_file(os.path.join(SAMPLES_DIR, 'reloc_main.s'))
            a.write_elf(os.path.join(tmp, 'ours.o'))
            images = {}
            for name in ('ref', 'ours'):
                run('ld.lld', '--no-relax', '-T', os.path.join(SAMPLES_DIR, 'reloc_link.ld'),
                    f'{name}.o', 'lib.o', '-o', f'{name}.elf')
                run('llvm-objcopy', '-O', 'binary', f'{name}.elf', f'{name}.bin')
                with open(os.path.join(tmp, f'{name}.bin'), 'rb') as f:
                    images[name] = f.read()
            self.assertEqual(images['ours'].hex(), images['ref'].hex())


# ---------------------------------------------------------------------------
# Preprocessor
# ---------------------------------------------------------------------------

class TestPreprocessor(unittest.TestCase):

    def test_rept(self):
        self.assertEqual(section(assemble('.equ N, 3\n.rept N\nnop\n.endr\n')),
                         bytes.fromhex('13000000') * 3)

    def test_rept_with_counter(self):
        self.assertEqual(section(assemble('.set i, 0\n.rept 4\n.byte i * 2\n.set i, i + 1\n.endr\n')),
                         bytes([0, 2, 4, 6]))

    def test_nested_rept(self):
        self.assertEqual(len(section(assemble('.rept 2\n.rept 3\n.byte 1\n.endr\n.endr\n'))), 6)

    def test_irp_and_irpc(self):
        a = assemble('.irp r, a0, a1\naddi \\r, \\r, 1\n.endr\n.data\n.irpc c, xyz\n.byte \'\\c\'\n.endr\n')
        self.assertEqual(words(section(a)), [0x00150513, 0x00158593])
        self.assertEqual(section(a, '.data'), b'xyz')

    def test_nested_macros(self):
        src = """
.macro inner x
    addi a0, a0, \\x
.endm
.macro outer y
    inner \\y
    .rept 2
    inner \\y+1
    .endr
.endm
    outer 5
"""
        self.assertEqual(words(section(assemble(src))), [0x00550513, 0x00650513, 0x00650513])

    def test_unique_labels_with_counter(self):
        src = '.macro wait\nloop\\@: addi t0, t0, -1\nbnez t0, loop\\@\n.endm\nwait\nwait\n'
        a = assemble(src)
        self.assertEqual(len(section(a)), 16)
        self.assertEqual(words(section(a))[1], words(section(a))[3])

    def test_exitm_and_purgem(self):
        a = assemble('.macro m\nnop\n.exitm\nnop\n.endm\nm\n')
        self.assertEqual(len(section(a)), 4)
        with self.assertRaises(RvAssemblerError):
            assemble('.macro m\nnop\n.endm\n.purgem m\nm\n')

    def test_keyword_and_space_separated_arguments(self):
        src = '.macro m a, b\naddi \\a, \\a, \\b\n.endm\nm b=3, a=a1\nm a2 4\n'
        self.assertEqual(words(section(assemble(src))), [0x00358593, 0x00460613])

    def test_ifb_and_ifc_in_macros(self):
        src = """
.macro opt reg, val
  .ifb \\val
    mv \\reg, zero
  .else
    .ifc \\reg, a0
      li a0, \\val
    .else
      li \\reg, \\val + 1
    .endif
  .endif
.endm
    opt a1
    opt a0, 5
    opt a2, 5
"""
        self.assertEqual(words(section(assemble(src))), [0x00000593, 0x00500513, 0x00600613])

    def test_statement_separator(self):
        self.assertEqual(words(section(assemble('addi a0, a0, 1; addi a1, a1, 2 # x; y\n'))),
                         [0x00150513, 0x00258593])
        self.assertEqual(section(assemble('.data\n.ascii "a;b"; .byte 1\n'), '.data'), b'a;b\x01')

    def test_block_errors(self):
        for src in ('.rept 2\nnop\n', '.endr\n', '.rept -1\nnop\n.endr\n',
                    '.rept COUNT\nnop\n.endr\n.equ COUNT, 2\n', '.macro\nnop\n.endm\n'):
            with self.subTest(src=src):
                with self.assertRaises(RvAssemblerError):
                    assemble(src)


# ---------------------------------------------------------------------------
# Directives and small fixes
# ---------------------------------------------------------------------------

class TestDirectives(unittest.TestCase):

    def test_conditionals_with_expressions(self):
        src = """
.equ V, 3
.if V > 2 && V < 5
  addi a0, a0, 1
.endif
.ifeq V - 3
  addi a0, a0, 2
.endif
.ifgt V - 10
  addi a0, a0, 3
.elseif V == 3
  addi a0, a0, 4
.endif
"""
        self.assertEqual(words(section(assemble(src))), [0x00150513, 0x00250513, 0x00450513])

    def test_csr_names_only_in_csr_operands(self):
        a = assemble('j time\ntime: csrr a0, time\ncsrw mstatus, a0\n')
        jal, csrr, csrw = words(section(a))
        self.assertEqual(jal, 0x0040006F)
        self.assertEqual(csrr >> 20, 0xC01)
        self.assertEqual(csrw >> 20, 0x300)
        with self.assertRaises(RvAssemblerError):
            assemble('li a0, mstatus\n')

    def test_string_escapes(self):
        a = assemble('.data\n.ascii "\\t\\n\\101\\x41\\e\\\\\\"\\q"\n.asciz "é"\n')
        self.assertEqual(section(a, '.data'), b'\t\nAA\x1b\\"q\xc3\xa9\x00')

    def test_incbin_uses_raw_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            name = 'dir\\tname.bin' if os.name != 'nt' else 'name.bin'
            with open(os.path.join(tmp, name), 'wb') as f:
                f.write(b'\x01\x02\x03')
            a = RvAssembler()
            a._include_dirs.insert(0, tmp)
            a.assemble_string(f'.data\n.incbin "{name}", 1\n')
            self.assertEqual(section(a, '.data'), b'\x02\x03')

    def test_align_in_code_pads_with_nops(self):
        a = assemble('c.nop\n.align 3\nnop\n.data\n.byte 1\n.align 2\n.byte 2\n')
        self.assertEqual(section(a).hex(), '01000100130000001300' + '0000')
        self.assertEqual(section(a, '.data'), b'\x01\0\0\0\x02')

    def test_align_with_odd_padding(self):
        a = assemble('.byte 1\n.align 3\n')
        self.assertEqual(section(a).hex(), '01' + '00' + '0100' + '13000000')

    def test_fill_sizes(self):
        a = assemble('.data\n.fill 2, 3, 0x11223344\n.fill 1, 8, -1\n')
        self.assertEqual(section(a, '.data').hex(), '443322443322' + 'ffffffff00000000')

    def test_section_flags(self):
        a = assemble('.section .fast, "ax"\nc.nop\n.align 2\n'
                     '.section .noinit, "aw", @nobits\nbuf: .space 16\n'
                     '.section .tbl, "a"\n.word 1\n')
        self.assertTrue(a._sections['.fast'].is_exec)
        self.assertEqual(section(a, '.fast').hex(), '01000100')
        self.assertTrue(a._sections['.noinit'].is_bss)
        self.assertEqual(section(a, '.noinit'), b'')
        self.assertGreater(a._symbols['buf'].value, a._sections['.tbl'].base)

    def test_comm_and_lcomm(self):
        a = assemble('.comm shared, 8, 8\n.lcomm private, 4\nnop\n')
        self.assertEqual(a._symbols['shared'].section, '.bss')
        self.assertTrue(a._symbols['shared'].is_global)
        self.assertFalse(a._symbols['private'].is_global)

    def test_warnings_are_collected_not_printed(self):
        a = assemble('.data\n.byte 300\n.frobnicate\n')
        self.assertEqual(len(a.warnings), 2)


class TestCommandLine(unittest.TestCase):

    def run_cli(self, *args):
        from rvassembler.cli import main
        return main(list(args))

    def test_single_format_output_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, 'p.s')
            with open(src, 'w') as f:
                f.write('nop\n')
            out = os.path.join(tmp, 'image.rom')
            self.assertEqual(self.run_cli('--binary', src, '-o', out), 0)
            with open(out, 'rb') as f:
                self.assertEqual(f.read(), bytes.fromhex('13000000'))

    def test_base_name_for_several_formats(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, 'p.s')
            with open(src, 'w') as f:
                f.write('nop\n')
            self.assertEqual(self.run_cli('--binary', '--hex', src), 0)
            self.assertTrue(os.path.exists(os.path.join(tmp, 'p.bin')))
            self.assertTrue(os.path.exists(os.path.join(tmp, 'p.hex')))

    def test_errors_return_non_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, 'p.s')
            with open(src, 'w') as f:
                f.write('.extern f\ncall f\n')
            self.assertEqual(self.run_cli('--binary', src), 1)
            self.assertEqual(self.run_cli('--elf', src), 0)

    def test_python_dash_m(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        p = subprocess.run([sys.executable, '-m', 'rvassembler', '--version'],
                           cwd=root, capture_output=True, text=True)
        self.assertEqual(p.returncode, 0)
        self.assertIn('RVasm', p.stdout)


if __name__ == '__main__':
    unittest.main(verbosity=2)
