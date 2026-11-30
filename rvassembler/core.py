"""
RVasm core: two-pass RISC-V assembler.

Preprocessing – read the source, split ``;``-separated statements, expand
          ``.include``, macros, ``.rept``/``.irp``/``.irpc`` blocks.

Pass 1  – scan the statements, assign addresses to labels, measure
          instruction and data sizes.  Decisions that depend on what is known
          at that point (the size of ``li`` with a symbolic value, the outcome
          of ``.if``/``.ifdef``) are recorded per statement so pass 2 makes
          exactly the same ones.

Layout  – place the sections one after another starting at the base
          address, relocate the pass-1 label values and evaluate ``.equ``
          symbols that referenced labels defined later.

Pass 2  – encode instructions, evaluate expressions, emit bytes and
          relocation records, and verify every label lands at the address
          computed in pass 1.

The bytes produced in pass 2 are final for the flat outputs (binary, MEM,
Intel HEX).  For the ELF object the relocated fields are cleared and the
relocation records are written, so a linker can place the sections anywhere
and resolve references to external symbols.
"""

import os
import re
import struct

from .instructions import (
    Reg,
    encode_instruction, encode_compressed,
    INSTRUCTION_SIGNATURES,
    I_TYPE, S_TYPE, B_TYPE, U_TYPE,
    parse_fence_operand, REGISTERS, CSR_NAMES,
)
from .pseudo import (
    expand_pseudo, is_pseudo, pseudo_size, li_sequence,
    PSEUDO_SIGNATURES, _hi20, _lo12,
)
from .expr import Val, ExprError, UndefinedSymbol, evaluate, is_operator
from .rvc import compress, offset_fits, COMPRESSIBLE
from .elf import (
    ELF32Writer, ABS_SECTION,
    STB_GLOBAL, STB_LOCAL, STB_WEAK,
    STT_NOTYPE, STT_OBJECT, STT_FUNC,
    R_RISCV_32, R_RISCV_BRANCH, R_RISCV_JAL, R_RISCV_CALL_PLT,
    R_RISCV_PCREL_HI20, R_RISCV_PCREL_LO12_I, R_RISCV_PCREL_LO12_S,
    R_RISCV_HI20, R_RISCV_LO12_I, R_RISCV_LO12_S,
    R_RISCV_RVC_BRANCH, R_RISCV_RVC_JUMP,
)
from .output import write_binary, write_memh, write_memb, write_ihex


class RvAssemblerError(Exception):
    """Error raised during assembly with optional source location."""
    def __init__(self, message, filename=None, lineno=None):
        self.filename = filename
        self.lineno = lineno
        loc = ''
        if filename:
            loc += filename
        if lineno:
            loc += f':{lineno}'
        full = f'{loc}: {message}' if loc else message
        super().__init__(full)


# ---------------------------------------------------------------------------
# Tokens
# ---------------------------------------------------------------------------

class StrLit(str):
    """
    A string literal token.  The value holds one character per byte
    (latin-1), ``raw`` the text as written between the quotes.
    """
    raw = ''


MODIFIERS = ('%hi', '%lo', '%pcrel_hi', '%pcrel_lo')

_MULTI_CHAR_OPS = ('<<', '>>', '<=', '>=', '==', '!=', '<>', '&&', '||')
_SINGLE_CHAR_OPS = ',()+-*/%&|^~!<>@'


class Mod:
    """A relocation modifier applied to an expression: %hi(expr), %lo(expr)…"""
    __slots__ = ('kind', 'val')

    def __init__(self, kind, val):
        self.kind = kind
        self.val = val

    def __repr__(self):
        return f'%{self.kind}({self.val!r})'


class Pending:
    """An expression that cannot be evaluated yet (pass 1, forward reference)."""
    __slots__ = ('tokens',)

    def __init__(self, tokens):
        self.tokens = tokens


def _local_label_name(number, instance):
    """Internal name of instance *instance* of numeric local label *number*."""
    return f'.L{number}\x02{instance}'


def _is_punct(tok, ch):
    """True if *tok* is the punctuation token *ch* (not a string literal)."""
    return type(tok) is str and tok == ch


def _scan_quoted(line, i):
    """Index just past the string / char literal starting at line[i]."""
    n = len(line)
    if line[i] == '"':
        i += 1
        while i < n and line[i] != '"':
            i += 2 if line[i] == '\\' else 1
        return i + 1
    # 'c', '\n' or GAS-style unterminated 'c
    i += 1
    i += 2 if (i < n and line[i] == '\\') else 1
    if i < n and line[i] == "'":
        i += 1
    return i


def _strip_comment(line):
    """Remove a trailing ``#`` comment, ignoring ``#`` inside literals."""
    i, n = 0, len(line)
    while i < n:
        c = line[i]
        if c in '"\'':
            i = _scan_quoted(line, i)
        elif c == '#':
            return line[:i].rstrip()
        else:
            i += 1
    return line.rstrip()


def _split_statements(line):
    """Split a source line on ``;`` (statement separator in RISC-V GAS)."""
    parts = []
    start = i = 0
    n = len(line)
    while i < n:
        c = line[i]
        if c in '"\'':
            i = _scan_quoted(line, i)
        elif c == '#':
            break
        elif c == ';':
            parts.append(line[start:i])
            start = i = i + 1
        else:
            i += 1
    parts.append(line[start:])
    return parts


def _split_top_level(text, sep=','):
    """Split *text* on *sep* outside quotes and parentheses."""
    parts = []
    depth = 0
    start = i = 0
    n = len(text)
    while i < n:
        c = text[i]
        if c in '"\'':
            i = _scan_quoted(text, i)
            continue
        if c == '(':
            depth += 1
        elif c == ')':
            depth -= 1
        elif c == sep and depth == 0:
            parts.append(text[start:i])
            start = i + 1
        i += 1
    parts.append(text[start:])
    return parts


def _split_operands(tokens):
    """Split a token list into comma-separated operand groups."""
    if not tokens:
        return []
    groups = [[]]
    depth = 0
    for t in tokens:
        if _is_punct(t, '('):
            depth += 1
        elif _is_punct(t, ')'):
            depth -= 1
        if _is_punct(t, ',') and depth == 0:
            groups.append([])
        else:
            groups[-1].append(t)
    return groups


def _is_identifier(tok):
    return type(tok) is str and not is_operator(tok) and tok not in MODIFIERS


_KIND_NAMES = {'r': 'register', 'i': 'immediate', 'm': 'offset(register)'}


def _describe_signature(sig):
    if not sig:
        return 'no operands'
    return ', '.join(_KIND_NAMES[k] for k in sig)


# Operand index holding a CSR (CSR names are only recognised there)
CSR_OPERAND_POS = {
    'csrrw': 1, 'csrrs': 1, 'csrrc': 1, 'csrrwi': 1, 'csrrsi': 1, 'csrrci': 1,
    'csrr': 1,
    'csrw': 0, 'csrs': 0, 'csrc': 0, 'csrwi': 0, 'csrsi': 0, 'csrci': 0,
}

# PC-relative operand fields and their relocation types
_PCREL_FIELDS = {
    'branch': R_RISCV_BRANCH,
    'jal': R_RISCV_JAL,
    'rvc_branch': R_RISCV_RVC_BRANCH,
    'rvc_jump': R_RISCV_RVC_JUMP,
}


def _field_kind(mn, idx):
    """Kind of immediate field operand *idx* of *mn* encodes into."""
    if mn in B_TYPE:
        return 'branch' if idx == 2 else 'abs'
    if mn == 'jal':
        return 'jal' if idx == 1 else 'abs'
    if mn in ('c.beqz', 'c.bnez'):
        return 'rvc_branch' if idx == 1 else 'abs'
    if mn in ('c.j', 'c.jal'):
        return 'rvc_jump'
    if mn in I_TYPE and idx == 2:
        return 'i12'
    if mn in S_TYPE and idx == 2:
        return 's12'
    if mn in U_TYPE and idx == 1:
        return 'u20'
    return 'abs'


# Bits kept when a relocated field is cleared in the ELF output:
# reloc type -> list of (offset, size, keep mask)
_RELOC_FIELDS = {
    R_RISCV_32:           [(0, 4, 0x00000000)],
    R_RISCV_BRANCH:       [(0, 4, 0x01FFF07F)],
    R_RISCV_JAL:          [(0, 4, 0x00000FFF)],
    R_RISCV_CALL_PLT:     [(0, 4, 0x00000FFF), (4, 4, 0x000FFFFF)],
    R_RISCV_HI20:         [(0, 4, 0x00000FFF)],
    R_RISCV_PCREL_HI20:   [(0, 4, 0x00000FFF)],
    R_RISCV_LO12_I:       [(0, 4, 0x000FFFFF)],
    R_RISCV_PCREL_LO12_I: [(0, 4, 0x000FFFFF)],
    R_RISCV_LO12_S:       [(0, 4, 0x01FFF07F)],
    R_RISCV_PCREL_LO12_S: [(0, 4, 0x01FFF07F)],
    R_RISCV_RVC_BRANCH:   [(0, 2, 0xE383)],
    R_RISCV_RVC_JUMP:     [(0, 2, 0xE003)],
}


def _default_section_flags(name):
    """(is_bss, is_exec, is_writable) for a section created by name only."""
    is_bss = name in ('.bss', '.sbss') or name.startswith(('.bss.', '.sbss.'))
    is_exec = name == '.text' or name.startswith('.text.')
    is_writable = is_bss or name in ('.data', '.sdata') or name.startswith(('.data.', '.sdata.'))
    return is_bss, is_exec, is_writable


# ---------------------------------------------------------------------------
# Section management
# ---------------------------------------------------------------------------

class Section:
    """Represents an output section (.text, .data, .bss, .rodata, …)."""

    def __init__(self, name, is_bss=None, base=0, is_exec=None, is_writable=None):
        d_bss, d_exec, d_write = _default_section_flags(name)
        self.name = name
        self.is_bss = d_bss if is_bss is None else is_bss
        self.is_exec = d_exec if is_exec is None else is_exec
        self.is_writable = d_write if is_writable is None else is_writable
        self.data = bytearray()
        self.base = base
        self.max_align = 1   # largest alignment requested inside the section
        self._offset = 0     # current write offset from base (used in both passes)

    @property
    def size(self):
        """Virtual size / current offset within the section."""
        return self._offset

    @property
    def current_address(self):
        return self.base + self._offset

    def emit(self, data):
        """Emit bytes into section data and advance the offset."""
        if not self.is_bss:
            self.data.extend(data)
        self._offset += len(data)

    def advance(self, n):
        """Advance the offset by *n* bytes without emitting (used in pass 1)."""
        self._offset += n

    def emit_byte(self, b):
        self.emit(bytes([b & 0xFF]))

    def emit_half(self, h):
        self.emit(struct.pack('<H', h & 0xFFFF))

    def emit_word(self, w):
        self.emit(struct.pack('<I', w & 0xFFFFFFFF))

    def padding_for(self, alignment):
        """Bytes needed to align the section offset to *alignment*."""
        if alignment <= 1:
            return 0
        return (-self._offset) % alignment


def _code_padding(pad):
    """Padding for code: zero bytes up to an even offset, c.nop, then nops."""
    out = b'\x00' * (pad % 2)
    pad -= pad % 2
    if pad % 4:
        out += b'\x01\x00'          # c.nop
        pad -= 2
    return out + b'\x13\x00\x00\x00' * (pad // 4)


# ---------------------------------------------------------------------------
# Symbol table entry
# ---------------------------------------------------------------------------

class Symbol:
    def __init__(self, name, value=None, section=None, is_global=False,
                 is_weak=False, sym_type=STT_NOTYPE):
        self.name = name
        self.value = value       # address / numeric value
        self.section = section   # section name (None: absolute)
        self.is_global = is_global
        self.is_weak = is_weak
        self.sym_type = sym_type
        self.size = 0
        self.defined = value is not None


# ---------------------------------------------------------------------------
# Relocation record
# ---------------------------------------------------------------------------

class Relocation:
    def __init__(self, section, offset, sym_name, reloc_type, addend=0):
        self.section = section
        self.offset = offset
        self.sym_name = sym_name     # None: absolute (symbol index 0)
        self.reloc_type = reloc_type
        self.addend = addend

    def __repr__(self):
        return (f'Relocation({self.section}+0x{self.offset:x}, type={self.reloc_type}, '
                f'sym={self.sym_name}, addend={self.addend})')


# ---------------------------------------------------------------------------
# Macro definition
# ---------------------------------------------------------------------------

class Macro:
    def __init__(self, name, params, lines, defaults=None):
        self.name = name
        self.params = params
        self.lines = lines   # list of source line strings
        self.defaults = defaults or {}


# ---------------------------------------------------------------------------
# Expression environments
# ---------------------------------------------------------------------------

class _AsmEnv:
    """Symbol access for the expression evaluator during the passes."""

    def __init__(self, asm):
        self.asm = asm

    def lookup(self, name):
        a = self.asm
        if name == '.':
            if a._dot is not None:
                return Val(a._dot[1], a._dot[0])
            return Val(a._sec().size, a._current_section)
        sym = a._symbols.get(name)
        if sym is not None and sym.defined:
            if sym.section is None:
                return Val(sym.value)
            return Val(0, name)
        if a._pass != 1 and name in a._extern_decls:
            return Val(0, name)      # external symbol
        if name.startswith('.L') and '\x02' in name:
            number = name[2:name.index('\x02')]
            raise UndefinedSymbol(f'{number}f (no later definition of local label {number})')
        raise UndefinedSymbol(name)

    def section_of(self, sym):
        a = self.asm
        if sym in a._sections and sym not in a._symbols:
            return sym               # section-relative value from '.'
        s = a._symbols.get(sym)
        if s is not None and s.defined:
            return s.section
        return None

    def address_of(self, sym):
        a = self.asm
        if sym in a._sections and sym not in a._symbols:
            return a._sections[sym].base
        s = a._symbols.get(sym)
        if s is not None and s.defined:
            return s.value
        return 0

    def absolute(self, val):
        a = self.asm
        if self.section_of(val.sym) is None:
            raise ExprError(f'external symbol {val.sym!r} can only be used as '
                            f'symbol + constant')
        if a._pass in (1, 'relax'):
            raise ExprError(f'value of {val.sym!r} is not known yet; a constant is required')
        a._layout_refs.add(f'{a._filename}:{a._lineno}')
        return self.address_of(val.sym) + val.const

    @staticmethod
    def is_register(tok):
        return isinstance(tok, Reg)

    @staticmethod
    def char_value(tok):
        if isinstance(tok, StrLit):
            if len(tok) == 1:
                return ord(tok)
            raise ExprError(f'string "{tok}" not allowed in an expression')
        return None


class _PreprocessorEnv(_AsmEnv):
    """Only numeric .equ/.set values seen so far (for .rept/.irp counts)."""

    def lookup(self, name):
        if name in self.asm._pp_equates:
            return Val(self.asm._pp_equates[name])
        raise UndefinedSymbol(name)

    def absolute(self, val):
        raise ExprError('a constant is required')


# ---------------------------------------------------------------------------
# Assembler
# ---------------------------------------------------------------------------

_COND_RE = re.compile(
    r'^(\.if(?:def|ndef|eq|ne|gt|ge|lt|le|b|nb|c|nc)?|\.elseif|\.else|\.endif)'
    r'(?![\w.$])(.*)$', re.IGNORECASE)

_ASSIGN_RE = re.compile(r'^([A-Za-z_.$][\w.$]*)\s*=(?!=)\s*(.*)$')

_EQU_RE = re.compile(r'^\.(?:equ|set|equiv|eqv)\s+([A-Za-z_.$][\w.$]*)\s*,\s*(.+)$',
                     re.IGNORECASE)

_DATA_SIZES = {
    '.byte': 1,
    '.half': 2, '.2byte': 2, '.short': 2,
    '.word': 4, '.4byte': 4, '.long': 4,
    '.dword': 8, '.8byte': 8, '.quad': 8,
}

_IGNORED_DIRECTIVES = ('.file', '.ident', '.attribute', '.addrsig',
                       '.addrsig_sym', '.loc', '.end')

_SYMBOL_TYPES = {
    'function': STT_FUNC, 'stt_func': STT_FUNC,
    'object': STT_OBJECT, 'stt_object': STT_OBJECT,
    'notype': STT_NOTYPE, 'stt_notype': STT_NOTYPE,
}


class RvAssembler:
    """
    Two-pass RISC-V RV32IMC assembler.

    Usage::

        asm = RvAssembler()
        asm.assemble_file('program.s')
        asm.write_elf('program.o')
        asm.write_binary('program.bin')
        asm.write_memh('program.mem')
        asm.write_memb('program.memb')
        asm.write_ihex('program.hex')

    Sections are placed one after another starting at *base_address*:
    ``.text`` first, then the other sections with contents in order of first
    use, and zero-initialised sections (``.bss``) last.
    """

    def __init__(self, base_address=0, compress=False):
        self._base_address = base_address
        # Compress eligible instructions to RVC (as with `.option rvc`)
        self._compress_default = compress

        self._externals = set()     # external symbols actually referenced

        # Relocation records (pass 2)
        self._relocs = []
        self._pcrel_hi = {}         # auipc address -> (target, needs relocation)
        self._local_label_count = 0
        self._layout_refs = set()   # locations whose value depends on the layout

        # Macros / preprocessing
        self._macros = {}
        self._macro_counter = 0     # value of \@
        self._pp_equates = {}

        # Error tracking
        self._errors = []
        self._warnings = []

        # Include path
        self._include_dirs = ['.']

        self._pass = 1
        self._line_idx = 0
        self._pass1_sizes = {}
        self._check_phase = True
        self._lenient = False       # pass 1: unknown expressions become Pending
        self._dot = None            # (section, offset) override for '.'
        self._rvc_long = set()      # branches that must stay 32-bit (relaxation)

        self._env = _AsmEnv(self)
        self._pp_env = _PreprocessorEnv(self)

        # Source tracking
        self._filename = '<input>'
        self._lineno = 0

        self._reset_pass1_state()

    def _reset_pass1_state(self):
        """State built by pass 1 (pass 1 may run several times to relax branches)."""
        self._sections = {
            '.text':   Section('.text'),
            '.data':   Section('.data'),
            '.bss':    Section('.bss'),
            '.rodata': Section('.rodata'),
        }
        self._section_order = ['.text']   # order of first use
        self._current_section = '.text'

        self._symbols = {}          # name -> Symbol
        self._global_decls = set()  # .global / .globl
        self._weak_decls = set()    # .weak
        self._extern_decls = set()  # names that may be undefined (external)
        self._local_decls = set()   # .local
        self._label_names = set()   # names defined as labels (duplicate check)
        self._equates = {}          # absolute .equ/.set values (name -> int)
        self._deferred_equs = []    # .equ that referenced later symbols

        # Conditional assembly stack: list of dicts {parent, active, done}
        self._cond_stack = []

        # Per-statement decisions taken in pass 1 and replayed in pass 2
        self._li_long = {}          # line -> li uses the fixed lui + addi form
        self._cond_results = {}     # line -> evaluated condition
        self._rvc = set()           # (line, sub-instruction) emitted compressed
        self._rvc_candidates = []   # compressed branches to check after pass 1
        self._reset_per_pass()

    def _reset_per_pass(self):
        """State that each pass rebuilds from the start of the source."""
        self._local_counts = {}     # numeric local label -> definitions so far
        self._rvc_enabled = self._compress_default
        self._option_stack = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def assemble_file(self, path):
        """Assemble a file from disk."""
        self._include_dirs.insert(0, os.path.dirname(os.path.abspath(path)))
        try:
            with open(path, 'r', encoding='utf-8', errors='replace') as f:
                source = f.read()
        except OSError as e:
            raise RvAssemblerError(str(e))
        self._filename = path
        self._assemble(source, path)
        self._raise_errors()

    def assemble_string(self, source, filename='<string>'):
        """Assemble from a string (useful for testing)."""
        self._filename = filename
        self._assemble(source, filename)
        self._raise_errors()

    @property
    def warnings(self):
        """Warnings produced by the last assembly."""
        return list(self._warnings)

    @property
    def relocations(self):
        """Relocation records produced by the last assembly."""
        return list(self._relocs)

    @property
    def undefined_symbols(self):
        """External symbols referenced but not defined in this source."""
        return sorted(self._externals)

    def _raise_errors(self):
        if self._errors:
            raise RvAssemblerError('\n'.join(dict.fromkeys(self._errors)))

    # ------------------------------------------------------------------
    # Output helpers
    # ------------------------------------------------------------------

    def _get_sections_list(self):
        """Return non-empty sections as (address, bytes) pairs."""
        if self._externals:
            raise RvAssemblerError(
                'cannot create a flat image: undefined external symbol(s): '
                + ', '.join(sorted(self._externals))
                + ' (link the ELF object instead)')
        result = []
        for sec in self._sections.values():
            if not sec.is_bss and sec.data:
                result.append((sec.base, bytes(sec.data)))
        return sorted(result)

    def _write_flat(self, kind, writer, path, *args):
        sections = self._get_sections_list()
        try:
            writer(sections, path, *args)
        except (IOError, OSError) as e:
            raise RvAssemblerError(f'Failed to write {kind} file {path}: {e}')
        except Exception as e:
            raise RvAssemblerError(f'Error writing {kind} file {path}: {e}')

    def _base(self, base_address):
        return base_address if base_address is not None else self._base_address

    def write_binary(self, path, base_address=None):
        """Write all non-BSS sections to a flat binary file."""
        self._write_flat('binary', write_binary, path, self._base(base_address))

    def write_memh(self, path, base_address=None, words=True):
        """Write sections in Verilog $readmemh format (hexadecimal)."""
        self._write_flat('memh', write_memh, path, self._base(base_address), words)

    def write_memb(self, path, base_address=None, words=True):
        """Write sections in Verilog $readmemb format (binary)."""
        self._write_flat('memb', write_memb, path, self._base(base_address), words)

    def write_ihex(self, path, base_address=None):
        """Write sections in Intel HEX format."""
        self._write_flat('Intel HEX', write_ihex, path, self._base(base_address))

    def write_elf(self, path):
        """Write an ELF32 relocatable object file."""
        if self._layout_refs:
            raise RvAssemblerError(
                'cannot create a relocatable ELF object: these expressions use the '
                'final address of a label in a way no relocation can express '
                '(use %hi/%lo, la or .word instead): '
                + ', '.join(sorted(self._layout_refs)))

        writer = ELF32Writer()

        # Sections referenced by symbols or relocations are always emitted
        used = {s.section for s in self._symbols.values() if s.defined and s.section}
        used |= {r.section for r in self._relocs}
        used |= {r.sym_name for r in self._relocs if r.sym_name in self._sections}

        section_data = {name: bytearray(sec.data) for name, sec in self._sections.items()}
        for rel in self._relocs:
            data = section_data[rel.section]
            for off, size, keep in _RELOC_FIELDS.get(rel.reloc_type, []):
                pos = rel.offset + off
                value = int.from_bytes(data[pos:pos + size], 'little') & keep
                data[pos:pos + size] = value.to_bytes(size, 'little')

        for name, sec in self._sections.items():
            # Declare the alignment the code asked for (instructions need 4)
            align = max(4 if sec.is_exec else 1, sec.max_align)
            if sec.is_bss:
                if sec.size > 0 or name in used:
                    writer.set_section_bss(name, sec.size, align=align)
            elif sec.data or name in used:
                writer.set_section_data(
                    name, bytes(section_data[name]),
                    is_exec=sec.is_exec,
                    is_writable=sec.is_writable,
                    align=align,
                )

        # Defined symbols (local .L symbols only when a relocation needs them)
        referenced = {r.sym_name for r in self._relocs}
        for sym in self._symbols.values():
            if not sym.defined:
                continue
            if sym.name.startswith('.L') and sym.name not in referenced \
                    and not (sym.is_global or sym.is_weak):
                continue
            binding = STB_GLOBAL if sym.is_global else (STB_WEAK if sym.is_weak else STB_LOCAL)
            if sym.section is None:
                section, value = ABS_SECTION, sym.value
            else:
                section, value = sym.section, sym.value - self._sections[sym.section].base
            writer.add_symbol(sym.name, section=section, value=value & 0xFFFFFFFF,
                              size=sym.size, binding=binding, sym_type=sym.sym_type)

        # Undefined (external) symbols
        for name in sorted(self._externals):
            binding = STB_WEAK if name in self._weak_decls else STB_GLOBAL
            writer.add_symbol(name, section=None, value=0, binding=binding)

        for rel in self._relocs:
            writer.add_reloc(rel.section, rel.offset, rel.sym_name,
                             rel.reloc_type, rel.addend)

        try:
            writer.write(path)
        except (IOError, OSError) as e:
            raise RvAssemblerError(f'Failed to write ELF file {path}: {e}')
        except Exception as e:
            raise RvAssemblerError(f'Error writing ELF file {path}: {e}')

    # ------------------------------------------------------------------
    # Main assembly entry
    # ------------------------------------------------------------------

    def _assemble(self, source, filename):
        """Preprocess, run both passes and lay out the sections."""
        try:
            lines = self._expand(self._read_source(source, filename))
        except RvAssemblerError as e:
            self._errors.append(str(e))
            return

        # Pass 1: collect symbols.  With RVC compression it is repeated until
        # every compressed branch reaches its target (sizes only grow).
        errors_before = list(self._errors)
        for _ in range(100):
            self._reset_pass1_state()
            self._errors = list(errors_before)
            self._pass = 1
            self._run_pass(lines)
            if self._cond_stack:
                self._errors.append(f'{self._filename}: missing .endif')
            if self._errors != errors_before or not self._relax():
                break
        else:
            self._errors.append(f'{filename}: branch relaxation did not converge')
        pass1_clean = not self._errors

        # Place sections in memory and relocate the pass-1 label values
        self._layout_sections()
        self._resolve_deferred_equates()

        # Reset section pointers for pass 2 (keeping the computed bases)
        for sec in self._sections.values():
            sec.data = bytearray()
            sec._offset = 0
        self._current_section = '.text'
        self._cond_stack = []
        self._reset_per_pass()

        # Pass 2: emit code
        self._pass = 2
        self._check_phase = pass1_clean
        self._run_pass(lines)

        if self._check_phase:
            for name, size in self._pass1_sizes.items():
                if self._sections[name].size != size:
                    self._errors.append(
                        f'{filename}: internal phase error: section {name} is '
                        f'{self._sections[name].size} bytes in pass 2 but '
                        f'{size} bytes in pass 1'
                    )

        # Final symbol bindings (.weak wins over .global, .local over both)
        for name, sym in self._symbols.items():
            local = name in self._local_decls
            sym.is_weak = name in self._weak_decls and not local
            sym.is_global = name in self._global_decls and not local and not sym.is_weak

    def _run_pass(self, lines):
        for idx, (filename, lineno, line) in enumerate(lines):
            self._filename = filename
            self._lineno = lineno
            self._line_idx = idx
            try:
                self._process_statement(line)
            except RvAssemblerError as e:
                self._errors.append(str(e))
                if self._pass == 2:
                    self._check_phase = False   # sizes no longer comparable
            except Exception as e:  # noqa: BLE001 - report as an assembly error
                self._errors.append(f'{filename}:{lineno}: {e}')
                if self._pass == 2:
                    self._check_phase = False

    def _relax(self):
        """
        Check the compressed branches chosen in pass 1 against the label
        positions it produced.  Those that cannot reach their target (or
        point to another section / an external symbol) are marked to be
        emitted as 32-bit instructions.  Returns True if anything changed.
        """
        changed = False
        saved = self._pass
        self._pass = 'relax'
        try:
            for key, sec_name, offset, target, c_mn, filename, lineno in self._rvc_candidates:
                self._filename, self._lineno = filename, lineno
                fits = False
                try:
                    if isinstance(target, Pending):
                        self._dot = (sec_name, offset)
                        try:
                            target = evaluate(target.tokens, self._env)
                        finally:
                            self._dot = None
                    if target.sym is not None and self._env.section_of(target.sym) == sec_name:
                        fits = offset_fits(c_mn, self._env.address_of(target.sym)
                                           + target.const - offset)
                except (ExprError, RvAssemblerError):
                    fits = False
                if not fits:
                    self._rvc_long.add(key)
                    changed = True
        finally:
            self._pass = saved
        return changed

    def _layout_sections(self):
        """
        Assign a base address to every section.

        Sections with contents come first (``.text`` at the base address, the
        rest in order of first use), followed by zero-initialised sections.
        Each section after the first starts at a multiple of its alignment.
        """
        names = list(self._section_order)
        names += [n for n in self._sections if n not in names]
        ordered = ([n for n in names if not self._sections[n].is_bss] +
                   [n for n in names if self._sections[n].is_bss])

        addr = self._base_address
        first = True
        for name in ordered:
            sec = self._sections[name]
            self._pass1_sizes[name] = sec.size
            align = max(4, sec.max_align)
            if sec.size == 0:
                sec.base = addr
                continue
            if first:
                if addr % sec.max_align:
                    self._warning(
                        f'base address 0x{addr:X} is not aligned to the '
                        f'{sec.max_align}-byte alignment required by {name}'
                    )
                first = False
            else:
                addr = (addr + align - 1) & ~(align - 1)
            sec.base = addr
            addr += sec.size

        for sym in self._symbols.values():
            if sym.section in self._sections and sym.value is not None:
                sym.value += self._sections[sym.section].base

    def _resolve_deferred_equates(self):
        """Evaluate .equ symbols whose value referenced later definitions."""
        pending = self._deferred_equs
        self._deferred_equs = []
        self._pass = 'layout'
        while pending:
            remaining = []
            for item in pending:
                name, tokens, filename, lineno = item
                self._filename, self._lineno = filename, lineno
                try:
                    val = evaluate(tokens, self._env)
                    self._set_symbol_value(name, val)
                except (ExprError, RvAssemblerError) as e:
                    remaining.append((item, e))
            if len(remaining) == len(pending):
                for (name, _, filename, lineno), e in remaining:
                    if isinstance(e, RvAssemblerError):
                        self._errors.append(str(e))
                    else:
                        self._errors.append(str(RvAssemblerError(f'{name}: {e}',
                                                                  filename, lineno)))
                break
            pending = [item for item, _ in remaining]

    # ------------------------------------------------------------------
    # Preprocessing: statements, include files, macros, repeat blocks
    # ------------------------------------------------------------------

    def _read_source(self, source, filename):
        """Split *source* into (filename, lineno, statement) entries."""
        entries = []
        for lineno, line in enumerate(source.splitlines(), 1):
            for stmt in _split_statements(line):
                entries.append((filename, lineno, stmt))
        return entries

    def _expand(self, entries, depth=0):  # noqa: C901
        """
        Expand macro definitions and calls, repeat blocks and includes.
        Returns the list of (filename, lineno, statement) to assemble.
        """
        if depth > 100:
            raise RvAssemblerError('Maximum include/macro nesting depth exceeded',
                                   self._filename, self._lineno)
        result = []
        i, n = 0, len(entries)
        while i < n:
            filename, lineno, line = entries[i]
            self._filename, self._lineno = filename, lineno
            stripped = _strip_comment(line).strip()
            word = stripped.split(None, 1)[0].lower() if stripped else ''

            if word == '.macro':
                name, params, defaults = self._parse_macro_header(stripped[len('.macro'):])
                body, i = self._collect_block(entries, i, ('.macro',), ('.endm', '.endmacro'))
                if name is None:
                    self._errors.append(str(RvAssemblerError(
                        '.macro without a name', filename, lineno)))
                else:
                    self._macros[name] = Macro(name, params, [b[2] for b in body], defaults)
                continue

            if word == '.purgem':
                name = stripped.split(None, 1)[1].strip() if ' ' in stripped else ''
                if self._macros.pop(name, None) is None:
                    self._errors.append(str(RvAssemblerError(
                        f'.purgem: macro {name!r} is not defined', filename, lineno)))
                i += 1
                continue

            if word in ('.rept', '.irp', '.irpc'):
                body, i = self._collect_block(entries, i, ('.rept', '.irp', '.irpc'), ('.endr',))
                try:
                    copies = self._repeat_block(word, stripped[len(word):].strip(), body,
                                                filename, lineno)
                except RvAssemblerError as e:
                    self._errors.append(str(e))
                    continue
                result.extend(self._expand(copies, depth + 1))
                continue

            if word in ('.endm', '.endmacro', '.endr', '.exitm'):
                self._errors.append(str(RvAssemblerError(
                    f'{word} without a matching block start', filename, lineno)))
                i += 1
                continue

            if word == '.include':
                m = re.match(r'^\.include\s+"([^"]+)"\s*$', stripped, re.IGNORECASE)
                if not m:
                    self._errors.append(str(RvAssemblerError(
                        '.include expects a quoted file name', filename, lineno)))
                else:
                    full_path = self._find_include(m.group(1), filename)
                    try:
                        with open(full_path, 'r', encoding='utf-8', errors='replace') as f:
                            inc_source = f.read()
                    except OSError as e:
                        raise RvAssemblerError(str(e), filename, lineno)
                    result.extend(self._expand(self._read_source(inc_source, full_path),
                                               depth + 1))
                i += 1
                continue

            self._track_pp_equate(stripped)

            expanded = self._try_macro_invoke(stripped, filename, lineno)
            if expanded is not None:
                result.extend(self._expand(expanded, depth + 1))
                i += 1
                continue

            result.append(entries[i])
            i += 1
        return result

    def _collect_block(self, entries, start, openers, closers):
        """
        Collect the body of a block starting at entries[start] up to its
        matching closer (nesting aware).  Returns (body_entries, next_index).
        """
        depth = 1
        i = start + 1
        while i < len(entries):
            stripped = _strip_comment(entries[i][2]).strip()
            word = stripped.split(None, 1)[0].lower() if stripped else ''
            if word in openers:
                depth += 1
            elif word in closers:
                depth -= 1
                if depth == 0:
                    return entries[start + 1:i], i + 1
            i += 1
        filename, lineno, _ = entries[start]
        self._errors.append(str(RvAssemblerError(
            f'missing {closers[0]} for block started here', filename, lineno)))
        return entries[start + 1:], len(entries)

    def _pp_eval(self, text, what):
        """Evaluate a constant during preprocessing (.rept counts)."""
        try:
            return self._to_int(evaluate(self._tokenise(text), self._pp_env), what)
        except ExprError as e:
            self._error(f'{what}: {e} (only numbers and .equ constants defined '
                        f'before this line can be used here)')

    def _track_pp_equate(self, stripped):
        """Remember numeric .equ/.set values for .rept counts."""
        m = _EQU_RE.match(stripped) or _ASSIGN_RE.match(stripped)
        if not m:
            return
        try:
            val = evaluate(self._tokenise(m.group(2)), self._pp_env)
        except (ExprError, RvAssemblerError):
            self._pp_equates.pop(m.group(1), None)
            return
        if val.sym is None:
            self._pp_equates[m.group(1)] = val.const

    def _repeat_block(self, word, rest, body, filename, lineno):
        """Expand the body of a .rept/.irp/.irpc block."""
        copies = []
        if word == '.rept':
            count = self._pp_eval(rest, '.rept')
            if count < 0:
                self._error('.rept: negative count')
            for _ in range(count):
                copies.extend(body)
            return copies

        param, sep, values = rest.partition(',')
        param = param.strip()
        if not param:
            self._error(f'{word}: missing parameter name')
        values = values.strip()
        if word == '.irp':
            items = [v.strip() for v in _split_top_level(values)] if sep and values else ['']
        else:
            items = list(values) if values else ['']
        pattern = re.compile(r'\\' + re.escape(param) + r'(?![\w$])')
        for item in items:
            for f, ln, text in body:
                new = pattern.sub(lambda _m, v=item: v, text).replace('\\()', '')
                copies.append((f, ln, new))
        return copies

    @staticmethod
    def _parse_macro_header(rest):
        """
        Parse ``name[,] param1[=default][,] param2 ...`` from a ``.macro`` line.
        Returns (name, params, defaults).
        """
        parts = [p for p in re.split(r'[\s,]+', rest.strip()) if p]
        if not parts:
            return None, [], {}
        name = parts[0]
        params = []
        defaults = {}
        for p in parts[1:]:
            pname, sep, default = p.partition('=')
            pname = pname.lstrip('%')
            params.append(pname)
            if sep:
                defaults[pname] = default
        return name, params, defaults

    def _find_include(self, path, from_file):
        """Locate an include file on the search path."""
        if os.path.isabs(path):
            return path
        dirs = [os.path.dirname(os.path.abspath(from_file))] + self._include_dirs
        for d in dirs:
            candidate = os.path.join(d, path)
            if os.path.exists(candidate):
                return candidate
        return path  # will fail to open later

    def _try_macro_invoke(self, line, filename, lineno):
        """
        If line begins with a known macro name, expand it and return
        a list of (filename, lineno, text) tuples; otherwise return None.

        Parameters are referenced in the body as ``\\param`` (GAS syntax);
        ``\\()`` separates a parameter from following text and ``\\@`` is
        the number of macros expanded so far.  For backwards compatibility a
        bare ``param`` that forms a whole word is also substituted.
        """
        label_m = re.match(r'^(\d+|[a-zA-Z_\.\$][a-zA-Z0-9_\.\$]*)\s*:\s*', line)
        stripped = line[label_m.end():] if label_m else line
        m = re.match(r'^([a-zA-Z_][a-zA-Z0-9_\.]*)(?![\w.$])(.*)', stripped)
        if not m or m.group(1) not in self._macros:
            return None

        macro = self._macros[m.group(1)]
        args_str = m.group(2).strip()
        if not args_str:
            args = []
        elif ',' in args_str or len(macro.params) <= 1:
            args = [a.strip() for a in _split_top_level(args_str)]
        else:
            args = args_str.split()

        values = {}
        positional = []
        for arg in args:
            kw = re.match(r'^([A-Za-z_][\w]*)\s*=(?!=)\s*(.*)$', arg)
            if kw and kw.group(1) in macro.params:
                values[kw.group(1)] = kw.group(2)
            else:
                positional.append(arg)
        if len(positional) > len(macro.params):
            self._error(
                f'Macro {macro.name!r} takes {len(macro.params)} argument(s), '
                f'got {len(positional)}', filename, lineno)
        for idx, param in enumerate(macro.params):
            if param in values:
                continue
            arg = positional[idx] if idx < len(positional) else ''
            values[param] = arg if arg != '' else macro.defaults.get(param, '')

        counter = str(self._macro_counter)
        self._macro_counter += 1

        params = sorted(macro.params, key=len, reverse=True)
        expanded = []
        if label_m:
            expanded.append((filename, lineno, label_m.group(0).strip()))
        for body_line in macro.lines:
            if _strip_comment(body_line).strip().lower() == '.exitm':
                break
            text = body_line
            for param in params:
                value = values[param]
                text = re.sub(r'\\' + re.escape(param) + r'(?![\w$])',
                              lambda _m, v=value: v, text)
                text = re.sub(r'(?<![\w$.\\])' + re.escape(param) + r'(?![\w$.])',
                              lambda _m, v=value: v, text)
            text = text.replace('\\@', counter).replace('\\()', '')
            expanded.append((filename, lineno, text))
        return expanded

    # ------------------------------------------------------------------
    # Statement processing (both passes)
    # ------------------------------------------------------------------

    def _sec(self):
        return self._sections[self._current_section]

    def _process_statement(self, line):
        stripped = _strip_comment(line).strip()
        if not stripped:
            return

        if self._handle_conditional_directive(stripped):
            return
        if not self._cond_active():
            return

        label_name, rest = self._split_label(stripped)
        if label_name:
            if label_name.isdigit():
                number = str(int(label_name))
                count = self._local_counts.get(number, 0)
                self._local_counts[number] = count + 1
                label_name = _local_label_name(number, count)
            if self._pass == 1:
                self._define_label(label_name)
            elif self._check_phase:
                sym = self._symbols.get(label_name)
                pc = self._sec().current_address
                if sym is not None and sym.section == self._current_section and sym.value != pc:
                    self._error(
                        f'internal phase error: label {label_name!r} is at 0x{pc:X} in '
                        f'pass 2 but was at 0x{sym.value:X} in pass 1'
                    )
        if not rest:
            return

        assign = _ASSIGN_RE.match(rest)
        if assign:                                  # symbol = expression
            if assign.group(1) == '.':
                self._error('assigning to "." is not supported; use .org')
            self._directive('.set', [assign.group(1), ','] + self._tokenise(assign.group(2)))
            return

        tokens = self._tokenise(rest)
        if not tokens:
            return
        first = tokens[0]
        if not _is_identifier(first) or isinstance(first, StrLit):
            self._error(f'syntax error: unexpected {first!r}')

        if first.startswith('.') and first != '.':
            self._directive(first.lower(), tokens[1:])
        elif self._pass == 1:
            self._pass1_instruction(first.lower(), tokens[1:])
        else:
            self._emit_instruction(first.lower(), tokens[1:])

    # ------------------------------------------------------------------
    # Expression helpers
    # ------------------------------------------------------------------

    def _eval(self, tokens, what):
        """Evaluate an expression token list to a Val (or Pending when lenient)."""
        try:
            return evaluate(tokens, self._env)
        except ExprError as e:
            if self._lenient:
                return Pending(list(tokens))
            self._error(f'{what}: {e}')

    def _to_int(self, val, what):
        """Plain integer value of *val* (a constant or a layout-resolved address)."""
        if val.sym is None:
            return val.const
        try:
            return self._env.absolute(val)
        except ExprError as e:
            self._error(f'{what}: {e}')

    def _const(self, group, what):
        """Evaluate a directive argument that must be a number in both passes."""
        val = self._eval(group, what)
        if val.sym is not None:
            self._error(f'{what}: a constant is required, not an address')
        return val.const

    def _set_symbol_value(self, name, val):
        """Define *name* from an expression value (.equ / .set / =)."""
        if val.sym is None:
            self._symbols[name] = Symbol(name, val.const, None)
            self._equates[name] = val.const
            return
        section = self._env.section_of(val.sym)
        if section is None:
            self._error(f'{name}: cannot be defined as an external symbol')
        self._symbols[name] = Symbol(name, self._env.address_of(val.sym) + val.const, section)
        self._equates.pop(name, None)

    # ------------------------------------------------------------------
    # Directives (both passes)
    # ------------------------------------------------------------------

    def _directive(self, d, args):  # noqa: C901
        sec = self._sec()
        groups = _split_operands(args)
        p1 = self._pass == 1

        if d in ('.text', '.data', '.bss', '.rodata'):
            self._switch_section(d)
            return

        if d == '.section':
            self._section_directive(groups)
            return

        if d in _DATA_SIZES:
            size = _DATA_SIZES[d]
            if p1:
                sec.advance(size * len(groups))
            else:
                for g in groups:
                    self._emit_data(sec, size, g, d)
            return

        if d in ('.ascii', '.asciz', '.string'):
            terminator = b'' if d == '.ascii' else b'\x00'
            for g in groups:
                if len(g) != 1 or not isinstance(g[0], StrLit):
                    self._error(f'{d}: expected a string literal')
                data = g[0].encode('latin-1') + terminator
                sec.advance(len(data)) if p1 else sec.emit(data)
            return

        if d in ('.space', '.zero', '.skip'):
            n = self._const(groups[0], d) if groups else 0
            if n < 0:
                self._error(f'{d}: negative size')
            if p1 or sec.is_bss:
                sec.advance(n)
            else:
                fill = self._to_int(self._eval(groups[1], d), d) if len(groups) > 1 else 0
                sec.emit(bytes([fill & 0xFF]) * n)
            return

        if d in ('.align', '.p2align', '.balign'):
            if d == '.balign':
                alignment = self._const(groups[0], d) if groups else 4
            else:
                alignment = 1 << (self._const(groups[0], d) if groups else 2)
            fill = None
            if len(groups) > 1 and groups[1] and not p1:
                fill = self._to_int(self._eval(groups[1], d), d)
            self._align_section(sec, alignment, fill)
            return

        if d == '.org':
            val = self._eval(groups[0], d) if groups else Val(0)
            if val.sym is None:
                target = val.const
            elif self._env.section_of(val.sym) == self._current_section:
                target = self._env.address_of(val.sym) + val.const - sec.base
            else:
                self._error('.org: target must be a constant or in the current section')
            if target < sec.size:
                self._error(f'Cannot .org backwards: current offset=0x{sec.size:X}, '
                            f'requested=0x{target:X}')
            if p1 or sec.is_bss:
                sec.advance(target - sec.size)
            else:
                fill = self._to_int(self._eval(groups[1], d), d) if len(groups) > 1 else 0
                sec.emit(bytes([fill & 0xFF]) * (target - sec.size))
            return

        if d == '.fill':
            count = self._const(groups[0], d) if groups else 0
            size = self._const(groups[1], d) if len(groups) > 1 else 1
            if not 0 <= size <= 8:
                self._error('.fill: size must be between 0 and 8')
            if count < 0:
                self._error('.fill: negative count')
            if p1 or sec.is_bss:
                sec.advance(count * size)
            else:
                value = self._to_int(self._eval(groups[2], d), d) if len(groups) > 2 else 0
                # As in GNU as: the low 4 bytes hold the value, upper bytes are zero
                unit = (value & 0xFFFFFFFF).to_bytes(8, 'little')[:size]
                sec.emit(unit * count)
            return

        if d == '.incbin':
            if not groups or len(groups[0]) != 1 or not isinstance(groups[0][0], StrLit):
                self._error('.incbin: expected a quoted file name')
            path = self._find_include(groups[0][0].raw, self._filename)
            skip = self._const(groups[1], d) if len(groups) > 1 else 0
            count = self._const(groups[2], d) if len(groups) > 2 else None
            try:
                with open(path, 'rb') as f:
                    data = f.read()
            except OSError as e:
                self._error(str(e))
            data = data[skip:] if count is None else data[skip:skip + count]
            sec.advance(len(data)) if p1 else sec.emit(data)
            return

        if d in ('.equ', '.set', '.equiv', '.eqv'):
            if len(groups) != 2 or len(groups[0]) != 1 or not _is_identifier(groups[0][0]):
                self._error(f'{d}: expected "symbol, expression"')
            name = groups[0][0]
            if name in self._label_names:
                self._error(f'Symbol {name!r} is already defined as a label')
            if p1 and d in ('.equiv', '.eqv') and name in self._symbols:
                self._error(f'Symbol {name!r} is already defined')
            if p1:
                try:
                    val = evaluate(groups[1], self._env)
                except ExprError:
                    # Refers to something defined later: evaluate after layout
                    self._symbols.pop(name, None)
                    self._equates.pop(name, None)
                    self._deferred_equs.append(
                        (name, groups[1], self._filename, self._lineno))
                    return
            else:
                val = self._eval(groups[1], d)
            self._set_symbol_value(name, val)
            return

        if d in ('.global', '.globl', '.weak', '.extern', '.local'):
            target = {'.global': self._global_decls, '.globl': self._global_decls,
                      '.weak': self._weak_decls, '.extern': self._extern_decls,
                      '.local': self._local_decls}[d]
            for g in groups:
                if len(g) != 1 or not _is_identifier(g[0]):
                    self._error(f'{d}: expected symbol names')
                target.add(g[0])
                if d != '.local':
                    self._extern_decls.add(g[0])
            return

        if d in ('.comm', '.lcomm'):
            if not groups or len(groups[0]) != 1 or not _is_identifier(groups[0][0]):
                self._error(f'{d}: expected "symbol, size[, alignment]"')
            name = groups[0][0]
            size = self._const(groups[1], d) if len(groups) > 1 else 0
            alignment = self._const(groups[2], d) if len(groups) > 2 else 4
            bss = self._sections['.bss']
            if '.bss' not in self._section_order:
                self._section_order.append('.bss')
            self._align_section(bss, alignment)
            if p1:
                if name in self._label_names:
                    self._error(f'Symbol {name!r} is already defined')
                self._label_names.add(name)
                self._define_symbol(name, bss.current_address, '.bss')
                if d == '.comm':
                    self._global_decls.add(name)
                self._symbols[name].sym_type = STT_OBJECT
                self._symbols[name].size = size
            bss.advance(size)
            return

        if d == '.type':
            if not p1:
                self._type_directive(groups)
            return

        if d == '.size':
            if not p1:
                if len(groups) != 2 or len(groups[0]) != 1 or groups[0][0] not in self._symbols:
                    self._error('.size: expected "defined_symbol, expression"')
                self._symbols[groups[0][0]].size = self._const(groups[1], d)
            return

        if d == '.option':
            option = groups[0][0] if groups and len(groups[0]) == 1 else None
            option = option.lower() if _is_identifier(option) else None
            if option == 'rvc':
                self._rvc_enabled = True
            elif option == 'norvc':
                self._rvc_enabled = False
            elif option == 'push':
                self._option_stack.append(self._rvc_enabled)
            elif option == 'pop':
                if not self._option_stack:
                    self._error('.option pop without .option push')
                self._rvc_enabled = self._option_stack.pop()
            # pic, nopic, relax, norelax, arch, ...: no effect here
            return

        if d in _IGNORED_DIRECTIVES or d.startswith('.cfi_'):
            return

        if d in ('.macro', '.endm', '.endmacro', '.rept', '.irp', '.irpc', '.endr',
                 '.include', '.exitm', '.purgem'):
            self._error(f'{d} is not allowed here')

        if not p1:
            self._warning(f'Unknown directive: {d}')

    def _emit_data(self, sec, size, group, d):
        """Emit one item of .byte/.half/.word/.dword."""
        if not group:
            self._error(f'{d}: empty value')
        val = self._eval(group, d)
        if val.sym is not None:
            target_sec = self._env.section_of(val.sym)
            if size == 4:
                self._add_reloc(R_RISCV_32, val.sym, val.const)
                if target_sec is None:
                    self._externals.add(val.sym)
                    value = val.const
                else:
                    value = self._env.address_of(val.sym) + val.const
            else:
                value = self._to_int(val, d)
        else:
            value = val.const
        if not -(1 << (8 * size - 1)) <= value < (1 << (8 * size)):
            self._warning(f'{d}: value 0x{value & ((1 << 64) - 1):X} truncated to {size} byte(s)')
        sec.emit((value & ((1 << (8 * size)) - 1)).to_bytes(size, 'little'))

    def _section_directive(self, groups):
        if not groups or len(groups[0]) != 1:
            self._error('.section: expected a section name')
        name = groups[0][0]
        if not isinstance(name, str) or is_operator(name):
            self._error('.section: expected a section name')
        name = str(name)
        if name not in self._sections:
            is_bss, is_exec, is_writable = _default_section_flags(name)
            if len(groups) > 1 and len(groups[1]) == 1 and isinstance(groups[1][0], StrLit):
                flags = groups[1][0]
                is_exec = 'x' in flags
                is_writable = 'w' in flags
            if len(groups) > 2:
                kind = ''.join(str(t) for t in groups[2]).lstrip('@%').lower()
                if kind == 'nobits':
                    is_bss = True
                elif kind == 'progbits':
                    is_bss = False
            self._sections[name] = Section(name, is_bss=is_bss, is_exec=is_exec,
                                           is_writable=is_writable)
        self._switch_section(name)

    def _type_directive(self, groups):
        if len(groups) != 2 or len(groups[0]) != 1:
            self._error('.type: expected "symbol, @function|@object"')
        name = groups[0][0]
        kind = ''.join(str(t) for t in groups[1]).lstrip('@%#').lower()
        if kind not in _SYMBOL_TYPES:
            self._error(f'.type: unknown symbol type {kind!r}')
        sym = self._symbols.get(name)
        if sym is None:
            self._error(f'.type: symbol {name!r} is not defined')
        sym.sym_type = _SYMBOL_TYPES[kind]

    def _align_section(self, sec, alignment, fill=None):
        if alignment <= 0 or alignment & (alignment - 1):
            self._error(f'Alignment {alignment} is not a power of two')
        sec.max_align = max(sec.max_align, alignment)
        pad = sec.padding_for(alignment)
        if not pad:
            return
        if self._pass == 1 or sec.is_bss:
            sec.advance(pad)
        elif fill is None and sec.is_exec:
            sec.emit(_code_padding(pad))
        else:
            sec.emit(bytes([(fill or 0) & 0xFF]) * pad)

    # ------------------------------------------------------------------
    # Instructions
    # ------------------------------------------------------------------

    def _pass1_instruction(self, mnemonic, args):
        """
        Advance the location counter by the size of an instruction (pass 1),
        deciding which instructions are emitted compressed.
        """
        sec = self._sec()
        if mnemonic.startswith('c.'):
            sec.advance(2)
            return
        if mnemonic != 'li' and not (self._rvc_enabled and
                                     (mnemonic in COMPRESSIBLE or is_pseudo(mnemonic))):
            sec.advance(pseudo_size(mnemonic, []) if is_pseudo(mnemonic) else 4)
            return
        size = 0
        for sub_idx, (sub_mn, sub_ops) in enumerate(self._pass1_expand(mnemonic, args)):
            size += self._pass1_sub_size(sub_mn, sub_ops, (self._line_idx, sub_idx),
                                         sec.size + size)
        sec.advance(size)

    def _pass1_expand(self, mnemonic, args):
        """Real instructions an instruction expands to, as far as pass 1 knows."""
        self._lenient = True
        try:
            _, ops = self._parse_operands(mnemonic, args)
        finally:
            self._lenient = False
        if mnemonic == 'li':
            rd, val = ops
            known = isinstance(val, Val) and val.sym is None
            self._li_long[self._line_idx] = not known
            if known:
                return li_sequence(rd, val.const)
            return [('lui', [rd, Pending([])]), ('addi', [rd, rd, Pending([])])]
        if mnemonic in ('la', 'lla', 'call', 'tail'):
            return [(None, None), (None, None)]     # auipc + addi/jalr, never compressed
        if is_pseudo(mnemonic):
            return expand_pseudo(mnemonic, ops)
        return [(mnemonic, ops)]

    def _pass1_sub_size(self, mn, ops, key, offset):
        """Size of one real instruction in pass 1 (2 if it will be compressed)."""
        if mn is None or not self._rvc_enabled or mn not in COMPRESSIBLE:
            return 4
        values = []
        target = None
        for idx, op in enumerate(ops):
            if isinstance(op, int):
                values.append(int(op))
            elif isinstance(op, Val) and op.sym is None:
                values.append(op.const)
            elif _field_kind(mn, idx) in _PCREL_FIELDS and isinstance(op, (Val, Pending)):
                target = op                      # label: decided by relaxation
                values.append(0)
            else:
                return 4                         # unknown or relocated immediate
        c = compress(mn, values)
        if c is None:
            return 4
        if target is not None:
            if key in self._rvc_long:
                return 4
            self._rvc_candidates.append((key, self._current_section, offset, target, c[0],
                                         self._filename, self._lineno))
        self._rvc.add(key)
        return 2

    def _emit_instruction(self, mnemonic, args):
        """Encode and emit one instruction (or expanded pseudo)."""
        if is_pseudo(mnemonic):
            self._emit_pseudo(mnemonic, args)
            return

        if mnemonic == 'fence':
            groups = _split_operands(args)
            if not groups:
                pred = succ = 0xF
            elif len(groups) == 2:
                pred, succ = (self._fence_operand(g) for g in groups)
            else:
                self._error('fence: expected no operands or "pred, succ"')
            self._sec().emit_word(encode_instruction('fence', [pred, succ]))
            return

        _, operands = self._parse_operands(mnemonic, args)
        self._emit_real(mnemonic, operands, (self._line_idx, 0))

    def _fence_operand(self, group):
        if len(group) == 1 and _is_identifier(group[0]) and group[0] not in self._symbols:
            return parse_fence_operand(group[0])
        return self._const(group, 'fence')

    def _emit_real(self, mnemonic, operands, key=None):
        """Resolve operands of a real instruction and emit it."""
        sec = self._sec()
        pc = sec.current_address
        resolved = [self._resolve_operand(mnemonic, idx, op, pc)
                    for idx, op in enumerate(operands)]
        if key in self._rvc:
            c = compress(mnemonic, resolved)
            if c is None:
                self._error(f'internal phase error: {mnemonic} was compressed in pass 1 '
                            f'but its operands no longer allow it')
            sec.emit_half(encode_compressed(*c))
        elif mnemonic.startswith('c.'):
            sec.emit_half(encode_compressed(mnemonic, resolved))
        else:
            sec.emit_word(encode_instruction(mnemonic, resolved))

    def _emit_pseudo(self, mnemonic, args):
        """Expand and emit a pseudo-instruction."""
        sec = self._sec()
        pc = sec.current_address
        _, operands = self._parse_operands(mnemonic, args)

        if mnemonic == 'li':
            rd, val = operands
            if isinstance(val, Mod):
                self._error('li: relocation modifiers are not allowed')
            long_form = self._li_long.get(self._line_idx, True)
            if val.sym is None:
                seq = li_sequence(rd, val.const, force_long=long_form)
                if not long_form and seq != li_sequence(rd, val.const):
                    self._error('li: value changed since pass 1 (was the symbol redefined?)')
            elif long_form:
                seq = [('lui', [rd, Mod('hi', val)]), ('addi', [rd, rd, Mod('lo', val)])]
            else:
                self._error('li: value changed since pass 1 (was the symbol redefined?)')
        elif mnemonic in ('la', 'lla'):
            rd, val = operands
            seq = self._pcrel_pair(rd, val, pc, 'addi', rd)
        elif mnemonic in ('call', 'tail'):
            val, = operands
            link, tmp = (Reg(1), Reg(1)) if mnemonic == 'call' else (Reg(0), Reg(6))
            seq = self._call_sequence(link, tmp, val, pc)
        else:
            seq = expand_pseudo(mnemonic, operands)

        for sub_idx, (sub_mn, sub_ops) in enumerate(seq):
            self._emit_real(sub_mn, sub_ops, (self._line_idx, sub_idx))

    def _local_target(self, val):
        """True if *val* is in the current section (fixed PC-relative offset)."""
        return val.sym is not None and self._env.section_of(val.sym) == self._current_section

    def _pcrel_pair(self, rd, val, pc, lo_mn, lo_rs):
        """auipc + lo_mn sequence reaching *val* PC-relatively (la/lla)."""
        if isinstance(val, Mod):
            self._error('relocation modifiers are not allowed here')
        if self._local_target(val):
            off = self._env.address_of(val.sym) + val.const - pc
            return [('auipc', [rd, _hi20(off)]), (lo_mn, [rd, lo_rs, _lo12(off)])]
        label = self._new_local_label(pc)
        return [('auipc', [rd, Mod('pcrel_hi', val)]),
                (lo_mn, [rd, lo_rs, Mod('pcrel_lo', Val(0, label))])]

    def _call_sequence(self, link, tmp, val, pc):
        """auipc + jalr for call/tail (R_RISCV_CALL_PLT when not local)."""
        if isinstance(val, Mod):
            self._error('relocation modifiers are not allowed here')
        if self._local_target(val):
            off = self._env.address_of(val.sym) + val.const - pc
        else:
            self._add_reloc(R_RISCV_CALL_PLT, val.sym, val.const)
            if val.sym is None:
                off = val.const - pc
            elif self._env.section_of(val.sym) is None:
                self._externals.add(val.sym)
                off = 0
            else:
                off = self._env.address_of(val.sym) + val.const - pc
        return [('auipc', [tmp, _hi20(off)]), ('jalr', [link, tmp, _lo12(off)])]

    def _new_local_label(self, address):
        """Create a local label (for %pcrel_lo) at *address* in the current section."""
        while True:
            name = f'.Lpcrel_hi{self._local_label_count}'
            self._local_label_count += 1
            if name not in self._symbols:
                break
        self._symbols[name] = Symbol(name, address, self._current_section)
        return name

    # ------------------------------------------------------------------
    # Operand parsing
    # ------------------------------------------------------------------

    def _parse_operands(self, mnemonic, tokens_list):
        """
        Split, classify and validate the operands of an instruction.

        Returns ``(signature, operands)`` where *operands* is the flat list
        expected by the encoders: memory operands ``off(reg)`` become
        ``reg, off`` and optional operands are filled in.  Immediates are
        :class:`Val` or :class:`Mod` objects resolved at emission time.
        """
        mn = mnemonic.lower()
        sigs = INSTRUCTION_SIGNATURES.get(mn) or PSEUDO_SIGNATURES.get(mn)
        if sigs is None:
            self._error(f'Unknown instruction: {mnemonic}')

        kinds = []
        values = []
        for idx, group in enumerate(_split_operands(tokens_list)):
            if not group:
                self._error(f'{mn}: operand {idx + 1} is empty')
            kind, value = self._parse_operand(mn, idx, group)
            kinds.append(kind)
            values.append(value)

        sig = ''.join(kinds)
        if sig not in sigs:
            expected = ' or '.join(f'({_describe_signature(s)})' for s in sigs)
            self._error(f'{mn}: invalid operands ({_describe_signature(sig)}); '
                        f'expected {expected}')

        flat = []
        for kind, value in zip(sig, values):
            if kind == 'm':
                flat.extend(value)
            else:
                flat.append(value)

        # Optional / implicit operands
        if mn == 'jal' and sig == 'i':
            flat = [Reg(1)] + flat
        elif mn == 'jalr':
            if sig == 'r':
                flat = [Reg(1), flat[0], Val(0)]
            elif sig == 'rr':
                flat = flat + [Val(0)]
        elif mn in ('c.lwsp', 'c.swsp', 'c.addi4spn') and sig == 'ri':
            flat = [flat[0], Reg(2), flat[1]]
        elif mn == 'c.addi16sp' and sig == 'i':
            flat = [Reg(2), flat[0]]
        return sig, flat

    def _parse_operand(self, mn, idx, group):
        """Classify one operand: ('r', Reg) | ('m', (Reg, offset)) | ('i', Val/Mod)."""
        # CSR names are only recognised in the CSR operand, where (as in GNU
        # as) they take precedence over symbols with the same name
        if (CSR_OPERAND_POS.get(mn) == idx and len(group) == 1 and
                _is_identifier(group[0]) and group[0].lower() in CSR_NAMES):
            return 'i', Val(CSR_NAMES[group[0].lower()])
        # Memory operand: [offset] ( reg )
        if (len(group) >= 3 and _is_punct(group[-1], ')') and
                isinstance(group[-2], Reg) and _is_punct(group[-3], '(')):
            offset_tokens = group[:-3]
            offset = self._operand_value(mn, offset_tokens) if offset_tokens else Val(0)
            return 'm', (group[-2], offset)
        if len(group) == 1 and isinstance(group[0], Reg):
            return 'r', group[0]
        return 'i', self._operand_value(mn, group)

    def _operand_value(self, mn, toks):
        """Immediate operand: an expression or %modifier(expression)."""
        head = toks[0]
        if type(head) is str and head.lower() in MODIFIERS:
            ok = len(toks) >= 4 and _is_punct(toks[1], '(') and _is_punct(toks[-1], ')')
            depth = 0
            for i, t in enumerate(toks[1:], 1):
                if _is_punct(t, '('):
                    depth += 1
                elif _is_punct(t, ')'):
                    depth -= 1
                    if depth == 0 and i != len(toks) - 1:
                        ok = False
            if not ok:
                self._error(f'{mn}: expected {head.lower()}(expression)')
            return Mod(head.lower()[1:], self._eval(toks[2:-1], mn))
        return self._eval(toks, mn)

    # ------------------------------------------------------------------
    # Operand resolution and relocations
    # ------------------------------------------------------------------

    def _add_reloc(self, rtype, sym, addend, extra_offset=0):
        if self._pass != 2:
            return
        self._relocs.append(Relocation(self._current_section, self._sec().size + extra_offset,
                                       sym, rtype, addend))

    def _resolve_operand(self, mn, idx, op, pc):
        """Integer value of an operand, recording relocations where needed."""
        if isinstance(op, int):
            return int(op)
        field = _field_kind(mn, idx)
        if isinstance(op, Mod):
            return self._resolve_modifier(mn, field, op, pc)
        val = op
        if field in _PCREL_FIELDS:
            if val.sym is None:
                return val.const                 # explicit offset
            target_sec = self._env.section_of(val.sym)
            if target_sec != self._current_section:
                self._add_reloc(_PCREL_FIELDS[field], val.sym, val.const)
                if target_sec is None:
                    self._externals.add(val.sym)
                    return 0
            return self._env.address_of(val.sym) + val.const - pc
        if val.sym is None:
            return val.const
        if self._env.section_of(val.sym) is None:
            self._error(f'{mn}: external symbol {val.sym!r} needs a relocation '
                        f'modifier such as %hi/%lo')
        return self._to_int(val, mn)

    def _resolve_modifier(self, mn, field, mod, pc):  # noqa: C901
        kind, val = mod.kind, mod.val
        lo_i = field == 'i12'
        if kind in ('hi', 'pcrel_hi') and field != 'u20':
            self._error(f'{mn}: %{kind} can only be used with lui/auipc')
        if kind in ('lo', 'pcrel_lo') and field not in ('i12', 's12'):
            self._error(f'{mn}: %{kind} can only be used in a 12-bit immediate')

        if kind in ('hi', 'lo'):
            if val.sym is None:
                target = val.const
            else:
                rtype = R_RISCV_HI20 if kind == 'hi' else (
                    R_RISCV_LO12_I if lo_i else R_RISCV_LO12_S)
                self._add_reloc(rtype, val.sym, val.const)
                if self._env.section_of(val.sym) is None:
                    self._externals.add(val.sym)
                target = self._env.address_of(val.sym) + val.const
            return _hi20(target) if kind == 'hi' else _lo12(target)

        if kind == 'pcrel_hi':
            if mn != 'auipc':
                self._error('%pcrel_hi can only be used with auipc')
            if val.sym is None:
                target, needs = val.const, True
            else:
                target_sec = self._env.section_of(val.sym)
                target = self._env.address_of(val.sym) + val.const
                needs = target_sec != self._current_section
                if target_sec is None:
                    self._externals.add(val.sym)
            if needs:
                self._add_reloc(R_RISCV_PCREL_HI20, val.sym, val.const)
            self._pcrel_hi[pc] = (target, needs)
            return _hi20(target - pc)

        # pcrel_lo: the operand is the label of the matching auipc
        if val.sym is None or self._env.section_of(val.sym) != self._current_section \
                or val.sym in self._sections:
            self._error('%pcrel_lo must reference the label of an auipc '
                        'in the same section')
        hi_addr = self._env.address_of(val.sym) + val.const
        entry = self._pcrel_hi.get(hi_addr)
        if entry is None:
            self._error(f'%pcrel_lo: no auipc with %pcrel_hi at {val.sym!r}')
        target, needs = entry
        if needs:
            if val.const:
                self._error('%pcrel_lo: use the label of the auipc without an offset')
            self._add_reloc(R_RISCV_PCREL_LO12_I if lo_i else R_RISCV_PCREL_LO12_S,
                            val.sym, 0)
        return _lo12(target - hi_addr)

    # ------------------------------------------------------------------
    # Symbol resolution (kept for API compatibility)
    # ------------------------------------------------------------------

    def _resolve_symbol(self, name):
        """Return the integer value of a symbol, or None if undefined."""
        sym = self._symbols.get(name)
        if sym is not None and sym.defined:
            return sym.value
        return None

    # ------------------------------------------------------------------
    # Tokeniser
    # ------------------------------------------------------------------

    def _tokenise(self, line):  # noqa: C901
        """
        Tokenise a statement into a list of tokens:
          Reg (registers), int (numbers, character constants),
          StrLit (string literals), str (identifiers, directives, operators,
          relocation modifiers such as %hi).
        """
        tokens = []
        i = 0
        line = line.strip()
        n = len(line)

        while i < n:
            c = line[i]

            if c in ' \t\r':
                i += 1
                continue

            if c == '#':
                break

            # String literal
            if c == '"':
                end = _scan_quoted(line, i)
                if end > n:
                    self._error('unterminated string')
                raw = line[i + 1:end - 1]
                tok = StrLit(self._decode_string(raw))
                tok.raw = raw
                tokens.append(tok)
                i = end
                continue

            # Character constant 'c' (a closed multi-character one is a string)
            if c == "'":
                j = i + 1
                closed = False
                while j < n:
                    if line[j] == '\\':
                        j += 2
                    elif line[j] == "'":
                        closed = True
                        break
                    else:
                        j += 1
                if closed:
                    raw = line[i + 1:j]
                    decoded = self._decode_string(raw)
                    if len(decoded) == 1:
                        tokens.append(ord(decoded))
                    else:
                        tok = StrLit(decoded)
                        tok.raw = raw
                        tokens.append(tok)
                    i = j + 1
                else:
                    k = i + 1
                    k += 2 if (k < n and line[k] == '\\') else 1
                    decoded = self._decode_string(line[i + 1:k])
                    tokens.append(ord(decoded[0]) if decoded else 0)
                    i = k
                continue

            if line[i:i + 2] in _MULTI_CHAR_OPS:
                tokens.append(line[i:i + 2])
                i += 2
                continue

            if c.isdigit():
                j = i
                while j < n and (line[j].isalnum() or line[j] == '_'):
                    j += 1
                local = re.fullmatch(r'(\d+)([bf])', line[i:j])
                if local:                       # numeric local label reference
                    number = str(int(local.group(1)))
                    count = self._local_counts.get(number, 0)
                    if local.group(2) == 'b':
                        if count == 0:
                            self._error(f'{line[i:j]}: no previous definition of '
                                        f'local label {number}')
                        tokens.append(_local_label_name(number, count - 1))
                    else:
                        tokens.append(_local_label_name(number, count))
                    i = j
                    continue
                text = line[i:j].replace('_', '')
                low = text.lower()
                try:
                    if low.startswith('0x'):
                        val = int(low[2:], 16)
                    elif low.startswith('0b'):
                        val = int(low[2:], 2)
                    elif low.startswith('0o'):
                        val = int(low[2:], 8)
                    elif len(low) > 1 and low.startswith('0'):
                        val = int(low, 8)
                    else:
                        val = int(low, 10)
                except ValueError:
                    self._error(f'Invalid number: {line[i:j]!r}')
                tokens.append(val)
                i = j
                continue

            # Relocation modifiers (%hi, %lo, …); otherwise '%' is modulo
            if c == '%':
                m = re.match(r'%[A-Za-z_]+', line[i:])
                if m and m.group(0).lower() in MODIFIERS:
                    tokens.append(m.group(0).lower())
                    i += m.end()
                    continue

            if c in _SINGLE_CHAR_OPS:
                tokens.append(c)
                i += 1
                continue

            # Identifiers (including directives and '.')
            if c.isalpha() or c in '_.$':
                j = i + 1
                while j < n and (line[j].isalnum() or line[j] in '_.$'):
                    j += 1
                word = line[i:j]
                lower = word.lower()
                if lower in REGISTERS:
                    tokens.append(Reg(REGISTERS[lower]))
                else:
                    tokens.append(word)
                i = j
                continue

            self._error(f'Unexpected character {c!r}')

        return tokens

    @staticmethod
    def _decode_string(raw):
        """
        Decode escape sequences of a string literal (GNU as rules).

        Returns a str holding one character per output byte (latin-1);
        non-ASCII source characters are stored as their UTF-8 bytes.
        """
        out = bytearray()
        simple = {'b': 8, 'f': 12, 'n': 10, 'r': 13, 't': 9, 'v': 11, 'a': 7,
                  'e': 27, '\\': 92, '"': 34, "'": 39}
        i, n = 0, len(raw)
        while i < n:
            c = raw[i]
            if c != '\\' or i + 1 >= n:
                out += c.encode('utf-8')
                i += 1
                continue
            esc = raw[i + 1]
            i += 2
            if esc in simple:
                out.append(simple[esc])
            elif esc in '01234567':
                digits = esc
                while i < n and len(digits) < 3 and raw[i] in '01234567':
                    digits += raw[i]
                    i += 1
                out.append(int(digits, 8) & 0xFF)
            elif esc in 'xX':
                digits = ''
                while i < n and raw[i] in '0123456789abcdefABCDEF':
                    digits += raw[i]
                    i += 1
                out.append(int(digits, 16) & 0xFF if digits else 0)
            else:
                out += esc.encode('utf-8')   # unknown escape: the character itself
        return out.decode('latin-1')

    # ------------------------------------------------------------------
    # Label parsing
    # ------------------------------------------------------------------

    def _split_label(self, line):
        """
        If line begins with a label definition (identifier followed by ':'),
        return (label_name, rest).  Otherwise return (None, line).
        """
        m = re.match(r'^(\d+|[a-zA-Z_\.\$][a-zA-Z0-9_\.\$]*)(\s*):(.*)$', line)
        if m:
            return m.group(1), m.group(3).strip()
        return None, line

    # ------------------------------------------------------------------
    # Conditional assembly
    # ------------------------------------------------------------------

    def _cond_active(self):
        return not self._cond_stack or self._cond_stack[-1]['active']

    def _handle_conditional_directive(self, line):
        """
        Handle .if*/.elseif/.else/.endif directives.
        Returns True if the line was consumed as a conditional directive.

        Conditions are evaluated in pass 1 only (with the symbols defined up
        to that line, as GAS does) and replayed in pass 2, so both passes
        always assemble the same lines.  Conditionals nested inside a block
        that is not being assembled are not evaluated.
        """
        m = _COND_RE.match(line)
        if not m:
            return False

        directive = m.group(1).lower()
        rest = m.group(2).strip()
        active = self._cond_active()

        if directive.startswith('.if'):
            val = self._cond_value(directive, rest) if active else False
            self._cond_stack.append({'parent': active, 'active': active and val,
                                     'done': val})
            return True

        if not self._cond_stack:
            if self._pass == 1:
                self._error(f'{directive} without matching .if')
            return True

        top = self._cond_stack[-1]
        if directive == '.elseif':
            if top['parent'] and not top['done']:
                val = self._cond_value('.if', rest)
                top['active'] = val
                top['done'] = val
            else:
                top['active'] = False
        elif directive == '.else':
            top['active'] = top['parent'] and not top['done']
            top['done'] = True
        elif directive == '.endif':
            self._cond_stack.pop()
        return True

    def _cond_value(self, directive, rest):
        if self._pass == 2:
            return self._cond_results[self._line_idx]
        if directive in ('.ifdef', '.ifndef'):
            defined = rest in self._symbols
            val = defined if directive == '.ifdef' else not defined
        elif directive in ('.ifb', '.ifnb'):
            val = (rest == '') == (directive == '.ifb')
        elif directive in ('.ifc', '.ifnc'):
            parts = _split_top_level(rest)
            if len(parts) != 2:
                self._error(f'{directive}: expected two strings separated by a comma')
            a, b = (p.strip().strip("'") for p in parts)
            val = (a == b) == (directive == '.ifc')
        else:
            value = self._const(self._tokenise(rest), directive)
            val = {
                '.if': value != 0, '.ifne': value != 0, '.ifeq': value == 0,
                '.ifgt': value > 0, '.ifge': value >= 0,
                '.iflt': value < 0, '.ifle': value <= 0,
            }[directive]
        self._cond_results[self._line_idx] = val
        return val

    # ------------------------------------------------------------------
    # Section switching
    # ------------------------------------------------------------------

    def _switch_section(self, name):
        if name not in self._sections:
            self._sections[name] = Section(name)
        if name not in self._section_order:
            self._section_order.append(name)
        self._current_section = name

    def _current_pc(self):
        return self._sec().current_address

    # ------------------------------------------------------------------
    # Symbol management
    # ------------------------------------------------------------------

    def _define_label(self, name):
        if name in self._label_names:
            self._error(f'Symbol {name!r} is already defined')
        if name in self._symbols:
            self._error(f'Symbol {name!r} is already defined with .equ/.set')
        self._label_names.add(name)
        self._define_symbol(name, self._current_pc(), self._current_section)

    def _define_symbol(self, name, value, section):
        self._symbols[name] = Symbol(name, value, section)

    # ------------------------------------------------------------------
    # Error / warning helpers
    # ------------------------------------------------------------------

    def _error(self, msg, filename=None, lineno=None):
        fn = filename or self._filename
        ln = lineno or self._lineno
        raise RvAssemblerError(msg, fn, ln)

    def _warning(self, msg):
        text = f'{self._filename}:{self._lineno}: Warning: {msg}'
        if text not in self._warnings:
            self._warnings.append(text)
