"""
RVasm core: two-pass RISC-V assembler.

Pass 1  – scan the source, assign addresses to labels, measure instruction
          sizes (needed for labels that follow two-instruction pseudo-ops).
          Decisions that depend on what is known at that point (the size of
          ``li`` with a symbolic value, the outcome of ``.if``/``.ifdef``) are
          recorded per source line so pass 2 makes exactly the same ones.

Layout  – place the sections one after another starting at the base
          address and relocate the pass-1 label values accordingly.

Pass 2  – encode instructions, resolve symbol references, emit bytes, and
          verify every label lands at the address computed in pass 1.
"""

import os
import sys
import struct
import re

from .instructions import (
    Reg,
    encode_instruction, encode_compressed,
    INSTRUCTION_SIGNATURES, PC_RELATIVE,
    parse_fence_operand, REGISTERS, CSR_NAMES,
)
from .pseudo import (
    expand_pseudo, is_pseudo, pseudo_size, li_sequence, li_size,
    PSEUDO_SIGNATURES, _hi20, _lo12,
)
from .elf import (
    ELF32Writer,
    STB_GLOBAL, STB_LOCAL, STB_WEAK,
    STT_NOTYPE,
    R_RISCV_32,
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
# Token helpers
# ---------------------------------------------------------------------------

class StrLit(str):
    """A string literal token (distinguishes ``","`` from the comma separator)."""
    __slots__ = ()


_OPERATOR_TOKENS = {'+', '-', '*', '/', '&', '|', '^', '~', '<<', '>>', '(', ')', '@', ','}


def _is_punct(tok, ch):
    """True if *tok* is the punctuation token *ch* (not a string literal)."""
    return type(tok) is str and tok == ch


def _is_operator(tok):
    return type(tok) is str and tok in _OPERATOR_TOKENS


def _strip_comment(line):
    """
    Remove a trailing ``#`` / ``;`` comment from *line*, ignoring comment
    characters that appear inside string or character literals.
    """
    i, n = 0, len(line)
    while i < n:
        c = line[i]
        if c == '"':
            i += 1
            while i < n and line[i] != '"':
                i += 2 if line[i] == '\\' else 1
            i += 1
        elif c == "'":
            # 'c', '\n' or GAS-style unterminated 'c
            i += 1
            i += 2 if (i < n and line[i] == '\\') else 1
            if i < n and line[i] == "'":
                i += 1
        elif c in '#;':
            return line[:i].rstrip()
        else:
            i += 1
    return line.rstrip()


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


_KIND_NAMES = {'r': 'register', 'i': 'immediate', 'm': 'offset(register)'}


def _describe_signature(sig):
    if not sig:
        return 'no operands'
    return ', '.join(_KIND_NAMES[k] for k in sig)


# ---------------------------------------------------------------------------
# Section management
# ---------------------------------------------------------------------------

class Section:
    """Represents an output section (.text, .data, .bss, .rodata, …)."""

    def __init__(self, name, is_bss=False, base=0):
        self.name = name
        self.is_bss = is_bss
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

    def align_to(self, alignment, fill=0):
        """
        Pad the section to the given byte alignment (relative to the start of
        the section, as GAS does) and return the padding size.
        """
        if alignment & (alignment - 1):
            raise ValueError(f'Alignment {alignment} is not a power of two')
        self.max_align = max(self.max_align, alignment)
        pad = self.padding_for(alignment)
        if pad:
            if self.is_bss:
                self._offset += pad
            else:
                self.emit(bytes([fill & 0xFF]) * pad)
        return pad

    def set_offset(self, offset, fill=0):
        """Move the location counter forward to *offset* (``.org``)."""
        if offset < self._offset:
            raise ValueError(
                f'Cannot .org backwards: current offset=0x{self._offset:X}, '
                f'requested=0x{offset:X}'
            )
        gap = offset - self._offset
        if gap:
            if self.is_bss:
                self._offset += gap
            else:
                self.emit(bytes([fill & 0xFF]) * gap)


# ---------------------------------------------------------------------------
# Symbol table entry
# ---------------------------------------------------------------------------

class Symbol:
    def __init__(self, name, value=None, section=None, is_global=False,
                 is_weak=False, sym_type=STT_NOTYPE):
        self.name = name
        self.value = value       # address / numeric value
        self.section = section   # section name
        self.is_global = is_global
        self.is_weak = is_weak
        self.sym_type = sym_type
        self.defined = value is not None


# ---------------------------------------------------------------------------
# Relocation record
# ---------------------------------------------------------------------------

class Relocation:
    def __init__(self, section, offset, sym_name, reloc_type, addend=0):
        self.section = section
        self.offset = offset
        self.sym_name = sym_name
        self.reloc_type = reloc_type
        self.addend = addend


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
# Assembler
# ---------------------------------------------------------------------------

_COND_RE = re.compile(r'^(\.ifdef|\.ifndef|\.if|\.elseif|\.else|\.endif)\b(.*)$',
                      re.IGNORECASE)

_DATA_DIRECTIVES = ('.byte', '.half', '.2byte', '.word', '.4byte', '.long',
                    '.dword', '.8byte', '.quad')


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

    def __init__(self, base_address=0):
        self._base_address = base_address

        # Sections
        self._sections = {
            '.text':   Section('.text',   is_bss=False),
            '.data':   Section('.data',   is_bss=False),
            '.bss':    Section('.bss',    is_bss=True),
            '.rodata': Section('.rodata', is_bss=False),
        }
        self._section_order = ['.text']   # order of first use
        self._current_section = '.text'

        # Symbol table
        self._symbols = {}        # name -> Symbol
        self._global_decls = set()  # names declared .global before definition
        self._weak_decls = set()
        self._label_names = set()   # names defined as labels (duplicate check)

        # Relocation records
        self._relocs = []         # list of Relocation

        # Macros
        self._macros = {}         # name -> Macro

        # Error tracking
        self._errors = []
        self._warnings = []

        # Include path
        self._include_dirs = ['.']

        # Conditional assembly stack: list of dicts {parent, active, done}
        self._cond_stack = []

        # .equ / .set value bindings (may shadow labels)
        self._equates = {}

        # Per-line decisions taken in pass 1 and replayed in pass 2
        self._pass = 1
        self._line_idx = 0
        self._li_sizes = {}       # line index -> bytes reserved for li
        self._cond_results = {}   # line index -> evaluated condition
        self._pass1_sizes = {}    # section name -> size after pass 1

        # Source tracking
        self._filename = '<input>'
        self._lineno = 0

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
        if self._errors:
            raise RvAssemblerError('\n'.join(dict.fromkeys(self._errors)))

    def assemble_string(self, source, filename='<string>'):
        """Assemble from a string (useful for testing)."""
        self._filename = filename
        self._assemble(source, filename)
        if self._errors:
            raise RvAssemblerError('\n'.join(dict.fromkeys(self._errors)))

    # ------------------------------------------------------------------
    # Output helpers
    # ------------------------------------------------------------------

    def _get_sections_list(self):
        """Return non-empty sections as (address, bytes) pairs."""
        result = []
        for sec in self._sections.values():
            if not sec.is_bss and sec.data:
                result.append((sec.base, bytes(sec.data)))
        return sorted(result)

    def write_binary(self, path, base_address=None):
        """Write all non-BSS sections to a flat binary file."""
        try:
            ba = base_address if base_address is not None else self._base_address
            write_binary(self._get_sections_list(), path, ba)
        except (IOError, OSError) as e:
            raise RvAssemblerError(f'Failed to write binary file {path}: {e}')
        except Exception as e:
            raise RvAssemblerError(f'Error writing binary file {path}: {e}')

    def write_memh(self, path, base_address=None, words=True):
        """Write sections in Verilog $readmemh format (hexadecimal)."""
        try:
            ba = base_address if base_address is not None else self._base_address
            write_memh(self._get_sections_list(), path, ba, words)
        except (IOError, OSError) as e:
            raise RvAssemblerError(f'Failed to write memh file {path}: {e}')
        except Exception as e:
            raise RvAssemblerError(f'Error writing memh file {path}: {e}')

    def write_memb(self, path, base_address=None, words=True):
        """Write sections in Verilog $readmemb format (binary)."""
        try:
            ba = base_address if base_address is not None else self._base_address
            write_memb(self._get_sections_list(), path, ba, words)
        except (IOError, OSError) as e:
            raise RvAssemblerError(f'Failed to write memb file {path}: {e}')
        except Exception as e:
            raise RvAssemblerError(f'Error writing memb file {path}: {e}')

    def write_ihex(self, path, base_address=None):
        """Write sections in Intel HEX format."""
        try:
            ba = base_address if base_address is not None else self._base_address
            write_ihex(self._get_sections_list(), path, ba)
        except (IOError, OSError) as e:
            raise RvAssemblerError(f'Failed to write Intel HEX file {path}: {e}')
        except Exception as e:
            raise RvAssemblerError(f'Error writing Intel HEX file {path}: {e}')

    def write_elf(self, path):
        writer = ELF32Writer()

        # Add sections
        for name, sec in self._sections.items():
            align = max(4, sec.max_align)
            if sec.is_bss:
                if sec._offset > 0:
                    writer.set_section_bss(name, sec._offset, align=align)
            else:
                if sec.data:
                    is_exec = (name == '.text' or name.startswith('.text.'))
                    is_writable = (name == '.data' or name.startswith('.data.'))
                    writer.set_section_data(
                        name, bytes(sec.data),
                        is_exec=is_exec,
                        is_writable=is_writable,
                        align=align,
                    )

        # Add symbols
        for sym in self._symbols.values():
            if not sym.defined:
                continue
            binding = STB_GLOBAL if sym.is_global else (STB_WEAK if sym.is_weak else STB_LOCAL)
            writer.add_symbol(
                sym.name,
                section=sym.section,
                value=sym.value - (self._sections[sym.section].base if sym.section else 0),
                binding=binding,
                sym_type=sym.sym_type,
            )

        # Add relocations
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
        """
        Perform a two-pass assembly.
        """
        # Pre-process: expand includes and macros, split into logical lines
        lines = self._preprocess(source, filename)

        # Pass 1: collect symbols
        self._pass = 1
        self._pass1(lines)
        pass1_clean = not self._errors

        # Place sections in memory and relocate the pass-1 label values
        self._layout_sections()

        # Reset section pointers for pass 2 (keeping the computed bases)
        for sec in self._sections.values():
            sec.data = bytearray()
            sec._offset = 0
        self._current_section = '.text'
        self._cond_stack = []

        # Pass 2: emit code
        self._pass = 2
        self._check_phase = pass1_clean
        self._pass2(lines)

        if self._check_phase:
            for name, size in self._pass1_sizes.items():
                if self._sections[name].size != size:
                    self._errors.append(
                        f'{filename}: internal phase error: section {name} is '
                        f'{self._sections[name].size} bytes in pass 2 but '
                        f'{size} bytes in pass 1'
                    )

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

    # ------------------------------------------------------------------
    # Preprocessing: include files, macro expansion
    # ------------------------------------------------------------------

    def _preprocess(self, source, filename, depth=0):
        """
        Return a list of (filename, lineno, text) tuples representing
        logical source lines after include/macro expansion.
        """
        if depth > 16:
            raise RvAssemblerError('Maximum include depth exceeded', filename)

        raw_lines = source.splitlines()
        result = []
        in_macro = False
        macro_name = None
        macro_params = []
        macro_defaults = {}
        macro_body = []

        i = 0
        while i < len(raw_lines):
            line = raw_lines[i].rstrip()
            lineno = i + 1

            # Strip inline comments for directive detection
            stripped = _strip_comment(line).strip()

            # Check for macro definition start
            if re.match(r'^\.macro\b', stripped, re.IGNORECASE):
                in_macro = True
                macro_name, macro_params, macro_defaults = \
                    self._parse_macro_header(stripped[len('.macro'):])
                macro_body = []
                i += 1
                continue

            if in_macro:
                if re.match(r'^(\.endm|\.endmacro)\b', stripped, re.IGNORECASE):
                    if macro_name:
                        self._macros[macro_name] = Macro(
                            macro_name, macro_params, macro_body, macro_defaults)
                    in_macro = False
                    macro_name = None
                    macro_body = []
                else:
                    macro_body.append(line)
                i += 1
                continue

            # Check for .include directive
            inc_match = re.match(r'^\.include\s+"([^"]+)"', stripped, re.IGNORECASE)
            if inc_match:
                inc_path = inc_match.group(1)
                full_path = self._find_include(inc_path, filename)
                try:
                    with open(full_path, 'r', encoding='utf-8', errors='replace') as f:
                        inc_source = f.read()
                    inc_lines = self._preprocess(inc_source, full_path, depth + 1)
                    result.extend(inc_lines)
                except OSError as e:
                    self._error(str(e), filename, lineno)
                i += 1
                continue

            # Check for macro invocation (line starts with a known macro name)
            macro_invoke = self._try_macro_invoke(stripped, filename, lineno)
            if macro_invoke is not None:
                result.extend(macro_invoke)
                i += 1
                continue

            result.append((filename, lineno, line))
            i += 1

        return result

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
        ``\\()`` can be used to separate a parameter from following text.
        For backwards compatibility a bare ``param`` that forms a whole word
        is also substituted.
        """
        # A label in front of the macro call is kept as its own line
        label_m = re.match(r'^([a-zA-Z_\.\$][a-zA-Z0-9_\.\$]*)\s*:\s*', line)
        stripped = line[label_m.end():] if label_m else line
        m = re.match(r'^([a-zA-Z_][a-zA-Z0-9_\.]*)(?![\w.$])(.*)', stripped)
        if not m or m.group(1) not in self._macros:
            return None

        macro = self._macros[m.group(1)]
        args_str = m.group(2).strip()
        args = [a.strip() for a in args_str.split(',')] if args_str else []
        if len(args) > len(macro.params):
            self._error(
                f'Macro {macro.name!r} takes {len(macro.params)} argument(s), '
                f'got {len(args)}', filename, lineno)

        values = {}
        for idx, param in enumerate(macro.params):
            arg = args[idx] if idx < len(args) else ''
            values[param] = arg if arg != '' else macro.defaults.get(param, '')

        # Longest names first so that \ab is not split as \a + b
        params = sorted(macro.params, key=len, reverse=True)
        expanded = []
        if label_m:
            expanded.append((filename, lineno, label_m.group(0).strip()))
        for body_line in macro.lines:
            text = body_line
            for param in params:
                value = values[param]
                text = re.sub(r'\\' + re.escape(param) + r'(?![\w$])',
                              lambda _m, v=value: v, text)
                text = re.sub(r'(?<![\w$.\\])' + re.escape(param) + r'(?![\w$.])',
                              lambda _m, v=value: v, text)
            text = text.replace('\\()', '')
            expanded.append((filename, lineno, text))
        return expanded

    # ------------------------------------------------------------------
    # Pass 1: symbol collection
    # ------------------------------------------------------------------

    def _pass1(self, lines):
        """
        Walk through all lines, tracking the program counter and recording
        label addresses.  Does NOT emit any bytes.
        """
        for idx, (filename, lineno, line) in enumerate(lines):
            self._filename = filename
            self._lineno = lineno
            self._line_idx = idx
            try:
                self._pass1_line(line)
            except RvAssemblerError as e:
                self._errors.append(str(e))
            except Exception as e:
                self._errors.append(f'{filename}:{lineno}: {e}')
        if self._cond_stack:
            self._errors.append(f'{self._filename}: missing .endif')

    def _pass1_line(self, line):
        """Process one source line in pass 1."""
        stripped = _strip_comment(line).strip()
        if not stripped:
            return

        # Handle conditional assembly
        if self._handle_conditional_directive(stripped):
            return
        if not self._cond_active():
            return

        # Parse labels
        label_name, rest = self._split_label(stripped)
        if label_name:
            self._define_label(label_name)

        if not rest:
            return

        # Tokenise the rest
        tokens_list = self._tokenise(rest)
        if not tokens_list:
            return

        first = tokens_list[0]

        # Directive
        if isinstance(first, str) and first.startswith('.'):
            self._pass1_directive(first.lower(), tokens_list[1:])
            return

        # Instruction or pseudo-instruction
        if isinstance(first, str):
            mnemonic = first.lower()
            self._advance_pc_for_instruction(mnemonic, tokens_list[1:])

    def _const(self, tok, what):
        """
        Value of a directive argument that must be known in pass 1
        (sizes, alignments, .org targets): a number, a character constant or
        a symbol defined with .equ/.set earlier in the source.
        """
        if isinstance(tok, Reg):
            self._error(f'{what}: register not allowed here')
        if isinstance(tok, StrLit):
            if len(tok) == 1:
                return ord(tok)
            self._error(f'{what}: string not allowed here')
        if isinstance(tok, int):
            return int(tok)
        if isinstance(tok, str) and tok in self._equates:
            return self._equates[tok]
        self._error(
            f'{what}: {tok!r} must be a number or a symbol defined with .equ '
            f'before this line'
        )

    def _clean_args(self, args):
        """Directive arguments without the comma separators."""
        return [a for a in args if not _is_punct(a, ',')]

    def _pass1_directive(self, directive, args):  # noqa: C901
        """Handle directives that affect the program counter in pass 1."""
        sec = self._sections[self._current_section]
        clean = self._clean_args(args)

        if directive in ('.text', '.data', '.bss', '.rodata'):
            self._switch_section(directive)

        elif directive == '.section':
            name = clean[0] if clean else '.text'
            if isinstance(name, str) and name.startswith('.'):
                self._switch_section(name)

        elif directive == '.byte':
            sec.advance(len(clean))

        elif directive in ('.half', '.2byte'):
            sec.advance(len(clean) * 2)

        elif directive in ('.word', '.4byte', '.long'):
            sec.advance(len(clean) * 4)

        elif directive in ('.dword', '.8byte', '.quad'):
            sec.advance(len(clean) * 8)

        elif directive in ('.ascii', '.asciz', '.string'):
            terminator = 1 if directive != '.ascii' else 0
            for a in clean:
                if isinstance(a, StrLit):
                    sec.advance(len(a) + terminator)

        elif directive in ('.space', '.zero', '.skip'):
            n = self._const(clean[0], directive) if clean else 0
            sec.advance(n)

        elif directive in ('.align', '.p2align'):
            # Both .align and .p2align use power-of-2 alignment on RISC-V
            align_val = self._const(clean[0], directive) if clean else 2
            self._align_section(sec, 1 << align_val, emit=False)

        elif directive == '.balign':
            align = self._const(clean[0], directive) if clean else 4
            self._align_section(sec, align, emit=False)

        elif directive == '.org':
            target = self._const(clean[0], directive) if clean else 0
            if target < sec.size:
                self._error(f'Cannot .org backwards: current offset=0x{sec.size:X}, '
                            f'requested=0x{target:X}')
            sec.advance(target - sec.size)

        elif directive in ('.global', '.globl'):
            for a in clean:
                if isinstance(a, str):
                    self._global_decls.add(a)

        elif directive == '.weak':
            for a in clean:
                if isinstance(a, str):
                    self._weak_decls.add(a)

        elif directive in ('.equ', '.set', '.equiv'):
            if len(clean) >= 2:
                name = clean[0]
                val = clean[1]
                if isinstance(val, str) and not isinstance(val, StrLit) and val in self._equates:
                    val = self._equates[val]
                if isinstance(name, str) and isinstance(val, int) and not isinstance(val, Reg):
                    if directive == '.equiv' and name in self._equates:
                        self._error(f'Symbol {name!r} is already defined')
                    if name in self._label_names:
                        self._error(f'Symbol {name!r} is already defined as a label')
                    self._equates[name] = int(val)
                    self._define_symbol(name, int(val), None)

        elif directive == '.incbin':
            fname = clean[0] if clean else None
            if isinstance(fname, str):
                path = self._find_include(fname, self._filename)
                try:
                    size = os.path.getsize(path)
                    skip = self._const(clean[1], directive) if len(clean) > 1 else 0
                    count = self._const(clean[2], directive) if len(clean) > 2 else size
                    size = min(max(0, size - skip), count)
                    sec.advance(max(0, size))
                except OSError:
                    pass   # reported in pass 2

        elif directive == '.fill':
            count = self._const(clean[0], directive) if clean else 0
            size = self._const(clean[1], directive) if len(clean) > 1 else 1
            sec.advance(count * size)

        elif directive == '.comm':
            if clean:
                name = clean[0]
                sz = self._const(clean[1], directive) if len(clean) > 1 else 4
                alignment = self._const(clean[2], directive) if len(clean) > 2 else 4
                bss = self._sections['.bss']
                if '.bss' not in self._section_order:
                    self._section_order.append('.bss')
                self._align_section(bss, alignment, emit=False)
                if isinstance(name, str):
                    if name in self._label_names:
                        self._error(f'Symbol {name!r} is already defined')
                    self._label_names.add(name)
                    self._define_symbol(name, bss.current_address, '.bss')
                bss.advance(sz)

    def _align_section(self, sec, alignment, fill=0, emit=True):
        if alignment <= 0 or alignment & (alignment - 1):
            self._error(f'Alignment {alignment} is not a power of two')
        sec.max_align = max(sec.max_align, alignment)
        pad = sec.padding_for(alignment)
        if not pad:
            return
        if emit and not sec.is_bss:
            sec.emit(bytes([fill & 0xFF]) * pad)
        else:
            sec.advance(pad)

    def _advance_pc_for_instruction(self, mnemonic, args):
        """Advance the virtual PC by the size of the instruction."""
        sec = self._sections[self._current_section]
        if mnemonic.startswith('c.'):
            sec.advance(2)
        elif mnemonic == 'li':
            size = self._pass1_li_size(args)
            self._li_sizes[self._line_idx] = size
            sec.advance(size)
        elif is_pseudo(mnemonic):
            sec.advance(pseudo_size(mnemonic, []))
        else:
            sec.advance(4)

    def _pass1_li_size(self, args):
        """
        Size of ``li`` in pass 1.  Uses the exact value when it is a number or
        a symbol already defined with .equ; otherwise reserves 8 bytes.
        """
        groups = _split_operands(args)
        if len(groups) == 2 and len(groups[1]) == 1:
            tok = groups[1][0]
            if isinstance(tok, StrLit) and len(tok) == 1:
                return li_size(ord(tok))
            if isinstance(tok, int) and not isinstance(tok, Reg):
                return li_size(tok)
            if isinstance(tok, str) and tok in self._equates:
                return li_size(self._equates[tok])
        return 8

    # ------------------------------------------------------------------
    # Pass 2: code emission
    # ------------------------------------------------------------------

    def _pass2(self, lines):
        """Walk through all lines, emitting bytes."""
        for idx, (filename, lineno, line) in enumerate(lines):
            self._filename = filename
            self._lineno = lineno
            self._line_idx = idx
            try:
                self._pass2_line(line)
            except RvAssemblerError as e:
                self._errors.append(str(e))
                self._check_phase = False   # sizes no longer comparable
            except Exception as e:
                self._errors.append(f'{filename}:{lineno}: {e}')
                self._check_phase = False

    def _pass2_line(self, line):
        """Process one source line in pass 2."""
        stripped = _strip_comment(line).strip()
        if not stripped:
            return

        # Conditional assembly
        if self._handle_conditional_directive(stripped):
            return
        if not self._cond_active():
            return

        # Labels were recorded in pass 1: check they did not move
        label_name, rest = self._split_label(stripped)
        if label_name and self._check_phase:
            sym = self._symbols.get(label_name)
            pc = self._current_pc()
            if sym is not None and sym.section == self._current_section and sym.value != pc:
                self._error(
                    f'internal phase error: label {label_name!r} is at 0x{pc:X} in '
                    f'pass 2 but was at 0x{sym.value:X} in pass 1'
                )
        if not rest:
            return

        tokens_list = self._tokenise(rest)
        if not tokens_list:
            return

        first = tokens_list[0]

        if isinstance(first, str) and first.startswith('.'):
            self._pass2_directive(first.lower(), tokens_list[1:])
            return

        if isinstance(first, str):
            self._emit_instruction(first.lower(), tokens_list[1:])

    # ------------------------------------------------------------------
    # Directive handling (pass 2)
    # ------------------------------------------------------------------

    def _pass2_directive(self, directive, args):  # noqa: C901
        sec = self._sections[self._current_section]
        clean = self._clean_args(args)

        if directive in _DATA_DIRECTIVES:
            for a in clean:
                if _is_operator(a):
                    self._error(
                        f'{directive}: expressions are not supported '
                        f'(found {a!r}); use a single number or symbol per item'
                    )

        if directive in ('.text', '.data', '.bss', '.rodata'):
            self._switch_section(directive)
            return

        if directive == '.section':
            name = clean[0] if clean else '.text'
            if isinstance(name, str) and name.startswith('.'):
                self._switch_section(name)
            return

        if directive == '.byte':
            for a in clean:
                sec.emit_byte(self._resolve_expr(a))
            return

        if directive in ('.half', '.2byte'):
            for a in clean:
                sec.emit_half(self._resolve_expr(a))
            return

        if directive in ('.word', '.4byte', '.long'):
            for a in clean:
                if isinstance(a, str) and not isinstance(a, StrLit) and self._resolve_symbol(a) is None \
                        and not re.match(r'^%(hi|lo)\(', a, re.IGNORECASE):
                    # External symbol: emit a relocation
                    offset = len(sec.data)
                    self._relocs.append(Relocation(
                        self._current_section, offset, a, R_RISCV_32, 0
                    ))
                    sec.emit_word(0)
                else:
                    sec.emit_word(self._resolve_expr(a))
            return

        if directive in ('.dword', '.8byte', '.quad'):
            for a in clean:
                val = self._resolve_expr(a)
                sec.emit(struct.pack('<Q', val & 0xFFFFFFFFFFFFFFFF))
            return

        if directive in ('.ascii', '.asciz', '.string'):
            terminator = b'' if directive == '.ascii' else b'\x00'
            for a in clean:
                if not isinstance(a, StrLit):
                    self._error(f'{directive}: expected a string literal, got {a!r}')
                sec.emit(a.encode('latin-1', errors='replace') + terminator)
            return

        if directive in ('.space', '.zero', '.skip'):
            n = self._const(clean[0], directive) if clean else 0
            fill = self._resolve_expr(clean[1]) if len(clean) > 1 else 0
            if not sec.is_bss:
                sec.emit(bytes([fill & 0xFF]) * n)
            else:
                sec.advance(n)
            return

        if directive in ('.align', '.p2align'):
            # Both .align and .p2align use power-of-2 alignment on RISC-V (GAS convention)
            align_val = self._const(clean[0], directive) if clean else 2
            fill = self._resolve_expr(clean[1]) if len(clean) > 1 else 0
            self._align_section(sec, 1 << align_val, fill)
            return

        if directive == '.balign':
            alignment = self._const(clean[0], directive) if clean else 4
            fill = self._resolve_expr(clean[1]) if len(clean) > 1 else 0
            self._align_section(sec, alignment, fill)
            return

        if directive == '.org':
            target = self._const(clean[0], directive) if clean else 0
            fill = self._resolve_expr(clean[1]) if len(clean) > 1 else 0
            sec.set_offset(target, fill)
            return

        if directive in ('.global', '.globl'):
            for a in clean:
                if isinstance(a, str):
                    if a in self._symbols:
                        self._symbols[a].is_global = True
            return

        if directive == '.weak':
            for a in clean:
                if isinstance(a, str):
                    if a in self._symbols:
                        self._symbols[a].is_weak = True
            return

        if directive in ('.equ', '.set', '.equiv'):
            if len(clean) >= 2:
                name = clean[0]
                val = clean[1]
                if isinstance(val, str) and not isinstance(val, StrLit) and val in self._equates:
                    val = self._equates[val]
                if isinstance(name, str) and isinstance(val, int) and not isinstance(val, Reg):
                    self._equates[name] = int(val)
                    self._define_symbol(name, int(val), None)
                else:
                    self._error(f'{directive}: value must be a number or a previously '
                                f'defined .equ symbol')
            return

        if directive == '.incbin':
            fname = clean[0] if clean else None
            if isinstance(fname, str):
                path = self._find_include(fname, self._filename)
                try:
                    with open(path, 'rb') as f:
                        data = f.read()
                except OSError as e:
                    self._error(str(e))
                skip = self._const(clean[1], directive) if len(clean) > 1 else 0
                count = self._const(clean[2], directive) if len(clean) > 2 else len(data)
                sec.emit(data[skip:skip + count])
            return

        if directive == '.fill':
            # .fill count[, size[, value]]
            count = self._const(clean[0], directive) if clean else 0
            size = self._const(clean[1], directive) if len(clean) > 1 else 1
            value = self._resolve_expr(clean[2]) if len(clean) > 2 else 0
            for _ in range(count):
                if size == 1:
                    sec.emit_byte(value)
                elif size == 2:
                    sec.emit_half(value)
                elif size == 4:
                    sec.emit_word(value)
                else:
                    sec.emit(bytes([value & 0xFF]) * size)
            return

        if directive == '.comm':
            if clean:
                sz = self._const(clean[1], directive) if len(clean) > 1 else 4
                alignment = self._const(clean[2], directive) if len(clean) > 2 else 4
                bss = self._sections['.bss']
                self._align_section(bss, alignment)
                bss.advance(sz)
            return

        if directive in ('.type', '.size', '.file', '.ident', '.option',
                         '.local', '.include', '.macro', '.endm', '.endmacro',
                         '.rept', '.endr'):
            # Recognised but handled elsewhere / not needed in pass 2
            return

        # Unknown directive: warn
        self._warning(f'Unknown directive: {directive}')

    # ------------------------------------------------------------------
    # Instruction emission
    # ------------------------------------------------------------------

    def _emit_instruction(self, mnemonic, args):
        """Encode and emit one instruction (or expanded pseudo)."""
        sec = self._sections[self._current_section]

        if is_pseudo(mnemonic):
            self._emit_pseudo(mnemonic, args)
            return

        sig, operands = self._parse_operands(mnemonic, args)

        if mnemonic == 'fence':
            if sig == '':
                pred = succ = 0xF
            else:
                pred, succ = (parse_fence_operand(o) if isinstance(o, str) else int(o)
                              for o in operands)
            sec.emit_word(encode_instruction('fence', [pred, succ]))
            return

        resolved = self._resolve_instruction_operands(mnemonic, operands)
        if mnemonic.startswith('c.'):
            sec.emit_half(encode_compressed(mnemonic, resolved))
        else:
            sec.emit_word(encode_instruction(mnemonic, resolved))

    def _emit_pseudo(self, mnemonic, args):
        """Expand and emit a pseudo-instruction."""
        sec = self._sections[self._current_section]
        pc = sec.current_address
        _, operands = self._parse_operands(mnemonic, args)

        if mnemonic == 'li':
            rd, imm = operands
            value = self._resolve_value(imm)
            reserved = self._li_sizes.get(self._line_idx, 8)
            expanded = li_sequence(rd, value, force_long=(reserved == 8))
            if 4 * len(expanded) != reserved:
                self._error(
                    f'li: value {value:#x} needs {4 * len(expanded)} bytes but pass 1 '
                    f'reserved {reserved} (was the symbol redefined?)'
                )
        else:
            expanded = expand_pseudo(mnemonic, operands, pc=pc,
                                     resolve=self._resolve_symbol)

        for sub_mn, sub_ops in expanded:
            sub_ops_resolved = self._resolve_instruction_operands(sub_mn, sub_ops)
            if sub_mn.startswith('c.'):
                sec.emit_half(encode_compressed(sub_mn, sub_ops_resolved))
            else:
                sec.emit_word(encode_instruction(sub_mn, sub_ops_resolved))

    # ------------------------------------------------------------------
    # Operand parsing
    # ------------------------------------------------------------------

    def _parse_operands(self, mnemonic, tokens_list):
        """
        Split, classify and validate the operands of an instruction.

        Returns ``(signature, operands)`` where *operands* is the flat list
        expected by the encoders: memory operands ``off(reg)`` become
        ``reg, off`` and optional operands are filled in.
        """
        mn = mnemonic.lower()
        sigs = INSTRUCTION_SIGNATURES.get(mn) or PSEUDO_SIGNATURES.get(mn)
        if sigs is None:
            self._error(f'Unknown instruction: {mnemonic}')

        kinds = []
        values = []
        for n, group in enumerate(_split_operands(tokens_list), 1):
            if not group:
                self._error(f'{mn}: operand {n} is empty')
            kind, value = self._parse_operand(mn, group)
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
                flat = [Reg(1), flat[0], 0]
            elif sig == 'rr':
                flat = flat + [0]
        elif mn in ('c.lwsp', 'c.swsp', 'c.addi4spn') and sig == 'ri':
            flat = [flat[0], Reg(2), flat[1]]
        elif mn == 'c.addi16sp' and sig == 'i':
            flat = [Reg(2), flat[0]]
        return sig, flat

    def _parse_operand(self, mn, group):
        """Classify one operand: ('r', Reg) | ('m', (Reg, offset)) | ('i', value)."""
        # Memory operand: [offset] ( reg )
        if (len(group) >= 3 and _is_punct(group[-1], ')') and
                isinstance(group[-2], Reg) and _is_punct(group[-3], '(')):
            offset_tokens = group[:-3]
            offset = self._operand_value(mn, offset_tokens) if offset_tokens else 0
            return 'm', (group[-2], offset)
        if len(group) == 1 and isinstance(group[0], Reg):
            return 'r', group[0]
        return 'i', self._operand_value(mn, group)

    def _operand_value(self, mn, toks):
        """
        Value of an immediate operand: a number, a symbol name (resolved
        later), a character constant, or %hi(...)/%lo(...).
        """
        if len(toks) == 1:
            t = toks[0]
            if isinstance(t, Reg):
                self._error(f'{mn}: register {t!r} not allowed here')
            if isinstance(t, StrLit):
                if len(t) == 1:
                    return ord(t)
                self._error(f'{mn}: string literal not allowed here')
            if _is_operator(t):
                self._error(f'{mn}: unexpected {t!r}')
            return t
        head = toks[0]
        if (type(head) is str and head.lower() in ('%hi', '%lo') and len(toks) >= 4 and
                _is_punct(toks[1], '(') and _is_punct(toks[-1], ')')):
            value = self._simple_expr_value(mn, toks[2:-1])
            return _hi20(value) if head.lower() == '%hi' else _lo12(value)
        self._error(f'{mn}: expressions are not supported in instruction operands '
                    f'({" ".join(str(t) for t in toks)})')

    def _simple_expr_value(self, mn, toks):
        """Evaluate ``value [(+|-) value ...]`` (used inside %hi/%lo)."""
        if not toks or len(toks) % 2 == 0:
            self._error(f'{mn}: malformed expression')
        total = self._resolve_value(toks[0])
        for i in range(1, len(toks), 2):
            op, operand = toks[i], toks[i + 1]
            if not (_is_punct(op, '+') or _is_punct(op, '-')):
                self._error(f'{mn}: only + and - are supported inside %hi/%lo')
            v = self._resolve_value(operand)
            total = total + v if op == '+' else total - v
        return total

    def _resolve_value(self, op):
        """Absolute value of a number or symbol operand."""
        if isinstance(op, Reg):
            self._error(f'register {op!r} not allowed here')
        if isinstance(op, int):
            return int(op)
        if isinstance(op, StrLit) and len(op) == 1:
            return ord(op)
        if isinstance(op, str):
            val = self._resolve_symbol(op)
            if val is None:
                self._error(f'Undefined symbol: {op}')
            return val
        self._error(f'Invalid operand: {op!r}')

    def _resolve_instruction_operands(self, mnemonic, operands):
        """
        Given a list of operands (which may be integers or string labels),
        resolve all string references to integer values, computing PC-relative
        offsets for branches/jumps where required.
        """
        sec = self._sections[self._current_section]
        pc = sec.current_address
        mn = mnemonic.lower()
        resolved = []

        for op in operands:
            if isinstance(op, int):
                resolved.append(op)
            elif isinstance(op, tuple):
                # ('pcrel_hi', sym) or ('pcrel_lo', sym)
                kind, sym = op
                addr = self._resolve_symbol(sym)
                if addr is None:
                    self._error(f'Undefined symbol: {sym}')
                if kind == 'pcrel_hi':
                    resolved.append(_hi20(addr - pc))
                else:
                    resolved.append(_lo12(addr - pc))
            elif isinstance(op, str):
                addr = self._resolve_symbol(op)
                if addr is None:
                    self._error(f'Undefined symbol: {op}')
                # Branch/jump targets are PC-relative offsets
                resolved.append(addr - pc if mn in PC_RELATIVE else addr)
            else:
                resolved.append(int(op))

        return resolved

    # ------------------------------------------------------------------
    # Symbol / expression resolution
    # ------------------------------------------------------------------

    def _resolve_symbol(self, name):
        """Return the integer value of a symbol, or None if undefined."""
        if name in self._equates:
            return self._equates[name]
        if name in self._symbols:
            sym = self._symbols[name]
            if sym.defined:
                return sym.value
        return None

    def _resolve_expr(self, expr):
        """
        Resolve a directive argument to an integer.  Handles:
          - Plain integers and character constants
          - Symbol names
          - Simple arithmetic expressions: sym+N, sym-N, %hi(sym), %lo(sym)
        """
        if isinstance(expr, Reg):
            self._error(f'register {expr!r} not allowed here')
        if isinstance(expr, int):
            return int(expr)
        if isinstance(expr, StrLit):
            if len(expr) == 1:
                return ord(expr)
            self._error(f'string {expr!r} not allowed here')
        if not isinstance(expr, str):
            self._error(f'Cannot resolve expression: {expr!r}')

        # Try direct integer parse
        try:
            return int(expr, 0)
        except (ValueError, TypeError):
            pass

        # Check equates / symbols
        val = self._resolve_symbol(expr)
        if val is not None:
            return val

        # Try arithmetic: "sym + N" or "sym - N"
        m = re.match(r'^([a-zA-Z_][a-zA-Z0-9_\.\$]*)\s*([+\-])\s*(\d+)$', expr)
        if m:
            sym_val = self._resolve_symbol(m.group(1))
            if sym_val is not None:
                n = int(m.group(3))
                return sym_val + n if m.group(2) == '+' else sym_val - n

        # hi() / lo() function syntax
        m = re.match(r'^%(hi|lo)\((.+)\)$', expr, re.IGNORECASE)
        if m:
            inner = self._resolve_expr(m.group(2).strip())
            if m.group(1).lower() == 'hi':
                return _hi20(inner)
            else:
                return _lo12(inner)

        self._error(f'Undefined symbol or unsupported expression: {expr!r}')

    # ------------------------------------------------------------------
    # Tokeniser (simple hand-rolled, not PLY for line-level parsing)
    # ------------------------------------------------------------------

    def _tokenise(self, line):  # noqa: C901
        """
        Tokenise a single source line into a list of tokens:
          Reg (registers), int (numbers, CSR names, character constants),
          StrLit (string literals), str (identifiers, directives, punctuation).
        """
        tokens = []
        i = 0
        line = line.strip()
        n = len(line)

        def prev_is_value():
            if not tokens:
                return False
            if len(tokens) == 1 and type(tokens[0]) is str:
                return False   # right after the mnemonic / directive
            p = tokens[-1]
            return not _is_operator(p) or _is_punct(p, ')')

        while i < n:
            c = line[i]

            # Skip whitespace
            if c in ' \t':
                i += 1
                continue

            # Comment
            if c in '#;':
                break

            # String literal
            if c == '"':
                j = i + 1
                while j < n:
                    if line[j] == '\\':
                        j += 2
                    elif line[j] == '"':
                        break
                    else:
                        j += 1
                tokens.append(StrLit(self._decode_string(line[i + 1:j])))
                i = j + 1
                continue

            # Character constant 'c' (or a legacy single-quoted string)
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
                    decoded = self._decode_string(line[i + 1:j])
                    tokens.append(ord(decoded) if len(decoded) == 1 else StrLit(decoded))
                    i = j + 1
                else:
                    # GAS-style unterminated character constant: 'c
                    k = i + 1
                    k += 2 if (k < n and line[k] == '\\') else 1
                    decoded = self._decode_string(line[i + 1:k])
                    tokens.append(ord(decoded[0]) if decoded else 0)
                    i = k
                continue

            # << and >>
            if line[i:i+2] in ('<<', '>>'):
                tokens.append(line[i:i+2])
                i += 2
                continue

            # Numbers.  A leading '-' is part of the number only when it cannot
            # be a binary minus (i.e. it does not follow a value).
            if c.isdigit() or (c == '-' and i + 1 < n and line[i+1].isdigit()
                               and not prev_is_value()):
                j = i
                if c == '-':
                    j += 1
                if j < n and line[j] == '0' and j + 1 < n:
                    nc = line[j + 1].lower()
                    if nc == 'x':
                        j += 2
                        while j < n and line[j] in '0123456789abcdefABCDEF_':
                            j += 1
                    elif nc == 'b':
                        j += 2
                        while j < n and line[j] in '01_':
                            j += 1
                    elif nc == 'o':
                        j += 2
                        while j < n and line[j] in '01234567_':
                            j += 1
                    else:
                        j += 1
                        while j < n and line[j].isdigit():
                            j += 1
                else:
                    while j < n and (line[j].isdigit() or line[j] == '_'):
                        j += 1
                num_str = line[i:j].replace('_', '')
                neg = num_str.startswith('-')
                body = num_str[1:] if neg else num_str
                try:
                    low = body.lower()
                    if low.startswith('0x'):
                        val = int(body[2:], 16)
                    elif low.startswith('0b'):
                        val = int(body[2:], 2)
                    elif low.startswith('0o'):
                        val = int(body[2:], 8)
                    elif body.startswith('0') and len(body) > 1:
                        val = int(body, 8)
                    else:
                        val = int(body)
                except ValueError:
                    self._error(f'Invalid number: {num_str!r}')
                tokens.append(-val if neg else val)
                i = j
                continue

            # Punctuation (must come after numbers to avoid splitting negative numbers)
            if c in ',()+-*/&|^~@':
                tokens.append(c)
                i += 1
                continue

            # Identifiers and keywords
            if c.isalpha() or c in '_.$%':
                j = i + 1
                while j < n and (line[j].isalnum() or line[j] in '_.$'):
                    j += 1
                word = line[i:j]
                lower = word.lower()

                # Register
                if lower in REGISTERS:
                    tokens.append(Reg(REGISTERS[lower]))
                    i = j
                    continue

                # CSR name
                if lower in CSR_NAMES:
                    tokens.append(CSR_NAMES[lower])
                    i = j
                    continue

                tokens.append(word)
                i = j
                continue

            self._error(f'Unexpected character {c!r}')

        return tokens

    @staticmethod
    def _decode_string(raw):
        """
        Decode escape sequences in a raw string literal.
        Only process common escape sequences; unknown ones are passed through literally.
        """
        result = []
        i = 0
        while i < len(raw):
            if raw[i] == '\\' and i + 1 < len(raw):
                esc = raw[i + 1]
                # Only process the most common escapes to avoid interfering with paths
                emap = {
                    'n': '\n', 'r': '\r', '\\': '\\',
                    '"': '"', "'": "'", '0': '\0',
                }
                if esc in emap:
                    result.append(emap[esc])
                    i += 2
                elif esc == 'x':
                    # Hex escape sequences
                    hx = ''
                    i += 2
                    while i < len(raw) and raw[i] in '0123456789abcdefABCDEF':
                        hx += raw[i]
                        i += 1
                    result.append(chr(int(hx, 16)) if hx else '\x00')
                else:
                    # Unknown escape: pass through literally (important for Windows paths)
                    result.append('\\')
                    result.append(esc)
                    i += 2
            else:
                result.append(raw[i])
                i += 1
        return ''.join(result)

    # ------------------------------------------------------------------
    # Label parsing
    # ------------------------------------------------------------------

    def _split_label(self, line):
        """
        If line begins with a label definition (identifier followed by ':'),
        return (label_name, rest).  Otherwise return (None, line).
        """
        m = re.match(r'^([a-zA-Z_\.\$][a-zA-Z0-9_\.\$]*)(\s*):(.*)$', line)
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
        Handle .if/.ifdef/.ifndef/.elseif/.else/.endif directives.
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

        if directive in ('.if', '.ifdef', '.ifndef'):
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
        if directive == '.ifdef':
            val = rest in self._symbols or rest in self._equates
        elif directive == '.ifndef':
            val = not (rest in self._symbols or rest in self._equates)
        else:
            val = bool(self._evaluate_if_expr(self._tokenise(rest)))
        self._cond_results[self._line_idx] = val
        return val

    def _evaluate_if_expr(self, tokens_list):
        """Very simple expression evaluator for .if directives."""
        if not tokens_list:
            return 0
        if len(tokens_list) > 1:
            self._error('.if: only a single number or symbol is supported as condition')
        return self._resolve_expr(tokens_list[0])

    # ------------------------------------------------------------------
    # Section switching
    # ------------------------------------------------------------------

    def _switch_section(self, name):
        if name not in self._sections:
            is_bss = name in ('.bss', '.sbss') or name.startswith(('.bss.', '.sbss.'))
            self._sections[name] = Section(name, is_bss=is_bss)
        if name not in self._section_order:
            self._section_order.append(name)
        self._current_section = name

    def _current_pc(self):
        sec = self._sections[self._current_section]
        return sec.current_address

    # ------------------------------------------------------------------
    # Symbol management
    # ------------------------------------------------------------------

    def _define_label(self, name):
        if name in self._label_names:
            self._error(f'Symbol {name!r} is already defined')
        if name in self._equates:
            self._error(f'Symbol {name!r} is already defined with .equ/.set')
        self._label_names.add(name)
        self._define_symbol(name, self._current_pc(), self._current_section)

    def _define_symbol(self, name, value, section):
        is_global = name in self._global_decls
        is_weak = name in self._weak_decls
        sym = Symbol(name, value, section, is_global=is_global, is_weak=is_weak)
        sym.defined = True
        self._symbols[name] = sym

    # ------------------------------------------------------------------
    # Error / warning helpers
    # ------------------------------------------------------------------

    def _error(self, msg, filename=None, lineno=None):
        fn = filename or self._filename
        ln = lineno or self._lineno
        raise RvAssemblerError(msg, fn, ln)

    def _warning(self, msg):
        self._warnings.append(f'{self._filename}:{self._lineno}: Warning: {msg}')
        print(f'Warning: {self._filename}:{self._lineno}: {msg}', file=sys.stderr)
