"""
RVasm core: two-pass RISC-V assembler.

Pass 1  – scan the source, assign addresses to labels, measure instruction
          sizes (needed for labels that follow two-instruction pseudo-ops).

Pass 2  – encode instructions, resolve symbol references, emit bytes.
"""

import os
import sys
import struct
import re

import ply.lex as lex

from .lexer import build_lexer, tokens  # noqa: F401 – re-export for PLY
from .instructions import (
    encode_instruction, encode_compressed,
    R_TYPE, I_TYPE, SHIFT_IMM, S_TYPE, B_TYPE, U_TYPE,
    SYSTEM_INST, CSR_TYPE,
    OPCODES, parse_fence_operand, REGISTERS, CSR_NAMES,
)
from .pseudo import expand_pseudo, is_pseudo, pseudo_size
from .elf import (
    ELF32Writer,
    STB_GLOBAL, STB_LOCAL, STB_WEAK,
    STT_FUNC, STT_OBJECT, STT_NOTYPE,
    R_RISCV_32, R_RISCV_BRANCH, R_RISCV_JAL,
    R_RISCV_PCREL_HI20, R_RISCV_PCREL_LO12_I,
    R_RISCV_HI20, R_RISCV_LO12_I,
    R_RISCV_CALL,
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
# Section management
# ---------------------------------------------------------------------------

class Section:
    """Represents an output section (.text, .data, .bss, .rodata, …)."""

    def __init__(self, name, is_bss=False, base=0):
        self.name = name
        self.is_bss = is_bss
        self.data = bytearray()
        self.base = base
        self._offset = 0    # current write offset from base (used in both passes)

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

    def align_to(self, alignment):
        """Pad section to given byte alignment, return padding size."""
        if alignment <= 1:
            return 0
        cur = self.current_address
        rem = cur % alignment
        if rem == 0:
            return 0
        pad = alignment - rem
        if not self.is_bss:
            self.data.extend(b'\x00' * pad)
        self._offset += pad
        return pad

    def set_address(self, addr):
        """Force the current address (.org directive)."""
        cur = self.current_address
        if addr < cur:
            raise ValueError(
                f'Cannot .org backwards: current=0x{cur:X}, requested=0x{addr:X}'
            )
        if addr > cur:
            gap = addr - cur
            if not self.is_bss:
                self.data.extend(b'\x00' * gap)
            self._offset += gap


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
    def __init__(self, name, params, lines):
        self.name = name
        self.params = params
        self.lines = lines   # list of source line strings


# ---------------------------------------------------------------------------
# Assembler
# ---------------------------------------------------------------------------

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
        self._current_section = '.text'

        # Symbol table
        self._symbols = {}        # name -> Symbol
        self._global_decls = set() # names declared .global before definition
        self._weak_decls = set()

        # Relocation records
        self._relocs = []         # list of Relocation

        # Macros
        self._macros = {}         # name -> Macro

        # Error tracking
        self._errors = []
        self._warnings = []

        # Include path
        self._include_dirs = ['.']

        # Conditional assembly stack: list of booleans
        self._cond_stack = []

        # .equ / .set value bindings (may shadow labels)
        self._equates = {}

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
            raise RvAssemblerError('\n'.join(self._errors))

    def assemble_string(self, source, filename='<string>'):
        """Assemble from a string (useful for testing)."""
        self._filename = filename
        self._assemble(source, filename)
        if self._errors:
            raise RvAssemblerError('\n'.join(self._errors))

    # ------------------------------------------------------------------
    # Output helpers
    # ------------------------------------------------------------------

    def _get_sections_list(self):
        """Return non-empty sections as (address, bytes) pairs."""
        result = []
        for sec in self._sections.values():
            if not sec.is_bss and sec.data:
                result.append((sec.base, bytes(sec.data)))
        return result

    def write_binary(self, path, base_address=None):
        """Write .text and .data sections to a flat binary file."""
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
            if sec.is_bss:
                if sec._offset > 0:
                    writer.set_section_bss(name, sec._offset, align=4)
            else:
                if sec.data:
                    is_exec = (name == '.text')
                    is_writable = (name == '.data')
                    writer.set_section_data(
                        name, bytes(sec.data),
                        is_exec=is_exec,
                        is_writable=is_writable,
                        align=4,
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
        self._pass1(lines)

        # Reset section pointers for pass 2
        for sec in self._sections.values():
            sec.data = bytearray()
            sec._offset = 0
        self._current_section = '.text'
        self._cond_stack = []

        # Pass 2: emit code
        self._pass2(lines)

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
        macro_body = []

        i = 0
        while i < len(raw_lines):
            line = raw_lines[i].rstrip()
            lineno = i + 1

            # Strip inline comments for directive detection
            stripped = re.sub(r'\s*[#;].*$', '', line).strip()

            # Check for macro definition start
            if re.match(r'^\s*\.macro\b', stripped, re.IGNORECASE):
                in_macro = True
                parts = stripped.split()
                macro_name = parts[1] if len(parts) > 1 else None
                macro_params = [p.strip().lstrip('%') for p in
                                ' '.join(parts[2:]).split(',') if p.strip()]
                macro_body = []
                i += 1
                continue

            if in_macro:
                if re.match(r'^\s*(\.endm|\.endmacro)\b', stripped, re.IGNORECASE):
                    if macro_name:
                        self._macros[macro_name] = Macro(macro_name, macro_params, macro_body)
                    in_macro = False
                    macro_name = None
                    macro_body = []
                else:
                    macro_body.append(line)
                i += 1
                continue

            # Check for .include directive
            inc_match = re.match(r'^\s*\.include\s+"([^"]+)"', stripped, re.IGNORECASE)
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
        """
        # First token on the line (ignoring label)
        stripped = re.sub(r'^[a-zA-Z_][a-zA-Z0-9_]*\s*:\s*', '', line).strip()
        m = re.match(r'^([a-zA-Z_][a-zA-Z0-9_]*)\b(.*)', stripped)
        if m:
            name = m.group(1)
            if name in self._macros:
                macro = self._macros[name]
                args_str = m.group(2).strip()
                args = [a.strip() for a in args_str.split(',') if a.strip()]
                expanded = []
                for body_line in macro.lines:
                    expanded_line = body_line
                    for param, arg in zip(macro.params, args):
                        expanded_line = re.sub(
                            r'\\?' + re.escape(param) + r'\b',
                            arg, expanded_line
                        )
                    expanded.append((filename, lineno, expanded_line))
                return expanded
        return None

    # ------------------------------------------------------------------
    # Pass 1: symbol collection
    # ------------------------------------------------------------------

    def _pass1(self, lines):
        """
        Walk through all lines, tracking the program counter and recording
        label addresses.  Does NOT emit any bytes.
        """
        for filename, lineno, line in lines:
            self._filename = filename
            self._lineno = lineno
            try:
                self._pass1_line(line)
            except RvAssemblerError as e:
                self._errors.append(str(e))
            except Exception as e:
                self._errors.append(f'{filename}:{lineno}: {e}')

    def _pass1_line(self, line):
        """Process one source line in pass 1."""
        # Skip blank lines and pure comment lines
        stripped = re.sub(r'\s*[#;].*$', '', line).strip()
        if not stripped:
            return

        # Handle conditional assembly
        if self._handle_conditional_directive(stripped, pass1=True):
            return
        if self._cond_stack and not self._cond_stack[-1]:
            return

        # Parse labels
        label_name, rest = self._split_label(stripped)
        if label_name:
            self._define_symbol(label_name, self._current_pc(), self._current_section)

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

    def _pass1_directive(self, directive, args):
        """Handle directives that affect the program counter in pass 1."""
        sec = self._sections[self._current_section]
        # Strip comma tokens for positional access
        clean = [a for a in args if a != ',']

        if directive in ('.text', '.data', '.bss', '.rodata'):
            self._switch_section(directive)

        elif directive == '.section':
            name = clean[0] if clean else '.text'
            if isinstance(name, str) and name.startswith('.'):
                self._switch_section(name)

        elif directive in ('.byte',):
            sec.advance(len(clean))

        elif directive in ('.half', '.2byte'):
            sec.advance(len(clean) * 2)

        elif directive in ('.word', '.4byte', '.long'):
            sec.advance(len(clean) * 4)

        elif directive in ('.dword', '.8byte', '.quad'):
            sec.advance(len(clean) * 8)

        elif directive in ('.ascii', '.asciz', '.string'):
            for a in clean:
                if isinstance(a, str) and not a.startswith('.'):
                    sec.advance(len(a))
            if directive in ('.asciz', '.string'):
                sec.advance(1)   # null terminator

        elif directive in ('.space', '.zero', '.skip'):
            n = clean[0] if clean else 0
            if isinstance(n, int):
                sec.advance(n)

        elif directive in ('.align', '.p2align'):
            align_val = clean[0] if clean else 2
            if isinstance(align_val, int):
                # Both .align and .p2align use power-of-2 alignment on RISC-V
                alignment = 1 << align_val
                cur = sec.current_address
                rem = cur % alignment
                if rem:
                    sec.advance(alignment - rem)

        elif directive == '.balign':
            align = clean[0] if clean else 4
            if isinstance(align, int):
                cur = sec.current_address
                rem = cur % align
                if rem:
                    sec.advance(align - rem)

        elif directive == '.org':
            addr = clean[0] if clean else 0
            if isinstance(addr, int):
                cur = sec.current_address
                if addr > cur:
                    sec.advance(addr - cur)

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
                if isinstance(name, str) and isinstance(val, int):
                    self._equates[name] = val
                    self._define_symbol(name, val, None)

        elif directive == '.incbin':
            fname = clean[0] if clean else None
            if isinstance(fname, str):
                path = self._find_include(fname, self._filename)
                try:
                    size = os.path.getsize(path)
                    skip = clean[1] if len(clean) > 1 else 0
                    count = clean[2] if len(clean) > 2 else size
                    if isinstance(skip, int):
                        size -= skip
                    if isinstance(count, int):
                        size = min(size, count)
                    sec.advance(max(0, size))
                except OSError:
                    pass

        elif directive == '.fill':
            count = clean[0] if clean else 0
            size = clean[1] if len(clean) > 1 else 1
            if isinstance(count, int) and isinstance(size, int):
                sec.advance(count * size)

        elif directive == '.comm':
            if clean:
                name = clean[0]
                sz = clean[1] if len(clean) > 1 else 4
                if isinstance(name, str) and isinstance(sz, int):
                    self._define_symbol(name, 0, '.bss')
                    self._sections['.bss'].advance(sz)

    def _advance_pc_for_instruction(self, mnemonic, args):
        """Advance the virtual PC by the size of the instruction."""
        sec = self._sections[self._current_section]
        if mnemonic.startswith('c.'):
            sec.advance(2)
        elif is_pseudo(mnemonic):
            # Try to get operand values for pseudo size calculation
            operands = self._extract_operand_values(args)
            size = pseudo_size(mnemonic, operands)
            sec.advance(size)
        else:
            sec.advance(4)

    def _extract_operand_values(self, token_list):
        """Extract operand values from a token list (best-effort)."""
        vals = []
        for t in token_list:
            if t == ',':
                continue
            if isinstance(t, int):
                vals.append(t)
            elif isinstance(t, str):
                vals.append(t)
        return vals

    # ------------------------------------------------------------------
    # Pass 2: code emission
    # ------------------------------------------------------------------

    def _pass2(self, lines):
        """Walk through all lines, emitting bytes."""
        for filename, lineno, line in lines:
            self._filename = filename
            self._lineno = lineno
            try:
                self._pass2_line(line)
            except RvAssemblerError as e:
                self._errors.append(str(e))
            except Exception as e:
                self._errors.append(f'{filename}:{lineno}: {e}')

    def _pass2_line(self, line):
        """Process one source line in pass 2."""
        stripped = re.sub(r'\s*[#;].*$', '', line).strip()
        if not stripped:
            return

        # Conditional assembly
        if self._handle_conditional_directive(stripped, pass1=False):
            return
        if self._cond_stack and not self._cond_stack[-1]:
            return

        # Parse labels (already recorded in pass 1, just skip)
        _, rest = self._split_label(stripped)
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
        # Strip comma tokens for positional access
        clean = [a for a in args if a != ',']

        if directive in ('.text', '.data', '.bss', '.rodata'):
            self._switch_section(directive)
            return

        if directive == '.section':
            name = clean[0] if clean else '.text'
            if isinstance(name, str) and name.startswith('.'):
                self._switch_section(name)
            return

        if directive in ('.byte',):
            for a in clean:
                val = self._resolve_expr(a)
                sec.emit_byte(val)
            return

        if directive in ('.half', '.2byte'):
            for a in clean:
                val = self._resolve_expr(a)
                sec.emit_half(val)
            return

        if directive in ('.word', '.4byte', '.long'):
            for a in clean:
                if isinstance(a, str) and not a.startswith('.'):
                    # Possibly a label reference
                    sym_val = self._resolve_symbol(a)
                    if sym_val is None:
                        # Add relocation
                        offset = len(sec.data)
                        self._relocs.append(Relocation(
                            self._current_section, offset, a, R_RISCV_32, 0
                        ))
                        sec.emit_word(0)
                    else:
                        sec.emit_word(sym_val)
                else:
                    val = self._resolve_expr(a)
                    sec.emit_word(val)
            return

        if directive in ('.dword', '.8byte', '.quad'):
            for a in clean:
                val = self._resolve_expr(a)
                sec.emit(struct.pack('<Q', val & 0xFFFFFFFFFFFFFFFF))
            return

        if directive == '.ascii':
            for a in clean:
                if isinstance(a, str) and not a.startswith('.'):
                    sec.emit(a.encode('latin-1', errors='replace'))
            return

        if directive in ('.asciz', '.string'):
            for a in clean:
                if isinstance(a, str) and not a.startswith('.'):
                    sec.emit(a.encode('latin-1', errors='replace') + b'\x00')
            return

        if directive in ('.space', '.zero', '.skip'):
            n = self._resolve_expr(clean[0]) if clean else 0
            fill = self._resolve_expr(clean[1]) if len(clean) > 1 else 0
            if not sec.is_bss:
                sec.emit(bytes([fill & 0xFF]) * n)
            else:
                sec.advance(n)
            return

        if directive in ('.align', '.p2align'):
            align_val = self._resolve_expr(clean[0]) if clean else 2
            # Both .align and .p2align use power-of-2 alignment on RISC-V (GAS convention)
            alignment = 1 << align_val
            fill = self._resolve_expr(clean[1]) if len(clean) > 1 else 0
            cur = sec.current_address
            rem = cur % alignment
            if rem:
                pad = alignment - rem
                if not sec.is_bss:
                    sec.emit(bytes([fill & 0xFF]) * pad)
                else:
                    sec.advance(pad)
            return

        if directive == '.balign':
            alignment = self._resolve_expr(clean[0]) if clean else 4
            fill = self._resolve_expr(clean[1]) if len(clean) > 1 else 0
            cur = sec.current_address
            rem = cur % alignment
            if rem:
                pad = alignment - rem
                if not sec.is_bss:
                    sec.emit(bytes([fill & 0xFF]) * pad)
                else:
                    sec.advance(pad)
            return

        if directive == '.org':
            addr = self._resolve_expr(clean[0]) if clean else 0
            sec.set_address(addr)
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
                if isinstance(name, str) and isinstance(val, int):
                    self._equates[name] = val
            return

        if directive == '.incbin':
            fname = clean[0] if clean else None
            if isinstance(fname, str):
                path = self._find_include(fname, self._filename)
                try:
                    with open(path, 'rb') as f:
                        data = f.read()
                    skip = self._resolve_expr(clean[1]) if len(clean) > 1 else 0
                    count = self._resolve_expr(clean[2]) if len(clean) > 2 else len(data)
                    sec.emit(data[skip:skip + count])
                except OSError as e:
                    self._error(str(e))
            return

        if directive == '.fill':
            # .fill count[, size[, value]]
            count = self._resolve_expr(clean[0]) if clean else 0
            size = self._resolve_expr(clean[1]) if len(clean) > 1 else 1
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
                name = clean[0]
                sz = self._resolve_expr(clean[1]) if len(clean) > 1 else 4
                alignment = self._resolve_expr(clean[2]) if len(clean) > 2 else 4
                bss = self._sections['.bss']
                bss.align_to(alignment)
                addr = bss.current_address
                if isinstance(name, str):
                    self._define_symbol(name, addr, '.bss')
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

    def _emit_instruction(self, mnemonic, args):  # noqa: C901
        """Encode and emit one instruction (or expanded pseudo)."""
        sec = self._sections[self._current_section]

        if is_pseudo(mnemonic):
            self._emit_pseudo(mnemonic, args)
            return

        # Special handling for FENCE: operands may be symbolic strings like 'iorw'
        if mnemonic == 'fence':
            raw = [t for t in args if t != ',']
            pred_str = str(raw[0]) if raw else 'iorw'
            succ_str = str(raw[1]) if len(raw) > 1 else 'iorw'
            # Each operand may be an integer already or a fence string
            pred = pred_str if isinstance(raw[0] if raw else 'iorw', str) else raw[0]
            succ = succ_str if isinstance(raw[1] if len(raw) > 1 else 'iorw', str) else (raw[1] if len(raw) > 1 else 0xF)
            if isinstance(pred, str):
                pred = parse_fence_operand(pred)
            if isinstance(succ, str):
                succ = parse_fence_operand(succ)
            word_val = encode_instruction('fence', [pred, succ])
            sec.emit_word(word_val)
            return

        if mnemonic == 'fence.i':
            sec.emit_word(encode_instruction('fence.i', []))
            return

        operands = self._parse_instruction_operands(mnemonic, args)

        if mnemonic.startswith('c.'):
            word_val = encode_compressed(mnemonic, operands)
            sec.emit_half(word_val)
            return

        # Resolve any remaining symbolic operands before encoding
        resolved = self._resolve_instruction_operands(mnemonic, operands)
        word_val = encode_instruction(mnemonic, resolved)
        sec.emit_word(word_val)

    def _emit_pseudo(self, mnemonic, args):
        """Expand and emit a pseudo-instruction."""
        sec = self._sections[self._current_section]
        pc = sec.current_address
        raw_operands = self._parse_pseudo_operands(mnemonic, args)
        expanded = expand_pseudo(mnemonic, raw_operands, pc=pc,
                                 resolve=self._resolve_symbol)
        for sub_mn, sub_ops in expanded:
            sub_ops_resolved = self._resolve_instruction_operands(sub_mn, sub_ops)
            if sub_mn.startswith('c.'):
                word = encode_compressed(sub_mn, sub_ops_resolved)
                sec.emit_half(word)
            else:
                word = encode_instruction(sub_mn, sub_ops_resolved)
                sec.emit_word(word)

    # ------------------------------------------------------------------
    # Operand parsing
    # ------------------------------------------------------------------

    def _parse_instruction_operands(self, mnemonic, tokens_list):  # noqa: C901
        """
        Parse an operand token list into a list of integer values.
        Handles:
          - Register operands
          - Immediate operands
          - offset(register) addressing
          - Label references (with PC-relative offset calculation)
        """
        mn = mnemonic.lower()
        operands = []
        tokens_list = [t for t in tokens_list if t != ',']

        # Memory addressing: some instructions expect offset(rs1) as a unit
        # We handle this by scanning for LPAREN patterns
        operands = self._expand_mem_operands(tokens_list)
        return operands

    def _parse_pseudo_operands(self, mnemonic, tokens_list):
        """Parse pseudo-instruction operands (may include unresolved labels)."""
        return self._expand_mem_operands([t for t in tokens_list if t != ','])

    def _expand_mem_operands(self, tokens_list):
        """
        Expand tokens, converting 'imm ( reg )' triples into [reg, imm] pairs
        suitable for memory instructions, or keep as-is for others.
        Also handles %hi(expr) and %lo(expr) operators.
        """
        result = []
        i = 0
        while i < len(tokens_list):
            t = tokens_list[i]
            
            # Check for %hi(...) or %lo(...) pattern: '%hi'/'%lo', '(', expr, ')'
            if (isinstance(t, str) and t.lower() in ('%hi', '%lo') and
                    i + 3 < len(tokens_list) and
                    tokens_list[i + 1] == '('):
                # Find matching closing paren
                paren_count = 1
                j = i + 2
                while j < len(tokens_list) and paren_count > 0:
                    if tokens_list[j] == '(':
                        paren_count += 1
                    elif tokens_list[j] == ')':
                        paren_count -= 1
                    j += 1
                
                if paren_count == 0:
                    # Reconstruct the expression: %hi(arg1 + arg2 + ... + argN)
                    expr_tokens = tokens_list[i+2:j-1]
                    expr_str = ' '.join(str(tok) for tok in expr_tokens)
                    expr_str = f'{t.lower()}({expr_str})'
                    result.append(self._resolve_expr(expr_str))
                    i = j
                    continue
            
            # Check for offset(reg) pattern: int/str, '(', int, ')'
            if (i + 3 < len(tokens_list) and
                    tokens_list[i + 1] == '(' and
                    tokens_list[i + 3] == ')'):
                offset = tokens_list[i]
                base_reg = tokens_list[i + 2]
                result.append(base_reg)   # rs1
                result.append(self._resolve_expr(offset))  # imm
                i += 4
            else:
                result.append(t)
                i += 1
        return result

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

        for i, op in enumerate(operands):
            if isinstance(op, int):
                resolved.append(op)
            elif isinstance(op, tuple):
                # ('pcrel_hi', sym) or ('pcrel_lo', sym)
                kind, sym = op
                addr = self._resolve_symbol(sym)
                if addr is None:
                    self._error(f'Undefined symbol: {sym}')
                    resolved.append(0)
                    continue
                if kind == 'pcrel_hi':
                    from .pseudo import _hi20
                    resolved.append(_hi20(addr - pc))
                else:
                    from .pseudo import _lo12
                    resolved.append(_lo12(addr - pc))
            elif isinstance(op, str):
                # Could be a label; compute offset if needed
                addr = self._resolve_symbol(op)
                if addr is None:
                    self._error(f'Undefined symbol: {op}')
                    resolved.append(0)
                    continue
                # For branch/jump instructions, operand is relative offset
                if mn in B_TYPE:
                    resolved.append(addr - pc)
                elif mn == 'jal':
                    resolved.append(addr - pc)
                elif mn in ('beq', 'bne', 'blt', 'bge', 'bltu', 'bgeu'):
                    resolved.append(addr - pc)
                elif mn in U_TYPE or mn == 'lui' or mn == 'auipc':
                    resolved.append(addr)
                else:
                    resolved.append(addr)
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
        Resolve an expression to an integer.  Handles:
          - Plain integers
          - Symbol names
          - Simple arithmetic expressions: sym+N, sym-N, hi(sym), lo(sym)
        """
        if isinstance(expr, int):
            return expr
        if not isinstance(expr, str):
            return 0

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
            from .pseudo import _hi20, _lo12
            if m.group(1).lower() == 'hi':
                return _hi20(inner)
            else:
                return _lo12(inner)

        self._warning(f'Cannot resolve expression: {expr!r}')
        return 0

    # ------------------------------------------------------------------
    # Tokeniser (simple hand-rolled, not PLY for line-level parsing)
    # ------------------------------------------------------------------

    def _tokenise(self, line):  # noqa: C901
        """
        Tokenise a single source line into a list of tokens:
          strings (identifiers, opcodes, directives, registers),
          integers, and punctuation characters.
        """
        tokens = []
        i = 0
        line = line.strip()

        while i < len(line):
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
                while j < len(line):
                    if line[j] == '\\':
                        j += 2
                    elif line[j] == '"':
                        j += 1
                        break
                    else:
                        j += 1
                raw = line[i + 1:j - 1]
                tokens.append(self._decode_string(raw))
                i = j
                continue

            if c == "'":
                j = i + 1
                while j < len(line):
                    if line[j] == '\\':
                        j += 2
                    elif line[j] == "'":
                        j += 1
                        break
                    else:
                        j += 1
                raw = line[i + 1:j - 1]
                tokens.append(self._decode_string(raw))
                i = j
                continue

            # << and >>
            if line[i:i+2] in ('<<', '>>'):
                tokens.append(line[i:i+2])
                i += 2
                continue

            # Numbers (must come before punctuation to properly handle negative numbers)
            if c.isdigit() or (c == '-' and i + 1 < len(line) and line[i+1].isdigit()):
                j = i
                if c == '-':
                    j += 1
                if j < len(line) and line[j] == '0' and j + 1 < len(line):
                    nc = line[j + 1].lower()
                    if nc == 'x':
                        j += 2
                        while j < len(line) and line[j] in '0123456789abcdefABCDEF_':
                            j += 1
                    elif nc == 'b':
                        j += 2
                        while j < len(line) and line[j] in '01_':
                            j += 1
                    elif nc == 'o':
                        j += 2
                        while j < len(line) and line[j] in '01234567_':
                            j += 1
                    else:
                        j += 1
                        while j < len(line) and line[j].isdigit():
                            j += 1
                else:
                    while j < len(line) and (line[j].isdigit() or line[j] == '_'):
                        j += 1
                num_str = line[i:j].replace('_', '')
                try:
                    if num_str.startswith(('-0x', '-0X')):
                        tokens.append(-int(num_str[1:], 16))
                    elif num_str.startswith(('0x', '0X')):
                        tokens.append(int(num_str, 16))
                    elif num_str.startswith(('-0b', '-0B')):
                        tokens.append(-int(num_str[1:], 2))
                    elif num_str.startswith(('0b', '0B')):
                        tokens.append(int(num_str, 2))
                    elif num_str.startswith('-0') and len(num_str) > 2:
                        tokens.append(-int(num_str[1:], 8))
                    elif num_str.startswith('0') and len(num_str) > 1 and not num_str.startswith('0x'):
                        tokens.append(int(num_str, 8))
                    else:
                        tokens.append(int(num_str))
                    i = j
                    continue
                except ValueError:
                    pass

            # Punctuation (must come after numbers to avoid splitting negative numbers)
            if c in ',()+-*/&|^~@':
                tokens.append(c)
                i += 1
                continue

            # Identifiers and keywords
            if c.isalpha() or c in '_.$%':
                j = i
                if c == '%':
                    j += 1
                while j < len(line) and (line[j].isalnum() or line[j] in '_.$'):
                    j += 1
                word = line[i:j]
                lower = word.lower()

                # Register
                if lower in REGISTERS:
                    tokens.append(REGISTERS[lower])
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

            # Dot-prefixed directives / identifiers
            if c == '.':
                j = i + 1
                while j < len(line) and (line[j].isalnum() or line[j] in '_.$'):
                    j += 1
                word = line[i:j]
                tokens.append(word.lower())
                i = j
                continue

            i += 1  # skip unknown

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

    def _handle_conditional_directive(self, line, pass1=True):
        """
        Handle .if/.ifdef/.ifndef/.else/.endif directives.
        Returns True if the line was consumed as a conditional directive.
        """
        m = re.match(r'^(\.if|\.ifdef|\.ifndef|\.else|\.endif|\.elseif)\b(.*)',
                     line, re.IGNORECASE)
        if not m:
            return False

        directive = m.group(1).lower()
        rest = m.group(2).strip()

        if directive == '.ifdef':
            sym = rest.strip()
            val = sym in self._symbols or sym in self._equates
            self._cond_stack.append(val)

        elif directive == '.ifndef':
            sym = rest.strip()
            val = not (sym in self._symbols or sym in self._equates)
            self._cond_stack.append(val)

        elif directive == '.if':
            tokens = self._tokenise(rest)
            val = bool(self._evaluate_if_expr(tokens))
            self._cond_stack.append(val)

        elif directive == '.elseif':
            if self._cond_stack:
                if not self._cond_stack[-1]:
                    tokens = self._tokenise(rest)
                    val = bool(self._evaluate_if_expr(tokens))
                    self._cond_stack[-1] = val
                else:
                    self._cond_stack[-1] = False  # already taken

        elif directive == '.else':
            if self._cond_stack:
                self._cond_stack[-1] = not self._cond_stack[-1]

        elif directive == '.endif':
            if self._cond_stack:
                self._cond_stack.pop()

        return True

    def _evaluate_if_expr(self, tokens_list):
        """Very simple expression evaluator for .if directives."""
        if not tokens_list:
            return 0
        t = tokens_list[0]
        if isinstance(t, int):
            return t
        if isinstance(t, str):
            return self._resolve_expr(t)
        return 0

    # ------------------------------------------------------------------
    # Section switching
    # ------------------------------------------------------------------

    def _switch_section(self, name):
        if name not in self._sections:
            self._sections[name] = Section(name, is_bss=(name == '.bss'))
        self._current_section = name

    def _current_pc(self):
        sec = self._sections[self._current_section]
        return sec.current_address

    # ------------------------------------------------------------------
    # Symbol management
    # ------------------------------------------------------------------

    def _define_symbol(self, name, value, section):
        if name in self._symbols and self._symbols[name].defined:
            pass  # allow redefinition for now (pass 1 may re-run)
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
