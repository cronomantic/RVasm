"""
ELF32 relocatable object file writer.

Produces a minimal ELF32 .o file compatible with GCC/Clang linkers,
containing .text, .data, .bss, .rodata sections and symbol/relocation tables.
"""

import struct
import os
import tempfile
from enum import IntEnum


# ---------------------------------------------------------------------------
# ELF32 constants
# ---------------------------------------------------------------------------

ELFMAG       = b'\x7fELF'
ELFCLASS32   = 1
ELFDATA2LSB  = 1   # little-endian
ET_REL       = 1   # relocatable
EM_RISCV     = 243
EV_CURRENT   = 1
ELFOSABI_NONE = 0

# Section header types
SHT_NULL     = 0
SHT_PROGBITS = 1
SHT_SYMTAB   = 2
SHT_STRTAB   = 3
SHT_RELA     = 4
SHT_NOBITS   = 8

# Section header flags
SHF_WRITE    = 0x1
SHF_ALLOC    = 0x2
SHF_EXECINSTR = 0x4
SHF_MERGE    = 0x10
SHF_STRINGS  = 0x20

# Symbol binding
STB_LOCAL    = 0
STB_GLOBAL   = 1
STB_WEAK     = 2

# Symbol type
STT_NOTYPE   = 0
STT_OBJECT   = 1
STT_FUNC     = 2
STT_SECTION  = 3
STT_FILE     = 4

# Symbol visibility
STV_DEFAULT  = 0

# Relocation types for RISC-V
R_RISCV_NONE     = 0
R_RISCV_32       = 1
R_RISCV_CALL     = 18
R_RISCV_CALL_PLT = 19
R_RISCV_PCREL_HI20 = 23
R_RISCV_PCREL_LO12_I = 24
R_RISCV_PCREL_LO12_S = 25
R_RISCV_HI20     = 26
R_RISCV_LO12_I   = 27
R_RISCV_LO12_S   = 28
R_RISCV_BRANCH   = 16
R_RISCV_JAL      = 17
R_RISCV_32_PCREL = 57

# ELF header size
EHDR_SIZE = 52
# Section header entry size
SHDR_SIZE = 40
# Symbol entry size (ELF32)
SYM32_SIZE = 16
# Relocation entry size (RELA32)
RELA32_SIZE = 12


# ---------------------------------------------------------------------------
# Safe file writing (atomic writes with error protection)
# ---------------------------------------------------------------------------

def _write_file_safely(path, data):
    """
    Write binary data to a file safely using atomic operations.
    
    First writes to a temporary file in the same directory, then atomically
    renames it to the target path. If any error occurs, the temporary file
    is cleaned up and the original file remains untouched.
    
    :param path: target file path
    :param data: bytes to write
    :raises: OSError on write/rename failures
    """
    target_dir = os.path.dirname(path) or '.'
    
    try:
        # Create temp file descriptor in the same directory
        fd, tmp_path = tempfile.mkstemp(dir=target_dir, prefix='.tmp_', suffix='.elf')
        try:
            # Write data to temp file
            with os.fdopen(fd, 'wb') as f:
                f.write(data)
            
            # On success, atomically rename temp -> target
            # On Windows, need to remove target first if it exists
            if os.path.exists(path):
                os.remove(path)
            os.rename(tmp_path, path)
        except Exception:
            # Clean up temp file on any error
            if os.path.exists(tmp_path):
                try:
                    os.close(fd)
                except (OSError, ValueError):
                    pass
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            raise
    except Exception as e:
        # Re-raise with more context
        raise OSError(f'Failed to write {path}: {e}') from e


# ---------------------------------------------------------------------------

def _pack_ehdr(e_shoff, e_shnum, e_shstrndx):
    """Pack a minimal ELF32 header."""
    return struct.pack(
        '<4sBBBBBxxxxxxx'   # e_ident (16 bytes)
        'HHIIIIIHHHHHH',    # rest of header
        ELFMAG, ELFCLASS32, ELFDATA2LSB, EV_CURRENT, ELFOSABI_NONE, 0,
        ET_REL,             # e_type
        EM_RISCV,           # e_machine
        EV_CURRENT,         # e_version
        0,                  # e_entry
        0,                  # e_phoff (no program headers)
        e_shoff,            # e_shoff
        0x0004,             # e_flags (RVC)
        EHDR_SIZE,          # e_ehsize
        0,                  # e_phentsize
        0,                  # e_phnum
        SHDR_SIZE,          # e_shentsize
        e_shnum,            # e_shnum
        e_shstrndx,         # e_shstrndx
    )


def _pack_shdr(sh_name, sh_type, sh_flags, sh_addr, sh_offset,
               sh_size, sh_link=0, sh_info=0, sh_addralign=1, sh_entsize=0):
    """Pack an ELF32 section header."""
    return struct.pack(
        '<IIIIIIIIII',
        sh_name,
        sh_type,
        sh_flags,
        sh_addr,
        sh_offset,
        sh_size,
        sh_link,
        sh_info,
        sh_addralign,
        sh_entsize,
    )


def _pack_sym32(st_name, st_value, st_size, st_info, st_other, st_shndx):
    """Pack an ELF32 symbol table entry."""
    return struct.pack(
        '<IIIBBH',
        st_name,
        st_value,
        st_size,
        st_info,
        st_other,
        st_shndx,
    )


def _pack_rela32(r_offset, r_info, r_addend):
    """Pack an ELF32 RELA relocation entry."""
    return struct.pack('<IIi', r_offset, r_info, r_addend)


class StringTable:
    """Simple ELF string table builder."""

    def __init__(self):
        self._data = bytearray(b'\x00')  # starts with null byte
        self._cache = {'': 0}

    def add(self, s):
        """Add string and return its offset."""
        if s in self._cache:
            return self._cache[s]
        off = len(self._data)
        self._data.extend(s.encode('utf-8') + b'\x00')
        self._cache[s] = off
        return off

    def to_bytes(self):
        return bytes(self._data)


class ELF32Writer:
    """
    Builds an ELF32 relocatable object file from assembled sections.

    Usage::

        writer = ELF32Writer()
        writer.set_section_data('.text', text_bytes, is_exec=True)
        writer.set_section_data('.data', data_bytes, is_writable=True)
        writer.set_section_bss('.bss', bss_size)
        writer.add_symbol('main', section='.text', value=0, size=0,
                          binding=STB_GLOBAL, sym_type=STT_FUNC)
        writer.add_reloc('.text', offset, sym_name, reloc_type, addend)
        writer.write(path)
    """

    def __init__(self):
        self._sections = []          # list of _Section dicts (ordered)
        self._section_map = {}       # name -> index in _sections
        self._symbols = []           # list of symbol dicts
        self._sym_map = {}           # name -> index in _symbols
        self._relocs = {}            # section_name -> list of reloc dicts
        self._shstrtab = StringTable()
        self._strtab = StringTable()

        # Add the undefined (SHN_UNDEF=0) symbol as first symbol
        self._add_undef_symbol()

    # ------------------------------------------------------------------
    def _add_undef_symbol(self):
        idx = len(self._symbols)
        self._symbols.append({
            'name': '', 'name_off': 0,
            'value': 0, 'size': 0,
            'info': 0, 'other': 0, 'shndx': 0,
        })
        return idx

    # ------------------------------------------------------------------
    def set_section_data(self, name, data, is_exec=False, is_writable=False,
                         align=4, is_strings=False, is_rodata=False):
        """Add or replace a PROGBITS section."""
        flags = SHF_ALLOC
        if is_exec:
            flags |= SHF_EXECINSTR
        if is_writable:
            flags |= SHF_WRITE
        if is_strings:
            flags |= SHF_MERGE | SHF_STRINGS

        self._upsert_section(name, SHT_PROGBITS, flags, bytes(data), align)

    def set_section_bss(self, name, size, align=4):
        """Add or replace a NOBITS (BSS) section."""
        self._upsert_section(name, SHT_NOBITS, SHF_ALLOC | SHF_WRITE,
                             b'', align, virtual_size=size)

    def _upsert_section(self, name, sh_type, flags, data, align,
                        virtual_size=None):
        if name in self._section_map:
            sec = self._sections[self._section_map[name]]
            sec['data'] = data
            sec['type'] = sh_type
            sec['flags'] = flags
            sec['align'] = align
            sec['virtual_size'] = virtual_size if virtual_size is not None else len(data)
        else:
            idx = len(self._sections)
            self._section_map[name] = idx
            self._sections.append({
                'name': name,
                'type': sh_type,
                'flags': flags,
                'data': data,
                'align': align,
                'virtual_size': virtual_size if virtual_size is not None else len(data),
            })
            # Add a section symbol for this section
            self._add_section_symbol(name, idx + 1)  # +1 because shndx is 1-based in final layout

    def _add_section_symbol(self, name, shndx_placeholder):
        """Add an STT_SECTION symbol for the given section."""
        info = (STB_LOCAL << 4) | STT_SECTION
        idx = len(self._symbols)
        name_off = self._strtab.add('')  # section symbols have empty name
        self._symbols.append({
            'name': name,  # internal key
            'name_off': name_off,
            'value': 0,
            'size': 0,
            'info': info,
            'other': STV_DEFAULT,
            'shndx_name': name,  # resolved in write()
            'shndx': 0,
        })
        return idx

    def add_symbol(self, name, section=None, value=0, size=0,
                   binding=STB_GLOBAL, sym_type=STT_NOTYPE):
        """Add a symbol to the symbol table."""
        info = (binding << 4) | sym_type
        name_off = self._strtab.add(name)
        if name in self._sym_map:
            # Update existing
            sym = self._symbols[self._sym_map[name]]
            sym.update({
                'name_off': name_off, 'value': value, 'size': size,
                'info': info, 'other': STV_DEFAULT,
                'shndx_name': section, 'shndx': 0,
            })
            return self._sym_map[name]
        idx = len(self._symbols)
        self._symbols.append({
            'name': name,
            'name_off': name_off,
            'value': value,
            'size': size,
            'info': info,
            'other': STV_DEFAULT,
            'shndx_name': section,
            'shndx': 0,
        })
        self._sym_map[name] = idx
        return idx

    def add_reloc(self, section, offset, sym_name, reloc_type, addend=0):
        """Add a RELA relocation entry."""
        if section not in self._relocs:
            self._relocs[section] = []
        self._relocs[section].append({
            'offset': offset,
            'sym_name': sym_name,
            'type': reloc_type,
            'addend': addend,
        })

    # ------------------------------------------------------------------
    def write(self, path):
        """Serialise to an ELF32 relocatable file."""
        data = self._build()
        _write_file_safely(path, data)

    def _build(self):  # noqa: C901 (complexity is inherent)
        """Build and return the ELF file as bytes."""

        # ----------------------------------------------------------
        # 1. Decide section order and assign final shndx values
        #    Layout: NULL | user sections | reloc sections | .symtab | .strtab | .shstrtab
        # ----------------------------------------------------------
        user_sections = self._sections       # list of section dicts
        n_user = len(user_sections)

        # Map section name -> 1-based shndx
        sec_shndx = {}
        for i, sec in enumerate(user_sections):
            sec_shndx[sec['name']] = i + 1   # 1-based (0 = SHN_UNDEF)

        # Collect reloc sections that have entries
        reloc_secs = []
        for sec_name, entries in self._relocs.items():
            if entries and sec_name in sec_shndx:
                reloc_secs.append(sec_name)

        n_reloc = len(reloc_secs)

        # Section indices
        symtab_idx  = 1 + n_user + n_reloc
        strtab_idx  = symtab_idx + 1
        shstrtab_idx = strtab_idx + 1
        e_shnum = shstrtab_idx + 1

        # ----------------------------------------------------------
        # 2. Resolve shndx placeholders in symbol table
        # ----------------------------------------------------------
        # Re-order symbols: locals first, then globals
        locals_syms  = []
        globals_syms = []
        for sym in self._symbols:
            # Resolve shndx_name
            shndx_name = sym.get('shndx_name')
            if shndx_name and shndx_name in sec_shndx:
                sym['shndx'] = sec_shndx[shndx_name]
            binding = (sym['info'] >> 4) & 0xF
            if binding == STB_GLOBAL or binding == STB_WEAK:
                globals_syms.append(sym)
            else:
                locals_syms.append(sym)
        ordered_syms = locals_syms + globals_syms
        n_local_syms = len(locals_syms)

        # Build sym_name -> index map in ordered list
        ordered_sym_idx = {}
        for i, sym in enumerate(ordered_syms):
            name = sym.get('name', '')
            if name:
                ordered_sym_idx[name] = i

        # ----------------------------------------------------------
        # 3. Build strtab and shstrtab
        # ----------------------------------------------------------
        strtab_data = self._strtab.to_bytes()

        shstrtab = StringTable()
        shstrtab_name_null    = shstrtab.add('')
        sec_name_offs = {sec['name']: shstrtab.add(sec['name'])
                         for sec in user_sections}
        reloc_name_offs = {n: shstrtab.add(f'.rela{n}') for n in reloc_secs}
        symtab_name_off  = shstrtab.add('.symtab')
        strtab_name_off  = shstrtab.add('.strtab')
        shstrtab_name_off = shstrtab.add('.shstrtab')
        shstrtab_data = shstrtab.to_bytes()

        # ----------------------------------------------------------
        # 4. Build symbol table bytes
        # ----------------------------------------------------------
        symtab_data = bytearray()
        for sym in ordered_syms:
            symtab_data += _pack_sym32(
                sym['name_off'], sym['value'], sym['size'],
                sym['info'], sym['other'], sym['shndx'],
            )

        # ----------------------------------------------------------
        # 5. Build relocation sections bytes
        # ----------------------------------------------------------
        reloc_data = {}
        for sec_name in reloc_secs:
            rd = bytearray()
            for rel in self._relocs[sec_name]:
                sym_name = rel['sym_name']
                sym_idx = ordered_sym_idx.get(sym_name, 0)
                r_info = (sym_idx << 8) | (rel['type'] & 0xFF)
                rd += _pack_rela32(rel['offset'], r_info, rel['addend'])
            reloc_data[sec_name] = bytes(rd)

        # ----------------------------------------------------------
        # 6. Compute file layout (offsets for each section's data)
        # ----------------------------------------------------------
        offset = EHDR_SIZE  # start right after ELF header (no program headers)

        def align_up(val, align):
            if align <= 1:
                return val
            return (val + align - 1) & ~(align - 1)

        sec_offsets = {}   # section name -> file offset of its data
        for sec in user_sections:
            offset = align_up(offset, sec['align'])
            sec_offsets[sec['name']] = offset
            if sec['type'] != SHT_NOBITS:
                offset += len(sec['data'])

        # Reloc sections
        reloc_offsets = {}
        for sec_name in reloc_secs:
            offset = align_up(offset, 4)
            reloc_offsets[sec_name] = offset
            offset += len(reloc_data[sec_name])

        # Symtab
        offset = align_up(offset, 4)
        symtab_off = offset
        offset += len(symtab_data)

        # Strtab
        strtab_off = offset
        offset += len(strtab_data)

        # Shstrtab
        shstrtab_off = offset
        offset += len(shstrtab_data)

        # Align to 4 bytes before section headers
        offset = align_up(offset, 4)
        shoff = offset

        # ----------------------------------------------------------
        # 7. Assemble the file
        # ----------------------------------------------------------
        buf = bytearray()

        # ELF header (placeholder, will be patched)
        buf += _pack_ehdr(shoff, e_shnum, shstrtab_idx)

        def pad_to(target):
            while len(buf) < target:
                buf.append(0)

        # Write user section data
        for sec in user_sections:
            if sec['type'] != SHT_NOBITS:
                pad_to(sec_offsets[sec['name']])
                buf += sec['data']

        # Write relocation data
        for sec_name in reloc_secs:
            pad_to(reloc_offsets[sec_name])
            buf += reloc_data[sec_name]

        # Write symbol table
        pad_to(symtab_off)
        buf += symtab_data

        # Write strtab
        pad_to(strtab_off)
        buf += strtab_data

        # Write shstrtab
        pad_to(shstrtab_off)
        buf += shstrtab_data

        # Pad to shoff
        pad_to(shoff)

        # ----------------------------------------------------------
        # 8. Write section headers
        # ----------------------------------------------------------

        # SHN_UNDEF (section 0)
        buf += _pack_shdr(0, SHT_NULL, 0, 0, 0, 0)

        # User sections
        for sec in user_sections:
            name_off = sec_name_offs[sec['name']]
            sh_offset = sec_offsets[sec['name']] if sec['type'] != SHT_NOBITS else 0
            sh_size = sec['virtual_size']
            buf += _pack_shdr(
                name_off, sec['type'], sec['flags'], 0,
                sh_offset, sh_size,
                sh_addralign=sec['align'],
            )

        # Reloc sections
        for sec_name in reloc_secs:
            name_off = reloc_name_offs[sec_name]
            buf += _pack_shdr(
                name_off, SHT_RELA, 0, 0,
                reloc_offsets[sec_name], len(reloc_data[sec_name]),
                sh_link=symtab_idx,
                sh_info=sec_shndx[sec_name],
                sh_addralign=4,
                sh_entsize=RELA32_SIZE,
            )

        # .symtab
        buf += _pack_shdr(
            symtab_name_off, SHT_SYMTAB, 0, 0,
            symtab_off, len(symtab_data),
            sh_link=strtab_idx,
            sh_info=n_local_syms,
            sh_addralign=4,
            sh_entsize=SYM32_SIZE,
        )

        # .strtab
        buf += _pack_shdr(
            strtab_name_off, SHT_STRTAB, 0, 0,
            strtab_off, len(strtab_data),
        )

        # .shstrtab
        buf += _pack_shdr(
            shstrtab_name_off, SHT_STRTAB, 0, 0,
            shstrtab_off, len(shstrtab_data),
        )

        return bytes(buf)
