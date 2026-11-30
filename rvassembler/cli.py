"""
RVasm - RISC-V RV32IMC Assembler (command line interface)

Usage:
    rvasm.py [options] <input.s>
    python -m rvassembler [options] <input.s>

Output formats:
    --elf       ELF32 relocatable object file (.o)   [default]
    --binary    Flat binary image (.bin)
    --memh      Verilog $readmemh compatible MEM hex file (.mem)
    --memb      Verilog $readmemb compatible MEM binary file (.memb)
    --hex       Intel HEX file (.hex)
    --all       Generate all output formats

Output names:
    -o NAME     With a single output format and a NAME that has an
                extension, NAME is the output file.  Otherwise NAME is a
                base name and each format adds its own extension.
"""

import argparse
import os
import sys
from typing import Optional

from . import __version__
from .core import RvAssembler, RvAssemblerError

# format flag -> (extension, writer method name, takes base address, takes words)
_FORMATS = {
    'binary': ('.bin', 'write_binary', True, False),
    'memh': ('.mem', 'write_memh', True, True),
    'memb': ('.memb', 'write_memb', True, True),
    'elf': ('.o', 'write_elf', False, False),
    'hex': ('.hex', 'write_ihex', True, False),
}

_SOURCE_EXTENSIONS = ('.s', '.S', '.asm', '.riscv')


def _output_paths(input_path, output, formats):
    """Map each requested format to its output path."""
    if output and len(formats) == 1 and os.path.splitext(output)[1]:
        return {formats[0]: output}
    if output:
        base = output
    else:
        base, ext = os.path.splitext(input_path)
        if ext not in _SOURCE_EXTENSIONS:
            base = input_path
    return {fmt: base + _FORMATS[fmt][0] for fmt in formats}


def _write(asm, fmt, path, base_address, words):
    _, method, takes_base, takes_words = _FORMATS[fmt]
    args = [path]
    if takes_base:
        args.append(base_address)
    if takes_words:
        args.append(words)
    getattr(asm, method)(*args)


def _print_layout(asm, out=sys.stderr):
    """Section addresses and symbols (for --verbose)."""
    print('Sections:', file=out)
    for name, sec in sorted(asm._sections.items(), key=lambda kv: kv[1].base):
        if sec.size:
            kind = 'nobits' if sec.is_bss else 'progbits'
            print(f'  {name:<16} 0x{sec.base:08X}  {sec.size:6d} bytes  {kind}', file=out)
    symbols = [s for s in asm._symbols.values() if s.defined and not s.name.startswith('.L')]
    if symbols:
        print('Symbols:', file=out)
        for sym in sorted(symbols, key=lambda s: (s.section is None, s.value)):
            where = sym.section or 'ABS'
            scope = 'global' if sym.is_global else ('weak' if sym.is_weak else 'local')
            print(f'  0x{sym.value & 0xFFFFFFFF:08X}  {where:<10} {scope:<6} {sym.name}', file=out)
    if asm.undefined_symbols:
        print('Undefined: ' + ', '.join(asm.undefined_symbols), file=out)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog='rvasm',
        description='RVasm – RISC-V RV32IMC Assembler',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument('input', help='Input assembly source file (.s or .asm)')
    parser.add_argument('-o', '--output', metavar='NAME',
                        help='Output file (single format with extension) or base name. '
                             'Defaults to the input file name without extension.')
    parser.add_argument('--binary', action='store_true', help='Generate flat binary output (.bin)')
    parser.add_argument('--memh', action='store_true',
                        help='Generate Verilog $readmemh MEM hex output (.mem)')
    parser.add_argument('--memb', action='store_true',
                        help='Generate Verilog $readmemb MEM binary output (.memb)')
    parser.add_argument('--elf', action='store_true',
                        help='Generate ELF32 relocatable object file (.o)')
    parser.add_argument('--hex', action='store_true', help='Generate Intel HEX output (.hex)')
    parser.add_argument('--all', action='store_true', help='Generate all output formats')
    parser.add_argument('--base-address', '--base', metavar='ADDR',
                        type=lambda x: int(x, 0), default=0, dest='base_address',
                        help='Address of the first section (default: 0x00000000)')
    parser.add_argument('--no-words', action='store_true', dest='no_words',
                        help='Emit MEM files byte-by-byte instead of word-by-word')
    parser.add_argument('--rvc', '--compress', action='store_true', dest='rvc',
                        help='Compress eligible instructions to RVC (like ".option rvc")')
    parser.add_argument('-I', '--include-dir', action='append', default=[],
                        metavar='DIR', dest='include_dirs',
                        help='Add a directory to the .include/.incbin search path')
    parser.add_argument('-v', '--verbose', action='store_true',
                        help='Print the section layout and symbol table')
    parser.add_argument('--version', action='version', version=f'RVasm {__version__}')

    args = parser.parse_args(argv)

    if args.all:
        formats = list(_FORMATS)
    else:
        formats = [f for f in _FORMATS if getattr(args, f)] or ['elf']

    asm = RvAssembler(base_address=args.base_address, compress=args.rvc)
    asm._include_dirs[:0] = args.include_dirs

    try:
        asm.assemble_file(args.input)
    except RvAssemblerError as e:
        for w in asm.warnings:
            print(w, file=sys.stderr)
        print(f'Error: {e}', file=sys.stderr)
        return 1

    for w in asm.warnings:
        print(w, file=sys.stderr)
    if args.verbose:
        _print_layout(asm)

    status = 0
    for fmt, path in _output_paths(args.input, args.output, formats).items():
        try:
            _write(asm, fmt, path, args.base_address, not args.no_words)
        except RvAssemblerError as e:
            print(f'Error: {e}', file=sys.stderr)
            status = 1
            continue
        print(f'  Generated: {path}')
    return status


def assemble(
    input: str,
    elf_output: Optional[str] = None,
    binary_output: Optional[str] = None,
    memh_output: Optional[str] = None,
    memb_output: Optional[str] = None,
    hex_output: Optional[str] = None,
    base_address: int = 0,
    as_bytes: bool = False,
    verbose: bool = False,
    compress: bool = False,
) -> bool:
    """
    Assemble *input* and write the requested outputs.

    Returns True on success; errors are printed to stderr.
    """
    asm = RvAssembler(base_address=base_address, compress=compress)
    try:
        asm.assemble_file(input)
    except RvAssemblerError as e:
        print(f'Error: {e}', file=sys.stderr)
        return False

    for w in asm.warnings:
        print(w, file=sys.stderr)
    if verbose:
        _print_layout(asm)

    outputs = [('elf', elf_output), ('binary', binary_output), ('memb', memb_output),
               ('memh', memh_output), ('hex', hex_output)]
    ok = True
    for fmt, path in outputs:
        if not path:
            continue
        try:
            _write(asm, fmt, path, base_address, not as_bytes)
        except RvAssemblerError as e:
            print(f'Error: {e}', file=sys.stderr)
            ok = False
    return ok
