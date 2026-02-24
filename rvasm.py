#!/usr/bin/env python3
"""
RVasm - RISC-V RV32IMC Assembler

Usage:
    rvasm.py [options] <input.s>

Output formats:
    --binary    Flat binary image (.bin)
    --memh      Verilog $readmemh compatible MEM hex file (.mem)
    --memb      Verilog $readmemb compatible MEM binary file (.memb)
    --elf       ELF32 relocatable object file (.o)   [default]
    --hex       Intel HEX file (.hex)
    --all       Generate all output formats
"""

import sys
import argparse


def main():
    parser = argparse.ArgumentParser(
        prog="rvasm",
        description="RVasm – RISC-V RV32IMC Assembler (Python/PLY)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "input",
        help="Input assembly source file (.s or .asm)",
    )
    parser.add_argument(
        "-o",
        "--output",
        metavar="FILE",
        help="Output file base name (without extension). "
        "Defaults to input filename without extension.",
    )
    parser.add_argument(
        "--binary",
        action="store_true",
        help="Generate flat binary output (.bin)",
    )
    parser.add_argument(
        "--memh",
        action="store_true",
        help="Generate Verilog $readmemh MEM hex output (.mem)",
    )
    parser.add_argument(
        "--memb",
        action="store_true",
        help="Generate Verilog $readmemb MEM binary output (.memb)",
    )
    parser.add_argument(
        "--elf",
        action="store_true",
        help="Generate ELF32 relocatable object file (.o)",
    )
    parser.add_argument(
        "--hex",
        action="store_true",
        help="Generate Intel HEX output (.hex)",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Generate all output formats",
    )
    parser.add_argument(
        "--base-address",
        "--base",
        metavar="ADDR",
        type=lambda x: int(x, 0),
        default=0,
        dest="base_address",
        help="Base (load) address for binary/mem/hex outputs (default: 0x00000000)",
    )
    parser.add_argument(
        "--no-words",
        action="store_true",
        dest="no_words",
        help="Emit MEM files byte-by-byte instead of word-by-word",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Show assembler warnings",
    )
    parser.add_argument(
        "--version",
        action="version",
        version="RVasm 1.0.0",
    )

    args = parser.parse_args()

    # Determine output base name
    if args.output:
        out_base = args.output
    else:
        # Strip common extensions
        inp = args.input
        for ext in (".s", ".asm", ".S", ".riscv"):
            if inp.endswith(ext):
                inp = inp[: -len(ext)]
                break
        out_base = inp

    # Import here so argument parsing errors print cleanly
    try:
        from rvassembler import RvAssembler, RvAssemblerError
    except ImportError:
        print(
            "Error: rvassembler package not found. Make sure PLY is installed.",
            file=sys.stderr,
        )
        print("  pip install ply", file=sys.stderr)
        sys.exit(1)

    asm = RvAssembler(base_address=args.base_address)

    try:
        asm.assemble_file(args.input)
    except RvAssemblerError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except FileNotFoundError:
        print(f"Error: Input file not found: {args.input!r}", file=sys.stderr)
        sys.exit(1)

    if args.verbose:
        for w in asm._warnings:
            print(w, file=sys.stderr)

    words = not args.no_words
    generated = []

    def gen(flag, ext, fn, *extra):
        if flag:
            path = out_base + ext
            fn(path, *extra)
            generated.append(path)

    emit_all = args.all
    emit_elf = args.elf or (
        not emit_all and not any([args.binary, args.memh, args.memb, args.hex])
    )

    # TODO: Capture file exceptions
    if emit_all or args.binary:
        gen(True, ".bin", asm.write_binary, args.base_address)
    if emit_all or args.memh:
        path = out_base + ".mem"
        asm.write_memh(path, args.base_address, words)
        generated.append(path)
    if emit_all or args.memb:
        path = out_base + ".memb"
        asm.write_memb(path, args.base_address, words)
        generated.append(path)
    if emit_all or emit_elf:
        gen(True, ".o", asm.write_elf)
    if emit_all or args.hex:
        gen(True, ".hex", asm.write_ihex, args.base_address)

    for path in generated:
        print(f"  Generated: {path}")


def assemble(
    input: str,
    elf_output: str | None = None,
    binary_output: str | None = None,
    memh_output: str | None = None,
    memb_output: str | None = None,
    hex_output: str | None = None,
    base_address: int = 0,
    as_bytes: bool = False,
    verbose: bool = False,
) -> bool:
    # Import here so argument parsing errors print cleanly
    try:
        from rvassembler import RvAssembler, RvAssemblerError
    except ImportError:
        print("Error: rvassembler package not found.", file=sys.stderr)
        return False

    words = not as_bytes
    asm = RvAssembler(base_address=base_address)

    try:
        asm.assemble_file(input)
    except RvAssemblerError as e:
        print(f"Error: {e}", file=sys.stderr)
        return False
    except FileNotFoundError:
        print(f"Error: Input file not found: {input!r}", file=sys.stderr)
        return False

    if verbose:
        for w in asm._warnings:
            print(w, file=sys.stderr)

    # TODO: Capture file exceptions
    if elf_output:
        asm.write_elf(elf_output)
    if binary_output:
        asm.write_binary(binary_output, base_address)
    if memb_output:
        asm.write_memb(memb_output, base_address, words)
    if memh_output:
        asm.write_memh(memh_output, base_address, words)
    if hex_output:
        asm.write_ihex(hex_output, base_address)

    return True


if __name__ == "__main__":
    main()
