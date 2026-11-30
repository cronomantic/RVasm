#!/usr/bin/env python3
"""
RVasm - RISC-V RV32IMC Assembler

Command line entry point; equivalent to ``python -m rvassembler``.
See ``rvasm.py --help`` for the options.
"""

import sys

from rvassembler.cli import main, assemble  # noqa: F401  (assemble re-exported)

if __name__ == '__main__':
    sys.exit(main())
