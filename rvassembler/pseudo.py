"""
RISC-V pseudo-instruction expansion.

Each pseudo-instruction expands into one or more real instructions,
represented as (mnemonic, [operand, ...]) tuples.  Operands may be
integer register numbers, immediate values, or symbolic strings (for
labels / relocations that need a second-pass fix-up).
"""

# hi20(x) = upper 20 bits adjusted for sign of low12 (GAS convention: 20-bit value)
def _hi20(x):
    x = x & 0xFFFFFFFF
    lo12 = x & 0xFFF
    hi = (x >> 12) & 0xFFFFF
    if lo12 >= 0x800:           # lo12 is negative when sign-extended
        hi = (hi + 1) & 0xFFFFF
    return hi  # 20-bit value (bits 31:12 of the final word)


def _lo12(x):
    lo = x & 0xFFF
    if lo >= 0x800:
        return lo - 0x1000      # sign-extend
    return lo


def expand_pseudo(mnemonic, operands, pc=0, resolve=None):
    """
    Expand a pseudo-instruction into a list of (mnemonic, operands) pairs.

    :param mnemonic:  lowercase pseudo-instruction name
    :param operands:  list of operand values (reg numbers or ints).
                      Labels that have not yet been resolved will be
                      passed as strings; callers should handle that.
    :param pc:        current program counter (for PC-relative pseudos)
    :param resolve:   callable(label) -> address | None  (symbol resolver)
    :returns:         list of (mnemonic_str, [operands...]) tuples, where
                      some operands may still be strings (unresolved labels)
    """
    mn = mnemonic.lower()

    # ------------------------------------------------------------------
    # NOP
    # ------------------------------------------------------------------
    if mn == 'nop':
        return [('addi', [0, 0, 0])]   # addi x0, x0, 0

    # ------------------------------------------------------------------
    # MV rd, rs  ->  addi rd, rs, 0
    # ------------------------------------------------------------------
    if mn == 'mv':
        rd, rs = operands
        return [('addi', [rd, rs, 0])]

    # ------------------------------------------------------------------
    # NOT rd, rs  ->  xori rd, rs, -1
    # ------------------------------------------------------------------
    if mn == 'not':
        rd, rs = operands
        return [('xori', [rd, rs, -1])]

    # ------------------------------------------------------------------
    # NEG rd, rs  ->  sub rd, x0, rs
    # ------------------------------------------------------------------
    if mn == 'neg':
        rd, rs = operands
        return [('sub', [rd, 0, rs])]

    # ------------------------------------------------------------------
    # SEQZ rd, rs  ->  sltiu rd, rs, 1
    # ------------------------------------------------------------------
    if mn == 'seqz':
        rd, rs = operands
        return [('sltiu', [rd, rs, 1])]

    # ------------------------------------------------------------------
    # SNEZ rd, rs  ->  sltu rd, x0, rs
    # ------------------------------------------------------------------
    if mn == 'snez':
        rd, rs = operands
        return [('sltu', [rd, 0, rs])]

    # ------------------------------------------------------------------
    # SLTZ rd, rs  ->  slt rd, rs, x0
    # ------------------------------------------------------------------
    if mn == 'sltz':
        rd, rs = operands
        return [('slt', [rd, rs, 0])]

    # ------------------------------------------------------------------
    # SGTZ rd, rs  ->  slt rd, x0, rs
    # ------------------------------------------------------------------
    if mn == 'sgtz':
        rd, rs = operands
        return [('slt', [rd, 0, rs])]

    # ------------------------------------------------------------------
    # Branch pseudo-instructions
    # ------------------------------------------------------------------
    if mn == 'beqz':
        rs, offset = operands
        return [('beq', [rs, 0, offset])]

    if mn == 'bnez':
        rs, offset = operands
        return [('bne', [rs, 0, offset])]

    if mn == 'blez':
        rs, offset = operands
        return [('bge', [0, rs, offset])]

    if mn == 'bgez':
        rs, offset = operands
        return [('bge', [rs, 0, offset])]

    if mn == 'bltz':
        rs, offset = operands
        return [('blt', [rs, 0, offset])]

    if mn == 'bgtz':
        rs, offset = operands
        return [('blt', [0, rs, offset])]

    if mn == 'bgt':
        rs, rt, offset = operands
        return [('blt', [rt, rs, offset])]

    if mn == 'ble':
        rs, rt, offset = operands
        return [('bge', [rt, rs, offset])]

    if mn == 'bgtu':
        rs, rt, offset = operands
        return [('bltu', [rt, rs, offset])]

    if mn == 'bleu':
        rs, rt, offset = operands
        return [('bgeu', [rt, rs, offset])]

    # ------------------------------------------------------------------
    # J offset  ->  jal x0, offset
    # ------------------------------------------------------------------
    if mn == 'j':
        offset, = operands
        return [('jal', [0, offset])]

    # ------------------------------------------------------------------
    # JR rs  ->  jalr x0, 0(rs)
    # ------------------------------------------------------------------
    if mn == 'jr':
        rs, = operands
        return [('jalr', [0, rs, 0])]

    # ------------------------------------------------------------------
    # RET  ->  jalr x0, 0(x1)
    # ------------------------------------------------------------------
    if mn == 'ret':
        return [('jalr', [0, 1, 0])]

    # ------------------------------------------------------------------
    # LI rd, imm
    # If imm fits in 12 bits: addi rd, x0, imm
    # Else:  lui rd, hi20(imm) ; addi rd, rd, lo12(imm)
    # ------------------------------------------------------------------
    if mn == 'li':
        rd, imm = operands
        if isinstance(imm, str):
            # Symbol - defer; will be resolved as a single addi with relocation
            return [('addi', [rd, 0, imm])]
        imm = int(imm)
        if -2048 <= imm <= 2047:
            return [('addi', [rd, 0, imm])]
        else:
            hi = _hi20(imm)
            lo = _lo12(imm)
            result = [('lui', [rd, hi])]
            if lo != 0:
                result.append(('addi', [rd, rd, lo]))
            return result

    # ------------------------------------------------------------------
    # LA rd, symbol
    # auipc rd, %pcrel_hi(symbol) ; addi rd, rd, %pcrel_lo(symbol)
    # ------------------------------------------------------------------
    if mn == 'la':
        rd, sym = operands
        if isinstance(sym, str) and resolve:
            addr = resolve(sym)
            if addr is not None:
                offset = addr - pc
                hi = _hi20(offset)
                lo = _lo12(offset)
                return [
                    ('auipc', [rd, hi]),
                    ('addi',  [rd, rd, lo]),
                ]
        # Unresolved - keep as symbolic
        return [
            ('auipc', [rd, ('pcrel_hi', sym)]),
            ('addi',  [rd, rd, ('pcrel_lo', sym)]),
        ]

    # ------------------------------------------------------------------
    # CALL symbol  ->  auipc x1, hi ; jalr x1, lo(x1)
    # ------------------------------------------------------------------
    if mn == 'call':
        sym, = operands
        if isinstance(sym, str) and resolve:
            addr = resolve(sym)
            if addr is not None:
                offset = addr - pc
                hi = _hi20(offset)
                lo = _lo12(offset)
                return [
                    ('auipc', [1, hi]),
                    ('jalr',  [1, 1, lo]),
                ]
        return [
            ('auipc', [1, ('pcrel_hi', sym)]),
            ('jalr',  [1, 1, ('pcrel_lo', sym)]),
        ]

    # ------------------------------------------------------------------
    # TAIL symbol  ->  auipc x6, hi ; jalr x0, lo(x6)
    # ------------------------------------------------------------------
    if mn == 'tail':
        sym, = operands
        if isinstance(sym, str) and resolve:
            addr = resolve(sym)
            if addr is not None:
                offset = addr - pc
                hi = _hi20(offset)
                lo = _lo12(offset)
                return [
                    ('auipc', [6, hi]),
                    ('jalr',  [0, 6, lo]),
                ]
        return [
            ('auipc', [6, ('pcrel_hi', sym)]),
            ('jalr',  [0, 6, ('pcrel_lo', sym)]),
        ]

    # ------------------------------------------------------------------
    # CSR pseudo-instructions
    # ------------------------------------------------------------------
    if mn == 'csrr':   # csrr rd, csr  ->  csrrs rd, csr, x0
        rd, csr = operands
        return [('csrrs', [rd, csr, 0])]

    if mn == 'csrw':   # csrw csr, rs  ->  csrrw x0, csr, rs
        csr, rs = operands
        return [('csrrw', [0, csr, rs])]

    if mn == 'csrs':   # csrs csr, rs  ->  csrrs x0, csr, rs
        csr, rs = operands
        return [('csrrs', [0, csr, rs])]

    if mn == 'csrc':   # csrc csr, rs  ->  csrrc x0, csr, rs
        csr, rs = operands
        return [('csrrc', [0, csr, rs])]

    if mn == 'csrwi':  # csrwi csr, uimm  ->  csrrwi x0, csr, uimm
        csr, uimm = operands
        return [('csrrwi', [0, csr, uimm])]

    if mn == 'csrsi':  # csrsi csr, uimm  ->  csrrsi x0, csr, uimm
        csr, uimm = operands
        return [('csrrsi', [0, csr, uimm])]

    if mn == 'csrci':  # csrci csr, uimm  ->  csrrci x0, csr, uimm
        csr, uimm = operands
        return [('csrrci', [0, csr, uimm])]

    # ------------------------------------------------------------------
    # Performance counters
    # ------------------------------------------------------------------
    if mn == 'rdcycle':
        rd, = operands
        return [('csrrs', [rd, 0xC00, 0])]    # cycle CSR

    if mn == 'rdcycleh':
        rd, = operands
        return [('csrrs', [rd, 0xC80, 0])]

    if mn == 'rdtime':
        rd, = operands
        return [('csrrs', [rd, 0xC01, 0])]    # time CSR

    if mn == 'rdtimeh':
        rd, = operands
        return [('csrrs', [rd, 0xC81, 0])]

    if mn == 'rdinstret':
        rd, = operands
        return [('csrrs', [rd, 0xC02, 0])]

    if mn == 'rdinstreth':
        rd, = operands
        return [('csrrs', [rd, 0xC82, 0])]

    raise ValueError(f'Unknown pseudo-instruction: {mnemonic}')


def is_pseudo(mnemonic):
    """Return True if mnemonic is a pseudo-instruction."""
    PSEUDO_SET = {
        'nop', 'mv', 'not', 'neg', 'negw',
        'seqz', 'snez', 'sltz', 'sgtz',
        'beqz', 'bnez', 'blez', 'bgez', 'bltz', 'bgtz',
        'bgt', 'ble', 'bgtu', 'bleu',
        'j', 'jr', 'ret', 'call', 'tail', 'li', 'la',
        'csrr', 'csrw', 'csrs', 'csrc', 'csrwi', 'csrsi', 'csrci',
        'rdcycle', 'rdcycleh', 'rdtime', 'rdtimeh', 'rdinstret', 'rdinstreth',
    }
    return mnemonic.lower() in PSEUDO_SET


def pseudo_size(mnemonic, operands, resolve=None, pc=0):
    """
    Return the number of bytes a pseudo-instruction will occupy.
    Used in pass 1 to advance the PC correctly.
    """
    mn = mnemonic.lower()

    # Two-instruction pseudos (8 bytes)
    two_inst = {'li', 'la', 'call', 'tail'}
    if mn in two_inst:
        if mn == 'li':
            rd, imm = operands
            if isinstance(imm, int) and -2048 <= imm <= 2047:
                return 4   # fits in single addi
            return 8       # lui + addi
        return 8           # conservatively 8 bytes

    # Single-instruction pseudos (4 bytes)
    return 4
