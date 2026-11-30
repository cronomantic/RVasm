"""
Automatic compression of RV32I instructions into their RV32C forms.

:func:`compress` follows the choices LLVM makes (checked against llvm-mc):
when several compressed forms apply, the same one is picked, and the
commutative operations (add, and, or, xor, beq/bne with x0) are also
compressed with their operands swapped.
"""

from .instructions import C_REGS

# Offset ranges of the PC-relative compressed instructions
RVC_OFFSET_RANGE = {
    'c.j': (-2048, 2046),
    'c.jal': (-2048, 2046),
    'c.beqz': (-256, 254),
    'c.bnez': (-256, 254),
}

# Instructions that may have a compressed form
COMPRESSIBLE = {
    'addi', 'lui', 'slli', 'srli', 'srai', 'andi',
    'add', 'sub', 'xor', 'or', 'and',
    'jal', 'jalr', 'beq', 'bne', 'lw', 'sw', 'ebreak',
}


def _in(value, lo, hi, multiple=1):
    return lo <= value <= hi and value % multiple == 0


def offset_fits(c_mnemonic, offset):
    """True if *offset* is reachable by the PC-relative compressed instruction."""
    lo, hi = RVC_OFFSET_RANGE[c_mnemonic]
    return _in(offset, lo, hi, 2)


def compress(mn, ops):  # noqa: C901
    """
    Return ``(c_mnemonic, operands)`` for the compressed equivalent of the
    real instruction ``mn`` with integer *ops* (in the order the encoders
    use), or None if it has no compressed form.
    """
    if mn == 'addi':
        rd, rs1, imm = ops
        if rd == 0 and rs1 == 0 and imm == 0:
            return 'c.nop', []
        if rd == rs1 and rd != 0 and imm != 0 and _in(imm, -32, 31):
            return 'c.addi', [rd, imm]
        if rd == rs1 == 2 and imm != 0 and _in(imm, -512, 496, 16):
            return 'c.addi16sp', [2, imm]
        if rs1 == 2 and rd in C_REGS and imm != 0 and _in(imm, 4, 1020, 4):
            return 'c.addi4spn', [rd, 2, imm]
        if rs1 == 0 and rd != 0 and _in(imm, -32, 31):
            return 'c.li', [rd, imm]
        if imm == 0 and rd != 0 and rs1 != 0:
            return 'c.mv', [rd, rs1]
        return None

    if mn == 'lui':
        rd, imm = ops
        imm &= 0xFFFFF
        if rd not in (0, 2) and (_in(imm, 1, 31) or _in(imm, 0xFFFE0, 0xFFFFF)):
            return 'c.lui', [rd, imm]
        return None

    if mn == 'slli':
        rd, rs1, sh = ops
        if rd == rs1 != 0 and _in(sh, 1, 31):
            return 'c.slli', [rd, sh]
        return None

    if mn in ('srli', 'srai'):
        rd, rs1, sh = ops
        if rd == rs1 and rd in C_REGS and _in(sh, 1, 31):
            return 'c.' + mn, [rd, sh]
        return None

    if mn == 'andi':
        rd, rs1, imm = ops
        if rd == rs1 and rd in C_REGS and _in(imm, -32, 31):
            return 'c.andi', [rd, imm]
        return None

    if mn == 'add':
        rd, rs1, rs2 = ops
        if rd == 0:
            return None
        if rs1 == 0 and rs2 != 0:
            return 'c.mv', [rd, rs2]
        if rs2 == 0 and rs1 != 0:
            return 'c.mv', [rd, rs1]
        if rd == rs1 and rs2 != 0:
            return 'c.add', [rd, rs2]
        if rd == rs2 and rs1 != 0:
            return 'c.add', [rd, rs1]
        return None

    if mn in ('sub', 'xor', 'or', 'and'):
        rd, rs1, rs2 = ops
        if rd in C_REGS and rd == rs1 and rs2 in C_REGS:
            return 'c.' + mn, [rd, rs2]
        if mn != 'sub' and rd in C_REGS and rd == rs2 and rs1 in C_REGS:
            return 'c.' + mn, [rd, rs1]
        return None

    if mn == 'jal':
        rd, off = ops
        c_mn = {0: 'c.j', 1: 'c.jal'}.get(rd)
        if c_mn and offset_fits(c_mn, off):
            return c_mn, [off]
        return None

    if mn == 'jalr':
        rd, rs1, imm = ops
        if imm == 0 and rs1 != 0 and rd in (0, 1):
            return ('c.jr' if rd == 0 else 'c.jalr'), [rs1]
        return None

    if mn in ('beq', 'bne'):
        rs1, rs2, off = ops
        c_mn = 'c.beqz' if mn == 'beq' else 'c.bnez'
        if rs2 == 0 and rs1 in C_REGS:
            reg = rs1
        elif rs1 == 0 and rs2 in C_REGS:
            reg = rs2
        else:
            return None
        if offset_fits(c_mn, off):
            return c_mn, [reg, off]
        return None

    if mn == 'lw':
        rd, rs1, off = ops
        if rs1 == 2 and rd != 0 and _in(off, 0, 252, 4):
            return 'c.lwsp', [rd, 2, off]
        if rd in C_REGS and rs1 in C_REGS and _in(off, 0, 124, 4):
            return 'c.lw', [rd, rs1, off]
        return None

    if mn == 'sw':
        rs2, rs1, off = ops
        if rs1 == 2 and _in(off, 0, 252, 4):
            return 'c.swsp', [rs2, 2, off]
        if rs2 in C_REGS and rs1 in C_REGS and _in(off, 0, 124, 4):
            return 'c.sw', [rs2, rs1, off]
        return None

    if mn == 'ebreak':
        return 'c.ebreak', []

    return None
