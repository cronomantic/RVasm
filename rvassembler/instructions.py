"""
RISC-V RV32IMC instruction encoding tables and functions.

Supports the following extensions:
  I  - Base Integer Instruction Set (32-bit)
  M  - Standard Extension for Integer Multiplication and Division
  C  - Standard Extension for Compressed Instructions (16-bit)
  Zicsr - Control and Status Register Instructions
  Zifencei - Instruction-Fetch Fence
"""

# ---------------------------------------------------------------------------
# Register operand type
# ---------------------------------------------------------------------------

class Reg(int):
    """
    A register operand.

    It behaves exactly like its register number (so the encoders can use it
    as a plain int) but lets the assembler tell ``x5``/``t0`` apart from the
    immediate ``5`` when validating operands.
    """
    __slots__ = ()

    def __repr__(self):
        return f'x{int(self)}'


# ---------------------------------------------------------------------------
# Register name -> register number
# ---------------------------------------------------------------------------

REGISTERS = {
    # ABI names
    'zero': 0,  'ra': 1,   'sp': 2,   'gp': 3,
    'tp': 4,    't0': 5,   't1': 6,   't2': 7,
    's0': 8,    'fp': 8,   's1': 9,   'a0': 10,
    'a1': 11,   'a2': 12,  'a3': 13,  'a4': 14,
    'a5': 15,   'a6': 16,  'a7': 17,  's2': 18,
    's3': 19,   's4': 20,  's5': 21,  's6': 22,
    's7': 23,   's8': 24,  's9': 25,  's10': 26,
    's11': 27,  't3': 28,  't4': 29,  't5': 30,
    't6': 31,
    # Numeric names x0..x31
    **{f'x{i}': i for i in range(32)},
}

# Compressed instructions use a subset of 8 registers: x8..x15 (s0..a5)
C_REGS = {8: 0, 9: 1, 10: 2, 11: 3, 12: 4, 13: 5, 14: 6, 15: 7}

# CSR symbolic names -> address
CSR_NAMES = {
    'ustatus': 0x000, 'uie': 0x004, 'utvec': 0x005,
    'uscratch': 0x040, 'uepc': 0x041, 'ucause': 0x042, 'utval': 0x043, 'uip': 0x044,
    'fflags': 0x001, 'frm': 0x002, 'fcsr': 0x003,
    'cycle': 0xC00, 'time': 0xC01, 'instret': 0xC02,
    'cycleh': 0xC80, 'timeh': 0xC81, 'instreth': 0xC82,
    'sstatus': 0x100, 'sedeleg': 0x102, 'sideleg': 0x103, 'sie': 0x104,
    'stvec': 0x105, 'scounteren': 0x106,
    'sscratch': 0x140, 'sepc': 0x141, 'scause': 0x142, 'stval': 0x143, 'sip': 0x144,
    'satp': 0x180,
    'mvendorid': 0xF11, 'marchid': 0xF12, 'mimpid': 0xF13, 'mhartid': 0xF14,
    'mstatus': 0x300, 'misa': 0x301, 'medeleg': 0x302, 'mideleg': 0x303,
    'mie': 0x304, 'mtvec': 0x305, 'mcounteren': 0x306,
    'mscratch': 0x340, 'mepc': 0x341, 'mcause': 0x342, 'mtval': 0x343, 'mip': 0x344,
    'mcycle': 0xB00, 'minstret': 0xB02,
    'mcycleh': 0xB80, 'minstreth': 0xB82,
    'pmpcfg0': 0x3A0, 'pmpcfg1': 0x3A1, 'pmpcfg2': 0x3A2, 'pmpcfg3': 0x3A3,
    **{f'pmpaddr{i}': 0x3B0 + i for i in range(16)},
    **{f'mhpmcounter{i}': 0xB00 + i for i in range(3, 32)},
    **{f'mhpmevent{i}': 0x320 + i for i in range(3, 32)},
    **{f'hpmcounter{i}': 0xC00 + i for i in range(3, 32)},
}

# ---------------------------------------------------------------------------
# Opcode / funct3 / funct7 tables
# ---------------------------------------------------------------------------

OPCODES = {
    'LOAD':    0b0000011,
    'LOAD_FP': 0b0000111,
    'MISC_MEM':0b0001111,
    'OP_IMM':  0b0010011,
    'AUIPC':   0b0010111,
    'STORE':   0b0100011,
    'STORE_FP':0b0100111,
    'AMO':     0b0101111,
    'OP':      0b0110011,
    'LUI':     0b0110111,
    'BRANCH':  0b1100011,
    'JALR':    0b1100111,
    'JAL':     0b1101111,
    'SYSTEM':  0b1110011,
}

# R-type instruction table: name -> (opcode, funct3, funct7)
R_TYPE = {
    'add':     (OPCODES['OP'], 0b000, 0b0000000),
    'sub':     (OPCODES['OP'], 0b000, 0b0100000),
    'sll':     (OPCODES['OP'], 0b001, 0b0000000),
    'slt':     (OPCODES['OP'], 0b010, 0b0000000),
    'sltu':    (OPCODES['OP'], 0b011, 0b0000000),
    'xor':     (OPCODES['OP'], 0b100, 0b0000000),
    'srl':     (OPCODES['OP'], 0b101, 0b0000000),
    'sra':     (OPCODES['OP'], 0b101, 0b0100000),
    'or':      (OPCODES['OP'], 0b110, 0b0000000),
    'and':     (OPCODES['OP'], 0b111, 0b0000000),
    # M extension
    'mul':     (OPCODES['OP'], 0b000, 0b0000001),
    'mulh':    (OPCODES['OP'], 0b001, 0b0000001),
    'mulhsu':  (OPCODES['OP'], 0b010, 0b0000001),
    'mulhu':   (OPCODES['OP'], 0b011, 0b0000001),
    'div':     (OPCODES['OP'], 0b100, 0b0000001),
    'divu':    (OPCODES['OP'], 0b101, 0b0000001),
    'rem':     (OPCODES['OP'], 0b110, 0b0000001),
    'remu':    (OPCODES['OP'], 0b111, 0b0000001),
}

# I-type instruction table: name -> (opcode, funct3)
I_TYPE = {
    'addi':   (OPCODES['OP_IMM'], 0b000),
    'slti':   (OPCODES['OP_IMM'], 0b010),
    'sltiu':  (OPCODES['OP_IMM'], 0b011),
    'xori':   (OPCODES['OP_IMM'], 0b100),
    'ori':    (OPCODES['OP_IMM'], 0b110),
    'andi':   (OPCODES['OP_IMM'], 0b111),
    'lb':     (OPCODES['LOAD'], 0b000),
    'lh':     (OPCODES['LOAD'], 0b001),
    'lw':     (OPCODES['LOAD'], 0b010),
    'lbu':    (OPCODES['LOAD'], 0b100),
    'lhu':    (OPCODES['LOAD'], 0b101),
    'jalr':   (OPCODES['JALR'], 0b000),
}

# S-type instruction table: name -> (opcode, funct3)
S_TYPE = {
    'sb': (OPCODES['STORE'], 0b000),
    'sh': (OPCODES['STORE'], 0b001),
    'sw': (OPCODES['STORE'], 0b010),
}

# B-type instruction table: name -> (opcode, funct3)
B_TYPE = {
    'beq':  (OPCODES['BRANCH'], 0b000),
    'bne':  (OPCODES['BRANCH'], 0b001),
    'blt':  (OPCODES['BRANCH'], 0b100),
    'bge':  (OPCODES['BRANCH'], 0b101),
    'bltu': (OPCODES['BRANCH'], 0b110),
    'bgeu': (OPCODES['BRANCH'], 0b111),
}

# U-type instruction table: name -> opcode
U_TYPE = {
    'lui':   OPCODES['LUI'],
    'auipc': OPCODES['AUIPC'],
}

# Shift immediate instructions (special I-type with shamt)
SHIFT_IMM = {
    'slli': (OPCODES['OP_IMM'], 0b001, 0b0000000),
    'srli': (OPCODES['OP_IMM'], 0b101, 0b0000000),
    'srai': (OPCODES['OP_IMM'], 0b101, 0b0100000),
}

# FENCE instruction (special MISC_MEM)
# SYSTEM instructions
SYSTEM_INST = {
    'ecall':  (0b000000000000, 0b000),
    'ebreak': (0b000000000001, 0b000),
    'mret':   (0b001100000010, 0b000),
    'sret':   (0b000100000010, 0b000),
    'uret':   (0b000000000010, 0b000),
    'wfi':    (0b000100000101, 0b000),
}

# CSR instructions
CSR_TYPE = {
    'csrrw':  (OPCODES['SYSTEM'], 0b001),
    'csrrs':  (OPCODES['SYSTEM'], 0b010),
    'csrrc':  (OPCODES['SYSTEM'], 0b011),
    'csrrwi': (OPCODES['SYSTEM'], 0b101),
    'csrrsi': (OPCODES['SYSTEM'], 0b110),
    'csrrci': (OPCODES['SYSTEM'], 0b111),
}

# ---------------------------------------------------------------------------
# Instruction encoding helpers
# ---------------------------------------------------------------------------

def sign_extend(value, bits):
    """Sign-extend value from 'bits' to Python int."""
    sign_bit = 1 << (bits - 1)
    return (value & (sign_bit - 1)) - (value & sign_bit)


def check_imm(value, bits, signed=True, name='immediate'):
    """Check that an immediate fits in the given number of bits."""
    if signed:
        lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    else:
        lo, hi = 0, (1 << bits) - 1
    if not (lo <= value <= hi):
        raise ValueError(
            f'{name} value {value} out of range [{lo}, {hi}] for {bits}-bit field'
        )
    return value & ((1 << bits) - 1)


def encode_r(opcode, funct3, funct7, rd, rs1, rs2):
    """Encode an R-type instruction."""
    return (
        (funct7 & 0x7F) << 25 |
        (rs2    & 0x1F) << 20 |
        (rs1    & 0x1F) << 15 |
        (funct3 & 0x07) << 12 |
        (rd     & 0x1F) <<  7 |
        (opcode & 0x7F)
    )


def encode_i(opcode, funct3, rd, rs1, imm):
    """Encode an I-type instruction (imm is the raw 12-bit signed value)."""
    imm12 = imm & 0xFFF
    return (
        (imm12  & 0xFFF) << 20 |
        (rs1    & 0x1F)  << 15 |
        (funct3 & 0x07)  << 12 |
        (rd     & 0x1F)  <<  7 |
        (opcode & 0x7F)
    )


def encode_s(opcode, funct3, rs1, rs2, imm):
    """Encode an S-type instruction."""
    imm12 = imm & 0xFFF
    imm_hi = (imm12 >> 5) & 0x7F
    imm_lo = imm12 & 0x1F
    return (
        (imm_hi & 0x7F) << 25 |
        (rs2    & 0x1F) << 20 |
        (rs1    & 0x1F) << 15 |
        (funct3 & 0x07) << 12 |
        (imm_lo & 0x1F) <<  7 |
        (opcode & 0x7F)
    )


def encode_b(opcode, funct3, rs1, rs2, imm):
    """Encode a B-type instruction (imm is a signed byte offset, must be even)."""
    imm13 = imm & 0x1FFF
    inst = (
        (((imm13 >> 12) & 1))  << 31 |
        (((imm13 >> 5)  & 0x3F)) << 25 |
        (rs2    & 0x1F)          << 20 |
        (rs1    & 0x1F)          << 15 |
        (funct3 & 0x07)          << 12 |
        (((imm13 >> 1)  & 0xF))  <<  8 |
        (((imm13 >> 11) & 1))    <<  7 |
        (opcode & 0x7F)
    )
    return inst


def encode_u(opcode, rd, imm):
    """Encode a U-type instruction.

    *imm* is the 20-bit immediate value as written in GAS assembly
    (e.g. ``lui a0, 0x12345`` passes imm=0x12345, which is placed in
    bits [31:12] of the encoded instruction).
    """
    imm20 = imm & 0xFFFFF
    return (
        (imm20  & 0xFFFFF) << 12 |
        (rd     & 0x1F)    <<  7 |
        (opcode & 0x7F)
    )


def encode_j(opcode, rd, imm):
    """Encode a J-type instruction (imm is signed byte offset, must be even)."""
    imm21 = imm & 0x1FFFFF
    inst = (
        (((imm21 >> 20) & 1))   << 31 |
        (((imm21 >> 1)  & 0x3FF)) << 21 |
        (((imm21 >> 11) & 1))   << 20 |
        (((imm21 >> 12) & 0xFF)) << 12 |
        (rd     & 0x1F)          <<  7 |
        (opcode & 0x7F)
    )
    return inst


# ---------------------------------------------------------------------------
# Main encode_instruction function
# ---------------------------------------------------------------------------

def encode_instruction(mnemonic, operands):
    """
    Encode a single RV32IMC instruction.

    :param mnemonic: lowercase instruction name (e.g. 'add', 'lw', 'beq')
    :param operands: list of operand values (register numbers or immediates)
    :returns: integer (32-bit for standard, 16-bit for compressed)
    :raises: ValueError / KeyError on error
    """
    mn = mnemonic.lower()

    # --- R-type ---
    if mn in R_TYPE:
        opcode, funct3, funct7 = R_TYPE[mn]
        rd, rs1, rs2 = operands
        return encode_r(opcode, funct3, funct7, rd, rs1, rs2)

    # --- Standard I-type ---
    if mn in I_TYPE:
        opcode, funct3 = I_TYPE[mn]
        rd, rs1, imm = operands
        check_imm(imm, 12, signed=True, name=mn)
        return encode_i(opcode, funct3, rd, rs1, imm)

    # --- Shift immediate ---
    if mn in SHIFT_IMM:
        opcode, funct3, funct7 = SHIFT_IMM[mn]
        rd, rs1, shamt = operands
        check_imm(shamt, 5, signed=False, name=mn)
        return encode_i(opcode, funct3, rd, rs1, (funct7 << 5) | (shamt & 0x1F))

    # --- S-type ---
    # Operand order follows the assembly syntax ``sw rs2, imm(rs1)``.
    if mn in S_TYPE:
        opcode, funct3 = S_TYPE[mn]
        rs2, rs1, imm = operands
        check_imm(imm, 12, signed=True, name=mn)
        return encode_s(opcode, funct3, rs1, rs2, imm)

    # --- B-type ---
    if mn in B_TYPE:
        opcode, funct3 = B_TYPE[mn]
        rs1, rs2, imm = operands
        check_imm(imm, 13, signed=True, name=mn)
        if imm & 1:
            raise ValueError(f'{mn}: branch offset must be even (got {imm})')
        return encode_b(opcode, funct3, rs1, rs2, imm)

    # --- U-type ---
    if mn in U_TYPE:
        opcode = U_TYPE[mn]
        rd, imm = operands
        # 20-bit immediate (as written in GAS: ``lui a0, 0x12345``).
        # Negative values down to -2**19 are accepted as their 20-bit
        # two's complement.
        if not (-(1 << 19) <= imm <= 0xFFFFF):
            raise ValueError(
                f'{mn} value {imm} out of range [{-(1 << 19)}, {0xFFFFF}] for 20-bit field'
            )
        return encode_u(opcode, rd, imm)

    # --- JAL ---
    if mn == 'jal':
        rd, imm = operands
        check_imm(imm, 21, signed=True, name='jal')
        if imm & 1:
            raise ValueError(f'jal: jump offset must be even (got {imm})')
        return encode_j(OPCODES['JAL'], rd, imm)

    # --- JALR (already in I_TYPE) ---

    # --- FENCE ---
    if mn == 'fence':
        pred, succ = operands  # 4-bit fields each
        check_imm(pred, 4, signed=False, name='fence predecessor')
        check_imm(succ, 4, signed=False, name='fence successor')
        return encode_i(OPCODES['MISC_MEM'], 0b000, 0, 0, ((pred & 0xF) << 4) | (succ & 0xF))

    if mn == 'fence.i':
        return encode_i(OPCODES['MISC_MEM'], 0b001, 0, 0, 0)

    # --- ECALL / EBREAK / MRET / SRET / WFI ---
    if mn in SYSTEM_INST:
        imm12, funct3 = SYSTEM_INST[mn]
        return encode_i(OPCODES['SYSTEM'], funct3, 0, 0, imm12)

    # --- CSR instructions ---
    if mn in CSR_TYPE:
        opcode, funct3 = CSR_TYPE[mn]
        rd, csr, rs1_uimm = operands
        check_imm(csr, 12, signed=False, name=f'{mn} CSR number')
        if funct3 & 0b100:   # csrr*i: 5-bit unsigned immediate
            check_imm(rs1_uimm, 5, signed=False, name=mn)
        return encode_i(opcode, funct3, rd, rs1_uimm, csr)

    raise ValueError(f'Unknown instruction: {mnemonic}')


# ---------------------------------------------------------------------------
# Compressed (RV32C) instruction encoding
# ---------------------------------------------------------------------------

def _c_reg(reg):
    """Map full register number to 3-bit compressed register index."""
    if reg not in C_REGS:
        raise ValueError(f'Register x{reg} cannot be used in compressed instruction (need x8-x15)')
    return C_REGS[reg]


def _scatter(value, mapping):
    """
    Place bits of *value* into an instruction word.

    *mapping* is a sequence of (source_bit, dest_bit) pairs, so the
    tables below can be read directly against the RISC-V spec diagrams.
    """
    out = 0
    for src, dst in mapping:
        out |= ((value >> src) & 1) << dst
    return out


def _c_check(name, value, lo, hi, multiple=1, nonzero=False):
    """Range / alignment check for compressed immediates."""
    if not (lo <= value <= hi) or value % multiple or (nonzero and value == 0):
        constraints = []
        if nonzero:
            constraints.append('non-zero')
        if multiple > 1:
            constraints.append(f'a multiple of {multiple}')
        extra = f' ({", ".join(constraints)})' if constraints else ''
        raise ValueError(
            f'{name}: immediate {value} must be in range [{lo}, {hi}]{extra}'
        )
    return value


def _c_nonzero_reg(name, reg, what='rd'):
    if reg == 0:
        raise ValueError(f'{name}: {what} cannot be x0')


# Bit placement tables (source immediate bit -> instruction bit)
_CJ_OFFSET = [(11, 12), (4, 11), (9, 10), (8, 9), (10, 8), (6, 7),
              (7, 6), (3, 5), (2, 4), (1, 3), (5, 2)]                 # offset[11|4|9:8|10|6|7|3:1|5]
_CB_OFFSET = [(8, 12), (4, 11), (3, 10), (7, 6), (6, 5),
              (2, 4), (1, 3), (5, 2)]                                 # offset[8|4:3] .. offset[7:6|2:1|5]
_CL_UIMM   = [(5, 12), (4, 11), (3, 10), (2, 6), (6, 5)]              # uimm[5:3] .. uimm[2|6]
_CI_IMM6   = [(5, 12), (4, 6), (3, 5), (2, 4), (1, 3), (0, 2)]        # imm[5] .. imm[4:0]
_CLWSP     = [(5, 12), (4, 6), (3, 5), (2, 4), (7, 3), (6, 2)]        # uimm[5] .. uimm[4:2|7:6]
_CSWSP     = [(5, 12), (4, 11), (3, 10), (2, 9), (7, 8), (6, 7)]      # uimm[5:2|7:6]
_CIW_UIMM  = [(5, 12), (4, 11), (9, 10), (8, 9), (7, 8), (6, 7),
              (2, 6), (3, 5)]                                         # nzuimm[5:4|9:6|2|3]
_C16SP     = [(9, 12), (4, 6), (6, 5), (8, 4), (7, 3), (5, 2)]        # nzimm[9] .. nzimm[4|6|8:7|5]

_CA_FUNCT = {'c.sub': 0b00, 'c.xor': 0b01, 'c.or': 0b10, 'c.and': 0b11}


def encode_compressed(mnemonic, operands):  # noqa: C901
    """
    Encode a 16-bit RV32C compressed instruction.

    Operand order follows the assembly syntax, with memory operands
    ``off(base)`` already split into ``base, off``:

      c.lw   rd', rs1', uimm        c.sw   rs2', rs1', uimm
      c.lwsp rd,  sp,   uimm        c.swsp rs2,  sp,   uimm
      c.addi4spn rd', sp, nzuimm    c.addi16sp sp, nzimm

    Returns a 16-bit integer or raises ValueError.
    """
    mn = mnemonic.lower()

    # --- CR format ---
    if mn == 'c.mv':
        rd, rs2 = operands
        _c_nonzero_reg(mn, rd)
        _c_nonzero_reg(mn, rs2, 'rs2')       # rs2 = x0 would encode c.jr
        return 0x8002 | (rd << 7) | (rs2 << 2)

    if mn == 'c.add':
        rd, rs2 = operands
        _c_nonzero_reg(mn, rd)
        _c_nonzero_reg(mn, rs2, 'rs2')       # rs2 = x0 would encode c.jalr
        return 0x9002 | (rd << 7) | (rs2 << 2)

    if mn == 'c.jr':
        rs1, = operands
        _c_nonzero_reg(mn, rs1, 'rs1')
        return 0x8002 | (rs1 << 7)

    if mn == 'c.jalr':
        rs1, = operands
        _c_nonzero_reg(mn, rs1, 'rs1')
        return 0x9002 | (rs1 << 7)

    if mn == 'c.ebreak':
        return 0x9002

    # --- CI format ---
    if mn == 'c.nop':
        return 0x0001

    if mn == 'c.addi':
        rd, imm = operands
        _c_nonzero_reg(mn, rd)
        _c_check(mn, imm, -32, 31, nonzero=True)
        return 0x0001 | (rd << 7) | _scatter(imm, _CI_IMM6)

    if mn == 'c.li':
        rd, imm = operands
        _c_check(mn, imm, -32, 31)
        return 0x4001 | (rd << 7) | _scatter(imm, _CI_IMM6)

    if mn == 'c.lui':
        # Immediate is the 20-bit value as for ``lui`` (1..31 or 0xFFFE0..0xFFFFF)
        rd, imm = operands
        if rd in (0, 2):
            raise ValueError('c.lui: rd cannot be x0 or x2')
        if -32 <= imm < 0:
            imm &= 0xFFFFF
        if not (1 <= imm <= 31 or 0xFFFE0 <= imm <= 0xFFFFF):
            raise ValueError(
                f'c.lui: immediate {imm:#x} must be in range [1, 31] or [0xfffe0, 0xfffff]')
        return 0x6001 | (rd << 7) | _scatter(imm, _CI_IMM6)

    if mn == 'c.addi16sp':
        rd, imm = operands
        if rd != 2:
            raise ValueError('c.addi16sp: destination must be sp')
        _c_check(mn, imm, -512, 496, multiple=16, nonzero=True)
        return 0x6101 | _scatter(imm, _C16SP)

    if mn == 'c.slli':
        rd, shamt = operands
        _c_nonzero_reg(mn, rd)
        _c_check(mn, shamt, 1, 31)
        return 0x0002 | (rd << 7) | _scatter(shamt, _CI_IMM6)

    if mn == 'c.lwsp':
        rd, base, imm = operands
        _c_nonzero_reg(mn, rd)
        if base != 2:
            raise ValueError('c.lwsp: base register must be sp')
        _c_check(mn, imm, 0, 252, multiple=4)
        return 0x4002 | (rd << 7) | _scatter(imm, _CLWSP)

    # --- CSS format ---
    if mn == 'c.swsp':
        rs2, base, imm = operands
        if base != 2:
            raise ValueError('c.swsp: base register must be sp')
        _c_check(mn, imm, 0, 252, multiple=4)
        return 0xC002 | (rs2 << 2) | _scatter(imm, _CSWSP)

    # --- CIW format ---
    if mn == 'c.addi4spn':
        rd, base, imm = operands
        if base != 2:
            raise ValueError('c.addi4spn: source register must be sp')
        _c_check(mn, imm, 4, 1020, multiple=4, nonzero=True)
        return 0x0000 | (_c_reg(rd) << 2) | _scatter(imm, _CIW_UIMM)

    # --- CL / CS format ---
    if mn == 'c.lw':
        rd, rs1, imm = operands
        _c_check(mn, imm, 0, 124, multiple=4)
        return 0x4000 | (_c_reg(rs1) << 7) | (_c_reg(rd) << 2) | _scatter(imm, _CL_UIMM)

    if mn == 'c.sw':
        rs2, rs1, imm = operands
        _c_check(mn, imm, 0, 124, multiple=4)
        return 0xC000 | (_c_reg(rs1) << 7) | (_c_reg(rs2) << 2) | _scatter(imm, _CL_UIMM)

    # --- CA format ---
    if mn in _CA_FUNCT:
        rd, rs2 = operands
        return (0x8C01 | (_c_reg(rd) << 7) | (_CA_FUNCT[mn] << 5) | (_c_reg(rs2) << 2))

    # --- CB format ---
    if mn in ('c.srli', 'c.srai'):
        rd, shamt = operands
        _c_check(mn, shamt, 1, 31)
        funct2 = 0b00 if mn == 'c.srli' else 0b01
        return 0x8001 | (funct2 << 10) | (_c_reg(rd) << 7) | _scatter(shamt, _CI_IMM6)

    if mn == 'c.andi':
        rd, imm = operands
        _c_check(mn, imm, -32, 31)
        return 0x8801 | (_c_reg(rd) << 7) | _scatter(imm, _CI_IMM6)

    if mn in ('c.beqz', 'c.bnez'):
        rs1, offset = operands
        _c_check(mn, offset, -256, 254, multiple=2)
        base = 0xC001 if mn == 'c.beqz' else 0xE001
        return base | (_c_reg(rs1) << 7) | _scatter(offset, _CB_OFFSET)

    # --- CJ format ---
    if mn in ('c.j', 'c.jal'):
        offset, = operands
        _c_check(mn, offset, -2048, 2046, multiple=2)
        base = 0xA001 if mn == 'c.j' else 0x2001
        return base | _scatter(offset, _CJ_OFFSET)

    raise ValueError(f'Unknown compressed instruction: {mnemonic}')

# ---------------------------------------------------------------------------
# Operand signatures
# ---------------------------------------------------------------------------
#
# Each entry lists the accepted operand shapes for a mnemonic, one letter
# per comma-separated operand:
#   r  register
#   i  immediate, symbol or CSR (anything that is not a register)
#   m  memory operand  ``offset(reg)`` / ``(reg)``
#
# The assembler validates the source operands against these before
# encoding, so e.g. ``addi a0, a1, t0`` or ``add a0, a1, 5`` are rejected.

_LOADS = ('lb', 'lh', 'lw', 'lbu', 'lhu')

INSTRUCTION_SIGNATURES = {
    **{mn: ('rrr',) for mn in R_TYPE},
    **{mn: ('rri',) for mn in I_TYPE if mn not in _LOADS and mn != 'jalr'},
    **{mn: ('rm',) for mn in _LOADS},
    'jalr': ('rri', 'rm', 'rr', 'r'),
    **{mn: ('rri',) for mn in SHIFT_IMM},
    **{mn: ('rm',) for mn in S_TYPE},
    **{mn: ('rri',) for mn in B_TYPE},
    **{mn: ('ri',) for mn in U_TYPE},
    'jal': ('ri', 'i'),
    'fence': ('', 'ii'),
    'fence.i': ('',),
    **{mn: ('',) for mn in SYSTEM_INST},
    'csrrw': ('rir',), 'csrrs': ('rir',), 'csrrc': ('rir',),
    'csrrwi': ('rii',), 'csrrsi': ('rii',), 'csrrci': ('rii',),
    # RV32C
    'c.nop': ('',), 'c.ebreak': ('',),
    'c.addi': ('ri',), 'c.li': ('ri',), 'c.lui': ('ri',),
    'c.slli': ('ri',), 'c.srli': ('ri',), 'c.srai': ('ri',), 'c.andi': ('ri',),
    'c.addi16sp': ('ri', 'i'),
    'c.addi4spn': ('rri', 'ri'),
    'c.lwsp': ('rm', 'ri'), 'c.swsp': ('rm', 'ri'),
    'c.lw': ('rm',), 'c.sw': ('rm',),
    'c.jr': ('r',), 'c.jalr': ('r',),
    'c.mv': ('rr',), 'c.add': ('rr',),
    'c.sub': ('rr',), 'c.xor': ('rr',), 'c.or': ('rr',), 'c.and': ('rr',),
    'c.beqz': ('ri',), 'c.bnez': ('ri',),
    'c.j': ('i',), 'c.jal': ('i',),
}

# Mnemonics whose label operand is PC-relative
PC_RELATIVE = set(B_TYPE) | {'jal', 'c.j', 'c.jal', 'c.beqz', 'c.bnez'}


# ---------------------------------------------------------------------------
# FENCE operand encoding
# ---------------------------------------------------------------------------

FENCE_BITS = {'i': 8, 'o': 4, 'r': 2, 'w': 1}


def parse_fence_operand(s):
    """Parse a fence operand string like 'iorw' into a 4-bit integer."""
    if s.lower() == 'iorw':
        return 0xF
    result = 0
    for ch in s.lower():
        if ch not in FENCE_BITS:
            raise ValueError(f'Invalid fence operand character: {ch!r}')
        result |= FENCE_BITS[ch]
    return result
