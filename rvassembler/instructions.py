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
    if mn in S_TYPE:
        opcode, funct3 = S_TYPE[mn]
        rs1, rs2, imm = operands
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
        # imm may be passed as full 32-bit value (upper 20 bits matter)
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


def encode_compressed(mnemonic, operands):
    """
    Encode a 16-bit RV32C compressed instruction.
    Returns a 16-bit integer or raises ValueError.
    """
    mn = mnemonic.lower()

    # --- CR format ---
    if mn == 'c.mv':
        rd, rs2 = operands
        if rd == 0:
            raise ValueError('c.mv: rd cannot be x0')
        return 0b1000_0000_0000_0010 | ((rd & 0x1F) << 7) | ((rs2 & 0x1F) << 2)

    if mn == 'c.add':
        rd, rs2 = operands
        if rd == 0 or rs2 == 0:
            raise ValueError('c.add: registers cannot be x0')
        return 0b1001_0000_0000_0010 | ((rd & 0x1F) << 7) | ((rs2 & 0x1F) << 2)

    if mn == 'c.jr':
        rs1, = operands
        if rs1 == 0:
            raise ValueError('c.jr: rs1 cannot be x0')
        return 0b1000_0000_0000_0010 | ((rs1 & 0x1F) << 7)

    if mn == 'c.jalr':
        rs1, = operands
        if rs1 == 0:
            raise ValueError('c.jalr: rs1 cannot be x0')
        return 0b1001_0000_0000_0010 | ((rs1 & 0x1F) << 7)

    if mn == 'c.ebreak':
        return 0b1001_0000_0000_0010

    # --- CI format ---
    if mn == 'c.nop':
        return 0b0000_0000_0000_0001

    if mn == 'c.addi':
        rd, imm = operands
        if rd == 0:
            raise ValueError('c.addi: rd cannot be x0')
        nzimm = imm & 0x3F
        return (0b0000_0000_0000_0001 |
                ((rd & 0x1F) << 7) |
                (((nzimm >> 5) & 1) << 12) |
                ((nzimm & 0x1F) << 2))

    if mn == 'c.addi16sp':
        imm, = operands  # multiple of 16
        nzimm = (imm >> 4) & 0x3F  # 6 bits encoding imm[9|4|6|8:7|5]
        nzimm_enc = (
            (((imm >> 9) & 1) << 5) |
            (((imm >> 4) & 1) << 4) |
            (((imm >> 6) & 1) << 3) |
            (((imm >> 7) & 3) << 1) |
            (((imm >> 5) & 1) << 0)
        )
        return (0b0110_0000_0000_0001 |
                (((imm >> 9) & 1) << 12) |
                (nzimm_enc << 2))

    if mn == 'c.li':
        rd, imm = operands
        nzimm = imm & 0x3F
        return (0b0100_0000_0000_0001 |
                ((rd & 0x1F) << 7) |
                (((nzimm >> 5) & 1) << 12) |
                ((nzimm & 0x1F) << 2))

    if mn == 'c.lui':
        rd, imm = operands
        if rd == 0 or rd == 2:
            raise ValueError(f'c.lui: rd cannot be x0 or x2')
        nzimm = (imm >> 12) & 0x3F
        return (0b0110_0000_0000_0001 |
                ((rd & 0x1F) << 7) |
                (((nzimm >> 5) & 1) << 12) |
                ((nzimm & 0x1F) << 2))

    if mn == 'c.slli':
        rd, shamt = operands
        if rd == 0:
            raise ValueError('c.slli: rd cannot be x0')
        return (0b0000_0000_0000_0010 |
                ((rd & 0x1F) << 7) |
                (((shamt >> 5) & 1) << 12) |
                ((shamt & 0x1F) << 2))

    if mn == 'c.lwsp':
        rd, imm = operands
        if rd == 0:
            raise ValueError('c.lwsp: rd cannot be x0')
        uimm = imm & 0xFF
        uimm_enc = (
            (((uimm >> 5) & 1) << 4) |
            (((uimm >> 2) & 7) << 1) |
            (((uimm >> 6) & 3) << 0)  # bits [7:6]
        )
        # Actually: imm[5] | imm[4:2] | imm[7:6]
        uimm_hi = (uimm >> 5) & 0x1
        uimm_lo = ((uimm >> 6) & 0x3) | (((uimm >> 2) & 0x7) << 2)
        return (0b0100_0000_0000_0010 |
                ((rd & 0x1F) << 7) |
                (uimm_hi << 12) |
                (uimm_lo << 2))

    # --- CSS format ---
    if mn == 'c.swsp':
        rs2, imm = operands
        uimm = imm & 0xFF
        uimm_enc = (((uimm >> 2) & 0xF) << 2) | (((uimm >> 6) & 0x3) << 6)
        return (0b1100_0000_0000_0010 |
                ((rs2 & 0x1F) << 2) |
                ((uimm_enc & 0xFF) << 7))  # imm[5:2|7:6] at [12:7]

    # --- CIW format ---
    if mn == 'c.addi4spn':
        rd_c, imm = operands
        nzuimm = (
            (((imm >> 3) & 1) << 5) |
            (((imm >> 2) & 1) << 4) |
            (((imm >> 6) & 0xF) << 0) |
            (((imm >> 4) & 3) << 0)
        )
        # Encoding: nzuimm[5:4|9:6|2|3] at bits [12:5]
        nzuimm_enc = (
            (((imm >> 5) & 1) << 7) |
            (((imm >> 4) & 1) << 6) |
            (((imm >> 9) & 1) << 5) |
            (((imm >> 8) & 1) << 4) |
            (((imm >> 7) & 1) << 3) |
            (((imm >> 6) & 1) << 2) |
            (((imm >> 2) & 1) << 1) |
            (((imm >> 3) & 1) << 0)
        )
        return (0b0000_0000_0000_0000 |
                (_c_reg(rd_c) << 2) |
                (nzuimm_enc << 5))

    # --- CL format ---
    if mn == 'c.lw':
        rd_c, rs1_c, imm = operands
        uimm_enc = (
            (((imm >> 3) & 0x7) << 3) |
            (((imm >> 2) & 1) << 1) |
            (((imm >> 6) & 1) << 0)
        )
        return (0b0100_0000_0000_0000 |
                (_c_reg(rd_c) << 2) |
                (uimm_enc << 5) |
                (_c_reg(rs1_c) << 7))

    # --- CS format ---
    if mn == 'c.sw':
        rs1_c, rs2_c, imm = operands
        uimm_enc = (
            (((imm >> 3) & 0x7) << 3) |
            (((imm >> 2) & 1) << 1) |
            (((imm >> 6) & 1) << 0)
        )
        return (0b1100_0000_0000_0000 |
                (_c_reg(rs2_c) << 2) |
                (uimm_enc << 5) |
                (_c_reg(rs1_c) << 7))

    # --- CA format ---
    if mn == 'c.sub':
        rd_c, rs2_c = operands
        return (0b1000_1100_0000_0001 |
                (_c_reg(rd_c) << 7) |
                (_c_reg(rs2_c) << 2))

    if mn == 'c.xor':
        rd_c, rs2_c = operands
        return (0b1000_1100_0010_0001 |
                (_c_reg(rd_c) << 7) |
                (_c_reg(rs2_c) << 2))

    if mn == 'c.or':
        rd_c, rs2_c = operands
        return (0b1000_1100_0100_0001 |
                (_c_reg(rd_c) << 7) |
                (_c_reg(rs2_c) << 2))

    if mn == 'c.and':
        rd_c, rs2_c = operands
        return (0b1000_1100_0110_0001 |
                (_c_reg(rd_c) << 7) |
                (_c_reg(rs2_c) << 2))

    # --- CB format ---
    if mn == 'c.srli':
        rd_c, shamt = operands
        return (0b1000_0000_0000_0001 |
                (_c_reg(rd_c) << 7) |
                (((shamt >> 5) & 1) << 12) |
                ((shamt & 0x1F) << 2))

    if mn == 'c.srai':
        rd_c, shamt = operands
        return (0b1000_0100_0000_0001 |
                (_c_reg(rd_c) << 7) |
                (((shamt >> 5) & 1) << 12) |
                ((shamt & 0x1F) << 2))

    if mn == 'c.andi':
        rd_c, imm = operands
        nzimm = imm & 0x3F
        return (0b1000_1000_0000_0001 |
                (_c_reg(rd_c) << 7) |
                (((nzimm >> 5) & 1) << 12) |
                ((nzimm & 0x1F) << 2))

    if mn == 'c.beqz':
        rs1_c, imm = operands
        offset = imm & 0x1FF
        enc = (
            (((offset >> 8) & 1) << 12) |
            (((offset >> 3) & 3) << 10) |
            (((offset >> 6) & 3) << 8) |
            (((offset >> 1) & 3) << 3) |
            (((offset >> 5) & 1) << 2)
        )
        return 0b1100_0000_0000_0001 | (_c_reg(rs1_c) << 7) | (enc & 0x1FFC)

    if mn == 'c.bnez':
        rs1_c, imm = operands
        offset = imm & 0x1FF
        enc = (
            (((offset >> 8) & 1) << 12) |
            (((offset >> 3) & 3) << 10) |
            (((offset >> 6) & 3) << 8) |
            (((offset >> 1) & 3) << 3) |
            (((offset >> 5) & 1) << 2)
        )
        return 0b1110_0000_0000_0001 | (_c_reg(rs1_c) << 7) | (enc & 0x1FFC)

    # --- CJ format ---
    if mn == 'c.j':
        imm, = operands
        offset = imm & 0x7FF
        enc = (
            (((offset >> 11) & 1) << 12) |
            (((offset >> 4)  & 1) << 11) |
            (((offset >> 9)  & 3) << 9)  |
            (((offset >> 8)  & 1) << 8)  |
            (((offset >> 10) & 1) << 7)  |
            (((offset >> 6)  & 1) << 6)  |
            (((offset >> 7)  & 1) << 5)  |
            (((offset >> 1)  & 7) << 2)  |
            (((offset >> 5)  & 1) << 1)
        )
        return 0b1010_0000_0000_0001 | (enc & 0x1FFE)

    if mn == 'c.jal':
        imm, = operands
        offset = imm & 0x7FF
        enc = (
            (((offset >> 11) & 1) << 12) |
            (((offset >> 4)  & 1) << 11) |
            (((offset >> 9)  & 3) << 9)  |
            (((offset >> 8)  & 1) << 8)  |
            (((offset >> 10) & 1) << 7)  |
            (((offset >> 6)  & 1) << 6)  |
            (((offset >> 7)  & 1) << 5)  |
            (((offset >> 1)  & 7) << 2)  |
            (((offset >> 5)  & 1) << 1)
        )
        return 0b0010_0000_0000_0001 | (enc & 0x1FFE)

    raise ValueError(f'Unknown compressed instruction: {mnemonic}')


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
