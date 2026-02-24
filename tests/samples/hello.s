# RVasm sample: Hello World / Basic RV32IMC program
# Tests a wide range of instructions, directives and pseudo-ops.

    .text
    .global _start

# -----------------------------------------------------------------------
# Program entry point
# -----------------------------------------------------------------------
_start:
    # Set up stack pointer
    lui     sp, %hi(0x10000)     # sp = 0x10000 (top of RAM, example)
    addi    sp, sp, %lo(0x10000)

    # Load a small immediate
    li      a0, 42

    # Load address of message string
    la      a1, msg

    # Call print_string (pseudo-call)
    jal     ra, print_string

    # Exit via ecall (environment call number 93 = exit on Linux)
    li      a7, 93
    li      a0, 0
    ecall

# -----------------------------------------------------------------------
# print_string: a1 = pointer to null-terminated string
# -----------------------------------------------------------------------
print_string:
    mv      t0, a1              # t0 = pointer
.ps_loop:
    lbu     t1, 0(t0)           # load byte
    beqz    t1, .ps_done        # if 0, done
    # Write syscall (Linux: a7=64, a0=fd=1, a1=buf, a2=count=1)
    addi    t0, t0, 1
    j       .ps_loop
.ps_done:
    ret

# -----------------------------------------------------------------------
# Arithmetic demo
# -----------------------------------------------------------------------
arith_demo:
    # R-type instructions
    add     a0, a1, a2
    sub     a0, a1, a2
    and     a0, a1, a2
    or      a0, a1, a2
    xor     a0, a1, a2
    sll     a0, a1, a2
    srl     a0, a1, a2
    sra     a0, a1, a2
    slt     a0, a1, a2
    sltu    a0, a1, a2

    # I-type immediate instructions
    addi    a0, a1, 100
    andi    a0, a1, 0xFF
    ori     a0, a1, 0x10
    xori    a0, a1, -1
    slti    a0, a1, 50
    sltiu   a0, a1, 50
    slli    a0, a1, 4
    srli    a0, a1, 2
    srai    a0, a1, 1

    # M-extension
    mul     a0, a1, a2
    mulh    a0, a1, a2
    mulhu   a0, a1, a2
    mulhsu  a0, a1, a2
    div     a0, a1, a2
    divu    a0, a1, a2
    rem     a0, a1, a2
    remu    a0, a1, a2

    ret

# -----------------------------------------------------------------------
# Load/Store demo
# -----------------------------------------------------------------------
load_store_demo:
    # Loads
    lw      a0, 0(sp)
    lh      a1, 4(sp)
    lb      a2, 6(sp)
    lhu     a3, 4(sp)
    lbu     a4, 6(sp)

    # Stores
    sw      a0, 0(sp)
    sh      a1, 4(sp)
    sb      a2, 6(sp)

    ret

# -----------------------------------------------------------------------
# Branch demo
# -----------------------------------------------------------------------
branch_demo:
    li      t0, 0
    li      t1, 10
.loop:
    beq     t0, t1, .done
    addi    t0, t0, 1
    bne     t0, t1, .loop
.done:
    # More branches
    blt     t0, t1, .loop
    bge     t0, t1, .done
    bltu    t0, t1, .loop
    bgeu    t0, t1, .done

    # Pseudo branches
    beqz    t0, .done
    bnez    t0, .done
    blez    t0, .done
    bgez    t0, .done
    bltz    t0, .done
    bgtz    t0, .done
    bgt     t0, t1, .done
    ble     t0, t1, .done

    ret

# -----------------------------------------------------------------------
# Pseudo-instruction demo
# -----------------------------------------------------------------------
pseudo_demo:
    nop
    mv      a0, a1
    not     a0, a1
    neg     a0, a1
    seqz    a0, a1
    snez    a0, a1
    sltz    a0, a1
    sgtz    a0, a1
    li      a0, 0x12345678    # large immediate -> lui + addi
    ret

# -----------------------------------------------------------------------
# CSR demo
# -----------------------------------------------------------------------
csr_demo:
    rdcycle  a0
    rdtime   a1
    rdinstret a2
    csrr    a0, mstatus
    csrw    mstatus, a0
    csrwi   mstatus, 0
    ret

# -----------------------------------------------------------------------
# FENCE
# -----------------------------------------------------------------------
fence_demo:
    fence   iorw, iorw
    fence.i
    ret

# -----------------------------------------------------------------------
# Data section
# -----------------------------------------------------------------------
    .data
    .align 2

msg:
    .asciz  "Hello, RISC-V!\n"

numbers:
    .word   1, 2, 3, 4, 5

byte_data:
    .byte   0xDE, 0xAD, 0xBE, 0xEF

half_data:
    .half   0x1234, 0x5678

# -----------------------------------------------------------------------
# BSS section
# -----------------------------------------------------------------------
    .bss
    .align 4

buffer:
    .space  64

counter:
    .space  4
