    .option rvc
    .text
    .globl _start
_start:
    li      a0, 10
    li      s0, 0x1000
    mv      s1, a0
1:  addi    a0, a0, -1
    bnez    a0, 1b
    beqz    s1, 2f
    j       3f
2:  beq     a0, s0, near
    bne     s0, zero, far_b
    j       far_j
near:
    lw      a5, 8(s0)
    sw      a5, 4(sp)
    add     a0, a0, a5
    and     s0, s1, s0
    .space  240
    beqz    a0, near
3:  ret
    .option push
    .option norvc
    addi    a0, a0, 1
    beqz    a0, 1b
    .option pop
    addi    a0, a0, 1
    .space  60
far_b:
    c.nop
    .align  2
1:  j       1b
    jal     helper
    .space  2000
far_j:
    jal     far_j_back
helper:
    ret
far_j_back:
    tail    helper
