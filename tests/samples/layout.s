    .equ BUFSZ, 16
    .text
    .global _start
_start:
top:
    li      sp, 0x80001000
    li      t0, 0x1000
    li      t1, -2049
    li      t2, 0x12345678
    li      a3, BUFSZ
    la      a0, table
    la      a1, buffer
    la      a2, msg
    sw      a3, 0(a1)
    sw      ra, 12(sp)
    sh      t1, 6(a1)
    sb      t2, -1(a0)
    lw      a4, 4(a0)
    lw      a5, (a0)
    lbu     t3, 3(a2)
    call    helper
    beq     a4, a5, done
    bne     a4, zero, top
    jal     helper
    jalr    a0
    lui     a4, %hi(table)
    addi    a4, a4, %lo(table)
    lw      a4, %lo(table)(a4)
    c.addi  s0, 1
    c.lw    a5, 64(s0)
    c.sw    a5, 124(s0)
    c.lwsp  a1, 8(sp)
    c.swsp  a1, 252(sp)
    c.addi4spn a2, sp, 16
    c.addi16sp sp, -64
    c.beqz  s1, compressed
    c.bnez  s1, done
compressed:
    c.j     top
    c.jal   helper
    c.lui   a0, 0xfffff
    .align 2
helper:
    ret
done:
    tail    helper

    .data
    .align 4
table:
    .word 0x11111111, table, done
buffer:
    .space BUFSZ
    .rodata
msg:
    .asciz "a#b;c", "x"
    .byte 'A', -1
