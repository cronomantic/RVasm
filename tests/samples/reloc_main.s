    .extern ext_func, ext_data, ext_far
    .global _start
    .text
_start:
    call    ext_func
    tail    local_func
    la      a0, ext_data
    la      a1, table
    lui     a2, %hi(ext_data + 8)
    lw      a2, %lo(ext_data + 8)(a2)
    lui     a3, %hi(table)
    sw      a3, %lo(table)(a3)
    addi    a3, a3, %lo(table)
.Lhi0:
    auipc   a4, %pcrel_hi(buffer + 4)
    lw      a4, %pcrel_lo(.Lhi0)(a4)
    sw      a4, %pcrel_lo(.Lhi0)(a4)
    beq     a0, a1, ext_func
    jal     ra, ext_far
    j       local_func
    .option rvc
    c.j     ext_func
    c.beqz  a0, ext_func
    c.bnez  s1, local_func
    .option norvc
local_func:
    ret
    .data
    .align 4
table:
    .word ext_data, ext_data + 4, table, local_func, . 
    .half (table_end - table)
table_end:
    .bss
buffer:
    .space 64
