    .global ext_func, ext_data, ext_far
    .section .text.lib, "ax"
ext_func:
    addi a0, a0, 1
    ret
ext_far:
    ret
    .section .data.lib, "aw"
ext_data:
    .word 0x12345678, 0x9abcdef0, 0x11111111
