SECTIONS {
  . = 0x80000000;
  .text : { *(.text) *(.text.lib) }
  . = ALIGN(16);
  .data : { *(.data) *(.data.lib) }
  .bss : { *(.bss) }
}
