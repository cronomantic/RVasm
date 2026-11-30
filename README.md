# RVasm - RISC-V RV32IMC Assembler

A modern, two-pass RISC-V assembler written in Python for assembling RV32IMC (32-bit RISC-V with Integer, Multiply/Divide, and Compressed instructions).

## Features

- ✅ **Complete RV32IMC instruction set** - RV32I base, RV32M (multiply/divide), RV32C (compressed)
- ✅ **Pseudo-instructions** - `li`, `la`, `mv`, `beqz`, `call`, etc.
- ✅ **Two-pass assembly** - Forward label resolution and proper PC calculation
- ✅ **Rich assembler directives** - `.text`, `.data`, `.bss`, `.rodata`, `.global`, `.macro`, `.include`, etc.
- ✅ **Symbol table** - Local, global, and weak symbols with proper scoping
- ✅ **Relocation information** - Full ELF32 relocation records for linker compatibility
- ✅ **Multiple output formats**:
  - Binary (flat image)
  - ELF32 relocatable object files (`.o`)
  - Verilog MEM hex format (`$readmemh`)
  - Verilog MEM binary format (`$readmemb`)
  - Intel HEX (for EEPROM programming)
- ✅ **RISC-V address operators** - `%hi()` and `%lo()` for loading 32-bit addresses
- ✅ **Macros and conditional assembly** - `.macro`/`.endm` and `.ifdef`/`.ifndef`/`.endif`
- ✅ **Error handling** - Clear error messages with file and line number information
- ✅ **Atomic file writes** - Safe writing with rollback on errors

## Installation

### Requirements
- Python 3.6+

### From source
```bash
git clone https://github.com/cronomantic/RVasm.git
cd RVasm
python -m rvassembler
```

## Quick Start

### Basic Usage

```bash
# Assemble to binary
python rvasm.py input.s -o output.bin

# Assemble to ELF object file
python rvasm.py input.s -o output.o

# Assemble to Verilog memory format
python rvasm.py input.s -o output.mem
```

### Python API

```python
from rvassembler import RvAssembler

# Create assembler
asm = RvAssembler()

# Assemble from file
asm.assemble_file('program.s')

# Or assemble from string
asm.assemble_string('''
    .text
    .global main
main:
    li      a0, 42
    ret
''')

# Write output in various formats
asm.write_binary('program.bin')
asm.write_elf('program.o')
asm.write_memh('program.mem')  # Verilog hex
asm.write_ihex('program.hex')   # Intel HEX
```

## Assembly Language Manual

### Instruction Format

```asm
[label:]  instruction  operand, operand, ...  [# comment]
```

### Registers

Standard RISC-V register names are supported (case-insensitive):
- Integer: `x0`-`x31`, `zero`, `ra`, `sp`, `gp`, `tp`, `t0`-`t6`, `s0`-`s11`, `a0`-`a7`
- CSR: `cycle`, `time`, `instret`, etc.

### Basic Instructions

```asm
# R-type (register-register)
add   x1, x2, x3      # x1 = x2 + x3
sub   x1, x2, x3
and   x1, x2, x3
or    x1, x2, x3
xor   x1, x2, x3
sll   x1, x2, x3      # Shift left
srl   x1, x2, x3      # Shift right logical
sra   x1, x2, x3      # Shift right arithmetic

# I-type (register-immediate)
addi  x1, x2, 100     # x1 = x2 + 100
andi  x1, x2, 0xFF
ori   x1, x2, 0x10
xori  x1, x2, -1
slti  x1, x2, 50      # Set if less than immediate
sltiu x1, x2, 50

# Shifts with immediates
slli  x1, x2, 4       # x1 = x2 << 4
srli  x1, x2, 2
srai  x1, x2, 1

# Load/Store
lw    x1, 0(x2)       # Load word from x2 + 0
lh    x1, 4(x2)       # Load halfword
lb    x1, 8(x2)       # Load byte
sw    x1, 0(x2)       # Store word
sh    x1, 4(x2)       # Store halfword
sb    x1, 8(x2)       # Store byte

# Branch
beq   x1, x2, label   # Jump if x1 == x2
bne   x1, x2, label
blt   x1, x2, label
bge   x1, x2, label
bltu  x1, x2, label   # Unsigned
bgeu  x1, x2, label

# Jump
jal   x1, label       # x1 = return address, jump to label
jalr  x1, 0(x2)       # Jump to x2, link to x1

# Upper immediate
lui   x1, 0x12345     # Load upper immediate
auipc x1, 0x12345     # Add to PC, upper immediate

# M-extension (multiply/divide)
mul   x1, x2, x3      # x1 = x2 * x3 (lower 32 bits)
mulh  x1, x2, x3      # Multiply high signed
mulhu x1, x2, x3      # Multiply high unsigned
div   x1, x2, x3      # x1 = x2 / x3
divu  x1, x2, x3      # Divide unsigned
rem   x1, x2, x3      # x1 = x2 % x3
remu  x1, x2, x3      # Remainder unsigned

# C-extension (compressed, 16-bit)
c.nop                 # Compressed NOP
c.li  x1, 5           # Compressed load immediate
c.addi x1, 10         # Compressed add immediate
c.add x1, x2          # Compressed add
c.jr  x1              # Compressed jump register
c.jalr x1             # Compressed jump and link
```

### Pseudo-Instructions

Convenient short-hands that expand to real instructions:

```asm
nop                   # No operation (addi x0, x0, 0)
li    x1, 0x12345678  # Load immediate (large values use lui + addi)
la    x1, symbol      # Load address
mv    x1, x2          # Move register (addi x1, x2, 0)

beqz  x1, label       # Branch if equal to zero
bnez  x1, label
blez  x1, label
bgez  x1, label
bltz  x1, label
bgtz  x1, label

not   x1, x2          # Bitwise NOT
neg   x1, x2          # Negate

seqz  x1, x2          # Set if equal to zero
snez  x1, x2
sltz  x1, x2
sgtz  x1, x2

j     label           # Jump (jal x0, label)
jr    x1              # Jump register (jalr x0, 0(x1))
ret                   # Return (jalr x0, 0(x1))
call  symbol          # Call subroutine (jal x1, symbol)
tail  symbol          # Tail call (jalr x0, symbol)
```

### Address Operators

Load 32-bit addresses using the `%hi()` and `%lo()` operators:

```asm
# Load a 32-bit address
lui   x1, %hi(0x80000000)     # Load upper 20 bits
addi  x1, x1, %lo(0x80000000) # Add lower 12 bits

# Works with symbols too
lui   x1, %hi(symbol)
addi  x1, x1, %lo(symbol)
lw    x2, 0(x1)               # Load from symbol
```

### Directives

```asm
# Section control
.text             # Code section
.data             # Initialized data section
.bss              # Uninitialized data section
.rodata           # Read-only data section

# Data definitions
.byte   0x12      # Byte(s)
.2byte  0x1234    # 2-byte value(s)
.4byte  0x12345678 # 4-byte value(s)
.word   42        # Same as .4byte
.dword  0x123456789ABCDEF0 # 8-byte value (truncated to 32-bit)

.ascii  "hello"   # String without null terminator
.asciz  "hello"   # String with null terminator
.string "hello"   # Same as .asciz

# Alignment
.align  2         # Align to 2^2 = 4-byte boundary (power of two, as in GAS for RISC-V)
.p2align 3        # Align to 2^3 = 8-byte boundary
.balign 16        # Align to 16-byte boundary

# Memory reservations
.space  100       # Reserve 100 bytes of zeros
.zero   100       # Same as .space
.skip   100       # Same as .space
.fill   count, size, value  # Fill memory

# Symbols
.global main      # Declare symbol as global
.globl  main      # Same as .global
.weak   symbol    # Declare weak symbol
.local  symbol    # Declare local symbol

# Equivalences
.equ    CONST, 42 # Define constant (alias for symbol)
.set    CONST, 42 # Same as .equ
.equiv  CONST, 42 # Same as .equ

# Organization
.org    0x100     # Advance to offset 0x100 from the start of the current section
.section .text    # Switch to named section

# Misc
.include "file.s" # Include another assembly file
.incbin  "file.bin" # Include raw binary file
.macro   name, arg1, arg2=default # Define macro; use \arg1, \arg2 in the body
.endm             # End macro
.rept   count     # Repeat block
.endr             # End repeat
.if     condition # Conditional assembly
.ifdef  SYMBOL
.ifndef SYMBOL
.elseif condition
.else
.endif
```

`.if` accepts a single number or `.equ` symbol. `.ifdef`/`.ifndef` only see
symbols defined *before* that line (as in GNU as).

Directive arguments that determine sizes (`.space`, `.fill`, `.align`,
`.balign`, `.org`, `.comm`) must be numbers or symbols defined with `.equ`
earlier in the source.

### Memory layout

Sections are placed one after another starting at the base address
(`--base-address`, default 0): `.text` first, then the other sections with
contents in order of first use, and zero-initialised sections (`.bss`) last.
Each section after the first starts at a multiple of its largest alignment
(at least 4 bytes). Labels get their final absolute addresses, so `la`,
`%hi`/`%lo` and `.word label` work across sections, and the flat outputs
(binary, MEM, Intel HEX) contain every section at its address.

### Example Programs

#### Hello World equivalent (no OS output)

```asm
.text
.global _start

_start:
    # Load address of message into a1
    lui   a1, %hi(message)
    addi  a1, a1, %lo(message)
    
    # System exit call (Linux RV32)
    li    a7, 93          # Exit syscall number
    li    a0, 0           # Exit code 0
    ecall
    
    j     .               # Infinite loop

.data
message:
    .asciz "Hello, RISC-V!"
```

#### Simple loop

```asm
.text
.global main
main:
    # Initialize counter
    li    t0, 10
    li    t1, 0           # Sum accumulator
    
loop:
    add   t1, t1, t0      # sum += i
    addi  t0, t0, -1      # i--
    bgtz  t0, loop        # if i > 0, loop
    
    # Move result to return register
    mv    a0, t1
    ret
```

#### Multiply using loop

```asm
.text
.global multiply
# a0 = multiplicand, a1 = multiplier
# returns product in a0
multiply:
    li    t0, 0           # result = 0
    
loop:
    beqz  a1, done        # if multiplier == 0, done
    add   t0, t0, a0      # result += multiplicand
    addi  a1, a1, -1      # multiplier--
    j     loop
    
done:
    mv    a0, t0          # move result to return register
    ret
```

### Comments

```asm
# This is a comment
add x1, x2, x3  # Inline comment
; This is also a comment (semicolon style)
```

## Output Formats

### Binary
Flat binary image with gaps filled with zeros. Use with embedded systems or loaders.
```bash
asm.write_binary('output.bin')
```

### ELF32 Relocatable Object
Standard ELF object file with symbol table and relocations. Linker-compatible.
```bash
asm.write_elf('output.o')
```

### Verilog MEM Hex
Verilog-compatible hexadecimal format for `$readmemh`. Each line is a 32-bit word or byte.
```bash
asm.write_memh('output.mem')      # 32-bit words (default)
asm.write_memh('output.mem', False)  # Bytes
```

### Verilog MEM Binary
Verilog-compatible binary format for `$readmemb`.
```bash
asm.write_memb('output.memb')
```

### Intel HEX
Industry-standard hex format for EEPROM and firmware programming.
```bash
asm.write_ihex('program.hex')
```

## Error Handling

The assembler provides clear error messages:

```
program.s:10: Undefined symbol: main
program.s:15: Immediate out of range: 4096 (max 2047 for addi)
program.s:20: Invalid operand count for instruction add
```

## License

MIT License - See LICENSE file for details

## Examples

See the `tests/samples/` directory for example programs:
- `minimal.s` - Minimal working program
- `hello.s` - Feature demonstration

## Contributing

Contributions are welcome! Please ensure all tests pass:

```bash
python -m unittest tests.test_assembler
```

## Changelog

### Version 1.0.0
- Initial release
- Complete RV32IMC instruction set
- All output formats
- %hi/%lo address operators
- Error protection on file writes
- Comprehensive documentation

---

**Author:** cronomantic  
**License:** MIT
