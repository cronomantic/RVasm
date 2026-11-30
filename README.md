# RVasm - RISC-V RV32IMC Assembler

A modern, two-pass RISC-V assembler written in Python for assembling RV32IMC (32-bit RISC-V with Integer, Multiply/Divide, and Compressed instructions).

## Features

- ✅ **Complete RV32IMC instruction set** - RV32I base, RV32M (multiply/divide), RV32C (compressed)
- ✅ **Pseudo-instructions** - `li`, `la`, `mv`, `beqz`, `call`, etc.
- ✅ **Two-pass assembly** - Forward label resolution and proper PC calculation
- ✅ **Rich assembler directives** - `.text`, `.data`, `.bss`, `.rodata`, `.global`, `.macro`, `.include`, etc.
- ✅ **Symbol table** - Local, global, weak and external symbols, `.type`/`.size`
- ✅ **Relocation information** - ELF32 relocations (`call`, `la`, `%hi`/`%lo`, `%pcrel_hi`/`%pcrel_lo`, branches, `.word`) so objects link with GNU ld / lld against other objects
- ✅ **Expressions** - GNU as operators and precedence, `.` (location counter), label differences
- ✅ **Multiple output formats**:
  - Binary (flat image)
  - ELF32 relocatable object files (`.o`)
  - Verilog MEM hex format (`$readmemh`)
  - Verilog MEM binary format (`$readmemb`)
  - Intel HEX (for EEPROM programming)
- ✅ **RISC-V address operators** - `%hi()`, `%lo()`, `%pcrel_hi()` and `%pcrel_lo()`
- ✅ **Automatic RVC compression** (opt-in) - `.option rvc`, `--rvc`, with branch relaxation; output matches LLVM
- ✅ **Numeric local labels** - `1:` with `1b` / `1f` references
- ✅ **Macros, repetition and conditional assembly** - `.macro` (nested, `\@`, defaults), `.rept`/`.irp`/`.irpc`, `.if`/`.ifdef`/`.ifeq`/… with `.elseif`/`.else`
- ✅ **Error handling** - Clear error messages with file and line number information
- ✅ **Atomic file writes** - Safe writing with rollback on errors

## Installation

### Requirements
- Python 3.8+ (no third-party dependencies)

### From source
```bash
git clone https://github.com/cronomantic/RVasm.git
cd RVasm
python -m rvassembler --help
```

## Quick Start

### Basic Usage

```bash
# Assemble to an ELF object file (default): writes input.o
python rvasm.py input.s

# Flat binary for a ROM at 0x80000000: writes output.bin
python rvasm.py --binary --base-address 0x80000000 input.s -o output.bin

# Several formats: -o is then a base name (prog.bin, prog.mem, prog.hex)
python rvasm.py --binary --memh --hex input.s -o prog

# Every format, plus the section layout and symbol table
python rvasm.py --all -v input.s
```

Add `--rvc` to compress eligible instructions automatically (see
[Compressed instructions](#compressed-instructions)).

`python -m rvassembler` accepts the same options as `rvasm.py`.
Use `-I DIR` to add directories to the `.include`/`.incbin` search path.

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

### Local labels

Numeric labels can be defined any number of times. `Nb` refers to the most
recent `N:` before the reference and `Nf` to the next one after it:

```asm
copy:
1:  lbu   t0, 0(a1)
    sb    t0, 0(a0)
    addi  a0, a0, 1
    addi  a1, a1, 1
    bnez  t0, 1b          # back to the 1: above
    beqz  a2, 1f          # forward to the next 1:
    nop
1:  ret
```

They are not written to the ELF symbol table, and work inside macros and
`.rept` blocks.

### Compressed instructions

Compressed (`c.*`) instructions can always be written explicitly. Automatic
compression of ordinary instructions is off by default (so existing code
keeps its size and addresses) and is enabled with `.option rvc` in the
source, `--rvc` on the command line or `RvAssembler(compress=True)`:

```asm
    .option rvc
    addi  a0, a0, 1       # -> c.addi a0, 1
    mv    a1, a0          # -> c.mv a1, a0
    ret                   # -> c.jr ra
    .option push
    .option norvc         # region that must keep 32-bit instructions
    addi  a0, a0, 1
    .option pop
```

The compressed form chosen for each instruction is the one LLVM picks.
Branches and jumps to labels in the same section are compressed when they can
reach their target; the assembler repeats its first pass until every
compressed branch fits, growing the others to 32 bits (as GNU as and LLVM
do). Branches to other sections or to external symbols, and instructions
whose immediate is only defined later in the source, stay 32-bit. `li` uses
`lui` + `addi`, so a few constants (e.g. 2048) take 2 bytes more than with
LLVM, which uses `c.li` + `c.slli` there.

### Pseudo-Instructions

Convenient short-hands that expand to real instructions:

```asm
nop                   # No operation (addi x0, x0, 0)
li    x1, 0x12345678  # Load immediate (large values use lui + addi)
la    x1, symbol      # Load address (auipc + addi, PC-relative)
lla   x1, symbol      # Same as la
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
call  symbol          # Call subroutine (auipc ra + jalr ra)
tail  symbol          # Tail call (auipc t1 + jalr zero)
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
.dword  0x123456789ABCDEF0 # 8-byte value(s)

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
.extern symbol    # Symbol defined in another object (see below)
.type   main, @function  # Symbol type in the ELF symbol table
.size   main, . - main   # Symbol size

# Equivalences
.equ    CONST, 42 # Define a symbol (any expression)
.set    CONST, 42 # Same as .equ (may be redefined)
CONST = 42        # Same as .set
.equiv  CONST, 42 # Like .equ, but an error if already defined

# Organization
.org    0x100     # Advance to offset 0x100 from the start of the current section
.section .text.init, "ax", @progbits  # Switch to (or create) a named section

# Misc
.include "file.s" # Include another assembly file
.incbin  "file.bin" # Include raw binary file
.macro   name, arg1, arg2=default # Define macro; use \arg1, \arg2 in the body
.endm             # End macro
.rept   count     # Repeat block
.endr             # End repeat
.irp    reg, a0, a1, a2   # Repeat with \reg = a0, a1, a2
.irpc   c, abc            # Repeat with \c = a, b, c
.if     condition # Conditional assembly
.ifdef  SYMBOL
.ifndef SYMBOL
.ifeq / .ifne / .ifgt / .ifge / .iflt / .ifle  expression
.ifb / .ifnb  \arg             # Blank / non-blank macro argument
.ifc / .ifnc  \arg, string     # String comparison
.elseif condition
.else
.endif
```

Conditions are evaluated with the symbols defined *before* that line (as in
GNU as); `.ifdef`/`.ifndef` likewise only see earlier definitions.

Directive arguments that determine sizes (`.space`, `.fill`, `.align`,
`.balign`, `.org`, `.comm`, `.rept`) must be constant expressions: numbers,
symbols defined with `.equ` earlier in the source, or differences of labels
in the same section.

### Expressions

Operands and directive arguments accept expressions with the GNU as
operators and precedence (lowest to highest):

| Operators                         | Notes                          |
|-----------------------------------|--------------------------------|
| `\|\|`                              | logical or (1/0)               |
| `&&`                              | logical and (1/0)              |
| `==` `!=` `<>` `<` `<=` `>` `>=`  | comparisons (-1 true, 0 false) |
| `+` `-`                           |                                |
| `\|` `^` `&`                       | bitwise                        |
| `*` `/` `%` `<<` `>>`             | `/` and `%` truncate toward 0  |

Unary operators: `-`, `+`, `~`, `!`. Operands can be numbers (`42`, `0x2A`,
`0b101010`, `052`), character constants (`'A'`), symbols, and `.` (the
current location). `label + 4`, `label - 4` and `end - start` (same section)
can be used anywhere; other operations on a label use its final address and
are only allowed for the flat output formats.

### Macros

```asm
.macro push reg, size=4
    addi  sp, sp, -\size
    sw    \reg, 0(sp)
.endm

.macro pop reg
    lw    \reg, 0(sp)
    addi  sp, sp, 4
.endm

    push  ra
    pop   ra
```

Inside a macro, `\param` is replaced by the argument (or its default),
`\()` separates a parameter from text that follows it, and `\@` is a number
unique to each expansion (useful for local labels: `loop\@:`). Arguments can
also be passed by name (`push reg=a0`). `.exitm` leaves the macro early and
`.purgem name` deletes it. Macros can call other macros and contain
`.rept`/`.irp` blocks.

### External symbols and linking

A symbol that is used but not defined must be declared with `.extern`,
`.global` or `.weak`; otherwise it is reported as an undefined symbol. The ELF
object then contains relocations for it, so it can be linked (for example
with `riscv64-unknown-elf-ld` or `ld.lld`) with the objects that define it.
Flat outputs (binary, MEM, Intel HEX) need every symbol defined, so they are
refused when external symbols are referenced.

References between sections (`la`, `call`, `%hi`/`%lo`, `.word label`, branches
to another section) are also emitted as relocations, so the linker can place
the sections anywhere. The ELF object declares the soft-float ABI with the
RVC flag.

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

### Comments and statement separator

```asm
# This is a comment
add x1, x2, x3  # Inline comment
addi a0, a0, 1; addi a1, a1, 1   # ';' separates statements (as in GNU as for RISC-V)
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
asm.write_memh('output.mem')               # 32-bit words (default)
asm.write_memh('output.mem', words=False)  # Bytes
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
program.s:10: jal: Undefined symbol: main
program.s:15: addi value 4096 out of range [-2048, 2047] for 12-bit field
program.s:20: add: invalid operands (register, register); expected (register, register, register)
```

## License

MIT License - See LICENSE file for details

## Examples

See the `tests/samples/` directory for example programs:
- `minimal.s` - Minimal working program
- `hello.s` - Feature demonstration
- `layout.s` - Sections, pseudo-instructions and RVC; `layout.expected.bin` is
  the image LLVM produces for it at 0x80000000

## Contributing

Contributions are welcome! Please ensure all tests pass:

```bash
python -m unittest discover -s tests
```

The encodings are checked against tables generated with LLVM; if `llvm-mc`
and `ld.lld` are installed, extra tests compare against them directly.

## Changelog

### Version 1.2.0
- Numeric local labels (`1:`, `1b`, `1f`)
- Optional automatic RVC compression (`.option rvc`/`norvc`/`push`/`pop`,
  `--rvc`, `compress=True`) with branch relaxation

### Version 1.1.0
- Fixed: stores (`sb`/`sh`/`sw`/`c.sw`) swapped their registers; several RVC
  encodings (`c.j`, `c.jal`, `c.beqz`, `c.bnez`, `c.lw`, `c.sw`, `c.lui`) were wrong
- Fixed: all sections started at address 0 and overlapped; they are now laid
  out from the base address
- Fixed: labels could move between passes (`li`, `.space` with `.equ`, `.asciz`
  with several strings, `.ifdef`)
- Fixed: ELF `e_flags` declared the double-float ABI, which prevented linking
- Registers are validated against immediates; comment characters in strings;
  macro parameters only replaced as whole words
- New: expressions, ELF relocations and external symbols, `.rept`/`.irp`/`.irpc`,
  nested macros, `\@`, `.extern`, `.type`/`.size`, `.ifeq` and friends,
  `%pcrel_hi`/`%pcrel_lo`, `lla`, `;` as statement separator, nop padding
  for `.align` in code, `python -m rvassembler`, `-I`
- Removed the unused PLY dependency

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
