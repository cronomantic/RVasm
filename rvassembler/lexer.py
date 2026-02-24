"""
PLY lexer for RISC-V assembly language.
"""

import ply.lex as lex
from .instructions import REGISTERS, CSR_NAMES

# ---------------------------------------------------------------------------
# All valid opcodes (RV32IMC + pseudo-instructions)
# ---------------------------------------------------------------------------

RV32_OPCODES = {
    # RV32I base
    'add', 'sub', 'sll', 'slt', 'sltu', 'xor', 'srl', 'sra', 'or', 'and',
    'addi', 'slti', 'sltiu', 'xori', 'ori', 'andi', 'slli', 'srli', 'srai',
    'lb', 'lh', 'lw', 'lbu', 'lhu',
    'sb', 'sh', 'sw',
    'beq', 'bne', 'blt', 'bge', 'bltu', 'bgeu',
    'lui', 'auipc',
    'jal', 'jalr',
    'fence', 'fence.i',
    'ecall', 'ebreak',
    'mret', 'sret', 'uret', 'wfi',
    # Zicsr
    'csrrw', 'csrrs', 'csrrc', 'csrrwi', 'csrrsi', 'csrrci',
    # RV32M
    'mul', 'mulh', 'mulhsu', 'mulhu', 'div', 'divu', 'rem', 'remu',
    # RV32C compressed
    'c.nop', 'c.addi', 'c.addi16sp', 'c.addi4spn',
    'c.li', 'c.lui', 'c.slli',
    'c.lwsp', 'c.swsp',
    'c.lw', 'c.sw',
    'c.jr', 'c.jalr', 'c.mv', 'c.add', 'c.ebreak',
    'c.sub', 'c.xor', 'c.or', 'c.and',
    'c.srli', 'c.srai', 'c.andi',
    'c.beqz', 'c.bnez',
    'c.j', 'c.jal',
    # Pseudo-instructions
    'nop', 'li', 'la', 'mv', 'not', 'neg', 'negw',
    'seqz', 'snez', 'sltz', 'sgtz',
    'beqz', 'bnez', 'blez', 'bgez', 'bltz', 'bgtz',
    'bgt', 'ble', 'bgtu', 'bleu',
    'j', 'jr', 'ret', 'call', 'tail',
    'csrr', 'csrw', 'csrs', 'csrc',
    'csrwi', 'csrsi', 'csrci',
    'rdcycle', 'rdcycleh', 'rdtime', 'rdtimeh', 'rdinstret', 'rdinstreth',
}

# Assembler directives
DIRECTIVES = {
    '.text', '.data', '.bss', '.rodata',
    '.byte', '.2byte', '.4byte', '.8byte', '.half', '.word', '.dword', '.quad',
    '.ascii', '.asciz', '.string',
    '.align', '.balign', '.p2align',
    '.org',
    '.space', '.zero', '.skip',
    '.global', '.globl', '.local', '.weak',
    '.equ', '.set', '.equiv',
    '.incbin', '.include',
    '.if', '.ifdef', '.ifndef', '.else', '.endif', '.elseif',
    '.macro', '.endm', '.endmacro',
    '.rept', '.endr',
    '.section',
    '.comm', '.lcomm',
    '.fill', '.size', '.type',
    '.file', '.ident',
    '.option',
}

# ---------------------------------------------------------------------------
# Token list
# ---------------------------------------------------------------------------

tokens = (
    'OPCODE',
    'DIRECTIVE',
    'REGISTER',
    'LABEL_DEF',
    'IDENTIFIER',
    'INTEGER',
    'STRING',
    'COMMA',
    'COLON',
    'LPAREN',
    'RPAREN',
    'PLUS',
    'MINUS',
    'STAR',
    'SLASH',
    'PERCENT',
    'LSHIFT',
    'RSHIFT',
    'AMPERSAND',
    'PIPE',
    'CARET',
    'TILDE',
    'AT',
    'NEWLINE',
    'COMMENT',
)

# ---------------------------------------------------------------------------
# Token rules (simple)
# ---------------------------------------------------------------------------

t_COMMA    = r','
t_COLON    = r':'
t_LPAREN   = r'\('
t_RPAREN   = r'\)'
t_PLUS     = r'\+'
t_STAR     = r'\*'
t_SLASH    = r'/'
t_PERCENT  = r'%'
t_AMPERSAND = r'&'
t_PIPE     = r'\|'
t_CARET    = r'\^'
t_TILDE    = r'~'
t_AT       = r'@'

# Ignore whitespace (spaces and tabs, but NOT newlines)
t_ignore = ' \t\r'


def t_COMMENT(t):
    r'[#;].*'
    # Comments are discarded
    pass


def t_NEWLINE(t):
    r'\n+'
    t.lexer.lineno += t.value.count('\n')
    return t


def t_STRING(t):
    r'"([^"\\]|\\.)*"|\'([^\'\\]|\\.)*\''
    # Strip quotes and process escape sequences
    raw = t.value[1:-1]
    result = []
    i = 0
    while i < len(raw):
        if raw[i] == '\\' and i + 1 < len(raw):
            esc = raw[i + 1]
            escape_map = {
                'n': '\n', 't': '\t', 'r': '\r',
                '\\': '\\', '"': '"', "'": "'",
                '0': '\0', 'a': '\a', 'b': '\b',
                'f': '\f', 'v': '\v',
            }
            if esc in escape_map:
                result.append(escape_map[esc])
                i += 2
            elif esc == 'x':
                # Hex escape
                hex_str = ''
                i += 2
                while i < len(raw) and raw[i] in '0123456789abcdefABCDEF':
                    hex_str += raw[i]
                    i += 1
                result.append(chr(int(hex_str, 16)) if hex_str else '\x00')
            else:
                result.append(esc)
                i += 2
        else:
            result.append(raw[i])
            i += 1
    t.value = ''.join(result)
    return t


def t_LSHIFT(t):
    r'<<'
    return t


def t_RSHIFT(t):
    r'>>'
    return t


def t_MINUS(t):
    r'-'
    return t


def t_INTEGER(t):
    r'0[xX][0-9a-fA-F]+|0[bB][01]+|0[oO]?[0-7]*|[0-9]+'
    val = t.value
    if val.startswith(('0x', '0X')):
        t.value = int(val, 16)
    elif val.startswith(('0b', '0B')):
        t.value = int(val, 2)
    elif val.startswith(('0o', '0O')):
        t.value = int(val, 8)
    elif val.startswith('0') and len(val) > 1:
        t.value = int(val, 8)
    else:
        t.value = int(val)
    return t


def t_IDENTIFIER(t):
    r'\.?[a-zA-Z_\.][a-zA-Z0-9_\.\$]*'
    val = t.value

    lower_val = val.lower()

    # Check for directive
    if lower_val in DIRECTIVES or val in DIRECTIVES:
        t.type = 'DIRECTIVE'
        t.value = lower_val
        return t

    # Check for opcode (case-insensitive)
    if lower_val in RV32_OPCODES:
        t.type = 'OPCODE'
        t.value = lower_val
        return t

    # Check for register name
    if lower_val in REGISTERS:
        t.type = 'REGISTER'
        t.value = REGISTERS[lower_val]
        return t

    # Check for CSR name
    if lower_val in CSR_NAMES:
        t.type = 'INTEGER'
        t.value = CSR_NAMES[lower_val]
        return t

    # Check for label definition (ends with colon - handled by parser)
    t.type = 'IDENTIFIER'
    t.value = val
    return t


def t_error(t):
    # Skip unknown characters with a warning
    import sys
    print(f'Warning: line {t.lexer.lineno}: Illegal character {t.value[0]!r}', file=sys.stderr)
    t.lexer.skip(1)


# ---------------------------------------------------------------------------
# Build the lexer
# ---------------------------------------------------------------------------

def build_lexer(**kwargs):
    """Build and return a new PLY lexer instance."""
    return lex.lex(module=__import__(__name__, fromlist=['']), **kwargs)
