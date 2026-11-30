"""
Expression evaluation for RVasm (GNU as syntax).

An expression evaluates to a :class:`Val`: an integer constant plus, for
relocatable expressions, the name of the symbol it is relative to
(``label + 4`` -> ``Val(4, 'label')``).  Symbol arithmetic follows the
usual assembler rules:

* ``sym + const``, ``const + sym`` and ``sym - const`` stay relocatable;
* ``sym1 - sym2`` is a constant when both are defined in the same section;
* any other operation on a symbol needs its final address.  The caller
  decides (through ``env.absolute``) whether that is allowed: it is in
  pass 2 for flat outputs, it is not in pass 1 or for external symbols.

Operator precedence is the GNU as one (lowest to highest)::

    ||
    &&
    ==  !=  <>  <  <=  >  >=
    +  -
    |  ^  &
    *  /  %  <<  >>

Unary operators are ``-``, ``+``, ``~`` and ``!``.  Comparisons yield -1
for true and 0 for false, as in GNU as; ``&&``, ``||`` and ``!`` yield 1/0.
Division and remainder truncate toward zero.
"""


class ExprError(ValueError):
    """Invalid expression."""


class UndefinedSymbol(ExprError):
    """An expression references a symbol that is not defined (yet)."""

    def __init__(self, name):
        self.name = name
        super().__init__(f'Undefined symbol: {name}')


class Val:
    """Result of an expression: ``const`` plus the address of ``sym`` (if any)."""

    __slots__ = ('const', 'sym')

    def __init__(self, const, sym=None):
        self.const = int(const)
        self.sym = sym

    @property
    def is_absolute(self):
        return self.sym is None

    def __eq__(self, other):
        return (isinstance(other, Val) and self.const == other.const
                and self.sym == other.sym)

    def __hash__(self):
        return hash((self.const, self.sym))

    def __repr__(self):
        if self.sym is None:
            return f'Val({self.const})'
        return f'Val({self.sym}{self.const:+d})'


BINARY_PRECEDENCE = {
    '||': 1,
    '&&': 2,
    '==': 3, '!=': 3, '<>': 3, '<': 3, '<=': 3, '>': 3, '>=': 3,
    '+': 4, '-': 4,
    '|': 5, '^': 5, '&': 5,
    '*': 6, '/': 6, '%': 6, '<<': 6, '>>': 6,
}

UNARY_OPERATORS = ('-', '+', '~', '!')

OPERATORS = set(BINARY_PRECEDENCE) | set(UNARY_OPERATORS) | {'(', ')', ',', '@'}


def is_operator(tok):
    """True for an operator / punctuation token (plain ``str``, not a subclass)."""
    return type(tok) is str and tok in OPERATORS


def _div(a, b):
    if b == 0:
        raise ExprError('division by zero')
    q = abs(a) // abs(b)
    return q if (a < 0) == (b < 0) else -q


def _apply_abs(op, a, b):
    """Apply a binary operator to two plain integers."""
    if op == '+':
        return a + b
    if op == '-':
        return a - b
    if op == '*':
        return a * b
    if op == '/':
        return _div(a, b)
    if op == '%':
        return a - b * _div(a, b)
    if op == '<<':
        if b < 0:
            raise ExprError('negative shift count')
        return a << b
    if op == '>>':
        if b < 0:
            raise ExprError('negative shift count')
        return a >> b
    if op == '&':
        return a & b
    if op == '|':
        return a | b
    if op == '^':
        return a ^ b
    if op == '&&':
        return 1 if (a and b) else 0
    if op == '||':
        return 1 if (a or b) else 0
    cmp = {
        '==': a == b, '!=': a != b, '<>': a != b,
        '<': a < b, '<=': a <= b, '>': a > b, '>=': a >= b,
    }
    return -1 if cmp[op] else 0


class Environment:
    """
    Symbol access used by the evaluator.  Subclasses (or duck-typed objects)
    provide:

    ``lookup(name) -> Val``
        Value of an identifier (``.`` is the location counter).  Raise
        :class:`UndefinedSymbol` if it is not defined.
    ``section_of(sym) -> str | None``
        Section a relocatable symbol belongs to (None: external).
    ``address_of(sym) -> int``
        Current address of a relocatable symbol.
    ``absolute(val) -> int``
        Final value of a relocatable *val* where a plain number is required,
        or raise :class:`ExprError` if that is not possible.
    ``is_register(tok) -> bool`` / ``char_value(tok) -> int | None``
        Token classification helpers.
    """


class _Parser:
    def __init__(self, tokens, env):
        self.toks = tokens
        self.pos = 0
        self.env = env

    def peek(self):
        return self.toks[self.pos] if self.pos < len(self.toks) else None

    def parse(self):
        if not self.toks:
            raise ExprError('missing expression')
        val = self.binary(1)
        if self.pos != len(self.toks):
            raise ExprError(f'unexpected {self.toks[self.pos]!r} in expression')
        return val

    def binary(self, min_prec):
        lhs = self.unary()
        while True:
            op = self.peek()
            if not is_operator(op) or op not in BINARY_PRECEDENCE:
                return lhs
            prec = BINARY_PRECEDENCE[op]
            if prec < min_prec:
                return lhs
            self.pos += 1
            rhs = self.binary(prec + 1)
            lhs = self.combine(op, lhs, rhs)

    def unary(self):
        tok = self.peek()
        if is_operator(tok) and tok in UNARY_OPERATORS:
            self.pos += 1
            val = self.unary()
            if tok == '+':
                return val
            a = self.absolute(val)
            if tok == '-':
                return Val(-a)
            if tok == '~':
                return Val(~a)
            return Val(0 if a else 1)
        return self.primary()

    def primary(self):
        tok = self.peek()
        if tok is None:
            raise ExprError('missing operand at end of expression')
        self.pos += 1
        if self.env.is_register(tok):
            raise ExprError(f'register {tok!r} not allowed in an expression')
        if is_operator(tok):
            if tok == '(':
                val = self.binary(1)
                if self.peek() != ')' or not is_operator(self.peek()):
                    raise ExprError('missing ")"')
                self.pos += 1
                return val
            raise ExprError(f'unexpected {tok!r}')
        char = self.env.char_value(tok)
        if char is not None:
            return Val(char)
        if isinstance(tok, int):
            return Val(tok)
        if isinstance(tok, str):
            return self.env.lookup(tok)
        raise ExprError(f'invalid operand {tok!r}')

    def absolute(self, val):
        if val.sym is None:
            return val.const
        return self.env.absolute(val)

    def combine(self, op, a, b):
        if op == '+':
            if a.sym is None or b.sym is None:
                return Val(a.const + b.const, a.sym or b.sym)
        elif op == '-':
            if b.sym is None:
                return Val(a.const - b.const, a.sym)
            if a.sym is not None:
                sec_a = self.env.section_of(a.sym)
                if sec_a is not None and sec_a == self.env.section_of(b.sym):
                    return Val(self.env.address_of(a.sym) + a.const
                               - self.env.address_of(b.sym) - b.const)
        return Val(_apply_abs(op, self.absolute(a), self.absolute(b)))


def evaluate(tokens, env):
    """Evaluate a token list and return a :class:`Val`."""
    return _Parser(list(tokens), env).parse()
