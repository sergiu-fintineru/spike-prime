#!/usr/bin/env python3
"""Expression values used by the decompiler, with Python operator precedence.

Every value on the simulated bytecode stack is an :class:`E`: a source
fragment plus the precedence of its outermost operator, so that
``parenthesise`` only adds brackets where Python actually needs them.
"""

# Python expression precedence, loosest first.
P_LAMBDA = 1
P_COND = 2          # a if b else c
P_OR = 3
P_AND = 4
P_NOT = 5
P_CMP = 6           # < > == != <= >= in, not in, is, is not
P_BOR = 7
P_BXOR = 8
P_BAND = 9
P_SHIFT = 10
P_ADD = 11
P_MUL = 12
P_UNARY = 13        # -x +x ~x
P_POW = 14
P_TRAILER = 16      # x.y  x[y]  x(y)
P_ATOM = 17

# Binary operator name (from runtime0.h) -> (symbol, precedence)
BINOPS = {
    "LESS": ("<", P_CMP), "MORE": (">", P_CMP), "EQUAL": ("==", P_CMP),
    "LESS_EQUAL": ("<=", P_CMP), "MORE_EQUAL": (">=", P_CMP),
    "NOT_EQUAL": ("!=", P_CMP), "IN": ("in", P_CMP), "IS": ("is", P_CMP),
    "NOT_IN": ("not in", P_CMP), "IS_NOT": ("is not", P_CMP),
    "OR": ("|", P_BOR), "XOR": ("^", P_BXOR), "AND": ("&", P_BAND),
    "LSHIFT": ("<<", P_SHIFT), "RSHIFT": (">>", P_SHIFT),
    "ADD": ("+", P_ADD), "SUBTRACT": ("-", P_ADD),
    "MULTIPLY": ("*", P_MUL), "MAT_MULTIPLY": ("@", P_MUL),
    "FLOOR_DIVIDE": ("//", P_MUL), "TRUE_DIVIDE": ("/", P_MUL),
    "MODULO": ("%", P_MUL), "POWER": ("**", P_POW),
}

# Augmented-assignment operators share the MP_BINARY_OP_INPLACE_* range.
INPLACE_OPS = {
    "INPLACE_OR": "|=", "INPLACE_XOR": "^=", "INPLACE_AND": "&=",
    "INPLACE_LSHIFT": "<<=", "INPLACE_RSHIFT": ">>=", "INPLACE_ADD": "+=",
    "INPLACE_SUBTRACT": "-=", "INPLACE_MULTIPLY": "*=",
    "INPLACE_MAT_MULTIPLY": "@=", "INPLACE_FLOOR_DIVIDE": "//=",
    "INPLACE_TRUE_DIVIDE": "/=", "INPLACE_MODULO": "%=",
    "INPLACE_POWER": "**=",
}

UNARY_OPS = {
    "UNARY_POSITIVE": ("+", P_UNARY), "UNARY_NEGATIVE": ("-", P_UNARY),
    "UNARY_INVERT": ("~", P_UNARY), "UNARY_NOT": ("not ", P_NOT),
}


class E(object):
    """A source fragment tagged with the precedence of its outermost operator."""

    __slots__ = ("s", "p", "op", "lhs", "rhs", "line", "off")

    def __init__(self, s, p=P_ATOM, op=None, lhs=None, rhs=None):
        self.s = s
        self.p = p
        self.op = op
        self.lhs = lhs
        self.rhs = rhs
        self.line = None        # source line this fragment started on
        self.off = None         # bytecode offset it started at

    def __str__(self):
        return self.s

    def __repr__(self):
        return "E(%r,%d)" % (self.s, self.p)

    def paren(self, min_p):
        """Render, bracketing when the fragment binds looser than *min_p*."""
        return "(%s)" % self.s if self.p < min_p else self.s


class Null(E):
    """MP_BC_LOAD_NULL: a hole, not a value (deletes, bare ``*``, class bases)."""

    def __init__(self):
        E.__init__(self, "<null>", P_ATOM)


class Method(E):
    """Result of LOAD_METHOD/LOAD_SUPER_METHOD, consumed by CALL_METHOD."""

    __slots__ = ("obj", "name", "sup")

    def __init__(self, obj, name, sup=False):
        self.obj = obj
        self.name = name
        self.sup = sup
        E.__init__(self, "%s.%s" % (obj.paren(P_TRAILER), name), P_TRAILER)


class BuildClass(E):
    """Marker pushed by LOAD_BUILD_CLASS, consumed by the following call."""

    def __init__(self):
        E.__init__(self, "__build_class__", P_ATOM)


class Func(E):
    """A MAKE_FUNCTION/MAKE_CLOSURE result: the nested scope plus its defaults."""

    __slots__ = ("scope", "defaults", "kwdefaults", "closure")

    def __init__(self, scope, defaults=None, kwdefaults=None, closure=None):
        self.scope = scope
        self.defaults = defaults or []
        self.kwdefaults = kwdefaults or {}
        self.closure = closure or []
        E.__init__(self, "<function %s>" % scope.name, P_ATOM)


def binop(op, lhs, rhs):
    """Build ``lhs op rhs``, bracketing operands by associativity."""
    sym, prec = BINOPS[op]
    if prec == P_POW:
        # ** is right-associative, and binds tighter than unary on its left.
        return E("%s ** %s" % (lhs.paren(P_UNARY + 1), rhs.paren(P_UNARY)), P_POW)
    if prec == P_CMP:
        # Comparisons are non-associative; bracket equally-tight operands.
        return E("%s %s %s" % (lhs.paren(P_CMP), sym, rhs.paren(P_CMP + 1)),
                 P_CMP, op, lhs, rhs)
    return E("%s %s %s" % (lhs.paren(prec), sym, rhs.paren(prec + 1)), prec, op)


def unop(op, operand):
    # `a is not b` / `a not in b` compile to the plain op plus UNARY_NOT, so
    # fold them back rather than emitting `not (a is b)`, which would compile
    # to a different (negated-jump) form.
    if op == "UNARY_NOT" and operand.op in ("IS", "IN"):
        sym = "is not" if operand.op == "IS" else "not in"
        return E("%s %s %s" % (operand.lhs.paren(P_CMP), sym,
                               operand.rhs.paren(P_CMP + 1)), P_CMP)
    sym, prec = UNARY_OPS[op]
    return E("%s%s" % (sym, operand.paren(prec)), prec)


class Slice(E):
    """A ``BUILD_SLICE`` result; never bracketed inside a subscript."""

    def __init__(self, text):
        E.__init__(self, text, P_ATOM)


def subscript(key):
    """Render a subscript index: tuples and slices drop their brackets."""
    items = getattr(key, "items", None)
    if items is not None and not isinstance(key, Slice):
        if len(items) == 1:
            return "%s," % items[0].paren(P_COND + 1)
        return ", ".join(i.paren(P_COND + 1) for i in items)
    return key.s


def join_parts(parts, base_line, cont_indent):
    """Join call arguments, breaking lines where the source did.

    MicroPython records a source line for every parse node, so an argument
    list spread over several lines leaves a line-table entry per line.  Laying
    the arguments out the same way reproduces that table exactly.
    """
    out = []
    cur = base_line
    for n, (text, line) in enumerate(parts):
        if base_line is not None and line is not None and line > cur:
            out.append(("," if n else "") + "\n" * (line - cur) + cont_indent)
            cur = line
        elif n:
            out.append(", ")
        out.append(text)
    return "".join(out)
