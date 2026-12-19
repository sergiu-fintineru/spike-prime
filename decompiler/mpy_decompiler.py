#!/usr/bin/env python3
"""Structured decompiler: MicroPython bytecode -> Python source.

Works on the :class:`mpy_core.RawCode` tree.  Each scope (module, function,
class body, lambda, comprehension) is decompiled on its own by simulating the
value stack while recovering control flow from the jump graph, so the output
is real Python -- ``if``/``while``/``for``/``try``/``with`` blocks rather than
a listing with jump comments.

Supports MPY v3 (MicroPython 1.9.x) and MPY v5 (MicroPython 1.12).
"""

from __future__ import print_function

import mpy_core
from mpy_core import qstr_str
from mpy_expr import (
    E, Null, Method, BuildClass, Func, Slice, subscript, join_parts,
    binop, unop,
    BINOPS, INPLACE_OPS, UNARY_OPS,
    P_LAMBDA, P_COND, P_OR, P_AND, P_NOT, P_CMP, P_ADD, P_UNARY,
    P_TRAILER, P_ATOM,
)

# Scope flag bits (py/runtime0.h).  MPY v3 and v5 disagree on two of them.
SCOPE_FLAGS = {
    3: {"generator": 0x04, "varkeywords": 0x02, "varargs": 0x01,
        "defkwargs": 0x08},
    5: {"generator": 0x01, "varkeywords": 0x02, "varargs": 0x04,
        "defkwargs": 0x08},
}

COMPREHENSIONS = {
    "<listcomp>": "list", "<dictcomp>": "dict", "<setcomp>": "set",
    "<genexpr>": "gen",
}

INDENT = "    "

# Keywords that must never be produced as a synthesised identifier.
_RESERVED = set("""False None True and as assert break class continue def del
elif else except finally for from global if import in is lambda nonlocal not or
pass raise return try while with yield""".split())


class DecompileError(Exception):
    pass


class Line(str):
    """A source line that remembers which line of the original file it was on."""

    __slots__ = ("lineno", "optional")

    def __new__(cls, text, lineno=None, optional=False):
        obj = str.__new__(cls, text)
        obj.lineno = lineno
        obj.optional = optional
        return obj


def _lineno(line):
    return getattr(line, "lineno", None)


def _indent(lines):
    return [Line(INDENT + l.replace("\n", "\n" + INDENT) if l else "",
                 _lineno(l), getattr(l, "optional", False)) for l in lines]


def place(lines):
    """Lay statements out on their original source lines, padding with blanks."""
    out = []
    cur = 1
    for l in lines:
        n = _lineno(l)
        if getattr(l, "optional", False) and (n is None or n < cur):
            continue          # a recovered docstring that no longer fits
        if n is not None and n > cur:
            out.extend([""] * (n - cur))
            cur = n
        out.append(str(l))
        cur += 1 + str(l).count("\n")
    return out


# Lines that keep a compound statement going at its own indentation level.
_BLOCK_CONTINUATIONS = ("else:", "elif ", "except", "finally:")


def _continues_block(line):
    """True if *line* is part of the compound statement started above it."""
    return (not line or line.startswith(INDENT)
            or line.startswith(_BLOCK_CONTINUATIONS))


def _merge_deletes(lines, mark):
    """``del a[0], b`` compiles to two deletes; put them back on one line."""
    if mark < 1 or len(lines) != mark + 1:
        return
    a, b = lines[mark - 1], lines[mark]
    if not (a.startswith("del ") and b.startswith("del ")):
        return
    if _lineno(a) is None or _lineno(a) != _lineno(b):
        return
    lines[mark - 1] = Line("%s, %s" % (a, b[4:]), _lineno(a))
    del lines[mark]


def _at(value, source):
    """Carry a source line from an operand to the expression built around it."""
    value.line = source.line
    value.off = source.off
    return value


def _safe_name(s):
    out = []
    for ch in s:
        out.append(ch if (ch.isalnum() or ch == "_") else "_")
    r = "".join(out)
    if not r or r[0].isdigit():
        r = "_" + r
    if r in _RESERVED:
        r = r + "_"
    return r


class Scope(object):
    """One RawCode plus the naming context it inherits from its parent."""

    def __init__(self, gq, rc, kind="function", closure_names=(), name=None):
        self.gq = gq
        self.rc = rc
        self.kind = kind
        self.closure_names = list(closure_names)
        self.name = name or (qstr_str(gq, rc.simple_name)
                             if rc.simple_name is not None else "<unknown>")
        self.version = rc.mpy_version or 5
        (self.n_state, self.n_exc, self.flags, self.n_pos,
         self.n_kwonly, self.n_def) = rc.prelude[:6]
        bits = SCOPE_FLAGS.get(self.version, SCOPE_FLAGS[5])
        self.is_generator = bool(self.flags & bits["generator"])
        self.has_varargs = bool(self.flags & bits["varargs"])
        self.has_varkeywords = bool(self.flags & bits["varkeywords"])
        self.arg_names = [qstr_str(gq, q) for q in rc.qstrs]
        self.local_names = self._name_locals()
        # Slots reached through LOAD_DEREF/STORE_DEREF hold cells, not values.
        self.cell_slots = set()
        self.stored_cells = set()
        self.global_names = set()

    # -- naming ------------------------------------------------------------

    def _name_locals(self):
        """Map every local slot to a source identifier.

        Slot order is: closure cells, declared args (positional then
        keyword-only), ``*args``, ``**kwargs``, then compiler temporaries.
        Only the arg names survive in the .mpy, so the rest are synthesised --
        and must not collide with a cell name inherited from the enclosing
        scope, which would shadow it.
        """
        names = []
        used = set()

        def fresh(stem):
            name = stem
            while name in used:
                name += "_"
            used.add(name)
            return name

        n_cells = len(self.closure_names)
        for i, arg in enumerate(self.arg_names):
            if i < n_cells:
                names.append(fresh(self.closure_names[i]))
            elif arg == "*":
                names.append(fresh("_a%d" % i))
            else:
                names.append(fresh(_safe_name(arg)))
        if self.has_varargs:
            names.append(fresh("_star"))
        if self.has_varkeywords:
            names.append(fresh("_dstar"))
        while len(names) < self.n_state:
            names.append(fresh("_v%d" % len(names)))
        return names

    def name_slot(self, idx, name):
        """Give a synthesised slot a real name recovered from a child scope."""
        if 0 <= idx < len(self.local_names) \
                and self.local_names[idx].startswith("_v"):
            name = _safe_name(name)
            if name not in self.local_names:
                self.local_names[idx] = name

    def local(self, idx):
        if 0 <= idx < len(self.local_names):
            return self.local_names[idx]
        return "_v%d" % idx

    # -- signature ---------------------------------------------------------

    def params(self):
        """Reconstruct the source parameter list from slot order."""
        n_cells = len(self.closure_names)
        pos = [self.local(i) for i in range(n_cells, self.n_pos)]
        kwonly = [self.local(i) for i in range(self.n_pos,
                                               self.n_pos + self.n_kwonly)]
        if self.has_varargs and len(kwonly) > 1:
            # With *args present the compiler assigns the last keyword-only
            # slot first, so slot order is the source order rotated right.
            kwonly = kwonly[1:] + kwonly[:1]
        star = self.local(self.n_pos + self.n_kwonly) \
            if self.has_varargs else None
        dstar = self.local(self.n_pos + self.n_kwonly +
                           (1 if self.has_varargs else 0)) \
            if self.has_varkeywords else None
        return pos, kwonly, star, dstar


def signature(scope, defaults, kwdefaults):
    pos, kwonly, star, dstar = scope.params()
    parts = []
    n_def = len(defaults)
    first_def = len(pos) - n_def
    for i, p in enumerate(pos):
        if i >= first_def and n_def:
            parts.append("%s=%s" % (p, defaults[i - first_def].paren(P_COND)))
        else:
            parts.append(p)
    if kwonly:
        parts.append("*%s" % (star or ""))
        for k in kwonly:
            if k in kwdefaults:
                parts.append("%s=%s" % (k, kwdefaults[k].paren(P_COND)))
            else:
                parts.append(k)
    elif star:
        parts.append("*%s" % star)
    if dstar:
        parts.append("**%s" % dstar)
    return ", ".join(parts)


# ---------------------------------------------------------------------------
# instruction classification
# ---------------------------------------------------------------------------

COND_JUMPS = ("POP_JUMP_IF_TRUE", "POP_JUMP_IF_FALSE")
OR_POP_JUMPS = ("JUMP_IF_TRUE_OR_POP", "JUMP_IF_FALSE_OR_POP")
BACK_JUMPS = COND_JUMPS + ("JUMP", "UNWIND_JUMP")

SIMPLE_STORES = ("STORE_NAME", "STORE_GLOBAL", "STORE_FAST", "STORE_FAST_N",
                 "STORE_DEREF")
TARGET_STARTS = SIMPLE_STORES + ("STORE_ATTR", "STORE_SUBSCR",
                                 "UNPACK_SEQUENCE", "UNPACK_EX")

# Opcodes that can only appear in a statement, never inside an expression.
# Used as a cheap filter before speculatively decompiling a region.
STATEMENT_OPS = frozenset((
    "POP_TOP", "RETURN_VALUE", "STORE_NAME", "STORE_GLOBAL", "STORE_FAST",
    "STORE_FAST_N", "STORE_DEREF", "STORE_ATTR", "STORE_SUBSCR",
    "DELETE_NAME", "DELETE_GLOBAL", "DELETE_FAST", "DELETE_DEREF",
    "UNPACK_SEQUENCE", "UNPACK_EX", "SETUP_EXCEPT", "SETUP_FINALLY",
    "SETUP_WITH", "END_FINALLY", "POP_EXCEPT", "POP_BLOCK",
    "POP_EXCEPT_JUMP", "RAISE_LAST", "RAISE_OBJ", "RAISE_FROM",
    "RAISE_VARARGS", "IMPORT_NAME", "IMPORT_FROM", "IMPORT_STAR",
    "FOR_ITER", "WITH_CLEANUP", "UNWIND_JUMP",
))

DUMMY = E("_", P_ATOM)


class Walker(object):
    """Decompiles the bytecode of a single scope."""

    def __init__(self, dec, scope):
        self.dec = dec
        self.scope = scope
        self.gq = scope.gq
        self.ins = mpy_core.disassemble(scope.gq, scope.rc)
        self.at = {}
        for n, ins in enumerate(self.ins):
            self.at[ins.off] = n
        self.loops = []          # (continue_off, break_off)
        self.comp_clauses = None  # set while decompiling a comprehension
        self.comp_value = None
        self.lines_map = mpy_core.LineMap(scope.rc)
        self.scope_end = len(self.ins)
        self.has_implicit_return = False
        self.chain_end = None
        self.region = (None, False)
        self.outer_used = {}
        self.last_if = None       # (start, end, was part of an elif chain)
        self.quiet = 0            # >0 while speculatively running a region
        self.hdr_used = {}
        self.hdr_base = {}
        self.prescan()

    # -- helpers -----------------------------------------------------------

    def prescan(self):
        """Note which slots are cells and which names are declared global."""
        for n, ins in enumerate(self.ins):
            if ins.name.startswith("MAKE_") and n + 1 < len(self.ins):
                nxt = self.ins[n + 1]
                if nxt.name in ("STORE_FAST", "STORE_FAST_N", "STORE_DEREF"):
                    idx = ins.arg[0] if isinstance(ins.arg, tuple) else ins.arg
                    child = self.const_code(idx)
                    cname = qstr_str(self.gq, child.simple_name)
                    if not cname.startswith("<"):
                        self.scope.name_slot(nxt.arg, cname)
        for ins in self.ins:
            if ins.name in ("LOAD_DEREF", "STORE_DEREF", "DELETE_DEREF"):
                self.scope.cell_slots.add(ins.arg)
                if ins.name != "LOAD_DEREF":
                    self.scope.stored_cells.add(ins.arg)
            elif ins.name in ("STORE_GLOBAL", "DELETE_GLOBAL"):
                self.scope.global_names.add(ins.arg)

    def const_obj(self, idx):
        """``LOAD_CONST_OBJ`` indexes the const table, not the object list."""
        rc = self.scope.rc
        n_args = rc.prelude[3] + rc.prelude[4]
        return rc.objs[idx - n_args]

    def const_code(self, idx):
        """``MAKE_FUNCTION``/``MAKE_CLOSURE`` index past the args and objects."""
        rc = self.scope.rc
        n_args = rc.prelude[3] + rc.prelude[4]
        return rc.raw_codes[idx - n_args - len(rc.objs)]

    def index(self, off):
        if off not in self.at:
            raise DecompileError("jump to offset 0x%x is not an instruction" % off)
        return self.at[off]

    def local(self, idx):
        return self.scope.local(idx)

    def back_edge(self, i, hi):
        """Largest index in [i, hi) holding a jump back to ``ins[i].off``."""
        off = self.ins[i].off
        found = None
        for k in range(i, hi):
            ins = self.ins[k]
            if ins.name in BACK_JUMPS and ins.target == off:
                found = k
        return found

    def next_cond(self, i, hi):
        for k in range(i, hi):
            if self.ins[k].name in COND_JUMPS:
                return k
        return None

    def can_be_expression(self, lo, hi):
        """Cheap necessary condition for [lo,hi) being a single expression."""
        for n in range(lo, hi):
            if self.ins[n].name in STATEMENT_OPS:
                return False
        return True

    def sandbox(self, lo, hi, st):
        """Run [lo,hi) on a copy of *st*; return the value if it is a pure
        expression (no statements, exactly one new value), else ``None``."""
        if not self.can_be_expression(lo, hi):
            return None
        copy = list(st)
        self.quiet += 1
        try:
            lines = self.run(lo, hi, copy)
        except (DecompileError, IndexError, KeyError):
            return None
        finally:
            self.quiet -= 1
        if lines or len(copy) != len(st) + 1:
            return None
        return copy[-1]

    # -- conditions --------------------------------------------------------

    def cond_chain_candidates(self, i, hi):
        """Where the short-circuit test starting at *i* might stop.

        A chain of tests compiled from ``and``/``or`` looks exactly like a run
        of separate nested ``if`` statements, so this returns every plausible
        end (longest first) and the caller picks the one that parses.
        """
        k = self.next_cond(i, hi)
        if k is None:
            raise DecompileError("no conditional jump at 0x%x" % self.ins[i].off)
        ends = [k + 1]
        while True:
            nxt = ends[-1]
            if nxt >= hi:
                break
            k2 = self.next_cond(nxt, hi)
            if k2 is None or k2 + 1 >= len(self.ins):
                break
            # A further test only continues the chain when the gap between
            # them is a pure expression and the jump really skips forward.
            if self.ins[k2].target <= self.ins[k2 + 1].off:
                break
            if self.sandbox(nxt, k2, []) is None:
                break
            ends.append(k2 + 1)
        ends.reverse()
        return ends

    def cond_region(self, lo, hi, label, jump_if, st):
        """Rebuild the boolean expression that [lo, hi) tests.

        This inverts ``c_if_cond`` in py/compile.c, which compiles a condition
        into a block that jumps to *label* when the condition equals
        *jump_if* and falls through otherwise.  Its ``and``/``or`` children
        each get the same treatment, and every child's jump goes either to
        *label* or to the block's own fall-through, so the children can be
        found by looking at nothing but the jump targets.
        """
        first = self.next_cond(lo, hi)
        if first is None:
            raise DecompileError("no test at 0x%x" % self.ins[lo].off)
        if first + 1 == hi:
            return self.cond_leaf(lo, hi, jump_if, st)

        hi_off = self.ins[hi].off if hi < len(self.ins) else None
        children = []
        pos = lo
        while pos < hi:
            k = self.next_cond(pos, hi)
            if k is None:
                raise DecompileError("no test at 0x%x" % self.ins[pos].off)
            target = self.ins[k].target
            if target == label or target == hi_off:
                end = k + 1
            else:
                # An intermediate label: a nested and/or group ends there.
                end = self.index(target)
                if not pos < end <= hi:
                    raise DecompileError("odd test target 0x%x" % target)
                target = self.ins[end - 1].target
            if target == label:
                children.append((pos, end, label, jump_if))
            elif target == hi_off:
                children.append((pos, end, hi_off, not jump_if))
            else:
                raise DecompileError("test at 0x%x leaves the condition"
                                     % self.ins[k].off)
            pos = end

        # Every direct child of an and/or chain leaves the same way.  The
        # first child that leaves differently is the start of a nested group,
        # and a nested group's own end label is this block's fall-through --
        # which only lines up if the group runs to the end.  So fold the tail
        # back into one child and let the recursion take it apart.
        for n, child in enumerate(children):
            if child[2] != children[0][2]:
                children = children[:n] + [(child[0], hi, label, jump_if)]
                break

        if len(children) == 1:
            clo, chi, ct, cj = children[0]
            if (ct, cj) == (label, jump_if) and chi == hi:
                raise DecompileError("cannot decompose the test at 0x%x"
                                     % self.ins[lo].off)
            return self.cond_region(clo, chi, ct, cj, st)

        # Children that exit through the block's own label are an `or` when
        # the block jumps on true, an `and` when it jumps on false; children
        # that exit through the fall-through are the other way round.
        if children[0][2] == label:
            word, prec = ("or", P_OR) if jump_if else ("and", P_AND)
        else:
            word, prec = ("and", P_AND) if jump_if else ("or", P_OR)

        parts = [self.cond_region(a, b, t, j, st) for a, b, t, j in children]
        text = (" %s " % word).join(
            [parts[0].paren(prec)] + [p.paren(prec + 1) for p in parts[1:]])
        return E(text, prec)

    def cond_leaf(self, lo, hi, jump_if, st):
        """A single test: an expression followed by one conditional jump."""
        k = self.next_cond(lo, hi)
        if k is None or k + 1 != hi:
            raise DecompileError("expected a single test at 0x%x"
                                 % self.ins[lo].off)
        if self.run(lo, k, st):
            raise DecompileError("statements inside a condition")
        value = st.pop()
        if (self.ins[k].name == "POP_JUMP_IF_TRUE") == jump_if:
            return value
        return E("not " + value.paren(P_NOT), P_NOT)

    # -- assignment targets ------------------------------------------------

    def one_target(self, j, st, top=False):
        """Consume one assignment target starting at index *j*.

        Pops the value being stored, running any address-computing
        instructions (``LOAD`` for ``a.b`` / ``a[i]`` targets) on the way.
        """
        while self.ins[j].name not in TARGET_STARTS:
            self.step(self.ins[j], j, st, [])
            j += 1
        ins = self.ins[j]
        name = ins.name
        if name == "UNPACK_SEQUENCE":
            val = st.pop()
            parts = []
            jj = j + 1
            for _ in range(ins.arg):
                st.append(DUMMY)
                t, jj, _v = self.one_target(jj, st)
                parts.append(t)
            text = ", ".join(parts)
            if ins.arg == 1:
                text += ","            # a one-element target still unpacks
            return (text if top else "(%s)" % text), jj, val
        if name == "UNPACK_EX":
            val = st.pop()
            n_left = ins.arg & 0xFF
            n_right = (ins.arg >> 8) & 0xFF
            parts = []
            jj = j + 1
            for n in range(n_left + 1 + n_right):
                st.append(DUMMY)
                t, jj, _v = self.one_target(jj, st)
                parts.append("*" + t if n == n_left else t)
            text = ", ".join(parts)
            return (text if top else "(%s)" % text), jj, val
        if name in SIMPLE_STORES:
            val = st.pop()
            if name in ("STORE_FAST", "STORE_FAST_N", "STORE_DEREF"):
                return self.local(ins.arg), j + 1, val
            return _safe_name(ins.arg), j + 1, val
        if name == "STORE_ATTR":
            obj = st.pop()
            val = st.pop()
            return "%s.%s" % (obj.paren(P_TRAILER), _safe_name(ins.arg)), j + 1, val
        if name == "STORE_SUBSCR":
            key = st.pop()
            obj = st.pop()
            val = st.pop()
            return "%s[%s]" % (obj.paren(P_TRAILER), subscript(key)), j + 1, val
        raise DecompileError("not an assignment target: %s" % name)

    # -- the main structuring loop ----------------------------------------

    def run(self, lo, hi, st, wants_label=False):
        """Decompile instructions [lo, hi) into a list of source lines.

        *wants_label* says the caller knows a label was assigned straight
        after this region -- the compiler only emits one there if the region
        did not end with a plain ``return`` (py/compile.c consults
        ``last_emit_was_return_value``), so it tells us a trailing ``if``
        must have had an ``else``.
        """
        saved_region = self.region
        self.region = (hi, wants_label)
        try:
            return self._run(lo, hi, st)
        finally:
            self.region = saved_region

    def _run(self, lo, hi, st):
        lines = []
        i = lo
        base = len(st)
        cur_line = self.lines_map.line(self.ins[lo].off) if lo < hi else 1
        while i < hi:
            ins = self.ins[i]
            name = ins.name
            mark = len(lines)
            if len(st) <= base:
                cur_line = self.lines_map.line(ins.off)
                self.stmt_off = ins.off

            if name == "FOR_ITER":
                i = self.do_for_iter(i, hi, st, lines)
                self.tag(lines, mark, cur_line)
                continue
            # `while True` is checked first: its top can be the very JUMP
            # that enters an inner `while <test>` loop.
            if self.back_edge(i, hi) is not None:
                nxt = self.try_infinite_loop(i, hi, st, lines)
                if nxt is not None:
                    i = nxt
                    self.tag(lines, mark, cur_line)
                    continue
            if name == "JUMP" and ins.target > ins.off:
                nxt = self.try_loop_with_test(i, hi, st, lines)
                if nxt is not None:
                    i = nxt
                    self.tag(lines, mark, cur_line)
                    continue
            if name == "ROT_TWO" and self.is_tuple_assign(i + 1, 2, st):
                i = self.do_tuple_assign(i, 2, i + 1, st, lines)
                self.tag(lines, mark, cur_line)
                continue
            if name == "ROT_THREE" and i + 1 < hi \
                    and self.ins[i + 1].name == "ROT_TWO" \
                    and self.is_tuple_assign(i + 2, 3, st):
                i = self.do_tuple_assign(i, 3, i + 2, st, lines)
                self.tag(lines, mark, cur_line)
                continue
            if name == "IMPORT_NAME":
                i = self.do_import(i, hi, st, lines)
                self.tag(lines, mark, cur_line)
                continue
            if name == "SETUP_EXCEPT":
                i = self.do_try_except(i, hi, st, lines)
                self.tag(lines, mark, cur_line)
                continue
            if name == "SETUP_FINALLY":
                i = self.do_try_finally(i, hi, st, lines)
                self.tag(lines, mark, cur_line)
                continue
            if name == "SETUP_WITH":
                i = self.do_with(i, hi, st, lines)
                self.tag(lines, mark, cur_line)
                continue
            if name in COND_JUMPS and ins.target > ins.off:
                i = self.do_if(i, hi, st, lines)
                self.tag(lines, mark, cur_line)
                continue
            if name in COND_JUMPS and self.loops \
                    and ins.target in self.loops[-1][0]:
                i = self.do_if_to_continue(i, hi, st, lines)
                self.tag(lines, mark, cur_line)
                continue
            if name in OR_POP_JUMPS:
                i = self.do_shortcircuit(i, hi, st)
                continue
            if name == "JUMP":
                nxt = self.do_jump(i, hi, st, lines)
                if nxt is not None:
                    i = nxt
                    self.tag(lines, mark, cur_line)
                    continue
            if name == "POP_TOP":
                n = self.unwind_run(i, hi)
                if n:
                    del st[-n:]
                    i += n
                    continue
            if name == "UNWIND_JUMP":
                lines.append(self.loop_jump(ins.arg[0]))
                self.tag(lines, mark, cur_line)
                i += 1
                continue

            depth = len(st)
            i = self.step(ins, i, st, lines)
            for v in st[depth:]:
                if v.line is None:
                    v.line = self.lines_map.line(ins.off)
                if v.off is None:
                    v.off = ins.off
            self.tag(lines, mark, cur_line)
            _merge_deletes(lines, mark)
        return lines

    @staticmethod
    def tag(lines, mark, lineno):
        """Attach *lineno* to the first line a step produced."""
        for n in range(mark, len(lines)):
            if _lineno(lines[n]) is None:
                lines[n] = Line(lines[n], lineno)
                return

    def unwind_run(self, i, hi):
        """Length of a POP_TOP run that only unwinds an iterator before a jump.

        ``break``/``continue`` inside a ``for`` discards the four stack slots
        the iterator occupies; those pops are not expression statements.
        """
        n = 0
        while i + n < hi and self.ins[i + n].name == "POP_TOP":
            n += 1
        if n < 2 or i + n >= hi:
            return 0
        nxt = self.ins[i + n]
        if nxt.name not in ("JUMP", "UNWIND_JUMP"):
            return 0
        target = nxt.arg[0] if isinstance(nxt.arg, tuple) else nxt.target
        try:
            self.loop_jump(target)
        except DecompileError:
            return 0
        return n

    def header_line(self, off):
        """Source line of a block header that emits no bytecode of its own.

        ``while True:`` compiles to nothing but a label, so its line shares an
        offset with the statement that follows; entries are handed out in
        source order (see :meth:`Decompiler.body`, which calibrates the start).
        """
        lines = self.lines_map.entries_at(off)
        if len(lines) < 2:
            return self.lines_map.line(off)
        rel = off - self.lines_map.start
        used = self.hdr_used.get(rel, 0)
        if not self.quiet:
            self.hdr_used[rel] = used + 1
        k = self.hdr_base.get(rel, 0) + used
        return lines[k] if k < len(lines) - 1 else lines[-1]

    def loop_jump(self, target):
        for conts, brk in reversed(self.loops):
            if target == brk:
                return "break"
            if target in conts:
                return "continue"
        raise DecompileError("jump to 0x%x escapes every loop" % target)

    def do_jump(self, i, hi, st, lines):
        """A bare JUMP left over after structuring: break, continue, or dead."""
        ins = self.ins[i]
        try:
            lines.append(self.loop_jump(ins.target))
        except DecompileError:
            if ins.target <= ins.off or self.index(ins.target) > hi:
                raise
            return self.index(ins.target)   # a forward jump over dead code
        return i + 1

    # -- loops -------------------------------------------------------------

    def try_loop_with_test(self, i, hi, st, lines):
        """``JUMP cond`` ... ``cond: <test> POP_JUMP_IF_* top`` -- while/for-range."""
        j = self.index(self.ins[i].target)
        if j <= i or j > hi:
            return None
        top_off = self.ins[i + 1].off
        k = None
        for n in range(j, hi):
            x = self.ins[n]
            if x.name in COND_JUMPS and x.target == top_off:
                k = n
        if k is None:
            return None
        brk = self.ins[k + 1].off if k + 1 < len(self.ins) else None
        cont = self.ins[j].off

        if self.ins[i + 1].name == "DUP_TOP" \
                and self.ins[j].name in ("DUP_TOP", "DUP_TOP_TWO"):
            nxt = self.do_range_loop(i, j, k, hi, st, lines)
            if nxt is not None:
                return nxt

        self.loops.append(((cont,), brk))
        try:
            body = self.run(i + 1, j, st)
        finally:
            self.loops.pop()
        cond = self.cond_region(j, k + 1, top_off, True, st)
        lines.append("while %s:" % cond.s)
        lines.extend(_indent(body or ["pass"]))
        return k + 1

    def do_range_loop(self, i, j, k, hi, st, lines):
        """The compiler's special form for ``for x in range(...)``.

        Layout (py/compile.c, compile_for_stmt_optimised_range)::

            [<end>]  <start>  JUMP entry
            top:  DUP_TOP  <store var>  <body>
            continue:  <step const>  BINARY_INPLACE_ADD
            entry:  DUP_TOP <end> | DUP_TOP_TWO ROT_TWO
                    BINARY_LESS/MORE  POP_JUMP_IF_TRUE top
            break:  POP_TOP [POP_TOP]
        """
        cmp_name = self.ins[k - 1].name
        if cmp_name not in ("BINARY_LESS", "BINARY_MORE"):
            return None
        if self.ins[j - 1].name != "BINARY_INPLACE_ADD" \
                or self.ins[j - 2].name != "LOAD_CONST_SMALL_INT":
            return None
        end_on_stack = self.ins[j].name == "DUP_TOP_TWO"
        if end_on_stack and (self.ins[j + 1].name != "ROT_TWO" or k != j + 3):
            return None

        step = self.ins[j - 2].arg
        start = st.pop()
        if end_on_stack:
            end = st.pop()
        else:
            sub = []
            if self.run(j + 1, k - 1, sub) or len(sub) != 1:
                raise DecompileError("unexpected range-loop limit")
            end = sub[0]

        st.append(DUMMY)                       # the DUP_TOP'd counter
        target, body_lo, _ = self.one_target(i + 2, st, top=True)
        args = [end.paren(P_COND)]
        if start.s != "0" or step != 1:
            args.insert(0, start.paren(P_COND))
        if step != 1:
            args.append(str(step))

        after = k + 1
        for _ in range(2 if end_on_stack else 1):
            if after < len(self.ins) and self.ins[after].name == "POP_TOP":
                after += 1
        brk = self.ins[k + 1].off if k + 1 < len(self.ins) else None
        self.loops.append(((self.ins[j].off, self.ins[j - 2].off), brk))
        try:
            body = self.run(body_lo, j - 2, st)
        finally:
            self.loops.pop()
        lines.append("for %s in range(%s):" % (target, ", ".join(args)))
        lines.extend(_indent(body or ["pass"]))
        return after

    def try_infinite_loop(self, i, hi, st, lines):
        """``top: <body> JUMP top`` -- ``while True``."""
        k = self.back_edge(i, hi)
        if k is None or self.ins[k].name != "JUMP":
            return None
        brk = self.ins[k + 1].off if k + 1 < len(self.ins) else None
        self.loops.append(((self.ins[i].off, self.ins[k].off), brk))
        try:
            body = self.run(i, k, st)
        finally:
            self.loops.pop()
        if self.comp_clauses is not None:
            return k + 1
        lines.append(Line("while True:", self.header_line(self.ins[i].off)))
        lines.extend(_indent(body or ["pass"]))
        return k + 1

    def do_for_iter(self, i, hi, st, lines):
        ins = self.ins[i]
        end = self.index(ins.target)
        if len(st) < 3:
            raise DecompileError("FOR_ITER without an iterator on the stack")
        iterable = st[-3]
        st.append(DUMMY)
        target, body_lo, _ = self.one_target(i + 1, st, top=True)
        k = end - 1
        while k > i and self.ins[k].name != "JUMP":
            k -= 1
        brk = ins.target
        clause = None
        if self.comp_clauses is not None:
            clause = len(self.comp_clauses)
            self.comp_clauses.append("for %s in %s" % (target, iterable.paren(P_OR)))
        self.loops.append(((ins.off,), brk))
        try:
            body = self.run(body_lo, k, st)
        finally:
            self.loops.pop()
        del st[-4:]
        if clause is not None:
            lines.extend(body)
            return end
        lines.append("for %s in %s:" % (target, iterable.paren(P_OR)))
        lines.extend(_indent(body or ["pass"]))
        return end

    # -- conditionals ------------------------------------------------------

    def do_if(self, i, hi, st, lines):
        ce = None
        for cand in self.cond_chain_candidates(i, hi):
            try:
                self.cond_region(i, cand, self.ins[cand - 1].target, False,
                                 list(st))
            except (DecompileError, IndexError, KeyError):
                continue
            ce = cand
            break
        if ce is None:
            raise DecompileError("cannot parse the test at 0x%x" % self.ins[i].off)
        last = self.ins[ce - 1]
        exit_off = last.target
        exit_i = self.index(exit_off)
        if exit_i > hi:
            exit_i = hi
        nxt = self.try_assert(i, ce, exit_i, st, lines)
        if nxt is not None:
            return nxt

        body_hi = exit_i
        else_hi = None
        trimmed = False
        if body_hi - 1 >= ce and self.ins[body_hi - 1].name == "JUMP":
            jt = self.ins[body_hi - 1].target
            if jt > exit_off:
                ji = self.index(jt)
                if ji <= hi:
                    body_hi -= 1
                    else_hi = ji
            elif jt == exit_off and jt == self.chain_end:
                # Every elif body ends with a jump to the chain's end label,
                # even the last one, where it lands on the next instruction.
                body_hi -= 1
                trimmed = True

        cond = self.cond_region(i, ce, exit_off, False, st)

        if else_hi is not None:
            a = self.sandbox(ce, body_hi, st)
            b = self.sandbox(exit_i, else_hi, st)
            if a is not None and b is not None:
                st.append(E("%s if %s else %s"
                            % (a.paren(P_OR), cond.paren(P_OR), b.paren(P_COND)),
                            P_COND))
                return else_hi

        if else_hi is None and self.region == (hi, True) \
                and exit_i < hi and self.ins[body_hi - 1].name == "RETURN_VALUE" \
                and self.ins[hi - 1].name == "RETURN_VALUE":
            # Without the `else:` the compiler would see a return as the last
            # emitted opcode and drop the implicit `return None`.
            else_hi = hi
        if self.comp_clauses is not None and else_hi is None:
            # Record the filter before walking the body, which may hold
            # further clauses of the same comprehension.
            self.comp_clauses.append("if %s" % cond.paren(P_OR))
            lines.extend(self.run(ce, body_hi, st))
            return body_hi
        body = self.run(ce, body_hi, st,
                        wants_label=(else_hi is not None or trimmed))
        lines.append("if %s:" % cond.s)
        lines.extend(_indent(body or ["pass"]))
        shaped = else_hi is not None or trimmed
        if else_hi is not None:
            saved = self.chain_end
            saved_last = self.last_if
            self.chain_end = self.ins[else_hi].off \
                if else_hi < len(self.ins) else None
            self.last_if = None
            try:
                els = self.run(exit_i, else_hi, st)
                nested = self.last_if
            finally:
                self.chain_end = saved
                self.last_if = saved_last
            # Only an `elif` chain lets the compiler share one end label, and
            # that is what makes the nested if emit its own jump to it.  A
            # plain `else:` holding an `if` does not, so keep them apart.
            if nested is not None and nested[1] == else_hi and nested[2] \
                    and els and els[0].startswith("if ") \
                    and els[0].endswith(":") \
                    and all(_continues_block(l) for l in els[1:]):
                lines.append("el" + els[0])
                lines.extend(els[1:])
            else:
                lines.append("else:")
                lines.extend(_indent(els or ["pass"]))
            self.last_if = (i, else_hi, shaped)
            return else_hi
        end = exit_i if trimmed else body_hi
        self.last_if = (i, end, shaped)
        return end

    def do_if_to_continue(self, i, hi, st, lines):
        """A test whose false branch jumps straight to the loop's next step."""
        ins = self.ins[i]
        cond = self.cond_region(i, i + 1, ins.target, False, st)
        if self.comp_clauses is not None:
            self.comp_clauses.append("if %s" % cond.paren(P_OR))
            lines.extend(self.run(i + 1, hi, st))
            return hi
        body = self.run(i + 1, hi, st)
        lines.append("if %s:" % cond.s)
        lines.extend(_indent(body or ["pass"]))
        return hi

    def try_assert(self, i, ce, exit_i, st, lines):
        """``assert x, m`` compiles to a test plus an explicit raise."""
        if ce - i < 1 or self.ins[ce - 1].name != "POP_JUMP_IF_TRUE":
            return None
        j = ce
        if j >= exit_i or self.ins[j].name != "LOAD_GLOBAL" \
                or self.ins[j].arg != "AssertionError":
            return None
        tail = self.ins[exit_i - 1].name
        if tail not in ("RAISE_OBJ", "RAISE_VARARGS"):
            return None
        cond = self.cond_region(i, ce, self.ins[ce - 1].target, True, st)
        msg = None
        if exit_i - j == 2:
            pass                                   # bare `assert cond`
        elif exit_i - j == 4 and self.ins[j + 2].name == "CALL_FUNCTION":
            sub = []
            self.run(j + 1, j + 2, sub)
            msg = sub and None or None
            tmp = []
            self.step(self.ins[j + 1], j + 1, tmp, [])
            msg = tmp[0] if tmp else None
            if msg is None:
                return None
        else:
            return None
        lines.append("assert %s%s" % (cond.paren(P_COND),
                                      ", %s" % msg.paren(P_COND) if msg else ""))
        return exit_i

    def do_shortcircuit(self, i, hi, st):
        ins = self.ins[i]
        j = self.index(ins.target)
        if j > hi:
            raise DecompileError("short-circuit jump leaves the region")
        kw = "or" if ins.name == "JUMP_IF_TRUE_OR_POP" else "and"
        prec = P_OR if kw == "or" else P_AND

        # Chained comparison: the merge point discards the duplicated operand.
        if j + 1 < len(self.ins) and self.ins[j].name == "ROT_TWO" \
                and self.ins[j + 1].name == "POP_TOP" \
                and self.ins[j - 1].name == "JUMP":
            left = st.pop()
            mid = st[-1]
            self.run(i + 1, j - 1, st)
            right = st.pop()
            if right.s.startswith(mid.s):
                merged = left.s + right.s[len(mid.s):]
            else:
                merged = "%s and %s" % (left.s, right.s)
            st.append(E(merged, P_CMP))
            return self.index(self.ins[j - 1].target)

        left = st.pop()
        self.run(i + 1, j, st)
        right = st.pop()
        st.append(E("%s %s %s" % (left.paren(prec), kw, right.paren(prec + 1)),
                    prec))
        return j

    # -- try / with --------------------------------------------------------

    def do_try_except(self, i, hi, st, lines):
        h = self.index(self.ins[i].target)
        body_hi = h
        success_off = None
        if self.ins[h - 1].name in ("POP_EXCEPT_JUMP", "JUMP"):
            success_off = self.ins[h - 1].target
            body_hi = h - 1
        if self.ins[body_hi - 1].name == "POP_BLOCK":      # MPY v3 shape
            body_hi -= 1
        body = self.run(i + 1, body_hi, st)

        if success_off is not None:
            end_i = self.index(success_off) - 1
        else:
            end_i = h
            while end_i < hi and self.ins[end_i].name != "END_FINALLY":
                end_i += 1
        clauses = self.parse_handlers(h, end_i, st)

        lines.append("try:")
        lines.extend(_indent(body or ["pass"]))
        last_off = None
        for head, clines in clauses:
            lines.append(head)
            lines.extend(_indent(clines or ["pass"]))
            last_off = self.handler_exit
        after = end_i + 1
        if success_off is not None:
            si = self.index(success_off)
            tail_hi = self.index(last_off) if last_off else si
            if tail_hi > si:
                els = self.run(si, tail_hi, st)
                if els:
                    lines.append("else:")
                    lines.extend(_indent(els))
                return tail_hi
            after = max(after, si)
        return after

    def parse_handlers(self, lo, hi, st):
        """Decode the chain of ``except`` clauses between *lo* and *hi*."""
        clauses = []
        self.handler_exit = None
        p = lo
        while p < hi:
            exc = None
            name = None
            if self.ins[p].name == "DUP_TOP":
                k = self.next_cond(p, hi)
                if k is None:
                    break
                end = k
                if self.ins[end - 1].name == "BINARY_EXCEPTION_MATCH":
                    end -= 1
                sub = [DUMMY]
                self.run(p + 1, end, sub)
                exc = sub[-1]
                nxt_clause = self.index(self.ins[k].target)
                p = k + 1
            else:
                nxt_clause = hi
            if self.ins[p].name == "POP_TOP":
                p += 1
            else:
                st.append(DUMMY)
                name, p, _ = self.one_target(p, st)
            cleanup = None
            if self.ins[p].name == "SETUP_FINALLY":
                cleanup = self.index(self.ins[p].target)
                p += 1
            body_hi = nxt_clause
            while body_hi > p and self.ins[body_hi - 1].name in (
                    "POP_EXCEPT_JUMP", "JUMP", "POP_EXCEPT", "END_FINALLY",
                    "POP_BLOCK"):
                if self.ins[body_hi - 1].name in ("POP_EXCEPT_JUMP", "JUMP"):
                    self.handler_exit = self.ins[body_hi - 1].target
                body_hi -= 1
            if cleanup is not None:
                body_hi = min(body_hi, cleanup - 1)
            body = self.run(p, body_hi, st)
            head = "except"
            if exc is not None:
                head += " " + exc.paren(P_OR)
            if name is not None:
                head += " as " + name
            clauses.append((head + ":", body))
            p = nxt_clause
        return clauses

    def do_try_finally(self, i, hi, st, lines):
        f = self.index(self.ins[i].target)
        body_hi = f
        if self.ins[body_hi - 1].name == "LOAD_CONST_NONE":
            body_hi -= 1
        if self.ins[body_hi - 1].name == "POP_BLOCK":
            body_hi -= 1
        body = self.run(i + 1, body_hi, st)
        end_i = f
        depth = 0
        while end_i < hi:
            n = self.ins[end_i].name
            if n in ("SETUP_FINALLY", "SETUP_EXCEPT", "SETUP_WITH"):
                depth += 1
            elif n == "END_FINALLY":
                if depth == 0:
                    break
                depth -= 1
            end_i += 1
        fin = self.run(f, end_i, st)
        if len(body) >= 1 and body[0] == "try:":
            lines.extend(body)                 # try/except/finally
        else:
            lines.append("try:")
            lines.extend(_indent(body or ["pass"]))
        lines.append("finally:")
        lines.extend(_indent(fin or ["pass"]))
        return end_i + 1

    def do_with(self, i, hi, st, lines):
        cleanup = self.index(self.ins[i].target)
        ctx = st.pop()
        p = i + 1
        target = None
        if self.ins[p].name == "POP_TOP":
            p += 1
        else:
            st.append(DUMMY)
            target, p, _ = self.one_target(p, st, top=True)
        body_hi = cleanup
        if self.ins[body_hi - 1].name == "LOAD_CONST_NONE":
            body_hi -= 1
        body = self.run(p, body_hi, st)
        head = "with %s" % ctx.paren(P_OR)
        if target:
            head += " as %s" % target
        lines.append(head + ":")
        lines.extend(_indent(body or ["pass"]))
        end_i = cleanup
        while end_i < hi and self.ins[end_i].name != "END_FINALLY":
            end_i += 1
        return end_i + 1

    # -- per-instruction execution ----------------------------------------

    def step(self, ins, i, st, lines):
        """Execute one non-structural instruction; return the next index."""
        name = ins.name
        arg = ins.arg
        push = st.append

        if name in TARGET_STARTS:
            return self.do_assign(i, st, lines)
        if name == "DUP_TOP":
            if self.target_ahead(i + 1):
                return self.do_assign(i, st, lines)
            push(st[-1])
            return i + 1

        if name == "LOAD_CONST_NONE":
            push(E("None"))
        elif name == "LOAD_CONST_TRUE":
            push(E("True"))
        elif name == "LOAD_CONST_FALSE":
            push(E("False"))
        elif name == "LOAD_CONST_SMALL_INT":
            push(E(str(arg), P_ATOM if arg >= 0 else P_UNARY))
        elif name == "LOAD_CONST_STRING":
            push(E(repr(arg)))
        elif name == "LOAD_CONST_OBJ":
            push(E(const_repr(self.const_obj(arg))))
        elif name == "LOAD_NULL":
            push(Null())
        elif name in ("LOAD_FAST", "LOAD_FAST_N", "LOAD_DEREF"):
            push(E(self.local(arg)))
        elif name in ("LOAD_NAME", "LOAD_GLOBAL"):
            push(E(_safe_name(arg)))
        elif name == "LOAD_ATTR":
            obj = st.pop()
            push(_at(E("%s.%s" % (obj.paren(P_TRAILER), _safe_name(arg)),
                       P_TRAILER), obj))
        elif name == "LOAD_METHOD":
            obj = st.pop()
            push(_at(Method(obj, _safe_name(arg)), obj))
        elif name == "LOAD_SUPER_METHOD":
            st.pop()                      # __class__ cell
            obj = st.pop()
            push(Method(E("super()", P_TRAILER), _safe_name(arg), sup=True))
        elif name == "LOAD_BUILD_CLASS":
            push(BuildClass())
        elif name == "LOAD_SUBSCR":
            key = st.pop()
            obj = st.pop()
            push(E("%s[%s]" % (obj.paren(P_TRAILER), subscript(key)), P_TRAILER))
        elif name == "DUP_TOP_TWO":
            st.extend(st[-2:])
        elif name == "POP_TOP":
            v = st.pop()
            if not isinstance(v, Null) and v is not DUMMY:
                lines.append(v.s)
        elif name == "ROT_TWO":
            st[-1], st[-2] = st[-2], st[-1]
        elif name == "ROT_THREE":
            st[-1], st[-2], st[-3] = st[-2], st[-3], st[-1]
        elif name in ("DELETE_NAME", "DELETE_GLOBAL"):
            lines.append("del %s" % _safe_name(arg))
        elif name in ("DELETE_FAST", "DELETE_DEREF"):
            lines.append("del %s" % self.local(arg))
        elif name == "BUILD_TUPLE":
            items = self.popn(st, arg)
            push(Tup(items, None if not items else self.outer_line(items[0])))
        elif name == "BUILD_LIST":
            items = self.popn(st, arg)
            push(self.display(items, "[%s]"))
        elif name == "BUILD_SET":
            items = self.popn(st, arg)
            push(self.display(items, "{%s}"))
        elif name == "BUILD_MAP":
            push(Dict([], self.lines_map.line(ins.off)))
        elif name == "STORE_MAP":
            key = st.pop()
            val = st.pop()
            d = st[-1]
            if not isinstance(d, Dict):
                raise DecompileError("STORE_MAP on a non-dict")
            d.add(key, val)
        elif name == "BUILD_SLICE":
            parts = self.popn(st, arg)
            push(Slice(":".join("" if p.s == "None" else p.paren(P_COND)
                                for p in parts)))
        elif name == "STORE_COMP":
            val = st.pop()
            if self.scope.name == "<dictcomp>":
                key = st.pop()
                self.comp_value = "%s: %s" % (val.paren(P_COND), key.paren(P_COND))
            else:
                self.comp_value = val.paren(P_COND)
        elif name == "GET_ITER":
            pass
        elif name == "GET_ITER_STACK":
            # The iterator occupies four stack slots; the object sits third.
            obj = st.pop()
            st.extend([Null(), obj, Null(), Null()])
        elif name in ("MAKE_FUNCTION", "MAKE_FUNCTION_DEFARGS",
                      "MAKE_CLOSURE", "MAKE_CLOSURE_DEFARGS"):
            return self.do_make_function(ins, i, st, lines)
        elif name in ("CALL_FUNCTION", "CALL_FUNCTION_VAR_KW",
                      "CALL_METHOD", "CALL_METHOD_VAR_KW"):
            return self.do_call(ins, i, st, lines)
        elif name == "RETURN_VALUE":
            v = st.pop()
            lines.append("return" if v.s == "None"
                         else "return %s" % v.paren(P_COND))
        elif name == "YIELD_VALUE":
            v = st.pop()
            if self.comp_clauses is not None:
                self.comp_value = v.paren(P_COND)
                push(DUMMY)
                return i + 1
            push(E("yield" if v.s == "None" else "yield %s" % v.paren(P_COND),
                   P_LAMBDA))
        elif name == "YIELD_FROM":
            st.pop()                       # the None pushed for `send`
            v = st.pop()
            push(E("yield from %s" % v.paren(P_COND), P_LAMBDA))
        elif name == "RAISE_LAST":
            lines.append("raise")
        elif name == "RAISE_OBJ":
            lines.append("raise %s" % st.pop().s)
        elif name == "RAISE_FROM":
            src = st.pop()
            lines.append("raise %s from %s" % (st.pop().s, src.s))
        elif name == "RAISE_VARARGS":
            vals = self.popn(st, arg)
            if not vals:
                lines.append("raise")
            elif len(vals) == 1:
                lines.append("raise %s" % vals[0].s)
            else:
                lines.append("raise %s from %s" % (vals[0].s, vals[1].s))
        elif name.startswith("UNARY_"):
            push(unop(name, st.pop()))
        elif name.startswith("BINARY_"):
            op = name[len("BINARY_"):]
            rhs = st.pop()
            lhs = st.pop()
            if op in INPLACE_OPS:
                push(_at(Aug(lhs, INPLACE_OPS[op], rhs), lhs))
            elif op == "EXCEPTION_MATCH":
                push(E("isinstance(%s, %s)" % (lhs.s, rhs.s), P_TRAILER))
            else:
                push(_at(binop(op, lhs, rhs), lhs))
        elif name in ("END_FINALLY", "WITH_CLEANUP", "POP_EXCEPT",
                      "POP_BLOCK", "POP_EXCEPT_JUMP"):
            pass
        else:
            raise DecompileError("unhandled opcode %s at 0x%04x" % (name, ins.off))
        return i + 1

    @staticmethod
    def popn(st, n):
        if n == 0:
            return []
        items = st[-n:]
        del st[-n:]
        return list(items)

    def target_ahead(self, j, limit=8):
        """True if an assignment target begins at *j* (after a few loads)."""
        stop = min(j + limit, len(self.ins))
        while j < stop:
            name = self.ins[j].name
            if name in TARGET_STARTS:
                return True
            if not name.startswith("LOAD_"):
                return False
            j += 1
        return False

    def is_tuple_assign(self, j, n, st):
        """Tell ``a, b = c, d`` from ``a.b += 1``, which also rotates.

        Both end in a rotate and a store, so require exactly *n* plain store
        targets in a row and reject an in-place result on the stack.
        """
        if len(st) < n or any(isinstance(v, Aug) for v in st[-n:]):
            return False
        for _ in range(n):
            stop = min(j + 8, len(self.ins))
            while j < stop and self.ins[j].name.startswith("LOAD_"):
                j += 1
            if j >= len(self.ins) or self.ins[j].name not in TARGET_STARTS:
                return False
            if self.ins[j].name in ("UNPACK_SEQUENCE", "UNPACK_EX"):
                return False
            j += 1
        return True

    def display(self, items, shape):
        """Build a list/set display, broken across lines as the source was."""
        base = self.outer_line(items[0]) if items else None
        value = E(shape % join_parts(
            [(v.paren(P_COND + 1), v.line) for v in items], base, INDENT))
        value.line = base
        value.off = items[0].off if items else None
        return value

    def do_tuple_assign(self, i, n, j, st, lines):
        """``a, b = c, d`` (and the three-element form).

        The compiler skips the tuple entirely: it pushes the values, rotates
        them into store order and assigns (py/compile.c, "Optimisation for
        a, b = c, d").
        """
        values = self.popn(st, n)
        targets = []
        for _ in range(n):
            st.append(DUMMY)
            text, j, _v = self.one_target(j, st, top=True)
            targets.append(text)
        lines.append("%s = %s" % (", ".join(targets),
                                  ", ".join(v.paren(P_COND + 1) for v in values)))
        return j

    def do_assign(self, i, st, lines):
        """Decode an assignment, including ``a = b = v`` chains.

        The compiler emits ``DUP_TOP <target>`` for every target but the last,
        so the duplicates and the stores are interleaved.
        """
        targets = []
        value = None
        j = i
        while j < len(self.ins) and self.ins[j].name == "DUP_TOP" \
                and self.target_ahead(j + 1):
            st.append(st[-1])
            text, j, v = self.one_target(j + 1, st, top=True)
            targets.append(text)
            if value is None:
                value = v
        text, j, v = self.one_target(j, st, top=True)
        targets.append(text)
        if value is None:
            value = v

        if isinstance(value, (Func, ClassDef, Decorated)) and len(targets) == 1:
            lines.extend(self.dec.def_lines(value, targets[0]))
        elif isinstance(value, Aug) and len(targets) == 1 \
                and targets[0] == value.lhs.s:
            lines.append("%s %s %s" % (targets[0], value.op,
                                       value.rhs.paren(P_COND)))
        elif isinstance(value, Null):
            for t in targets:
                lines.append("del %s" % t)
        else:
            lines.append("%s = %s" % (" = ".join(targets),
                                      value.paren(P_LAMBDA)))
        return j

    # -- imports -----------------------------------------------------------

    def outer_line(self, value):
        """Line of the display that *value* is the first element of.

        A collection written over several lines records a line for itself and
        another for its first element, both at the same bytecode offset; hand
        them out from the innermost outwards.
        """
        if value.off is None or value.off == self.stmt_off:
            # At a statement boundary the extra entries belong to statements
            # that emitted no code (docstrings, `while True:`), not to a
            # display spanning several lines.
            return value.line
        entries = self.lines_map.entries_at(value.off)
        rel = value.off - self.lines_map.start
        cursor = self.outer_used.get(rel)
        if cursor is None:
            if value.line not in entries:
                return value.line
            # The innermost display keeps the line its elements are on; each
            # one further out takes the entry before it.
            cursor = len(entries) - 1 - entries[::-1].index(value.line)
        if cursor < 0:
            return value.line
        if not self.quiet:
            self.outer_used[rel] = cursor - 1
        return entries[cursor]

    def name_store(self, j, name):
        """Name the local slot that the store at *j* writes to."""
        if j < len(self.ins) and self.ins[j].name in (
                "STORE_FAST", "STORE_FAST_N", "STORE_DEREF"):
            self.scope.name_slot(self.ins[j].arg, name)

    def do_import(self, i, hi, st, lines):
        ins = self.ins[i]
        fromlist = st.pop()
        level = st.pop()
        dots = "." * int(level.s) if level.s.isdigit() else ""
        module = dots + ins.arg
        j = i + 1
        if j < hi and self.ins[j].name == "IMPORT_STAR":
            lines.append("from %s import *" % module)
            return j + 1
        if fromlist.s == "None":
            attrs = []
            while j < hi and self.ins[j].name == "LOAD_ATTR":
                attrs.append(self.ins[j].arg)
                j += 1
            if not attrs:
                # `import a.b` binds `a`; the slot name is not recorded, so
                # give it the name the statement would have bound.
                self.name_store(j, ins.arg.split(".")[0])
            st.append(DUMMY)
            target, j, _ = self.one_target(j, st, top=True)
            head = ins.arg.split(".")[0]
            if not attrs and target == _safe_name(head):
                lines.append("import %s" % module)
            else:
                lines.append("import %s as %s" % (module, target))
            return j
        names = []
        while j < hi and self.ins[j].name == "IMPORT_FROM":
            n = self.ins[j].arg
            j += 1
            self.name_store(j, n)
            st.append(DUMMY)
            t, j, _ = self.one_target(j, st)
            names.append(n if t == _safe_name(n) else "%s as %s" % (n, t))
        if j < hi and self.ins[j].name == "POP_TOP":
            j += 1
        lines.append("from %s import %s" % (module, ", ".join(names)))
        return j

    # -- functions, classes, calls ----------------------------------------

    def do_make_function(self, ins, i, st, lines):
        name = ins.name
        if name.startswith("MAKE_CLOSURE"):
            child_idx, n_closed = ins.arg
            cells = self.popn(st, n_closed)
            closure_names = [c.s for c in cells]
        else:
            child_idx, closure_names = ins.arg, []
        defaults, kwdefaults = [], {}
        if name.endswith("DEFARGS"):
            d = st.pop()
            t = st.pop()
            kwdefaults = d.pairs_by_key() if isinstance(d, Dict) else {}
            defaults = t.items if isinstance(t, Tup) else []
        child = self.const_code(child_idx)
        sub = Scope(self.gq, child, closure_names=closure_names)
        kind = sub.name
        if kind == "<lambda>":
            st.append(E("lambda%s: %s" % (
                (" " + signature(sub, defaults, kwdefaults))
                if signature(sub, defaults, kwdefaults) else "",
                self.dec.lambda_body(sub)), P_LAMBDA))
        elif kind in COMPREHENSIONS:
            st.append(Comp(sub, self.dec))
        else:
            st.append(Func(sub, defaults, kwdefaults, closure_names))
        return i + 1

    def do_call(self, ins, i, st, lines):
        name = ins.name
        n_pos = ins.arg & 0xFF
        n_kw = (ins.arg >> 8) & 0xFF
        star = dstar = None
        if name.endswith("VAR_KW"):
            dstar = st.pop()
            star = st.pop()
        kwargs = []
        for _ in range(n_kw):
            v = st.pop()
            k = st.pop()
            kwargs.insert(0, (k, v))
        args = self.popn(st, n_pos)
        fn = st.pop()

        if isinstance(fn, Comp):
            st.append(E(fn.render(args[0]), P_ATOM))
            return i + 1
        if isinstance(fn, BuildClass):
            body = args[0]
            cname = args[1]
            bases = [a.paren(P_COND) for a in args[2:]]
            bases += ["%s=%s" % (k.s.strip("'\""), v.paren(P_COND))
                      for k, v in kwargs]
            if star is not None and not isinstance(star, Null):
                bases.append("*" + star.paren(P_UNARY))
            if dstar is not None and not isinstance(dstar, Null):
                bases.append("**" + dstar.paren(P_UNARY))
            st.append(ClassDef(body.scope, cname.s.strip("'\""), bases))
            return i + 1
        if n_pos == 1 and not kwargs and star is None \
                and isinstance(args[0], (Func, ClassDef, Decorated)):
            st.append(Decorated(args[0], fn))
            return i + 1

        if fn.s == "super" and len(args) == 2 and not kwargs \
                and star is None and args[0].s == "__class__" \
                and args[1].s == self.scope.local(0):
            st.append(E("super()", P_TRAILER))
            return i + 1

        parts = [(a.paren(P_COND), a.line) for a in args]
        if star is not None and not isinstance(star, Null):
            parts.append(("*" + star.paren(P_UNARY), star.line))
        parts += [("%s=%s" % (k.s.strip("'\""), v.paren(P_COND)), k.line)
                  for k, v in kwargs]
        if dstar is not None and not isinstance(dstar, Null):
            parts.append(("**" + dstar.paren(P_UNARY), dstar.line))
        inner = join_parts(parts, fn.line, INDENT)
        out = E("%s(%s)" % (fn.paren(P_TRAILER), inner), P_TRAILER)
        out.line = fn.line
        st.append(out)
        return i + 1


# ---------------------------------------------------------------------------
# composite stack values
# ---------------------------------------------------------------------------

class Tup(E):
    __slots__ = ("items",)

    def __init__(self, items, base=None):
        self.items = list(items)
        if len(items) == 1:
            text = "(%s,)" % items[0].paren(P_COND + 1)
        elif items:
            text = "(%s)" % join_parts(
                [(v.paren(P_COND + 1), v.line) for v in items], base, INDENT)
        else:
            text = "()"
        E.__init__(self, text, P_ATOM)
        self.line = base if items else None
        self.off = items[0].off if items else None


class Dict(E):
    __slots__ = ("items", "base")

    def __init__(self, items, base=None):
        self.items = list(items)
        E.__init__(self, "{}", P_ATOM)
        self.base = base
        self.line = base
        self._render()

    def add(self, key, val):
        self.items.append((key, val))
        self._render()

    def _render(self):
        parts = [("%s: %s" % (k.paren(P_COND), v.paren(P_COND)), v.line)
                 for k, v in self.items]
        self.s = "{%s}" % join_parts(parts, self.base, INDENT)

    def pairs_by_key(self):
        out = {}
        for k, v in self.items:
            out[k.s.strip("'\"")] = v
        return out


class Aug(E):
    """An in-place binary op, which may turn out to be an augmented assign."""

    __slots__ = ()

    def __init__(self, lhs, op, rhs):
        E.__init__(self, "%s %s %s" % (lhs.paren(P_ADD), op[:-1],
                                       rhs.paren(P_ADD + 1)), P_ADD)
        self.lhs = lhs
        self.op = op
        self.rhs = rhs


class ClassDef(E):
    __slots__ = ("scope", "cname", "bases")

    def __init__(self, scope, cname, bases):
        self.scope = scope
        self.cname = cname
        self.bases = bases
        E.__init__(self, "<class %s>" % cname, P_ATOM)


class Decorated(E):
    __slots__ = ("inner", "deco")

    def __init__(self, inner, deco):
        self.inner = inner
        self.deco = deco
        E.__init__(self, "<decorated>", P_ATOM)

    def decorators(self):
        out = [self.deco]
        node = self.inner
        while isinstance(node, Decorated):
            out.append(node.deco)
            node = node.inner
        return list(reversed(out)), node


class Comp(E):
    """A comprehension scope, rendered once its iterable arrives via CALL."""

    __slots__ = ("scope", "dec")

    def __init__(self, scope, dec):
        self.scope = scope
        self.dec = dec
        E.__init__(self, "<comprehension>", P_ATOM)

    def render(self, iterable):
        value, clauses = self.dec.comprehension(self.scope)
        # The outermost iterable is passed in as an argument; it follows any
        # closure cells in the slot order.
        arg = self.scope.local(len(self.scope.closure_names))
        if clauses and clauses[0].endswith(arg):
            clauses[0] = clauses[0][:-len(arg)] + iterable.paren(P_OR)
        inner = "%s %s" % (value, " ".join(clauses))
        kind = self.scope.name
        if kind == "<listcomp>":
            return "[%s]" % inner
        if kind == "<setcomp>" or kind == "<dictcomp>":
            return "{%s}" % inner
        return "(%s)" % inner


def const_repr(obj):
    if obj is Ellipsis:
        return "..."
    return repr(obj)


# ---------------------------------------------------------------------------
# scope driver
# ---------------------------------------------------------------------------

class Decompiler(object):
    def __init__(self, gq):
        self.gq = gq

    # -- bodies ------------------------------------------------------------

    @staticmethod
    def empty_statement_lines(rc):
        """Source lines of statements that compiled to nothing.

        A lone constant -- a docstring, most often -- leaves only an entry in
        the line table, so it shows up as two entries at the same offset.
        """
        table = mpy_core.decode_line_info(rc.line_info)
        out = []
        for n in range(1, len(table) - 1):
            if table[n][0] == table[n + 1][0] and table[n][1] != table[n + 1][1]:
                out.append(table[n][1])
        return out

    def body(self, scope):
        """Decompile a scope's bytecode into statement lines."""
        w = Walker(self, scope)
        w.dec = self
        n = len(w.ins)
        if scope.kind == "class" and n >= 2 \
                and w.ins[n - 1].name == "RETURN_VALUE" \
                and w.ins[n - 2].name in ("LOAD_DEREF", "LOAD_FAST",
                                          "LOAD_FAST_N"):
            scope.name_slot(w.ins[n - 2].arg, "__class__")
            n -= 2
        elif n >= 2 and w.ins[n - 1].name == "RETURN_VALUE" \
                and w.ins[n - 2].name == "LOAD_CONST_NONE":
            n -= 2
            w.has_implicit_return = True
        w.scope_end = n
        w.outer_used = {}
        lines = w.run(0, n, [], wants_label=w.has_implicit_return)
        if w.hdr_used:
            # Run again: now that the no-code headers have been counted, the
            # leading line-table entries at each offset can be handed out
            # correctly (the earliest ones belong to docstrings).
            for rel, used in w.hdr_used.items():
                total = len([1 for o, _ in w.lines_map.table if o == rel])
                if rel == 0:
                    total -= 1
                w.hdr_base[rel] = max(0, total - 1 - used)
            w.hdr_used = {}
            w.outer_used = {}
            lines = w.run(0, n, [], wants_label=w.has_implicit_return)
        decls = []
        n_cells = len(scope.closure_names)
        nonlocals = sorted(set(
            scope.local(s) for s in scope.stored_cells if s < n_cells))
        if nonlocals and scope.kind == "function":
            decls.append("nonlocal %s" % ", ".join(nonlocals))
        if scope.global_names:
            decls.append("global %s" % ", ".join(
                sorted(_safe_name(g) for g in scope.global_names)))
        lines = decls + lines
        used = set(_lineno(l) for l in lines)
        for line in self.empty_statement_lines(scope.rc):
            if line in used:
                continue          # a block header (while/try) also emits no code
            at = len(lines)
            for n, l in enumerate(lines):
                if (_lineno(l) or 0) > line:
                    at = n
                    break
            if at < len(lines) and lines[at].startswith(INDENT):
                continue                      # would land inside a nested block
            lines.insert(at, Line("''", line, optional=True))
        return lines

    def lambda_body(self, scope):
        w = Walker(self, scope)
        st = []
        n = len(w.ins) - 1                     # drop the trailing RETURN_VALUE
        if scope.is_generator and n >= 2 \
                and w.ins[n - 1].name == "LOAD_CONST_NONE" \
                and w.ins[n - 2].name == "POP_TOP":
            # A generator lambda discards its body value and returns None.
            n -= 2
        lines = w.run(0, n, st)
        if lines or len(st) != 1:
            raise DecompileError("lambda body is not a single expression")
        return st[0].paren(P_COND)

    def comprehension(self, scope):
        w = Walker(self, scope)
        w.comp_clauses = []
        n = len(w.ins)
        if w.ins[n - 1].name == "RETURN_VALUE":
            n -= 1
            if w.ins[n - 1].name == "LOAD_CONST_NONE":
                n -= 1
        w.run(0, n, [])
        if w.comp_value is None:
            raise DecompileError("no element expression in %s" % scope.name)
        return w.comp_value, w.comp_clauses

    # -- statements --------------------------------------------------------

    def def_lines(self, value, name):
        """Render ``value`` (a Func/ClassDef/Decorated) bound to *name*."""
        decorators = []
        if isinstance(value, Decorated):
            decorators, value = value.decorators()
        out = ["@%s" % d.paren(P_TRAILER) for d in decorators]
        if isinstance(value, ClassDef):
            scope = value.scope
            scope.kind = "class"
            head = "class %s" % name
            if value.bases:
                head += "(%s)" % ", ".join(value.bases)
            out.append(head + ":")
            body = self.class_body(scope)
        else:
            scope = value.scope
            scope.kind = "function"
            out.append("def %s(%s):" % (
                name, signature(scope, value.defaults, value.kwdefaults)))
            body = self.body(scope)
        out.extend(_indent(body or ["pass"]))
        return out

    def class_body(self, scope):
        lines = self.body(scope)
        # Drop the compiler-generated __module__/__qualname__ prologue.
        while lines and (lines[0].startswith("__module__ = ")
                         or lines[0].startswith("__qualname__ = ")):
            lines.pop(0)
        return lines


def decompile(gq, rc, source_name=None):
    """Decompile a whole .mpy module into Python source text."""
    scope = Scope(gq, rc, kind="module")
    dec = Decompiler(gq)
    lines = place(dec.body(scope))
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines) + ("\n" if lines else "")
