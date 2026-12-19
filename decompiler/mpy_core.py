#!/usr/bin/env python3
"""
Pure-Python, dependency-free reader/disassembler for MicroPython .mpy files.

Supports the two bytecode versions found in the LEGO hub dumps:

  * MPY v3  - MicroPython v1.9.x  (tools/mpy-tool.py from v1.9.4)
  * MPY v5  - MicroPython v1.12+  (tools/mpy-tool.py from v1.12)

The readers are direct ports of the corresponding MicroPython
``tools/mpy-tool.py`` logic, so qstr windows, preludes, object tables and
opcode encodings are handled exactly as the original tools do.

No third-party modules and no data files: the one table the format needs,
MPY v5's static qstr pool, is embedded below.
"""

from __future__ import print_function

import io
import os
import sys

# ---------------------------------------------------------------------------
# constants
# ---------------------------------------------------------------------------

MP_CODE_BYTECODE = 2
MP_CODE_NATIVE_PY = 3
MP_CODE_NATIVE_VIPER = 4
MP_CODE_NATIVE_ASM = 5

FMT_BYTE = 0
FMT_QSTR = 1
FMT_VAR_UINT = 2
FMT_OFFSET = 3

MP_BC_MASK_EXTRA_BYTE = 0x9E

MPY_VERSIONS = (3, 5)


class MPYError(Exception):
    pass


class QStr(object):
    __slots__ = ("str",)

    def __init__(self, s):
        self.str = s

    def __repr__(self):
        return "QStr(%r)" % self.str


class RawCode(object):
    """Common representation produced by both readers."""

    def __init__(self, bytecode, qstrs, objs, raw_codes, code_kind=MP_CODE_BYTECODE):
        self.bytecode = bytecode          # bytearray with qstr slots patched in
        self.qstrs = qstrs                # list of qstr indices/objects (arg names)
        self.objs = objs                  # constant table
        self.raw_codes = raw_codes        # nested RawCode objects
        self.code_kind = code_kind
        self.simple_name = None           # QStr or int
        self.source_file = None           # QStr or int
        self.prelude = None               # (n_state, n_exc, flags, n_pos, n_kwonly, n_def)
        self.opcode_start = 0             # index of first real opcode in .bytecode
        self.mpy_version = None
        self.feature_flags = 0
        self.smallint_bits = 31
        self.qstr_win_size = None
        self.native_data = b""
        self.line_info = b""           # the code_info line-number table
        self.code_start = 0            # offset the line table counts from


# ---------------------------------------------------------------------------
# shared byte helpers
# ---------------------------------------------------------------------------


def read_byte(f):
    b = f.read(1)
    if not b:
        raise MPYError("unexpected EOF")
    if isinstance(b, bytes):
        return b[0]
    return ord(b)


def read_uint(f):
    """MicroPython's unsigned varint: 7 data bits per byte, big-endian groups."""
    i = 0
    while True:
        b = read_byte(f)
        i = (i << 7) | (b & 0x7F)
        if not (b & 0x80):
            break
    return i


def decode_uint(buf, ip):
    unum = 0
    while True:
        if ip >= len(buf):
            raise MPYError("EOF decoding uint")
        val = buf[ip]
        ip += 1
        unum = (unum << 7) | (val & 0x7F)
        if not (val & 0x80):
            break
    return ip, unum


def read_obj(f):
    obj_type = f.read(1)
    if not obj_type:
        raise MPYError("unexpected EOF in object table")
    if isinstance(obj_type, bytes):
        tag = obj_type[0:1]
    else:
        tag = chr(obj_type)
    if tag == b"e" or tag == "e":
        return Ellipsis
    buf = f.read(read_uint(f))
    if tag == b"s" or tag == "s":
        return buf.decode("utf-8", "replace")
    if tag == b"b" or tag == "b":
        return bytes(buf)
    if tag == b"i" or tag == "i":
        try:
            return int(buf.decode("ascii", "replace"), 10)
        except ValueError:
            return buf
    if tag in (b"f", b"c", "f", "c"):
        try:
            s = buf.decode("ascii", "replace")
            return float(s) if tag in (b"f", "f") else complex(s)
        except ValueError:
            return buf
    return ("unknown_obj", tag, bytes(buf))


# MicroPython v1.12's static qstr pool (py/makeqstrdata.py, static_qstr_list).
# MPY v5 encodes a reference to one of these as a zero length followed by the
# index, so the exact order is part of the file format.
STATIC_QSTRS = [
    '', '__dir__', '\n', ' ', '*', '/', '<module>', '_', '__call__',
    '__class__', '__delitem__', '__enter__', '__exit__', '__getattr__',
    '__getitem__', '__hash__', '__init__', '__int__', '__iter__', '__len__',
    '__main__', '__module__', '__name__', '__new__', '__next__',
    '__qualname__', '__repr__', '__setitem__', '__str__', 'ArithmeticError',
    'AssertionError', 'AttributeError', 'BaseException', 'EOFError',
    'Ellipsis', 'Exception', 'GeneratorExit', 'ImportError',
    'IndentationError', 'IndexError', 'KeyError', 'KeyboardInterrupt',
    'LookupError', 'MemoryError', 'NameError', 'NoneType',
    'NotImplementedError', 'OSError', 'OverflowError', 'RuntimeError',
    'StopIteration', 'SyntaxError', 'SystemExit', 'TypeError', 'ValueError',
    'ZeroDivisionError', 'abs', 'all', 'any', 'append', 'args', 'bool',
    'builtins', 'bytearray', 'bytecode', 'bytes', 'callable', 'chr',
    'classmethod', 'clear', 'close', 'const', 'copy', 'count', 'dict',
    'dir', 'divmod', 'end', 'endswith', 'eval', 'exec', 'extend', 'find',
    'format', 'from_bytes', 'get', 'getattr', 'globals', 'hasattr', 'hash',
    'id', 'index', 'insert', 'int', 'isalpha', 'isdigit', 'isinstance',
    'islower', 'isspace', 'issubclass', 'isupper', 'items', 'iter', 'join',
    'key', 'keys', 'len', 'list', 'little', 'locals', 'lower', 'lstrip',
    'main', 'map', 'micropython', 'next', 'object', 'open', 'ord', 'pop',
    'popitem', 'pow', 'print', 'range', 'read', 'readinto', 'readline',
    'remove', 'replace', 'repr', 'reverse', 'rfind', 'rindex', 'round',
    'rsplit', 'rstrip', 'self', 'send', 'sep', 'set', 'setattr',
    'setdefault', 'sort', 'sorted', 'split', 'start', 'startswith',
    'staticmethod', 'step', 'stop', 'str', 'strip', 'sum', 'super', 'throw',
    'to_bytes', 'tuple', 'type', 'update', 'upper', 'utf-8', 'value',
    'values', 'write', 'zip',
]


def _static_qstr_list():
    return STATIC_QSTRS


def _set_version(rc, ver, feature, smallint, win_size):
    """Propagate file-level metadata to a RawCode and all of its children."""
    rc.mpy_version = ver
    rc.feature_flags = feature
    rc.smallint_bits = smallint
    rc.qstr_win_size = win_size
    for child in rc.raw_codes:
        _set_version(child, ver, feature, smallint, win_size)


class QStrWindow(object):
    def __init__(self, size):
        self.window = []
        self.size = max(1, size)

    def push(self, val):
        self.window = [val] + self.window[: self.size - 1]

    def access(self, idx):
        if idx >= len(self.window):
            raise MPYError("qstr window index out of range")
        val = self.window[idx]
        self.window = [val] + self.window[:idx] + self.window[idx + 1 :]
        return val


# ===========================================================================
# MPY v3  (MicroPython 1.9.x)
# ===========================================================================

# v3 opcode format table verbatim from v1.9.4 tools/mpy-tool.py / py/bc.c
def _make_v3_opcode_format():
    def OC4(a, b, c, d):
        return a | (b << 2) | (c << 4) | (d << 6)

    U = B = 0
    Q = 1
    V = 2
    O = 3
    groups = [
        OC4(U, U, U, U), OC4(U, U, U, U), OC4(U, U, U, U), OC4(U, U, U, U),  # 0x00-0x0f
        OC4(B, B, B, U), OC4(V, U, Q, V), OC4(B, V, V, Q), OC4(Q, Q, Q, Q),  # 0x10-0x1f
        OC4(B, B, V, V), OC4(Q, Q, Q, B), OC4(V, V, Q, Q), OC4(U, U, U, U),  # 0x20-0x2f
        OC4(B, B, B, B), OC4(B, O, O, O), OC4(O, O, U, U), OC4(U, O, B, O),  # 0x30-0x3f
        OC4(O, B, B, O), OC4(B, B, O, B), OC4(U, U, U, U), OC4(U, U, U, U),  # 0x40-0x4f
        OC4(V, V, U, V), OC4(B, U, V, V), OC4(V, V, V, B), OC4(B, B, B, U),  # 0x50-0x5f
        OC4(V, V, V, V), OC4(V, V, V, V), OC4(Q, Q, B, U), OC4(U, U, U, U),  # 0x60-0x6f
    ]
    assert len(groups) == 28
    # 0x70-0xaf: small-int / fast-local multi ops (single byte)
    groups += [OC4(B, B, B, B)] * 16
    # 0xb0-0xd3: byte/uint multi and binary ops
    groups += [OC4(B, B, B, B)] * 9
    # 0xd4-0xd7: special case (0xd7 carries a var-uint)
    groups += [OC4(U, U, U, B)]
    # 0xd8-0xf7: byte/uint multi and binary ops
    groups += [OC4(B, B, B, B)] * 8
    # 0xf8-0xff: varuint
    groups += [OC4(U, U, U, U)] * 2
    assert len(groups) == 64
    return bytes(groups)


V3_OPCODE_FORMAT = _make_v3_opcode_format()

# extra-byte opcodes in v3
V3_MAKE_CLOSURE = 0x62
V3_MAKE_CLOSURE_DEFARGS = 0x63
V3_RAISE_VARARGS = 0x5C
V3_LOAD_NAME = 0x1B
V3_LOAD_GLOBAL = 0x1C
V3_LOAD_ATTR = 0x1D
V3_LOAD_METHOD = 0x1E
V3_STORE_ATTR = 0x26


def v3_opcode_format(bytecode, ip, cache_enabled=False):
    """Return (format, size) for the opcode at *ip* (MPY v3)."""
    opcode = bytecode[ip]
    ip_start = ip
    f = (V3_OPCODE_FORMAT[opcode >> 2] >> (2 * (opcode & 3))) & 3
    if f == FMT_QSTR:
        ip += 3
    else:
        extra = (
            opcode == V3_RAISE_VARARGS
            or opcode == V3_MAKE_CLOSURE
            or opcode == V3_MAKE_CLOSURE_DEFARGS
            or (cache_enabled and opcode in (
                V3_LOAD_NAME, V3_LOAD_GLOBAL, V3_LOAD_ATTR, V3_LOAD_METHOD,
                V3_STORE_ATTR))
        )
        ip += 1
        if f == FMT_VAR_UINT:
            while ip < len(bytecode) and (bytecode[ip] & 0x80):
                ip += 1
            ip += 1
        elif f == FMT_OFFSET:
            ip += 2
        ip += 1 if extra else 0
    return f, ip - ip_start


def v3_extract_prelude(bytecode):
    ip = 0
    ip, n_state = decode_uint(bytecode, ip)
    ip, n_exc_stack = decode_uint(bytecode, ip)
    scope_flags = bytecode[ip]; ip += 1
    n_pos_args = bytecode[ip]; ip += 1
    n_kwonly_args = bytecode[ip]; ip += 1
    n_def_pos_args = bytecode[ip]; ip += 1
    ip2, code_info_size = decode_uint(bytecode, ip)
    info_end = ip + code_info_size
    ip += code_info_size
    while ip < len(bytecode) and bytecode[ip] != 0xFF:
        ip += 1
    ip += 1
    prelude = (n_state, n_exc_stack, scope_flags, n_pos_args,
               n_kwonly_args, n_def_pos_args)
    return ip, ip2, prelude, bytes(bytecode[ip2 + 4:info_end]), info_end


class V3Reader(object):
    """Reader for MPY version 3 (MicroPython 1.9.x)."""

    def __init__(self, data):
        self.f = io.BytesIO(data)
        self.gq = []                 # sequential qstr list, as mpy-tool does

    def read_qstr(self):
        ln = read_uint(self.f)
        data = self.f.read(ln)
        if len(data) != ln:
            raise MPYError("unexpected EOF reading qstr")
        s = data.decode("utf-8", "replace")
        self.gq.append(QStr(s))
        return len(self.gq) - 1

    def read_qstr_and_pack(self, bc, ip):
        qst = self.read_qstr()
        bc[ip] = qst & 0xFF
        bc[ip + 1] = (qst >> 8) & 0xFF
        return qst

    def read_bytecode_qstrs(self, bc, ip, cache_enabled):
        while ip < len(bc):
            f, sz = v3_opcode_format(bc, ip, cache_enabled)
            if f == FMT_QSTR:
                self.read_qstr_and_pack(bc, ip + 1)
            ip += sz

    def read_raw_code(self, cache_enabled):
        bc_len = read_uint(self.f)
        bc = bytearray(self.f.read(bc_len))
        if len(bc) != bc_len:
            raise MPYError("unexpected EOF reading bytecode")
        ip, ip2, prelude, line_info, info_end = v3_extract_prelude(bc)
        simple_name = self.read_qstr_and_pack(bc, ip2)
        source_file = self.read_qstr_and_pack(bc, ip2 + 2)
        self.read_bytecode_qstrs(bc, ip, cache_enabled)
        n_obj = read_uint(self.f)
        n_raw_code = read_uint(self.f)
        qstrs = [self.read_qstr() for _ in range(prelude[3] + prelude[4])]
        objs = [read_obj(self.f) for _ in range(n_obj)]
        children = [self.read_raw_code(cache_enabled) for _ in range(n_raw_code)]

        rc = RawCode(bc, qstrs, objs, children)
        rc.simple_name = self.gq[simple_name] if isinstance(simple_name, int) else simple_name
        rc.source_file = self.gq[source_file] if isinstance(source_file, int) else source_file
        rc.prelude = prelude
        rc.opcode_start = ip
        rc.line_info = line_info
        # MPY v3 counts line-table offsets from the cell-info list, which the
        # v1.9.4 emitter writes through the bytecode (not the code-info) path.
        rc.code_start = info_end
        return rc

    def read_mpy(self):
        header = self.f.read(4)
        if len(header) < 4 or header[0:1] != b"M":
            raise MPYError("not a .mpy file")
        ver, feature, smallint = header[1], header[2], header[3]
        cache_enabled = bool(feature & 1)
        rc = self.read_raw_code(cache_enabled)
        _set_version(rc, ver, feature, smallint, None)
        return self.gq, rc, self.f.tell()


# ===========================================================================
# MPY v5  (MicroPython 1.12+)
# ===========================================================================

def v5_opcode_format(bytecode, ip, cache_enabled=False, count_var_uint=True):
    """Return (format, size) for the opcode at *ip* (MPY v5).

    ``count_var_uint`` mirrors mpy-tool: during loading the varint bytes are
    not yet in the buffer, so callers pass False and consume them explicitly.
    """
    opcode = bytecode[ip]
    ip_start = ip
    f = (0x000003A4 >> (2 * (opcode >> 4))) & 3
    if f == FMT_QSTR:
        if cache_enabled and opcode in (0x11, 0x12, 0x13, 0x18):
            ip += 1
        ip += 3
    else:
        extra = (opcode & MP_BC_MASK_EXTRA_BYTE) == 0
        ip += 1
        if f == FMT_VAR_UINT and count_var_uint:
            while ip < len(bytecode) and (bytecode[ip] & 0x80):
                ip += 1
            ip += 1
        elif f == FMT_OFFSET:
            ip += 2
        ip += 1 if extra else 0
    return f, ip - ip_start


class V5Buffer(object):
    """Growable bytecode buffer used while loading a v5 raw-code block."""

    def __init__(self, expected):
        self.buf = bytearray(max(0, expected))
        self.idx = 0

    def append(self, b):
        if self.idx >= len(self.buf):
            self.buf.extend(b"\x00" * (self.idx - len(self.buf) + 1))
        self.buf[self.idx] = b
        self.idx += 1

    def is_full(self):
        return self.idx >= self._expected

    @property
    def _expected(self):
        return getattr(self, "expected", len(self.buf))


def _read_prelude_sig(read_b):
    z = read_b()
    S = (z >> 3) & 0xF
    E = (z >> 2) & 0x1
    F = 0
    A = z & 0x3
    K = 0
    D = 0
    n = 0
    while z & 0x80:
        z = read_b()
        S |= (z & 0x30) << (2 * n)
        E |= (z & 0x02) << n
        F |= ((z & 0x40) >> 6) << n
        A |= (z & 0x4) << n
        K |= ((z & 0x08) >> 3) << n
        D |= (z & 0x1) << n
        n += 1
    return S + 1, E, F, A, K, D


def _read_prelude_size(read_b):
    I = 0
    C = 0
    n = 0
    while True:
        z = read_b()
        I |= ((z & 0x7E) >> 1) << (6 * n)
        C |= (z & 1) << n
        if not (z & 0x80):
            break
        n += 1
    return I, C


class V5Reader(object):
    """Reader for MPY version 5 (MicroPython 1.12+)."""

    def __init__(self, data):
        self.f = io.BytesIO(data)
        self.gq = [None] + [QStr(s) for s in _static_qstr_list()]
        self.cache_enabled = False
        self.unicode = False

    def read_qstr(self, win):
        ln = read_uint(self.f)
        if ln == 0:
            idx = read_byte(self.f)
            if idx >= len(self.gq) or self.gq[idx] is None:
                return idx
            return idx
        if ln & 1:
            return win.access(ln >> 1)
        ln >>= 1
        data = self.f.read(ln)
        if len(data) != ln:
            raise MPYError("unexpected EOF reading qstr")
        s = data.decode("utf-8", "replace")
        self.gq.append(QStr(s))
        win.push(len(self.gq) - 1)
        return len(self.gq) - 1

    def read_qstr_and_pack(self, buf, win):
        qst = self.read_qstr(win)
        buf.append(qst & 0xFF)
        buf.append((qst >> 8) & 0xFF)
        return qst

    def read_bytecode(self, buf, win, expected):
        while buf.idx < expected:
            op = read_byte(self.f)
            buf.append(op)
            f, sz = v5_opcode_format(buf.buf, buf.idx - 1, self.cache_enabled,
                                     count_var_uint=False)
            sz -= 1
            if f == FMT_QSTR:
                self.read_qstr_and_pack(buf, win)
                sz -= 2
            elif f == FMT_VAR_UINT:
                while True:
                    b = read_byte(self.f)
                    buf.append(b)
                    if not (b & 0x80):
                        break
            for _ in range(max(0, sz)):
                buf.append(read_byte(self.f))

    def read_prelude(self, buf, win):
        def rb():
            b = read_byte(self.f)
            buf.append(b)
            return b
        prelude = _read_prelude_sig(rb)
        n_info, n_cell = _read_prelude_size(rb)
        simple_name = self.read_qstr_and_pack(buf, win)
        source_file = self.read_qstr_and_pack(buf, win)
        info_start = buf.idx
        for _ in range(max(0, n_info - 4 + n_cell)):
            rb()
        opcode_start = buf.idx
        line_info = bytes(buf.buf[info_start:info_start + max(0, n_info - 4)])
        return prelude, simple_name, source_file, opcode_start, line_info

    def read_raw_code(self, win):
        kind_len = read_uint(self.f)
        kind = (kind_len & 3) + MP_CODE_BYTECODE
        fun_len = kind_len >> 2
        buf = V5Buffer(fun_len)
        prelude = None
        simple_name = None
        source_file = None
        opcode_start = 0
        line_info = b""

        if kind == MP_CODE_BYTECODE:
            (prelude, simple_name, source_file, opcode_start,
             line_info) = self.read_prelude(buf, win)
            self.read_bytecode(buf, win, fun_len)
        else:
            data = self.f.read(fun_len)
            if len(data) != fun_len:
                raise MPYError("unexpected EOF reading native code")
            buf.buf = bytearray(data)
            buf.idx = len(data)
            if kind in (MP_CODE_NATIVE_PY, MP_CODE_NATIVE_VIPER):
                n_links = read_uint(self.f)
                for _ in range(n_links):
                    read_uint(self.f)           # offset
                    self.read_qstr(win)        # qstr link
            if kind == MP_CODE_NATIVE_PY:
                read_uint(self.f)               # prelude offset
                self.read_qstr(win)             # simple name
                self.read_qstr(win)             # source file
            else:
                read_uint(self.f)               # scope flags
                if kind == MP_CODE_NATIVE_ASM:
                    read_uint(self.f)           # n_pos_args
                    read_uint(self.f)           # type sig

        n_obj = read_uint(self.f)
        n_raw_code = read_uint(self.f)
        n_local = (prelude[3] + prelude[4]) if prelude else 0
        qstrs = [self.read_qstr(win) for _ in range(n_local)]
        objs = [read_obj(self.f) for _ in range(n_obj)]
        children = [self.read_raw_code(win) for _ in range(n_raw_code)]

        rc = RawCode(bytes(buf.buf[:buf.idx]), qstrs, objs, children, kind)
        if prelude is not None:
            rc.simple_name = self.gq[simple_name] if isinstance(simple_name, int) else simple_name
            rc.source_file = self.gq[source_file] if isinstance(source_file, int) else source_file
            rc.prelude = prelude
            rc.opcode_start = opcode_start
            rc.line_info = line_info
            rc.code_start = opcode_start
        else:
            rc.native_data = bytes(buf.buf[:buf.idx])
        return rc

    def read_mpy(self):
        header = self.f.read(4)
        if len(header) < 4 or header[0:1] != b"M":
            raise MPYError("not a .mpy file")
        ver, feature, smallint = header[1], header[2], header[3]
        self.cache_enabled = bool(feature & 1)
        self.unicode = bool(feature & 2)
        win_size = read_uint(self.f)
        win = QStrWindow(win_size)
        rc = self.read_raw_code(win)
        _set_version(rc, ver, feature, smallint, win_size)
        return self.gq, rc, self.f.tell()


# ===========================================================================
# public reader
# ===========================================================================


def read_mpy(data):
    """Parse .mpy *data*, returning (global_qstrs, raw_code, bytes_consumed)."""
    if len(data) < 4 or data[0:1] != b"M":
        raise MPYError("not a .mpy file")
    version = data[1]
    if version == 3:
        return V3Reader(data).read_mpy()
    if version == 5:
        return V5Reader(data).read_mpy()
    raise MPYError("unsupported MPY version %d (supported: %s)" %
                   (version, ", ".join(str(v) for v in MPY_VERSIONS)))


def read_mpy_file(path):
    with open(path, "rb") as f:
        data = f.read()
    return read_mpy(data)


def qstr_str(gq, qst):
    if hasattr(qst, "str"):
        return qst.str
    if isinstance(qst, int):
        if 0 <= qst < len(gq) and gq[qst] is not None:
            return gq[qst].str
        return "qstr_%d" % qst
    return str(qst)


# ---------------------------------------------------------------------------
# opcode names / disassembler
# ---------------------------------------------------------------------------

UNARY_NAMES = ["UNARY_POSITIVE", "UNARY_NEGATIVE", "UNARY_INVERT", "UNARY_NOT"]

BINARY_NAMES_V3 = [
    "LESS", "MORE", "EQUAL", "LESS_EQUAL", "MORE_EQUAL", "NOT_EQUAL",
    "IN", "IS", "EXCEPTION_MATCH",
    "INPLACE_OR", "INPLACE_XOR", "INPLACE_AND", "INPLACE_LSHIFT",
    "INPLACE_RSHIFT", "INPLACE_ADD", "INPLACE_SUBTRACT", "INPLACE_MULTIPLY",
    "INPLACE_FLOOR_DIVIDE", "INPLACE_TRUE_DIVIDE", "INPLACE_MODULO",
    "INPLACE_POWER", "OR", "XOR", "AND", "LSHIFT", "RSHIFT", "ADD",
    "SUBTRACT", "MULTIPLY", "FLOOR_DIVIDE", "TRUE_DIVIDE", "MODULO", "POWER",
]

BINARY_NAMES_V5 = [
    "LESS", "MORE", "EQUAL", "LESS_EQUAL", "MORE_EQUAL", "NOT_EQUAL",
    "IN", "IS", "EXCEPTION_MATCH",
    "INPLACE_OR", "INPLACE_XOR", "INPLACE_AND", "INPLACE_LSHIFT",
    "INPLACE_RSHIFT", "INPLACE_ADD", "INPLACE_SUBTRACT", "INPLACE_MULTIPLY",
    "INPLACE_MAT_MULTIPLY", "INPLACE_FLOOR_DIVIDE", "INPLACE_TRUE_DIVIDE",
    "INPLACE_MODULO", "INPLACE_POWER", "OR", "XOR", "AND", "LSHIFT", "RSHIFT",
    "ADD", "SUBTRACT", "MULTIPLY", "MAT_MULTIPLY", "FLOOR_DIVIDE",
    "TRUE_DIVIDE", "MODULO", "POWER",
]

# v3 opcode number -> (name, format)
V3_OPCODES = {
    0x10: ("LOAD_CONST_FALSE", "none"),
    0x11: ("LOAD_CONST_NONE", "none"),
    0x12: ("LOAD_CONST_TRUE", "none"),
    0x14: ("LOAD_CONST_SMALL_INT", "signed"),
    0x16: ("LOAD_CONST_STRING", "qstr"),
    0x17: ("LOAD_CONST_OBJ", "varuint"),
    0x18: ("LOAD_NULL", "none"),
    0x19: ("LOAD_FAST_N", "varuint"),
    0x1A: ("LOAD_DEREF", "varuint"),
    0x1B: ("LOAD_NAME", "qstr"),
    0x1C: ("LOAD_GLOBAL", "qstr"),
    0x1D: ("LOAD_ATTR", "qstr"),
    0x1E: ("LOAD_METHOD", "qstr"),
    0x1F: ("LOAD_SUPER_METHOD", "qstr"),
    0x20: ("LOAD_BUILD_CLASS", "none"),
    0x21: ("LOAD_SUBSCR", "none"),
    0x22: ("STORE_FAST_N", "varuint"),
    0x23: ("STORE_DEREF", "varuint"),
    0x24: ("STORE_NAME", "qstr"),
    0x25: ("STORE_GLOBAL", "qstr"),
    0x26: ("STORE_ATTR", "qstr"),
    0x27: ("STORE_SUBSCR", "none"),
    0x28: ("DELETE_FAST", "varuint"),
    0x29: ("DELETE_DEREF", "varuint"),
    0x2A: ("DELETE_NAME", "qstr"),
    0x2B: ("DELETE_GLOBAL", "qstr"),
    0x30: ("DUP_TOP", "none"),
    0x31: ("DUP_TOP_TWO", "none"),
    0x32: ("POP_TOP", "none"),
    0x33: ("ROT_TWO", "none"),
    0x34: ("ROT_THREE", "none"),
    0x35: ("JUMP", "offset"),
    0x36: ("POP_JUMP_IF_TRUE", "offset"),
    0x37: ("POP_JUMP_IF_FALSE", "offset"),
    0x38: ("JUMP_IF_TRUE_OR_POP", "offset"),
    0x39: ("JUMP_IF_FALSE_OR_POP", "offset"),
    0x3D: ("SETUP_WITH", "offset"),
    0x3E: ("WITH_CLEANUP", "none"),
    0x3F: ("SETUP_EXCEPT", "offset"),
    0x40: ("SETUP_FINALLY", "offset"),
    0x41: ("END_FINALLY", "none"),
    0x42: ("GET_ITER", "none"),
    0x43: ("FOR_ITER", "offset"),
    0x44: ("POP_BLOCK", "none"),
    0x45: ("POP_EXCEPT", "none"),
    0x46: ("UNWIND_JUMP", "offset"),
    0x47: ("GET_ITER_STACK", "none"),
    0x50: ("BUILD_TUPLE", "varuint"),
    0x51: ("BUILD_LIST", "varuint"),
    0x53: ("BUILD_MAP", "varuint"),
    0x54: ("STORE_MAP", "none"),
    0x56: ("BUILD_SET", "varuint"),
    0x57: ("STORE_COMP", "varuint"),
    0x58: ("BUILD_SLICE", "varuint"),
    0x59: ("UNPACK_SEQUENCE", "varuint"),
    0x5A: ("UNPACK_EX", "varuint"),
    0x5B: ("RETURN_VALUE", "none"),
    0x5C: ("RAISE_VARARGS", "byte"),
    0x5D: ("YIELD_VALUE", "none"),
    0x5E: ("YIELD_FROM", "none"),
    0x60: ("MAKE_FUNCTION", "varuint"),
    0x61: ("MAKE_FUNCTION_DEFARGS", "varuint"),
    0x62: ("MAKE_CLOSURE", "varuint"),
    0x63: ("MAKE_CLOSURE_DEFARGS", "varuint"),
    0x64: ("CALL_FUNCTION", "varuint"),
    0x65: ("CALL_FUNCTION_VAR_KW", "varuint"),
    0x66: ("CALL_METHOD", "varuint"),
    0x67: ("CALL_METHOD_VAR_KW", "varuint"),
    0x68: ("IMPORT_NAME", "qstr"),
    0x69: ("IMPORT_FROM", "qstr"),
    0x6A: ("IMPORT_STAR", "none"),
}

# v5 opcode number -> (name, format)
V5_OPCODES = {
    0x10: ("LOAD_CONST_STRING", "qstr"),
    0x11: ("LOAD_NAME", "qstr"),
    0x12: ("LOAD_GLOBAL", "qstr"),
    0x13: ("LOAD_ATTR", "qstr"),
    0x14: ("LOAD_METHOD", "qstr"),
    0x15: ("LOAD_SUPER_METHOD", "qstr"),
    0x16: ("STORE_NAME", "qstr"),
    0x17: ("STORE_GLOBAL", "qstr"),
    0x18: ("STORE_ATTR", "qstr"),
    0x19: ("DELETE_NAME", "qstr"),
    0x1A: ("DELETE_GLOBAL", "qstr"),
    0x1B: ("IMPORT_NAME", "qstr"),
    0x1C: ("IMPORT_FROM", "qstr"),
    0x20: ("MAKE_CLOSURE", "varuint"),
    0x21: ("MAKE_CLOSURE_DEFARGS", "varuint"),
    0x22: ("LOAD_CONST_SMALL_INT", "signed"),
    0x23: ("LOAD_CONST_OBJ", "varuint"),
    0x24: ("LOAD_FAST_N", "varuint"),
    0x25: ("LOAD_DEREF", "varuint"),
    0x26: ("STORE_FAST_N", "varuint"),
    0x27: ("STORE_DEREF", "varuint"),
    0x28: ("DELETE_FAST", "varuint"),
    0x29: ("DELETE_DEREF", "varuint"),
    0x2A: ("BUILD_TUPLE", "varuint"),
    0x2B: ("BUILD_LIST", "varuint"),
    0x2C: ("BUILD_MAP", "varuint"),
    0x2D: ("BUILD_SET", "varuint"),
    0x2E: ("BUILD_SLICE", "varuint"),
    0x2F: ("STORE_COMP", "varuint"),
    0x30: ("UNPACK_SEQUENCE", "varuint"),
    0x31: ("UNPACK_EX", "varuint"),
    0x32: ("MAKE_FUNCTION", "varuint"),
    0x33: ("MAKE_FUNCTION_DEFARGS", "varuint"),
    0x34: ("CALL_FUNCTION", "varuint"),
    0x35: ("CALL_FUNCTION_VAR_KW", "varuint"),
    0x36: ("CALL_METHOD", "varuint"),
    0x37: ("CALL_METHOD_VAR_KW", "varuint"),
    0x40: ("UNWIND_JUMP", "offset"),
    0x42: ("JUMP", "offset"),
    0x43: ("POP_JUMP_IF_TRUE", "offset"),
    0x44: ("POP_JUMP_IF_FALSE", "offset"),
    0x45: ("JUMP_IF_TRUE_OR_POP", "offset"),
    0x46: ("JUMP_IF_FALSE_OR_POP", "offset"),
    0x47: ("SETUP_WITH", "offset"),
    0x48: ("SETUP_EXCEPT", "offset"),
    0x49: ("SETUP_FINALLY", "offset"),
    0x4A: ("POP_EXCEPT_JUMP", "offset"),
    0x4B: ("FOR_ITER", "offset"),
    0x50: ("LOAD_CONST_FALSE", "none"),
    0x51: ("LOAD_CONST_NONE", "none"),
    0x52: ("LOAD_CONST_TRUE", "none"),
    0x53: ("LOAD_NULL", "none"),
    0x54: ("LOAD_BUILD_CLASS", "none"),
    0x55: ("LOAD_SUBSCR", "none"),
    0x56: ("STORE_SUBSCR", "none"),
    0x57: ("DUP_TOP", "none"),
    0x58: ("DUP_TOP_TWO", "none"),
    0x59: ("POP_TOP", "none"),
    0x5A: ("ROT_TWO", "none"),
    0x5B: ("ROT_THREE", "none"),
    0x5C: ("WITH_CLEANUP", "none"),
    0x5D: ("END_FINALLY", "none"),
    0x5E: ("GET_ITER", "none"),
    0x5F: ("GET_ITER_STACK", "none"),
    0x62: ("STORE_MAP", "none"),
    0x63: ("RETURN_VALUE", "none"),
    0x64: ("RAISE_LAST", "none"),
    0x65: ("RAISE_OBJ", "none"),
    0x66: ("RAISE_FROM", "none"),
    0x67: ("YIELD_VALUE", "none"),
    0x68: ("YIELD_FROM", "none"),
    0x69: ("IMPORT_STAR", "none"),
}


class Instr(object):
    __slots__ = ("off", "op", "name", "arg", "size", "target")

    def __init__(self, off, op, name, arg=None, size=1, target=None):
        self.off = off
        self.op = op
        self.name = name
        self.arg = arg
        self.size = size
        self.target = target

    def __repr__(self):
        if self.arg is None:
            return "%04x %s" % (self.off, self.name)
        return "%04x %s %r" % (self.off, self.name, self.arg)


def _decode_varuint(bc, ip):
    """In-bytecode varuint: 7 bits per byte, most significant group first."""
    val = 0
    while ip < len(bc):
        b = bc[ip]
        ip += 1
        val = (val << 7) | (b & 0x7F)
        if not (b & 0x80):
            break
    return val, ip


def _decode_signed(bc, ip):
    """LOAD_CONST_SMALL_INT's varint: same groups, sign taken from bit 0x40."""
    val = -1 if (ip < len(bc) and (bc[ip] & 0x40)) else 0
    while ip < len(bc):
        b = bc[ip]
        ip += 1
        val = (val << 7) | (b & 0x7F)
        if not (b & 0x80):
            break
    return val, ip


# Opcodes whose 16-bit label is written by emit_write_bytecode_byte_unsigned_label
# (plain forward delta) rather than the excess-0x8000 signed form.
V3_UNSIGNED_JUMPS = (0x3D, 0x3F, 0x40, 0x43)            # SETUP_WITH/EXCEPT/FINALLY, FOR_ITER
V5_UNSIGNED_JUMPS = (0x47, 0x48, 0x49, 0x4A, 0x4B)      # ... + POP_EXCEPT_JUMP, FOR_ITER


def _offset_target(off, raw, unsigned):
    """Both label forms are relative to ``off + 3`` (the ip after the 3-byte op).

    emitbc.c writes ``label - bytecode_offset - 3`` for unsigned labels and
    ``label - bytecode_offset - 3 + 0x8000`` for signed ones.
    """
    base = off + 3
    if unsigned:
        return base + raw
    return base + raw - 0x8000


def disassemble(gq, rc):
    """Disassemble one RawCode, returning a list of Instr."""
    if rc.code_kind != MP_CODE_BYTECODE:
        return []
    bc = bytes(rc.bytecode)
    version = rc.mpy_version or 5
    opcode_map = V3_OPCODES if version == 3 else V5_OPCODES
    cache = bool(rc.feature_flags & 1)
    ip = min(rc.opcode_start, len(bc))
    out = []
    while ip < len(bc):
        off = ip
        op = bc[ip]
        ip += 1
        name = None
        fmt = None
        arg = None

        if 0x70 <= op <= 0xAF and version == 5:
            name = "LOAD_CONST_SMALL_INT"
            arg = op - 0x70 - 16
        elif 0x70 <= op <= 0xAF and version == 3:
            name = "LOAD_CONST_SMALL_INT"
            arg = op - 0x70 - 16
        elif 0xB0 <= op <= 0xBF:
            name, arg = "LOAD_FAST", op - 0xB0
        elif 0xC0 <= op <= 0xCF:
            name, arg = "STORE_FAST", op - 0xC0
        elif 0xD0 <= op <= (0xD3 if version == 3 else 0xD6):
            name = UNARY_NAMES[op - 0xD0]
        elif 0xD7 <= op <= 0xFF:
            names = BINARY_NAMES_V3 if version == 3 else BINARY_NAMES_V5
            idx = op - 0xD7
            name = "BINARY_" + (names[idx] if idx < len(names) else "OP_%02X" % op)
        elif op in opcode_map:
            name, fmt = opcode_map[op]

        if name is None:
            name = "OP_%02X" % op
            # advance using the format table so we stay in sync
            f, sz = ((v3_opcode_format(bc, off, cache)) if version == 3
                     else (v5_opcode_format(bc, off, cache)))
            ip = off + sz
            out.append(Instr(off, op, name, None, ip - off))
            continue

        target = None
        if fmt == "qstr":
            if cache and op in ((0x1B, 0x1C, 0x1D, 0x1E, 0x26) if version == 3
                                else (0x11, 0x12, 0x13, 0x18)):
                if ip < len(bc):
                    ip += 1
            if ip + 1 < len(bc):
                qst = bc[ip] | (bc[ip + 1] << 8)
                ip += 2
                arg = qstr_str(gq, qst)
            else:
                arg = "<qstr?>"
                ip = len(bc)
        elif fmt == "varuint" or fmt == "byte":
            arg, ip = _decode_varuint(bc, ip)
            if fmt == "byte":
                arg = arg & 0xFF
            # some varuint ops carry an extra byte (closures / jumps)
            extra_ops = (0x62, 0x63) if version == 3 else (0x20, 0x21, 0x40)
            if op in extra_ops and ip < len(bc):
                extra = bc[ip]
                ip += 1
                arg = (arg, extra)
        elif fmt == "signed":
            arg, ip = _decode_signed(bc, ip)
        elif fmt == "offset":
            if ip + 1 < len(bc):
                raw = bc[ip] | (bc[ip + 1] << 8)
                ip += 2
                unsigned = op in (V3_UNSIGNED_JUMPS if version == 3
                                  else V5_UNSIGNED_JUMPS)
                target = _offset_target(off, raw, unsigned)
                arg = target
                # UNWIND_JUMP carries one extra byte (exception depth)
                if op == (0x46 if version == 3 else 0x40) and ip < len(bc):
                    extra = bc[ip]
                    ip += 1
                    arg = (target, extra)
            else:
                ip = len(bc)
                target = None
                arg = None

        out.append(Instr(off, op, name, arg, ip - off, target))

    return out


# ---------------------------------------------------------------------------
# text formatting helpers
# ---------------------------------------------------------------------------


def format_instr(ins):
    if ins.arg is None:
        return "%04x: %s" % (ins.off, ins.name)
    return "%04x: %s %s" % (ins.off, ins.name, ins.arg)


def disassemble_tree(gq, rc, indent=0):
    pad = "  " * indent
    lines = []
    name = qstr_str(gq, rc.simple_name) if rc.simple_name is not None else "<unknown>"
    src = qstr_str(gq, rc.source_file) if rc.source_file is not None else "<unknown>"
    lines.append("%sFile %s" % (pad, src))
    lines.append("%sScope %s" % (pad, name))
    if rc.prelude:
        lines.append("%sPrelude: n_state=%d n_exc=%d flags=%d n_pos=%d n_kwonly=%d n_def=%d" %
                     (pad, *rc.prelude))
    lines.append("%sQStrs: %s" % (pad, [qstr_str(gq, q) for q in rc.qstrs]))
    lines.append("%sObjs: %s" % (pad, [repr(o) for o in rc.objs]))
    lines.append("%sChildren: %d" % (pad, len(rc.raw_codes)))
    if rc.code_kind == MP_CODE_BYTECODE:
        for ins in disassemble(gq, rc):
            lines.append("%s  %s" % (pad, format_instr(ins)))
    else:
        lines.append("%s  <native code kind=%d len=%d>" %
                     (pad, rc.code_kind, len(rc.bytecode)))
    for i, child in enumerate(rc.raw_codes):
        lines.append("%s--- child[%d] ---" % (pad, i))
        lines.extend(disassemble_tree(gq, child, indent + 1))
    return lines


# ---------------------------------------------------------------------------
# source line numbers
# ---------------------------------------------------------------------------


def decode_line_info(line_info):
    """Decode a code_info line table into ``[(bytecode_offset, line), ...]``.

    The encoding (py/emitbc.c) stores (bytes_to_skip, lines_to_skip) deltas as
    either ``0b0LLBBBBB`` or ``0b1LLLBBBB 0bLLLLLLLL``, starting at line 1.
    """
    table = [(0, 1)]
    off = 0
    line = 1
    i = 0
    n = len(line_info)
    while i < n:
        b0 = line_info[i]
        if b0 & 0x80:
            if i + 1 >= n:
                break
            skip_bytes = b0 & 0x0F
            skip_lines = ((b0 << 4) & 0x700) | line_info[i + 1]
            i += 2
        else:
            skip_bytes = b0 & 0x1F
            skip_lines = (b0 >> 5) & 0x03
            i += 1
        off += skip_bytes
        line += skip_lines
        table.append((off, line))
    return table


class LineMap(object):
    """Maps a bytecode offset within a RawCode to its source line."""

    def __init__(self, rc):
        self.start = rc.code_start or rc.opcode_start
        self.table = decode_line_info(rc.line_info)

    def entries_at(self, off):
        """Every source line recorded at *off*, outermost statement first.

        Several statements share an offset when the outer ones emit no
        bytecode -- a docstring, or a ``while True:`` header.
        """
        rel = off - self.start
        lines = [l for o, l in self.table if o == rel]
        if rel == 0 and len(lines) > 1 and lines[0] == 1:
            lines = lines[1:]           # drop the synthetic start-of-scope entry
        return lines

    def line(self, off):
        rel = off - self.start
        best = self.table[0][1]
        for o, l in self.table:
            if o > rel:
                break
            best = l
        return best
