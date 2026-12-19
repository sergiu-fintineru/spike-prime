#!/usr/bin/env python3
"""Round-trip verification: decompile a .mpy, recompile it, compare the bytes.

Byte-for-byte equality is the only honest test that a decompiler recovered the
program, so this module drives mpy-cross over the output and diffs the result.
"""

from __future__ import print_function

import os
import subprocess
import sys
import tempfile

import mpy_core
import mpy_decompiler
from mpy_core import qstr_str

# MPY bytecode version -> the MicroPython release that emits it.
MPY_RELEASE = {3: "1.9.4", 5: "1.12"}


# How close a round trip came.
EXACT = "exact"          # identical bytes
BYTECODE = "bytecode"    # same code, only the line-number table differs
DIFFER = "differ"        # the code itself came back different
FAILED = "failed"        # could not be decompiled or recompiled


class Result(object):
    def __init__(self, path, ok, reason="", source=None,
                 original=None, rebuilt=None, match=FAILED):
        self.path = path
        self.ok = ok
        self.reason = reason
        self.source = source
        self.original = original
        self.rebuilt = rebuilt
        self.match = match

    def __str__(self):
        label = {EXACT: "EXACT ", BYTECODE: "SAME  ", DIFFER: "DIFFER",
                 FAILED: "FAILED"}[self.match]
        return "%s %s%s" % (label, self.path,
                            "" if self.ok else "  (" + self.reason + ")")


def compile_mpy(compiler, src_path, out_path, source_name=None, extra=()):
    cmd = [compiler, "-o", out_path]
    if source_name:
        cmd += ["-s", source_name]
    cmd += list(extra)
    cmd.append(src_path)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    out = p.communicate()[0]
    if p.returncode != 0:
        raise RuntimeError(out.decode("utf-8", "replace").strip())
    return out_path


def cross_flags(rc):
    """Reproduce the header flags the original file was built with."""
    flags = ["-msmall-int-bits=%d" % rc.smallint_bits]
    if not (rc.feature_flags & 2):
        flags.append("-mno-unicode")
    if rc.feature_flags & 1:
        flags.append("-mcache-lookup-bc")
    return flags


def _scopes(gq, rc, path="<module>", out=None):
    out = out if out is not None else []
    out.append((path, rc))
    for child in rc.raw_codes:
        _scopes(gq, child, path + "/" + qstr_str(gq, child.simple_name), out)
    return out


def compare(original, rebuilt):
    """Classify how close *rebuilt* is to *original*.

    Line numbers live in a separate table from the code, so a file that comes
    back with identical bytecode but a different table is reported separately
    -- the program was recovered, only its formatting was not.
    """
    if original == rebuilt:
        return EXACT, ""
    try:
        gq_a, rc_a, _ = mpy_core.read_mpy(original)
        gq_b, rc_b, _ = mpy_core.read_mpy(rebuilt)
    except Exception as exc:
        return DIFFER, "rebuilt file does not parse: %s" % exc
    a = _scopes(gq_a, rc_a)
    b = _scopes(gq_b, rc_b)
    if len(a) != len(b):
        return DIFFER, "%d scopes vs %d" % (len(a), len(b))
    for (name, x), (_, y) in zip(a, b):
        if bytes(x.bytecode[x.opcode_start:]) != bytes(y.bytecode[y.opcode_start:]):
            return DIFFER, "bytecode differs in %s" % name
    for (name, x), (_, y) in zip(a, b):
        if x.line_info != y.line_info:
            return BYTECODE, "same bytecode, line numbers differ in %s" % name
    return BYTECODE, "same bytecode, headers or qstr ids differ"


def first_difference(a, b):
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    if len(a) != len(b):
        return n
    return None


def verify_mpy(path, compilers, tmpdir=None):
    """Decompile *path*, recompile it, and compare against the original.

    *compilers* maps a bytecode version to an mpy-cross binary, or to a list
    of them: hub modules are built with source line numbers switched off, so
    reproducing them needs an mpy-cross built the same way, and the best
    result of the available ones is the one that counts.
    """
    with open(path, "rb") as f:
        data = f.read()
    try:
        gq, rc, _ = mpy_core.read_mpy(data)
    except Exception as exc:
        return Result(path, False, "parse: %s" % exc)
    choices = compilers.get(rc.mpy_version)
    if not choices:
        return Result(path, False, "no mpy-cross for MPY v%d" % rc.mpy_version)
    if isinstance(choices, str):
        choices = [choices]
    try:
        source = mpy_decompiler.decompile(gq, rc)
    except Exception as exc:
        return Result(path, False, "decompile: %s: %s"
                      % (type(exc).__name__, exc))
    source_name = qstr_str(gq, rc.source_file) if rc.source_file else "<stdin>"

    tmp = tmpdir or tempfile.mkdtemp(prefix="mpyverify")
    base = os.path.join(tmp, "rt")
    with open(base + ".py", "w") as f:
        f.write(source)

    best = None
    for compiler in choices:
        try:
            compile_mpy(compiler, base + ".py", base + ".mpy", source_name,
                        cross_flags(rc))
        except RuntimeError as exc:
            if best is None:
                best = Result(path, False, "recompile: %s" % exc, source)
            continue
        with open(base + ".mpy", "rb") as f:
            rebuilt = f.read()
        match, why = compare(data, rebuilt)
        if match == EXACT:
            return Result(path, True, "", source, data, rebuilt, EXACT)
        off = first_difference(data, rebuilt)
        result = Result(path, False,
                        "%s; %d bytes vs %d, first difference at 0x%x"
                        % (why, len(data), len(rebuilt), off or 0),
                        source, data, rebuilt, match)
        if best is None or best.match == FAILED \
                or (match == BYTECODE and best.match == DIFFER):
            best = result
    return best


def verify_py(path, compiler, tmpdir=None):
    """Compile a .py, decompile it, recompile, and compare the two .mpy files."""
    tmp = tmpdir or tempfile.mkdtemp(prefix="mpyverify")
    name = os.path.basename(path)
    first = os.path.join(tmp, "first.mpy")
    try:
        compile_mpy(compiler, path, first, name)
    except RuntimeError as exc:
        return Result(path, False, "source does not compile: %s" % exc)
    res = verify_mpy(first, {3: [compiler], 5: [compiler]}, tmp)
    res.path = path
    return res
