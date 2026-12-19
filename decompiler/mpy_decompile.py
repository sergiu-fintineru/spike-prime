#!/usr/bin/env python3
"""Command line front end for the .mpy decompiler.

    mpy_decompile.py FILE...                  decompile .mpy to Python
    mpy_decompile.py --dis FILE...            full bytecode disassembly
    mpy_decompile.py --verify FILE...         decompile, recompile, compare
    mpy_decompile.py --scan FIRMWARE.bin      analyse a raw flash image

Pure Python, no third-party modules.  ``--verify`` is the only mode that needs
anything else: an ``mpy-cross`` binary matching the file's bytecode version.
"""

from __future__ import print_function

import argparse
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import mpy_core
import mpy_decompiler
import mpy_firmware
import mpy_verify
from mpy_core import MPYError, qstr_str


def iter_files(paths, suffixes, recursive):
    """Yield (path, name) pairs; *name* keeps the layout under a directory."""
    for path in paths:
        if os.path.isdir(path):
            if not recursive:
                print("%s: is a directory (use -r)" % path, file=sys.stderr)
                continue
            for root, _dirs, names in os.walk(path):
                for name in sorted(names):
                    if any(name.endswith(s) for s in suffixes):
                        full = os.path.join(root, name)
                        yield full, os.path.relpath(full, path)
        else:
            yield path, os.path.basename(path)


def probe_compilers(paths):
    """Group the mpy-cross binaries by the bytecode version each emits."""
    found = {}
    tmp = tempfile.mkdtemp(prefix="mpycross")
    src = os.path.join(tmp, "probe.py")
    with open(src, "w") as f:
        f.write("x = 1\n")
    for path in paths:
        out = os.path.join(tmp, "probe.mpy")
        try:
            mpy_verify.compile_mpy(path, src, out)
            with open(out, "rb") as f:
                header = f.read(2)
        except Exception as exc:
            print("%s: cannot run (%s)" % (path, exc), file=sys.stderr)
            continue
        if len(header) == 2 and header[0:1] == b"M":
            found.setdefault(header[1], []).append(path)
    return found


def write_output(text, path, name, out, suffix, as_dir=False):
    if out is None:
        print(text, end="")
        return
    if as_dir or os.path.isdir(out):
        dest = os.path.join(out, name.rsplit(".", 1)[0] + suffix)
    else:
        dest = out
    directory = os.path.dirname(dest)
    if directory and not os.path.isdir(directory):
        os.makedirs(directory)
    with open(dest, "w") as f:
        f.write(text)
    print("%s -> %s" % (path, dest))


def cmd_decompile(args, files):
    failures = 0
    for path, name in files:
        try:
            gq, rc, _ = mpy_core.read_mpy_file(path)
            text = mpy_decompiler.decompile(gq, rc)
        except (MPYError, mpy_decompiler.DecompileError) as exc:
            print("%s: %s" % (path, exc), file=sys.stderr)
            failures += 1
            continue
        except Exception as exc:                 # noqa: BLE001 - report and go on
            print("%s: %s: %s" % (path, type(exc).__name__, exc), file=sys.stderr)
            failures += 1
            continue
        write_output(text, path, name, args.output, ".py", args.many)
    return failures


def cmd_disassemble(args, files):
    failures = 0
    for path, name in files:
        try:
            gq, rc, _ = mpy_core.read_mpy_file(path)
        except Exception as exc:
            print("%s: %s" % (path, exc), file=sys.stderr)
            failures += 1
            continue
        header = ["# %s" % path,
                  "# MPY v%d, small ints %d bits, feature flags 0x%02x"
                  % (rc.mpy_version, rc.smallint_bits, rc.feature_flags)]
        text = "\n".join(header + mpy_core.disassemble_tree(gq, rc)) + "\n"
        write_output(text, path, name, args.output, ".dis", args.many)
    return failures


def cmd_verify(args, files):
    compilers = probe_compilers(args.mpy_cross)
    if not compilers:
        print("--verify needs at least one working --mpy-cross binary",
              file=sys.stderr)
        return 1
    tmp = tempfile.mkdtemp(prefix="mpyverify")
    counts = {}
    for path, name in files:
        result = mpy_verify.verify_mpy(path, compilers, tmp)
        print(result)
        counts[result.match] = counts.get(result.match, 0) + 1
        if not result.ok and args.output:
            write_output(result.source or "", path, name, args.output, ".py",
                         True)
    total = len(files)
    print("\n%d files: %d byte for byte, %d same bytecode, %d different, "
          "%d could not be checked"
          % (total, counts.get(mpy_verify.EXACT, 0),
             counts.get(mpy_verify.BYTECODE, 0),
             counts.get(mpy_verify.DIFFER, 0),
             counts.get(mpy_verify.FAILED, 0)))
    return total - counts.get(mpy_verify.EXACT, 0) \
        - counts.get(mpy_verify.BYTECODE, 0)


def cmd_scan(args, files):
    for path, _name in files:
        with open(path, "rb") as f:
            data = f.read()
        print("=== %s" % path)
        print(mpy_firmware.report(data, args.load_address))
        if args.output:
            for off, used, gq, rc in mpy_firmware.embedded_mpy(data):
                try:
                    text = mpy_decompiler.decompile(gq, rc)
                except Exception as exc:
                    print("  0x%06x: %s" % (off, exc), file=sys.stderr)
                    continue
                name = qstr_str(gq, rc.source_file) or "blob_%06x" % off
                write_output(text, path, os.path.basename(name),
                             args.output, ".py", True)
        print()
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Decompile MicroPython .mpy files (MPY v3 and v5).")
    parser.add_argument("files", nargs="+", metavar="FILE")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dis", action="store_true",
                      help="print a bytecode disassembly instead of Python")
    mode.add_argument("--verify", action="store_true",
                      help="recompile the output and compare it to the input")
    mode.add_argument("--scan", action="store_true",
                      help="analyse a raw firmware flash image")
    parser.add_argument("-o", "--output", metavar="PATH",
                        help="write to this file, or into this directory")
    parser.add_argument("-r", "--recursive", action="store_true",
                        help="descend into directories")
    parser.add_argument("--mpy-cross", action="append", default=[],
                        metavar="PATH",
                        help="an mpy-cross binary for --verify; repeat for "
                             "several bytecode versions")
    parser.add_argument("--load-address", type=lambda s: int(s, 0),
                        help="override the flash address a --scan image is "
                             "linked at")
    args = parser.parse_args(argv)

    suffixes = (".bin",) if args.scan else (".mpy",)
    files = list(iter_files(args.files, suffixes, args.recursive))
    if not files:
        print("no matching files", file=sys.stderr)
        return 1

    # With more than one input, -o names a directory to fill.
    args.many = len(files) > 1

    if args.scan:
        return cmd_scan(args, files)
    if args.dis:
        return cmd_disassemble(args, files)
    if args.verify:
        return cmd_verify(args, files)
    return cmd_decompile(args, files)


if __name__ == "__main__":
    sys.exit(main())
