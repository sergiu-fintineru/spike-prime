#!/usr/bin/env python3
"""Analysis of raw flash images (the ``firmware/`` dumps).

These are not containers: they are the bytes of an STM32F413 (ARM Cortex-M4)
flash region, starting at the vector table.  There is no .mpy file in them to
unpack -- MicroPython's own Python-level data is compiled in as C structures.

What can be recovered without a full ARM decompiler:

* the vector table, and from it the address the image is linked at;
* the complete QSTR pool -- every identifier, attribute and string literal the
  firmware knows, which is the firmware's Python-visible vocabulary;
* frozen modules, if the build has any (name table plus .mpy payloads);
* any whole .mpy file embedded in the image.

Disassembling the Thumb-2 code would show how the interpreter is implemented,
not what Python it runs, so this module deliberately stops at the data.
"""

from __future__ import print_function

import re
import struct

import mpy_core

# STM32F4 address map.
FLASH_BASE = 0x08000000
FLASH_END = 0x08200000
SRAM_BASE = 0x20000000
SRAM_END = 0x20060000

# Dumps in this repository have the first 0x8000 bytes (bootloader) stripped.
DEFAULT_LOAD = 0x08008000


class Image(object):
    """A raw flash image plus whatever could be worked out about it."""

    def __init__(self, data, load_address=None):
        self.data = data
        self.stack_pointer = None
        self.reset_handler = None
        self.load_address = load_address
        self.arch = None
        self._identify()

    def _identify(self):
        if len(self.data) < 8:
            return
        sp, reset = struct.unpack_from("<II", self.data, 0)
        if not (SRAM_BASE <= sp <= SRAM_END):
            return
        if not (FLASH_BASE <= reset < FLASH_END) or not (reset & 1):
            return
        self.arch = "ARM Cortex-M (Thumb-2)"
        self.stack_pointer = sp
        self.reset_handler = reset & ~1
        if self.load_address is None:
            # The reset handler must land inside the image; the dumps are cut
            # on a 0x8000 boundary, so try those until one fits.
            for base in range(FLASH_BASE, FLASH_END, 0x8000):
                if base <= self.reset_handler < base + len(self.data):
                    self.load_address = base
                    break
            else:
                self.load_address = DEFAULT_LOAD

    def offset_of(self, address):
        if self.load_address is None:
            return None
        off = address - self.load_address
        return off if 0 <= off < len(self.data) else None

    def address_of(self, offset):
        if self.load_address is None:
            return None
        return self.load_address + offset

    def summary(self):
        if self.arch is None:
            return "not a recognisable Cortex-M image (%d bytes)" % len(self.data)
        return ("%s, %d bytes, linked at 0x%08x\n"
                "  initial stack pointer 0x%08x\n"
                "  reset handler         0x%08x (file offset 0x%x)"
                % (self.arch, len(self.data), self.load_address,
                   self.stack_pointer, self.reset_handler,
                   self.offset_of(self.reset_handler) or 0))


def qstr_pool(data, min_run=8):
    """Extract MicroPython's QSTR pool.

    Each interned string is stored 4-byte aligned as a 2-byte hash, a 1-byte
    length, the characters and a NUL.  Real pools are long sorted runs of
    these, which is what distinguishes them from coincidence.
    """
    runs = []
    run = []
    i = 0
    n = len(data)
    while i + 4 <= n:
        length = data[i + 2]
        end = i + 3 + length
        if 1 <= length <= 60 and end < n and data[end] == 0:
            text = data[i + 3:end]
            if all(32 <= c < 127 for c in text):
                run.append((i, text.decode("ascii")))
                i = (end + 4) & ~3
                continue
        if len(run) >= min_run:
            runs.append(run)
        run = []
        i += 4
    if len(run) >= min_run:
        runs.append(run)
    return runs


def all_qstrs(data):
    """Every interned string in the image, in pool order."""
    out = []
    for run in qstr_pool(data):
        out.extend(s for _, s in run)
    return out


def frozen_module_names(data):
    """Names from ``mp_frozen_mpy_names`` / ``mp_frozen_str_names`` if present.

    Those tables are runs of NUL-separated module names ending in an empty
    name, so look for a run of plausible import paths.
    """
    found = []
    pattern = re.compile(rb"(?:[A-Za-z_][A-Za-z0-9_/]{0,40}(?:\.py)?\x00){3,}\x00")
    for m in pattern.finditer(data):
        names = [p.decode("ascii") for p in m.group(0).split(b"\x00") if p]
        if sum(1 for x in names if x.endswith(".py")) >= 2:
            found.append((m.start(), names))
    return found


def embedded_mpy(data, versions=(3, 5)):
    """Offsets of complete .mpy files embedded in the image.

    Every candidate header is parsed in full; a blob only counts if it reads
    cleanly, which rejects the many byte pairs that merely look like one.
    """
    out = []
    for version in versions:
        marker = b"M" + bytes([version])
        start = 0
        while True:
            at = data.find(marker, start)
            if at < 0:
                break
            start = at + 1
            try:
                gq, rc, used = mpy_core.read_mpy(data[at:])
            except Exception:
                continue
            if used > 16:
                out.append((at, used, gq, rc))
    out.sort()
    return out


def strings(data, min_length=6):
    """Printable ASCII runs, for banners and build identifiers."""
    for m in re.finditer(rb"[ -~]{%d,}" % min_length, data):
        yield m.start(), m.group(0).decode("ascii")


def report(data, load_address=None, limit=40):
    """A human-readable summary of what the image contains."""
    image = Image(data, load_address)
    lines = [image.summary()]

    pools = qstr_pool(data)
    total = sum(len(r) for r in pools)
    lines.append("")
    lines.append("QSTR pool: %d strings in %d runs" % (total, len(pools)))
    for run in sorted(pools, key=len, reverse=True)[:6]:
        addr = image.address_of(run[0][0])
        lines.append("  0x%06x%s  %4d strings  %s ..." % (
            run[0][0], " (0x%08x)" % addr if addr else "", len(run),
            ", ".join(s for _, s in run[:5])))

    frozen = frozen_module_names(data)
    lines.append("")
    if frozen:
        lines.append("Frozen module names:")
        for off, names in frozen[:4]:
            lines.append("  0x%06x  %s" % (off, ", ".join(names[:12])))
    else:
        lines.append("Frozen module names: none "
                     "(this build keeps its Python in the filesystem)")

    blobs = embedded_mpy(data)
    lines.append("")
    if blobs:
        lines.append("Embedded .mpy files:")
        for off, used, gq, rc in blobs:
            lines.append("  0x%06x  %d bytes  MPY v%d  %s"
                         % (off, used, rc.mpy_version,
                            mpy_core.qstr_str(gq, rc.source_file)))
    else:
        lines.append("Embedded .mpy files: none")

    banners = [s for _, s in strings(data, 10)
               if "MicroPython" in s or "GCC" in s or "STM32" in s]
    if banners:
        lines.append("")
        lines.append("Build strings:")
        for s in banners[:limit]:
            lines.append("  " + s)
    return "\n".join(lines)
