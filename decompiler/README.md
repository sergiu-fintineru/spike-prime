# Decompiler

A MicroPython `.mpy` decompiler written from scratch in Python, with no
dependencies of any kind — no packages, no vendored data files, nothing but
the standard library.  It turns the compiled modules in `filesystem/` back
into Python source, and it can analyse the raw flash images in `firmware/`.

Both bytecode versions used by the hubs are supported:

| MPY version | MicroPython     | Found in                                  |
| ----------- | --------------- | ----------------------------------------- |
| v3          | v1.9.4          | the earliest SPIKE/Storm dumps            |
| v5          | v1.12 to v1.14  | everything since                          |

Each firmware image carries the banner that pins this down -- for instance
`MicroPython v1.9.4-1146-gca9944357` in the 1.0.3 image and
`MicroPython v1.14-36-g377ea11` in the Storm 3.2.36 one.  `decompile.py
--scan` prints it.  For round-tripping, stock `mpy-cross` v1.12 reproduces
v1.12 and v1.14 modules equally well.

## Usage

```bash
# One file, to stdout.
python3 decompiler/decompile.py "filesystem/.../hub_runtime.mpy"

# A whole dump, into a directory.
python3 decompiler/decompile.py -r "filesystem/spike - v1.1.01.0002-3e5a121 - 3.0.1" -o /tmp/out

# Bytecode listing instead of Python.
python3 decompiler/decompile.py --dis "filesystem/.../hub_runtime.mpy"

# Analyse a raw flash image.
python3 decompiler/decompile.py --scan "firmware/.../1305a63b872f7915d2c3b5d4f14e2380.bin"
```

## Verifying the output

The real test of a decompiler is whether its output compiles back to the file
it started from, so that check is built in.  It needs an `mpy-cross` binary
for the bytecode version in question; pass `--mpy-cross` once per binary and
the right one is matched to each file automatically.

```bash
# Build the compilers (needs a C toolchain; done once).
git clone --depth 1 -b v1.12  https://github.com/micropython/micropython /tmp/mp/v112
git clone --depth 1 -b v1.9.4 https://github.com/micropython/micropython /tmp/mp/v194
make -C /tmp/mp/v112/mpy-cross -j4
make -C /tmp/mp/v194/mpy-cross -j4

# The hub's own modules are built with source line numbers switched off, so
# build a second pair that matches.
cp -r /tmp/mp/v112 /tmp/mp/v112n && cp -r /tmp/mp/v194 /tmp/mp/v194n
sed -i 's/MICROPY_ENABLE_SOURCE_LINE  (1)/MICROPY_ENABLE_SOURCE_LINE  (0)/' \
    /tmp/mp/v112n/mpy-cross/mpconfigport.h /tmp/mp/v194n/mpy-cross/mpconfigport.h
make -C /tmp/mp/v112n/mpy-cross -j4
make -C /tmp/mp/v194n/mpy-cross -j4

python3 decompiler/decompile.py --verify -r filesystem \
    --mpy-cross /tmp/mp/v112/mpy-cross/mpy-cross \
    --mpy-cross /tmp/mp/v194/mpy-cross/mpy-cross \
    --mpy-cross /tmp/mp/v112n/mpy-cross/mpy-cross \
    --mpy-cross /tmp/mp/v194n/mpy-cross/mpy-cross
```

Each file is decompiled, recompiled with every `mpy-cross` that emits its
bytecode version, and the closest result compared byte for byte against the
original.

## How exact the output is

Measured over every `.mpy` file in this repository (1737 v5 + 63 v3):

| Result                                         | Files |
| ---------------------------------------------- | ----- |
| decompiles to code that parses as valid Python | 1800  |
| recompiles to **identical bytecode**           | 1778  |
| recompiles to an **identical file**            | 1628  |

Of the 172 that are not identical, 150 come back with the same bytecode and
differ only in the line-number table or (for v3) in qstr numbering; the other
22 have one differing string constant each, for the reason below.

Compiling the 103 `.py` sources that ship alongside the modules and
round-tripping those gives 89 of 103 byte for byte and 103 of 103 with
identical bytecode.  (Those sources are ordinary files with line numbers in
them, which is the harder case: the layout of a multi-line statement has to be
reconstructed as well as the code.)

Line numbers are recovered from the `code_info` table and statements are
emitted on the lines they came from — blank lines, multi-line argument lists
and nested collection literals included.  What is left over is source layout
that leaves no trace: a line break inside an expression that emitted no parse
node of its own, or two statements on one line (`def f(): pass`).

### The limits

Things the format does not record, and which the output therefore invents:

* names of local variables (`_v3`), of `*args`/`**kwargs` (`_star`,
  `_dstar`) and of comprehension variables — only *argument* names are stored;
* comments and docstrings.  A docstring compiles to nothing but a line-table
  entry, so where one was, the output has `''` on that line.

Two things stop a file short of byte-for-byte even when the program itself is
recovered perfectly:

* **The hub's compiler is not stock.**  Twenty-two modules encode one long
  string literal as a qstr where stock `mpy-cross` encodes it as an object,
  so LEGO built their `mpy-cross` with a different qstr configuration.  That
  is the whole of the remaining bytecode difference: one constant per file.
* **MPY v3 leaks qstr numbers.**  v3 saves the bytecode verbatim, including
  the compiler's internal qstr ids (v5 re-encodes them).  Those ids depend on
  the full set of identifiers in the file, including the `*args`/`**kwargs`
  names that are never stored, so v3 modules using them come back
  bytecode-identical but not byte-identical.  v5 has no such problem.

## Firmware images

The files under `firmware/` are not archives: they are the bytes of an
STM32F413 (ARM Cortex-M4) flash region, starting at the vector table.  An ARM
disassembler would show how the MicroPython interpreter is implemented, not
what Python it runs, so `--scan` goes after the data instead:

* the vector table, and the address the image is linked at (0x08008000 for
  the dumps here, which have the first 0x8000 bytes removed);
* the complete QSTR pool — every identifier, attribute name and string the
  firmware knows (around 1 400 of them);
* the frozen-module name table and any frozen bytecode, if the build has any;
* any complete `.mpy` file embedded in the image, which `-o` will decompile.

For every image in this repository the answer to the last two is "none": the
LEGO builds keep all of their Python in the filesystem, which is what the
`filesystem/` dumps contain.  The scan reports that rather than guessing.

## Layout

| File                | What it is                                            |
| ------------------- | ----------------------------------------------------- |
| `mpy_core.py`       | `.mpy` readers (v3 and v5), disassembler, line tables  |
| `mpy_expr.py`       | expression values and Python operator precedence       |
| `mpy_decompiler.py` | bytecode → structured Python                           |
| `mpy_verify.py`     | the recompile-and-compare harness                      |
| `mpy_firmware.py`   | raw flash image analysis                               |
| `mpy_decompile.py`  | command line front end (`decompile.py` calls it)       |

The readers follow MicroPython's own `py/persistentcode.c`, `py/emitbc.c` and
`tools/mpy-tool.py` for each version; the decompiler's control-flow recovery
follows the shapes `py/compile.c` emits.
