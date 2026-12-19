#!/usr/bin/env python3
"""Decompile MicroPython .mpy files back to Python.  See mpy_decompile.py."""

import sys

from mpy_decompile import main

if __name__ == "__main__":
    sys.exit(main())
