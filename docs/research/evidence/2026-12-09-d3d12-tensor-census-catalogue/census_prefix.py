#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""Run census.py on a prefix of a GGUF that holds the whole header and tensor index.

census.py reads only the header and tensor index, but records os.path.getsize.
For a file fetched with an HTTP Range request, FULL_BYTES gives the size of the
complete file (the catalogue's approx_bytes), so the "bytes" field stays right.
Usage:
  FULL_BYTES=<n> census_prefix.py census.py --gguf-py <llama.cpp/gguf-py> prefix.gguf
"""
import os
import runpy
import sys

full = int(os.environ["FULL_BYTES"])
os.path.getsize = lambda _path: full
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
