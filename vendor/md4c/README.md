# vendor/md4c/

[md4c](https://github.com/mity/md4c) parses the Markdown of a model's reply for
the console chat view (#851): `src/bridge/chat_markdown.cpp` turns its callbacks
into display blocks, and the UWP view turns those into XAML. The LAN API does
not use it.

`md4c.c` and `md4c.h` are the upstream files of tag **v0.6.0**, unmodified.
`SHA256SUMS` pins them, and `scripts/check-coherence.py` fails when either
differs from its pin. The licence is MIT: `LICENSES/md4c-LICENSE`, shipped in
the MSIX as `licenses\md4c-LICENSE`.

Both builds compile `md4c.c` with its own flags, as they do llama.cpp: the
`md4c` CMake target, and a `TurnOffAllWarnings` item in `uwp/xllama.vcxproj`.

## Updating

1. Copy `src/md4c.c` and `src/md4c.h` of the new tag here, and its
   `LICENSE.md` to `LICENSES/md4c-LICENSE`.
2. Update the tag, commit and hashes in `SHA256SUMS` and in
   `LICENSES/SOURCES.md`.
3. Run `ctest` (`tests/test_chat_markdown.cpp`) and `scripts/check-coherence.py`.
