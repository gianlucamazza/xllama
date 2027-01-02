- **An eight-column Q4_0 prefill kernel for the D3D12 backend, opt-in and not
  measured.** `d3d12-prefill-columns.txt` = `8` adds it to the four-column
  profile for Q4_0 batches of at least 8 columns; the default and the `4`
  profile are unchanged, and so are the four-column blobs. Ported from
  [knyazz/xllama](https://github.com/knyazz/xllama). A host test shows its
  arithmetic is bit-identical to the single-column kernel's; it has not run on
  a console (#778).
