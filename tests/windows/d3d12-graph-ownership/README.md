# WARP graph ownership

With the pinned llama.cpp submodule and its repository patches, run on Windows with the D3D12 debug layer available.

```powershell
cmake -S tests/windows/d3d12-graph-ownership -B build/graph-ownership -A x64
cmake --build build/graph-ownership --config Release --target graph-ownership-test --parallel 4
ctest --test-dir build/graph-ownership -C Release --verbose --no-tests=error
```

The fixture creates a WARP device and a queue, hands both to the backend with `ggml_d3d12_set_device` (`src/bridge/ggml_d3d12_internal.h`), and reads what the backend holds through `ggml_d3d12_snapshot` and `ggml_d3d12_pinned`. It links the production sources unchanged and blocks the queue it owns. GGML builds an in-place ADD on an offset view. The real shader adds 2 to 128 values initialized to 3. A healthy submission returns 5. The fixture restores 3, blocks the queue before Execute, and waits for the backend's five-second failure. It verifies that a second graph call leaves the submission count and marker unchanged and that the guarded getter preserves a seeded destination.

The fixture frees every GGML graph, buffer and backend handle while the marker is pending. Private-data tags check that both original D3D12 resources survive. Only then does the test acquire a readback reference, release the gate, and poll the existing backend for retirement. All 128 values must read 5 after the original marker completes. Executing the in-place ADD twice would produce 7. The test also requires an empty retained-resource list, a disabled backend and zero debug-layer errors or corruption messages.

This case exercises an accepted marker on one WARP process. Live signal rejection and mapped-pointer bypasses have separate Linux controls. Series S/X package behavior, physical residency and inference timing require console measurement. [Linux evidence](../../../docs/research/evidence/2026-11-28-d3d12-rejected-signal/README.md)

The split readback case pins bias ADD to WARP and the following RMS_NORM to
CPU. It checks placement, requires one GPU dispatch, and compares the
normalized output exactly with the CPU graph. Nonuniform inputs expose a
skipped or duplicated ADD.
