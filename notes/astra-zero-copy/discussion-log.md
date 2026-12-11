# Investigation log: avoiding/minimizing memory copies in `scico.linop.xray.astra`

## Starting point

All ASTRA-wrapping code in `scico/linop/xray/astra/` (`_astra_2d.py`,
`_astra_3d.py`, `_astra_cone.py`) dispatches into the astra toolbox via
`jax.pure_callback`, wrapping a plain Python closure that calls astra's
Python API (`astra.create_sino`, `astra.create_backprojection`,
`astra.create_sino3d_gpu`, `astra.create_backprojection3d_gpu`, and the
`data{2,3}d.create`/`algorithm.*` sequence used by `fbp`/`fdk`). Task: explore
whether this can be made more memory-efficient via (a) the DLPack protocol
into astra's numpy-facing interface, or (b) `jax.ffi` calling astra's C++
core directly.

## Why `pure_callback` is the actual source of the inefficiency

Confirmed directly from the jax source (`jax/_src/callback.py`,
`pure_callback_impl`):

```python
args = api.device_put(args, cpu_device)       # GPU (or any device) -> host, unconditional
with config.default_device(cpu_device):
    return tree_util.tree_map(np.asarray, callback(*args))   # host -> device, unconditional
```

`jax.pure_callback`'s entire mechanism is XLA's host-callback machinery:
operand buffers are *always* shipped to host memory before the Python
callback runs, and results are *always* shipped back afterward. This is
intrinsic to how a host callback is implemented in XLA — it is not something
the callback body can opt out of, and it happens *before* any of our code
executes.

## Avenue 1 — DLPack via astra's own `data3d.link()`

- `astra.data3d.link()` (astra ≥ 2.2, confirmed in the installed 2.5.0
  package) genuinely accepts any array implementing the DLPack protocol —
  numpy, PyTorch, CuPy, and `jax.Array` (verified: `jnp.Array.__dlpack__` /
  `__dlpack_device__` both exist and report the correct device). This is a
  real, zero-copy GPU-to-GPU link when both producer and astra are already
  on the GPU.
- Two problems:
  - It only exists for 3D (`data3d`). `astra.data2d.link()` is numpy-only —
    no DLPack path for the 2D projectors.
  - **It doesn't help here regardless**, because of the point above: by the
    time our `pure_callback` closure runs, the GPU buffer is already gone —
    `device_put(args, cpu_device)` already moved it to host. Wrapping the
    resulting host array in DLPack afterward just describes a host buffer;
    there is no GPU pointer left to share. See the "DLPack doesn't help"
    Q&A below for the concise version of this argument.

## Avenue 2 — `jax.ffi` straight into astra's C++ core

This is the one that could actually remove the device↔host round trip,
because an FFI custom call executes in-process on the device, with XLA
handing the handler real device pointers (and its CUDA stream) directly —
no host round trip by construction.

Feasibility facts gathered:
- `jax.ffi` (`ffi_call`, `register_ffi_target`, `include_dir`) is the
  modern, documented custom-call mechanism, not experimental-only.
- astra's own `GPULink` class (`pythonutils.py`) exists precisely to accept
  a bare CUDA pointer + pitch from another library — the same primitive an
  FFI shim would construct from an XLA-provided buffer.
- The conda-forge `astra-toolbox` package (the one scico's own install docs
  recommend) ships real C++ dev headers (`$CONDA_PREFIX/include/astra/*.h`:
  `Data3D.h`, `CudaBackProjectionAlgorithm3D.h`, etc.) and a linkable
  `libastra`. So linking new C++ code against astra's actual projector
  classes is plausible via the same package already in use, not a special
  build.
- Costs are in engineering, not feasibility: a new compiled extension (CMake
  /setuptools) linked against both `jax.ffi.include_dir()` and astra's C++
  lib; correct CUDA stream handoff between XLA's FFI execution context and
  astra's kernels; coupling to astra's internal (less stable) C++ API; and
  it only benefits the 3D GPU path (2D/CPU gain nothing).

## Decision

Given the cost/risk of the full FFI project and that DLPack alone doesn't
solve the real problem, did the smaller, low-risk fix first: replace
`np.array(x)` with `np.asarray(x)` in all 8 `pure_callback` closures across
the three files, on branch `brendt/astra-callback-copy-cleanup` (off
`main`). Verified via astra's `creators.py` that every one of these calls
(`create_sino`, `create_sino3d_gpu`, `create_backprojection3d_gpu`,
`data{2,3}d.create("-sino"/"-vol", ...)`) only *reads* the array to populate
astra's own buffer — never mutates it — so the read-only, cached, zero-copy
view `jax.Array.__array__` returns (confirmed in jax's `array.py`, the
`_value` property) is safe to use instead of forcing an extra copy with
`np.array`.

Left the `jax.device_put(x, device=self.cpu_dev)` calls that precede
`pure_callback` in the 3D/cone files untouched — see the Q&A below for why.

Full test suite (`scico/test/linop/xray/astra/`) still passes: 29 passed,
20 skipped (GPU-only tests, expected on the CPU-only astra build used for
that check).

## Benchmark

See `notes/astra-zero-copy/benchmark-np_asarray-vs-np_array.md` for the full
results (toro5, GPU 0, `py312g` env). Summary: ~7% reduction in total
wall-clock time per forward-projection call at both 256³ and 512³, with the
raw copy cost dropping from tens/hundreds of ms to microseconds. A real,
consistent win, but modest relative to what's still on the table: the
GPU→host transfer inside `pure_callback`'s own `device_put` is untouched by
this fix and dominates the remaining gap.

## Q&A

### Q1: Can the `jax.device_put(x, device=self.cpu_dev)` calls be avoided by passing a sharded array to astra directly?

No — astra has no concept of a sharded/multi-buffer array at *any* level of
its API. Confirmed from its C++ headers: the data model is
`CDataStorage`/`CDataMemory` (`Data.h`), a single contiguous buffer per data
object, with no distributed/sharded storage class. This holds at every
entry point we examined — the Python bindings (`data2d`/`data3d.create`),
the DLPack path (`data3d.link`), and the raw-pointer path (`GPULink`) — all
of them model exactly one buffer on exactly one device. So the premise
("astra can work with a sharded array") doesn't hold; there's no way to feed
it shards directly, regardless of whether the call goes through
`pure_callback`, DLPack, or a future `jax.ffi` custom call.

That means *some* gather of a sharded input into one buffer is unavoidable
before reaching astra. What the explicit `jax.device_put(x,
device=self.cpu_dev)` buys over just relying on `pure_callback`'s own
internal `device_put(args, cpu_device)` is determinism: it pins the gather
to a specific, known CPU device chosen by the `XRayTransform3D`/
`XRayTransform3DCone` instance itself (`self.cpu_dev = jax.devices("cpu")[0]`,
set once at construction), rather than leaving it to whichever
`xb.local_devices(backend="cpu")[0]` happens to resolve to inside jax's
internals at call time — relevant once sharding and the paired
`input_sharding`/`output_sharding` re-distribution are in play. Removing it
wouldn't eliminate a gather step; it would just hand control of that same
gather back to `pure_callback`'s own, less controllable, implementation.

Where this *could* genuinely improve under the `jax.ffi` approach: instead
of gathering shards to a CPU device (GPU→host, for every shard), the FFI
path could gather shards directly onto a single target GPU via an
intra-cluster collective (NCCL `all-gather`, device-to-device only, no host
involvement), then hand that single GPU buffer straight to the FFI shim's
astra call. The gather is still required — astra still can't take shards —
but it would no longer be routed through host RAM.

### Q2: Why doesn't the DLPack approach help avoid memory copying?

`jax.pure_callback`'s implementation unconditionally moves its operands to
host memory *before* the Python callback runs (`args =
api.device_put(args, cpu_device)` executes first; only then does
`callback(*args)` get called — see `jax/_src/callback.py`). That GPU→host
transfer is literally what XLA's host-callback mechanism is: ship the
buffer to the host, invoke Python, ship the result back. It is unconditional
and happens before any of our code — including any DLPack wrapping — gets a
chance to run.

So by the time our closure could call something like
`astra.data3d.link()` on a DLPack capsule, the data is already sitting in
host RAM; DLPack at that point just describes a host buffer, which is no
better than the numpy copy we already had (and is exactly what the
`np.asarray` fix already captures, for free, without needing DLPack at
all). DLPack's actual value — handing a *live GPU pointer* from one library
to another with no copy — requires a GPU pointer to still exist when DLPack
is applied. `pure_callback` guarantees there isn't one by that point. The
only way to get DLPack's real benefit is to never go through
`pure_callback`'s host-callback machinery in the first place, which is
exactly what a genuine on-device `jax.ffi` custom call offers instead.

## Follow-up Q&A (round 2)

### Q3: Does astra's multi-GPU support actually shard the data, or copy the whole thing to each GPU?

Settled empirically on toro5 rather than from headers alone, since the
macOS build used earlier is CPU-only and doesn't even compile
`CCompositeGeometryManager` (`#ifdef ASTRA_CUDA` guards the whole header).
The CUDA-enabled `libastra.so` on toro5 does, and its string table confirms
real splitting machinery: `"Input split into %zu parts"`, `"VolumePart
split %d %d %d -> %p"`, `setGPUIndices`, `CCompositeGeometryManager::doFP,
multi-volume`, etc. — `CPart` subclasses (`CVolumePart`/`CProjectionPart`)
carry `subX/subY/subZ` offsets, i.e. genuine spatial sub-blocks, not
per-GPU copies of the whole array.

Empirical test (`toro5:/tmp/claude/astra_multigpu_test.py`): forward-project
a 1600³ float32 volume (15.26 GiB — larger than one 2080 Ti's 11 GiB),
sampling `nvidia-smi` memory per GPU concurrently during the call, with
`astra.set_gpu_index(0)` vs `astra.set_gpu_index([0,1,2,3])`:

| Config | Success | Time | Peak GPU mem bump (MiB) per device |
|---|---|---|---|
| 1 GPU (idx 0) | yes | 11.55 s | `[5346, 0, 0, 0, 0, 0, 0, 0]` |
| 4 GPUs (idx 0-3) | yes | 11.07 s | `[1358, 1514, 1514, 1514, 0, 0, 0, 0]` |

If astra copied the full volume to every GPU, each of the 4 GPUs in the
second row would show the same ~5.3 GiB bump as the single-GPU case.
Instead each shows a fraction of it, spread roughly evenly — direct
evidence of a real split, matching the binary strings above. Notably, even
the single-GPU run didn't hold the full 15 GiB at once (5.3 GiB bump only),
so this splitting (`splitJobs`, sized against available GPU memory) is a
general memory-management strategy that runs the parts sequentially on one
GPU, or distributes them across several when multiple indices are set via
`astra.set_gpu_index([...])` — no other Python-level API changes needed to
turn it on.

Caveat: wall-clock time was essentially unchanged (11.55 s -> 11.07 s)
despite 4x the GPUs, so either astra dispatches the per-GPU jobs
sequentially rather than concurrently, or this single quick call is
dominated by fixed overhead rather than sustained kernel throughput — not
root-caused, flagged for later, orthogonal to the shard-vs-copy question.

### Q4: Does jax offer a non-FFI alternative to `pure_callback` that avoids the host round trip?

No. jax's host-callback family has exactly three members —
`jax.pure_callback`, `jax.io_callback`, `jax.debug.callback` — and all
three contain the identical host-materialization step, confirmed directly
in the source:

```python
args = api.device_put(args, cpu_device)   # before the Python callback runs
```

(`jax/_src/callback.py:90` for `pure_callback`, `:434` for `io_callback`;
`jax/_src/debugging.py:96` for `debug_callback`.) This isn't an
implementation quirk specific to `pure_callback` — it's inherent to what
"call into arbitrary Python" has to mean under XLA's execution model:
CPython runs on the host, so any primitive that hands control to it must
first get the data onto the host. `io_callback` differs from
`pure_callback` only in supporting ordered/impure side effects (no
autodiff); `debug_callback` is for printing/debugging. None of them changes
the device-placement behavior.

The only jax mechanism that runs natively inside the compiled XLA program,
on-device, without that materialization, is a true custom call — i.e.
`jax.ffi`. There is no non-FFI alternative.

## Design implication for the `jax.ffi` prototype

astra's own multi-GPU splitting (Q3 above) is orthogonal to, and currently
unreachable from, the planned FFI shim's basic design: a single `ffi_call`
operand is (per Q1) already gathered onto one device before the shim sees
it, and `astra.set_gpu_index([...])` is a global, side-effecting call, not
something tied to which device XLA happens to be executing the custom call
on. A first version of the shim should target a single GPU (whatever XLA
placed the operand on) and not try to also drive astra's own multi-GPU
split.

That combination (jax-sharded array -> astra's internal splitter) genuinely
doesn't compose, and isn't worth pursuing. But that does not make
multi-GPU support impossible for the FFI approach generally — it means
multi-GPU has to come from *jax's own* sharding/SPMD machinery driving many
independent single-GPU astra calls, not from astra's splitter. The relevant
tool is `jax.experimental.custom_partitioning`: a custom call can declare
its own SPMD partitioning rule (a function returning a per-shard lowering
fn, given the mesh and the operand's sharding), and XLA runs that
per-shard function independently on each device holding a shard, inserting
any needed collective (e.g. an all-reduce) automatically via a declared
`reduction_factors` list. This is literally designed for "this op has a
smarter multi-device implementation than naively gathering everything
first" — the module's own worked example replaces `jax.numpy.fft.fft` with
a version that skips the all-gather it would otherwise need, which is the
same shape of problem.

Concretely, the decomposition depends on geometry:

- **Parallel beam (`XRayTransform3D`)**: exact, zero-communication split —
  shard the volume by z, the sinogram by detector row. A parallel3d ray's
  z-coordinate never changes along its path, so each z-slab of volume maps
  to the disjoint corresponding row-range of the sinogram and back. No
  collective needed; same pattern as the FFT example (a purely batched
  axis).
- **Cone beam (`XRayTransform3DCone`)**: no axis gives an exact disjoint
  split (perspective spreading). Either replicate the volume per GPU and
  shard only by view/angle (no reduction, no memory savings on the
  volume), or shard the volume by z/sub-block and declare the resulting
  partial-sinogram sum as a reduction factor so jax inserts an all-reduce
  (NCCL, device-to-device, no host involved) — the latter is the one that
  actually saves per-GPU volume memory.

Unverified (would need real prototyping): whether the FFI handler reliably
learns which physical device/CUDA context it is executing on, to point
astra's GPU context at the right device before calling in (a standard
problem for any multi-GPU custom call, not novel to this); and whether
`custom_partitioning`'s inserted collectives interact cleanly with a
CUDA-stream-synchronized external call.

Simpler fallback if `custom_partitioning` proves fiddly in practice: skip
jax's automatic sharding machinery, and have scico construct N independent
single-GPU `XRayTransform` instances (one per z-chunk, pinned to a device
via plain `jax.device_put`), run and sum them explicitly at the call site.
Less transparent/composable with the existing `input_sharding`/
`output_sharding` API, but needs no new jax mechanism.

## Status / resume point (paused 2026-12-10)

**Decision:** the `jax.ffi` custom-call approach is worth pursuing. DLPack
alone was ruled out (Avenue 1); the multi-GPU composability concern that
prompted a pause has a credible answer (`jax.experimental.custom_partitioning`,
see the design-implication section above) rather than being a dead end.

**Done so far (this is real, committed work, not just notes):**
- Branch `brendt/astra-callback-copy-cleanup` (off `main`), commit
  `f7baa91`: replaced `np.array(x)` with `np.asarray(x)` in all 8
  `pure_callback` closures across `_astra_2d.py`/`_astra_3d.py`/
  `_astra_cone.py`. Removes a redundant host-side copy; full astra test
  suite passes (29 passed, 20 skipped — GPU-only tests, CPU-only astra
  build). `CHANGES.rst` bullet added.
- Benchmarked that fix on `toro5` GPU 0 (`py312g` env): ~7% reduction in
  total wall-clock time per forward-projection call at 256³ and 512³ (full
  numbers in `benchmark-np_asarray-vs-np_array.md`).
- This branch (`brendt/astra-callback-copy-cleanup`) has **not** been
  merged or pushed anywhere — it's a local commit only.

**Not yet started:** the `jax.ffi` custom-call prototype itself. No branch
created for it yet, no code written.

**To resume:**
1. Create a new branch off `main` for the FFI prototype (per the standing
   rule: new branch when starting any implementation) — do not continue on
   `brendt/astra-callback-copy-cleanup` for this, it's a separate, already
   self-contained change.
2. Scope the first version to a single GPU only (whatever XLA places the
   operand on) — do not attempt astra's own multi-GPU splitting
   (`CCompositeGeometryManager`) or jax-level sharding in the first cut;
   that composition question is answered in principle (see design
   implication section) but unimplemented and unverified.
3. Build/validate on `toro5` (`ssh toro5`; GPU host, 8x RTX 2080 Ti seen via
   jax in the `py312g` conda env — jax 0.12.0.1, astra 2.3.1, CUDA-enabled
   `libastra.so`). Any code copied there goes under `/tmp/claude/` on that
   host (already used for `astra_copy_bench.py` and
   `astra_multigpu_test.py` — both still there if useful as reference/
   starting points, though they're throwaway benchmarking scripts, not
   part of the real implementation).
4. Key facts to recall without re-deriving (full reasoning/evidence is
   above in this file): `pure_callback`/`io_callback`/`debug_callback` all
   force a host round-trip unconditionally — only a true custom call avoids
   it; astra ships real C++ dev headers + a linkable `libastra` via the
   same conda-forge package scico's docs already recommend; astra's
   `GPULink` class and `data3d.link()` show the raw-pointer/DLPack
   machinery already exists on astra's side for a custom call to hook
   into; `jax.ffi.include_dir()`/`ffi_call`/`register_ffi_target` are the
   relevant jax entry points.
5. Open/unresolved thread, not blocking: the multi-GPU astra test on toro5
   showed no wall-clock speedup from 4 GPUs vs 1 (11.55s vs 11.07s) despite
   a clear memory-sharding split — possibly sequential per-GPU job
   dispatch inside astra, possibly fixed-overhead-dominated at this problem
   size. Not investigated further; flagged in the Q&A section above.

All narrative/evidence behind these decisions is in the sections above this
one in this file; `MEMORY.md` / the `astra-ffi-investigation` memory entry
points back here for a future session.
