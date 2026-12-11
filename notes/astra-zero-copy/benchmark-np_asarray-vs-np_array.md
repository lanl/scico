# Benchmark: `np.asarray` vs `np.array` in the ASTRA `pure_callback` wrappers

Measures the effect of the fix on branch `brendt/astra-callback-copy-cleanup`
(commit `f7baa91`), which replaces `np.array(x)` with `np.asarray(x)` at the
top of each `jax.pure_callback` closure in `scico/linop/xray/astra/` (see
`notes/astra-zero-copy/discussion-log.md` for the full rationale).

## Setup

- Host: `toro5`, GPU 0 of 5x NVIDIA RTX 2080 Ti.
- Environment: conda env `py312g` (jax `0.12.0.1` with CUDA devices, astra
  `2.3.1`).
- Script: self-contained, no scico import required — replicates the exact
  `_proj` closure pattern from `scico/linop/xray/astra/_astra_3d.py`
  (`astra.create_sino3d_gpu` wrapped in `jax.pure_callback`), timed
  end-to-end with 3 warmup calls + 10 timed calls per configuration.
  Left at `toro5:/tmp/claude/astra_copy_bench.py`.
- Also isolates the raw copy cost on its own: `np.array(x_cpu)` vs
  `np.asarray(x_cpu)` on the same CPU-resident `jax.Array` that the
  `pure_callback` closure actually receives (50 iterations, averaged).

## Results

| Volume | Angles | `np.array` (old) | `np.asarray` (new) | Difference | Raw copy: old → new |
|---|---|---|---|---|---|
| 256³ | 180 | 360.903 ms | 335.618 ms | 25.285 ms (**7.01%**) | 24.9661 ms → 0.0053 ms |
| 512³ | 360 | 2999.721 ms | 2789.935 ms | 209.786 ms (**6.99%**) | 198.6284 ms → 0.0276 ms |
| 1024³ | 360 | — | — | — | CUDA OOM on single 2080 Ti (11 GB); not pursued |

(Standard deviations across the 10 timed calls were small: ≤21 ms at 512³,
≤0.6 ms at 256³ — the measurements are stable.)

## Interpretation

- The raw copy cost scales ~linearly with array size (8× volume → ~8×
  copy time: 25 ms → 199 ms), consistent with a bandwidth-bound host
  `memcpy`.
- `np.asarray` eliminates essentially all of that cost (down to a few
  microseconds), confirming it returns the cached, read-only, zero-copy
  view `jax.Array.__array__` already produces, rather than re-copying.
- Net effect: a consistent **~7% reduction in total wall-clock time per
  forward-projection call** at both sizes tested. Since both the removed
  copy and the GPU kernel scale with volume size, the percentage held
  steady across the two sizes measured rather than drifting up or down.
- This is a fixed, real win, but a modest one relative to what remains:
  the GPU→host transfer that `jax.pure_callback`'s own internal
  `device_put(args, cpu_device)` performs on every call is untouched by
  this fix and dominates the remaining gap — removing *that* is the
  motivation for the `jax.ffi`-based custom-call investigation.
