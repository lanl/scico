# scico benchmark suite

Performance benchmarks for scico, run with
[airspeed velocity](https://asv.readthedocs.io/) (asv). asv runs a suite
repeatedly across a project's history, stores the results, and reports
changes, so its purpose here is to detect performance regressions between
commits rather than to produce absolute figures.

## Installation

```sh
pip install asv
```

asv needs a description of the machine it is running on, stored in
`~/.asv-machine.json`. Generate it once with

```sh
asv machine --yes
```

## Running

All commands are run from the repository root, where `asv.conf.json` is.

Build an isolated environment, install scico into it, and benchmark the
current `main`:

```sh
asv run
```

Check that the suite is valid -- that every module imports and every
benchmark is well formed -- without running any of the benchmark code.
This is the fastest check while editing, and the first thing to run after
adding a benchmark:

```sh
asv check --python=same
```

Run the benchmarks once each, without recording results, which is the
usual edit-and-check loop:

```sh
asv run --python=same --quick --dry-run
```

Run a subset, matched as a regular expression against
`module.Class.method`:

```sh
asv run --python=same --quick --dry-run --bench bench_linop
asv run --python=same --quick --dry-run --bench 'bench_optimize.TVDenoise'
asv run --python=same --quick --dry-run --bench 'bench_linop.Convolve.time_forward'
```

Note that `asv dev`, which older documentation and tutorials recommend as
the shorthand for the above, **was removed in asv 0.6** and is not a valid
subcommand.

Compare two commits and report the differences:

```sh
asv continuous main HEAD
asv compare main HEAD
```

Benchmark a range of history and browse the result:

```sh
asv run main~20..main
asv publish && asv preview
```

### `--python=same`, and why it needs scico installed

`asv run` with no `--python` builds a wheel and installs it into an
environment it manages, which is what makes results comparable across
commits. `--python=same` instead uses the interpreter asv itself is
running under, which is much faster and is what the development commands
above use.

In that mode asv does **not** install the project, and it does not pass
`PYTHONPATH` through to the subprocesses in which it discovers and runs
benchmarks. scico must therefore already be importable from that
interpreter, by `pip install -e .` or equivalent. Relying on scico being
importable from the current directory -- which is how a development
checkout is usually used -- is not enough, and fails during discovery
with:

```
ModuleNotFoundError: No module named 'scico'
```

## Configuration

`asv.conf.json` pins `JAX_PLATFORMS=cpu` and `JAX_ENABLE_X64=0` for every
run, so that results do not depend on whichever backend and dtype width
the developer's shell happens to select. To benchmark on an accelerator
instead, see "GPU runs" below.

The dependency matrix is empty, so the suite runs against whatever
`requirements.txt` currently resolves to. To compare across jax versions,
set a matrix in `asv.conf.json`:

```json
"matrix": {"req": {"jax": ["0.8.0", "0.12.1"], "jaxlib": ["0.8.0", "0.12.1"]}}
```

## GPU runs

Benchmarking on an accelerator needs `JAX_PLATFORMS` overridden, but not
by exporting it in the shell before calling `asv run`: `asv.conf.json`'s
`env` block is applied to every benchmark subprocess specifically so
results do not depend on the developer's shell, and so it overrides
anything inherited, including a `JAX_PLATFORMS` set beforehand. The
override instead has to live in a config file, and results taken on a
GPU are not comparable with those taken on a CPU, so it belongs in a
*separate* config file, keeping an independent results tree, rather than
as an edit of `asv.conf.json` itself.

`asv-gpu.conf.json`, alongside `asv.conf.json` at the repository root,
is that file. It is identical except for:

- `env`: `JAX_PLATFORMS` is `cuda` instead of `cpu`.
- `env_dir`, `results_dir` and `html_dir`: `.asv/gpu-env`,
  `.asv/gpu-results` and `.asv/gpu-html` instead of `.asv/env`,
  `.asv/results` and `.asv/html`, so a GPU run neither overwrites nor
  mixes into the CPU result tree.

`benchmark_dir` is unchanged and shared: the suite itself is
backend-agnostic, so only the environment needs to differ. Drive it with
`--config`:

```sh
asv check --config asv-gpu.conf.json --python=same
asv run --config asv-gpu.conf.json --python=same --quick --dry-run --bench bench_linop
asv compare --config asv-gpu.conf.json main HEAD
```

`requirements.txt` pins plain `jax`/`jaxlib`, which resolve to CPU
wheels from PyPI. `asv-gpu.conf.json`'s `matrix.req` is empty, copied
from `asv.conf.json`, so as it stands, a bare `asv run --config
asv-gpu.conf.json` (no `--python=same`) would build an environment from
that same `requirements.txt` and only then set `JAX_PLATFORMS=cuda` on
it -- which leaves jax unable to find a GPU, not running on one. Setting
the environment variable does not change what gets installed. Making a
full, asv-managed `asv run` actually use a GPU needs a CUDA-enabled jax
pulled in instead, e.g. by adding `"jax": ["cuda12"]` to that `matrix.req`,
and a host whose CUDA/cuDNN runtime matches. That is fragile to set up
from nothing; where a GPU host already has a working jax-cuda install in
some existing Python environment, `--python=same` pointed at that
interpreter, as in the commands above, is the more reliable route, and
is also what the `--python=same` CPU workflow earlier in this file
already depends on.

Since it is the same physical machine, `asv`'s machine registration
(`~/.asv-machine.json`, or the `asv machine` command) can optionally be
given a second, distinctly-named profile for the GPU runs, and that name
passed via `--machine`, so that `asv show`/`asv publish` output stays
unambiguous about which numbers came from which backend. This is a
readability aid, not a requirement: the separate `results_dir` above is
what actually keeps the two from being compared as if equivalent.

## Layout

| File | Covers |
| --- | --- |
| `common.py` | shared helpers: synchronization, warm-up, cached test data |
| `bench_linop.py` | `scico.linop`: forward, adjoint and Gram application, including the native `linop.xray.XRayTransform2D`/`XRayTransform3D` projectors and the `linop.ProjectedGradient` family |
| `bench_functional.py` | `scico.functional`: evaluation and proximal operators |
| `bench_loss.py` | `scico.loss`: evaluation, gradient and proximal operators |
| `bench_operator.py` | `scico.operator` derivatives, and `scico.metric` |
| `bench_optimize.py` | `scico.optimize`: a fixed number of iterations of each solver |
| `bench_solver.py` | `scico.solver`: the inner solvers the optimizers use |
| `bench_numpy.py` | `scico.numpy` and `BlockArray`, against plain arrays |
| `bench_compile.py` | tracing and compilation cost, including cold start |
| `bench_import.py` | import cost, in a fresh subprocess |

## Benchmarking a jax-based library

Two mistakes specific to jax will silently produce meaningless timings
rather than an error. Both are handled by `common.py`, and anything added
to this suite must handle them too.

**Asynchronous dispatch.** A jax operation returns as soon as it is
enqueued on the device, not when it has been computed, so timing a bare
call measures Python dispatch overhead and nothing else. Measured on a
2000x2000 `float32` matrix product: 0.024 ms unblocked against 247 ms
blocked, a factor of about 10,000. **Every timed function must return its
result through `common.sync()`**, which wraps `jax.block_until_ready` and
maps over pytrees, so it handles a `BlockArray`, the lists of arrays the
optimizers hold, and the `(array, dict)` pairs the solvers return.

**Tracing and compilation.** The first call to a jitted function pays
costs orders of magnitude larger than the execution being measured: the
first ADMM solve of a 256x256 deconvolution problem took about 1227 ms
against about 116 ms for each subsequent solve. Benchmarks that measure
execution must warm every path they time, in `setup`, via
`BenchmarkBase.warmup()`. The `denoise_tv_multi.py` example script
documents the same effect and handles it the same way.

Note that the warm-up has to cover *each* timed operation, not just one
of them. An un-warmed benchmark does not fail; it silently reports a
compilation time. While this suite was being written, an un-warmed
elementwise multiply reported 26 ms where the true figure was 0.14 ms.

`bench_compile.py` deliberately measures what the warm-up hides, and so
has to defeat jax's caches. It does so in two ways. `common.compile_time`
wraps the callable in a freshly constructed `jax.jit` object, giving it an
identity no cache has seen; this was confirmed to recompile, and to agree
with an explicit `jax.clear_caches()`. `ColdStart` instead calls
`jax.clear_caches()` inside the timed region, which is the only way to
reach compilation performed inside scico's own operators. Do not enable
jax's persistent, on-disk compilation cache when running that module; it
is off by default, and would defeat both approaches.

## Writing benchmarks

- Derive from `common.BenchmarkBase`, which supplies a `timeout` generous
  enough to cover compilation done in `setup`, and the `warmup` helper.
- Return every timed result through `sync()`.
- Warm up every timed operation in `setup`.
- Fix iteration counts; never let a convergence tolerance decide how much
  work is done. A tolerance makes the work vary with numerical details
  that differ between commits, which both makes timings incomparable and
  reports a convergence change as a performance change.
- Draw random data through `common.random_array` and friends, which seed
  explicitly and cache, so that every commit sees identical input and
  asv's repeated `setup` calls do not regenerate it.
- Keep problems small. The suite is run across many commits, and the
  point is to compare like with like, not to saturate the hardware.
- Parametrize over names rather than over constructed objects, so that
  asv's result database keys on a stable, readable string.

## Not covered

- **Denoisers.** `functional.BM3D`, `functional.BM4D` and
  `functional.DnCNN` need optional dependencies, and `DnCNN` also needs
  weights from the `scico/data/flax` git submodule, which is unpopulated
  in a fresh checkout. Benchmarking them would make the suite fail to run
  rather than run more slowly.
- **`scico.flax`.** Training benchmarks would dominate the suite's run
  time, and the data generation they need has the same submodule
  dependency. Only the cost of importing it is covered, in
  `bench_import.py`.
- **`scico.ray`.** Needs a ray cluster.
- **Third-party projectors** (`astra`, `svmbir`) and `scico.examples`,
  all of which need optional dependencies. The native, pure-jax
  `linop.xray.XRayTransform2D`/`XRayTransform3D` have no such dependency
  and are covered in `bench_linop.py`.
- **`linop.CircularConvolve3D`** and **`optimize.admm.CircularConvolve3DSolver`.**
  Both need the optional `jaxdecomp` package.
- **`linop.ConvolveByX`.** Omitted since it may be deprecated soon.
- **Memory.** asv's `mem_` benchmarks size an object by pickling it,
  which does not meaningfully apply to a device array, and `peakmem_`
  reports process RSS, which does not reflect accelerator memory. Neither
  would measure what matters here.
