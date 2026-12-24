#!/usr/bin/env python

"""Manually run scico's test suite on a GPU-equipped host, against either
an open PR's head commit or an arbitrary branch (including main), and
(for a PR) report pass/fail back to GitHub as a commit status via the
``gh`` CLI.

scico itself is never installed into the target conda environment:
its source has no compiled extensions and its ``__version__`` is a
plain string literal rather than installed-package metadata, so the
checked-out worktree is simply prepended to ``PYTHONPATH`` instead.
This means repeated or concurrent runs sharing one --conda-env don't
interfere with each other the way they would if each run re-registered
its own `pip install -e .`. Pass --install-deps if the target ref
changes requirements.txt/dev_requirements.txt and those need picking
up; that step does mutate the shared environment.

SECURITY NOTE: this checks out and *executes* the target ref's code,
including PR branches from forks. There is no sandboxing beyond a
dedicated git worktree. Only run it against PRs whose diff you have
reviewed. By default it asks for interactive confirmation before
checking out a PR; pass --yes to skip that for unattended/cron use once
you trust the workflow (e.g. restricting it to PRs from known
collaborators).

Run `python run_gpu_ci.py -h` for usage details. See also availgpu.py
and envinfo.py in this directory.
"""

import argparse
import datetime
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

DEFAULT_REPO = "lanl/scico"
DEFAULT_CONTEXT = "gpu-tests"
DEFAULT_PYTEST_ARGS = "-x --level=2 --pyargs scico"
DEFAULT_WORK_DIR = Path.home() / ".cache" / "scico-gpu-ci"


class StepError(RuntimeError):
    """Raised for a problem in the environment/setup, as opposed to a
    test failure. Reported to GitHub (when applicable) as state 'error'
    rather than 'failure'.
    """


def log(msg):
    print(f"[run_gpu_ci] {msg}", flush=True)


def run(cmd, cwd=None, env=None, check=True, capture=False):
    """Run a command, echoing it first."""

    log("+ " + " ".join(shlex.quote(str(c)) for c in cmd))
    return subprocess.run(
        cmd,
        cwd=cwd,
        env=env,
        check=check,
        text=True,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.STDOUT if capture else None,
    )


def conda_wrap(cmd, conda_env):
    """Prefix `cmd` to run inside the named conda environment, if any."""

    if conda_env:
        return ["conda", "run", "-n", conda_env, "--no-capture-output", *cmd]
    return list(cmd)


# --------------------------------------------------------------------------
# GPU availability
# --------------------------------------------------------------------------


def check_gpus(conda_env, min_gpus, max_load, max_memory, visible_devices):
    """Check physical GPU availability/load (via GPUtil, same thresholds
    as availgpu.py) and that jax in the target environment actually sees
    a non-CPU device (same idea as envinfo.py). Raises StepError with a
    clear message if the host doesn't currently have enough free GPUs.
    Returns the CUDA_VISIBLE_DEVICES value to use for the test run.
    """

    if visible_devices:
        log(f"Using explicitly specified --visible-devices={visible_devices}; "
            "skipping load/memory check.")
        return visible_devices

    probe = (
        "import GPUtil, json\n"
        "gpus = GPUtil.getGPUs()\n"
        "avail = GPUtil.getAvailable(order='first', limit=65536, "
        f"maxLoad={max_load}, maxMemory={max_memory}, includeNan=False)\n"
        "print(json.dumps({'total': len(gpus), 'available': avail}))\n"
    )
    proc = run(conda_wrap(["python", "-c", probe], conda_env), check=False, capture=True)
    if proc.returncode != 0:
        raise StepError(
            "Could not query GPU status (is GPUtil installed in the target "
            f"environment?):\n{proc.stdout}"
        )
    info = json.loads(proc.stdout.strip().splitlines()[-1])

    if info["total"] == 0:
        raise StepError("No GPUs detected on this host.")
    if len(info["available"]) < min_gpus:
        raise StepError(
            f"Only {len(info['available'])} of {info['total']} GPUs are available "
            f"(load < {max_load}, memory < {max_memory}); need {min_gpus}. Try again "
            "later, or pass --visible-devices to force specific device indices."
        )

    jax_probe = (
        "import sys, jax\n"
        "sys.stderr = open('/dev/null', 'w')\n"
        "print(jax.devices()[0].device_kind)\n"
    )
    proc = run(conda_wrap(["python", "-c", jax_probe], conda_env), check=False, capture=True)
    kind = proc.stdout.strip().splitlines()[-1] if proc.returncode == 0 else "unknown"
    if kind.lower() == "cpu":
        raise StepError(
            "GPUs are physically present, but jax in the target environment reports "
            "device kind 'cpu'. Check the jax/jaxlib CUDA installation in that "
            "environment (or pass --conda-env to select the right one)."
        )

    chosen = info["available"][:min_gpus]
    log(f"GPU check OK: {len(info['available'])}/{info['total']} GPUs available "
        f"(jax device kind: {kind}); using device(s) {chosen}")
    return ",".join(str(d) for d in chosen)


# --------------------------------------------------------------------------
# Target resolution and checkout
# --------------------------------------------------------------------------


def resolve_pr(repo, pr_number):
    """Return (sha, description) for a PR's current head commit."""

    proc = run(
        ["gh", "pr", "view", str(pr_number), "--repo", repo,
         "--json", "headRefOid,headRefName,title,isCrossRepository,headRepositoryOwner"],
        capture=True,
    )
    data = json.loads(proc.stdout)
    fork_note = ""
    if data.get("isCrossRepository"):
        owner = data.get("headRepositoryOwner", {}).get("login", "?")
        fork_note = f" (fork: {owner})"
    desc = f"PR #{pr_number} '{data['title']}' @ {data['headRefName']}{fork_note}"
    return data["headRefOid"], desc


def ensure_worktree(repo_checkout, work_dir, name):
    """Create (if missing) and return the path to a dedicated worktree."""

    wt_path = work_dir / name
    if not wt_path.exists():
        work_dir.mkdir(parents=True, exist_ok=True)
        run(["git", "worktree", "add", "--detach", str(wt_path)], cwd=repo_checkout)
    else:
        log(f"Reusing existing worktree at {wt_path}")
    return wt_path


def checkout_target(wt_path, repo, pr_number, branch, skip_submodule):
    if pr_number is not None:
        run(["gh", "pr", "checkout", str(pr_number), "--repo", repo, "--force"], cwd=wt_path)
    else:
        run(["git", "fetch", "origin", branch], cwd=wt_path)
        run(["git", "checkout", "-B", branch, "FETCH_HEAD"], cwd=wt_path)

    sha = run(["git", "rev-parse", "HEAD"], cwd=wt_path, capture=True).stdout.strip()

    if not skip_submodule:
        # Also pulls LFS content via the smudge filter, assuming git-lfs
        # is installed and authenticated against the GitLab LFS endpoint
        # on this host (see data/README.rst).
        run(["git", "submodule", "update", "--init"], cwd=wt_path)
    else:
        log("Skipping 'data' submodule update (--skip-submodule); tests that need it "
            "(e.g. some denoiser/optimizer tests) may fail or be skipped.")

    return sha


# --------------------------------------------------------------------------
# Test execution
# --------------------------------------------------------------------------


def install_dependencies(wt_path, conda_env):
    """Install/update scico's declared dependencies (not scico itself) in
    the target environment. Opt-in (--install-deps) and only needed when
    the target ref changes requirements.txt/dev_requirements.txt; scico's
    own source is made importable via PYTHONPATH instead (see run_tests),
    since it has no compiled extensions and __version__ is a plain string
    literal in scico/__init__.py rather than installed-package metadata,
    so no install step is needed for scico itself.
    """

    run(conda_wrap(
        ["pip", "install", "-r", "requirements.txt", "-r", "dev_requirements.txt"], conda_env
    ), cwd=wt_path)


def run_tests(wt_path, conda_env, pytest_args, cuda_visible_devices, log_path, timeout):
    cmd = conda_wrap(["pytest", *shlex.split(pytest_args)], conda_env)
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = cuda_visible_devices
    # Make the worktree's scico importable without installing it, so that
    # runs sharing a conda environment (e.g. against different PRs, or
    # concurrently) don't interfere with each other by each registering
    # their own editable install over the last one.
    env["PYTHONPATH"] = os.pathsep.join(
        [str(wt_path)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    )

    log(f"Running tests (log: {log_path}) ...")
    log("+ " + " ".join(shlex.quote(c) for c in cmd))
    with open(log_path, "w") as logfile:
        proc = subprocess.Popen(
            cmd, cwd=wt_path, env=env, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
        try:
            for line in proc.stdout:
                sys.stdout.write(line)
                logfile.write(line)
            returncode = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            raise StepError(f"Test run exceeded timeout of {timeout}s and was killed.")
    return returncode == 0


def summarize_log(log_path, max_lines=40):
    """Return the tail of the log file, for use as a PR comment body."""

    lines = Path(log_path).read_text().splitlines()
    return "\n".join(lines[-max_lines:])


# --------------------------------------------------------------------------
# GitHub reporting
# --------------------------------------------------------------------------


def post_status(repo, sha, state, context, description, target_url=None):
    args = [
        "gh", "api", f"repos/{repo}/statuses/{sha}",
        "-f", f"state={state}",
        "-f", f"context={context}",
        "-f", f"description={description[:140]}",
    ]
    if target_url:
        args += ["-f", f"target_url={target_url}"]
    run(args)


def post_comment(repo, pr_number, body):
    run(["gh", "pr", "comment", str(pr_number), "--repo", repo, "--body", body])


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    target = p.add_mutually_exclusive_group(required=True)
    target.add_argument("--pr", type=int, metavar="N", help="Run against open PR number N.")
    target.add_argument("--branch", metavar="REF", help="Run against a branch (e.g. 'main'), "
                         "reported only locally since there is no associated PR.")

    p.add_argument("--repo", default=DEFAULT_REPO, help=f"GitHub repo (default: {DEFAULT_REPO}).")
    p.add_argument("--conda-env", metavar="NAME", help="Conda environment to run in. If "
                    "omitted, uses the currently activated environment.")
    p.add_argument("--repo-checkout", type=Path, default=Path.cwd(), help="Path to an "
                    "existing scico clone to create the worktree from (default: cwd).")
    p.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR, help="Directory "
                    f"holding per-target worktrees (default: {DEFAULT_WORK_DIR}).")
    p.add_argument("--log-dir", type=Path, default=None, help="Directory to write the "
                    "test log to (default: inside --work-dir).")

    p.add_argument("--context", default=DEFAULT_CONTEXT, help="Commit status context name "
                    f"(default: {DEFAULT_CONTEXT!r}).")
    p.add_argument("--pytest-args", default=DEFAULT_PYTEST_ARGS, help="Arguments passed to "
                    f"pytest (default: {DEFAULT_PYTEST_ARGS!r}).")
    p.add_argument("--timeout", type=int, default=None, help="Kill the test run after this "
                    "many seconds (default: no timeout).")

    p.add_argument("--min-gpus", type=int, default=1, help="Minimum number of free GPUs "
                    "required (default: 1).")
    p.add_argument("--max-load", type=float, default=0.1, help="Max GPU load fraction to "
                    "count as 'free' (default: 0.1).")
    p.add_argument("--max-memory", type=float, default=0.1, help="Max GPU memory fraction "
                    "to count as 'free' (default: 0.1).")
    p.add_argument("--visible-devices", metavar="LIST", help="Explicit CUDA_VISIBLE_DEVICES "
                    "value, bypassing the load/memory check.")

    p.add_argument("--skip-submodule", action="store_true", help="Don't update the 'data' "
                    "git submodule (skips pulling LFS content too).")
    p.add_argument("--install-deps", action="store_true", help="Install/update "
                    "requirements.txt and dev_requirements.txt in the target environment "
                    "before running tests. Off by default: scico's own source is made "
                    "importable via PYTHONPATH without installing anything, so this is "
                    "only needed when the target ref changes one of those files. Mutates "
                    "the shared conda environment, so avoid running concurrently with "
                    "another invocation using the same --conda-env.")
    p.add_argument("--skip-pending", action="store_true", help="Don't post an initial "
                    "'pending' status before running tests.")
    p.add_argument("--no-report", action="store_true", help="Run everything but never post "
                    "to GitHub, even if --pr was given (local-only, like --branch).")
    p.add_argument("--no-comment-on-failure", action="store_true", help="Don't post a PR "
                    "comment with log tail when the run fails (default: do post one).")
    p.add_argument("--dry-run", action="store_true", help="Resolve the target and check "
                    "GPU availability, then print the plan and exit without checking out "
                    "or running anything.")
    p.add_argument("--yes", action="store_true", help="Don't ask for confirmation before "
                    "checking out and executing the target's code.")
    return p.parse_args()


def main():
    args = parse_args()
    is_pr = args.pr is not None
    post_to_github = is_pr and not args.no_report

    # --- Resolve target -------------------------------------------------
    if is_pr:
        sha, description = resolve_pr(args.repo, args.pr)
        worktree_name = f"pr-{args.pr}"
    else:
        proc = run(["git", "ls-remote", f"https://github.com/{args.repo}.git", args.branch],
                   capture=True)
        if not proc.stdout.strip():
            sys.exit(f"ERROR: branch {args.branch!r} not found on {args.repo}.")
        sha = proc.stdout.split()[0]
        description = f"branch '{args.branch}'"
        worktree_name = f"branch-{args.branch.replace('/', '-')}"

    log(f"Target: {description} @ {sha}")

    if not args.yes and not args.dry_run:
        prompt = f"About to check out and execute code from {description}. Continue? [y/N] "
        if input(prompt).strip().lower() not in ("y", "yes"):
            sys.exit("Aborted.")

    # --- GPU check (before touching the worktree) ------------------------
    try:
        cuda_visible_devices = check_gpus(
            args.conda_env, args.min_gpus, args.max_load, args.max_memory, args.visible_devices
        )
    except StepError as e:
        log(f"GPU check failed: {e}")
        if post_to_github:
            post_status(args.repo, sha, "error", args.context, f"GPU check failed: {e}")
        sys.exit(1)

    log_dir = args.log_dir or (args.work_dir / "logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    log_path = log_dir / f"{worktree_name}-{timestamp}.log"

    if args.dry_run:
        log("Dry run requested; stopping here. Would have:")
        log(f"  - checked out {description} into {args.work_dir / worktree_name}")
        if args.install_deps:
            log("  - installed requirements.txt and dev_requirements.txt")
        log(f"  - run: pytest {args.pytest_args}  (CUDA_VISIBLE_DEVICES={cuda_visible_devices}, "
            "PYTHONPATH prepended with the worktree)")
        log(f"  - logged to {log_path}")
        if post_to_github:
            log(f"  - posted commit statuses to {args.repo}@{sha} under context "
                f"'{args.context}'")
        return

    if post_to_github and not args.skip_pending:
        post_status(args.repo, sha, "pending", args.context, "GPU tests running...")

    # --- Checkout, (optionally) install deps, run -------------------------
    try:
        wt_path = ensure_worktree(args.repo_checkout, args.work_dir, worktree_name)
        checked_out_sha = checkout_target(
            wt_path, args.repo, args.pr, args.branch, args.skip_submodule
        )
        if checked_out_sha != sha:
            log(f"NOTE: resolved sha {sha} but checked out {checked_out_sha} "
                "(the ref moved between resolution and checkout); reporting against "
                "the commit actually tested.")
            sha = checked_out_sha
        if args.install_deps:
            install_dependencies(wt_path, args.conda_env)
    except (subprocess.CalledProcessError, StepError) as e:
        msg = f"Setup failed: {e}"
        log(msg)
        if post_to_github:
            post_status(args.repo, sha, "error", args.context, msg)
        sys.exit(1)

    try:
        passed = run_tests(
            wt_path, args.conda_env, args.pytest_args, cuda_visible_devices, log_path,
            args.timeout,
        )
    except StepError as e:
        log(str(e))
        if post_to_github:
            post_status(args.repo, sha, "error", args.context, str(e))
        sys.exit(1)

    # --- Report -----------------------------------------------------------
    state = "success" if passed else "failure"
    description = "GPU tests passed" if passed else "GPU tests failed"
    log(f"{description} (log: {log_path})")

    if post_to_github:
        post_status(args.repo, sha, state, args.context, description)
        if not passed and not args.no_comment_on_failure:
            tail = summarize_log(log_path)
            body = f"GPU test run failed (`{args.context}`). Last lines of output:\n\n```\n{tail}\n```"
            post_comment(args.repo, args.pr, body)
    else:
        log(f"Local run only; no GitHub status posted. Full log at {log_path}")

    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
