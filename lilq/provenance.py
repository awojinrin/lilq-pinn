"""
Hardware / environment / git provenance capture
===================================================

Implements Computational_Package_1_v2.md Section 2's "Common Protocol"
requirement: every timed experiment records ``hardware.json`` and
``environment.txt`` so a later reader can determine exactly what
produced a given number without investigative archaeology. Most of the
manuscript-vs-repository discrepancies chased down earlier in this
project (DECISIONS.md, Codebase_v3_Proposal.md S2.5) came down to "which
run, which code version, which machine state produced this number" --
questions that took real work to answer after the fact only because
nothing recorded them at the time. This module exists to retire that
class of question going forward.

Every capture function is defensive: a missing tool (git, nvidia-smi) or
an unreadable field degrades to ``None``/``"available": False`` rather
than raising. Provenance capture must never be the reason a multi-hour
experiment run crashes.
"""

import contextlib
import io
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import scipy
import torch


# BLAS-relevant thread-count environment variables. The computational
# package spec requires these to be *set*, not just recorded -- BLAS
# libraries read them at load time, so they must be set in the
# environment before numpy/scipy is first imported (e.g. at the top of an
# experiment script's entry point, or in the submitting shell / SLURM job
# script). This module can only report what's currently in effect; it
# cannot retroactively fix an unset value in a process where numpy has
# already loaded.
_BLAS_THREAD_ENV_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def _run(args: list, cwd: Optional[Path] = None, timeout: float = 10.0) -> Optional[str]:
    """Run a subprocess, returning stripped stdout or None on any failure.

    Never raises: a missing executable, non-repo directory, or timeout
    all degrade to None rather than propagating.
    """
    try:
        # UTF-8, not the locale's encoding: a diff with non-ASCII text
        # otherwise fails to decode on Windows (cp1252) and stdout is None.
        result = subprocess.run(
            args, cwd=cwd, capture_output=True, text=True, timeout=timeout,
            encoding="utf-8", errors="replace",
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip()


BUNDLE_PROVENANCE_FILE = "PROVENANCE.json"


def capture_git_info(repo_root: Optional[Path] = None) -> dict:
    """Commit hash, branch, and any uncommitted diff.

    Defaults to the repository containing this file. Outside a git
    checkout (e.g. the source bundle uploaded to a cluster, which ships
    without ``.git``), falls back to the ``PROVENANCE.json`` that
    ``scripts/make_hprc_bundle.py`` writes into the bundle, marked
    ``"source": "bundle"``. Returns ``{"available": False}`` if neither
    exists -- callers should treat that as "provenance unknown", not an
    error.
    """
    if repo_root is None:
        repo_root = Path(__file__).resolve().parent.parent

    commit = _run(["git", "rev-parse", "HEAD"], cwd=repo_root)
    if commit is None:
        bundle_file = Path(repo_root) / BUNDLE_PROVENANCE_FILE
        try:
            with open(bundle_file) as f:
                bundled = json.load(f)
        except (OSError, ValueError):
            return {"available": False}
        return {"available": True, "source": "bundle", **bundled}

    branch = _run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=repo_root)
    diff = _run(["git", "diff", "HEAD"], cwd=repo_root)
    return {
        "available": True,
        "source": "git",
        "commit": commit,
        "branch": branch,
        "dirty": bool(diff),
        # Full diff can be large; still worth having in the JSON verbatim
        # since a dirty tree is exactly the "which code produced this"
        # ambiguity this module exists to eliminate.
        "diff": diff or None,
    }


def capture_blas_thread_env() -> dict:
    """Currently-set values of the BLAS thread-count environment variables."""
    return {k: os.environ.get(k) for k in _BLAS_THREAD_ENV_VARS}


def _cpu_model_name() -> Optional[str]:
    """Best-effort human-readable CPU model string, cross-platform."""
    if platform.system() == "Linux":
        try:
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except OSError:
            pass
    proc = platform.processor()
    return proc or None


def capture_cpu_info() -> dict:
    """``logical_cores`` is the whole machine; ``usable_cores`` is what this
    process may actually run on -- they differ inside a scheduler
    allocation (e.g. 64 vs the job's own cores on a cluster node)."""
    usable = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    return {
        "model": _cpu_model_name(),
        "machine": platform.machine(),
        "logical_cores": os.cpu_count(),
        "usable_cores": usable,
        "hostname": platform.node(),
        "system": f"{platform.system()} {platform.release()}",
    }


_SLURM_ENV_VARS = (
    "SLURM_JOB_ID", "SLURM_JOB_NAME", "SLURM_JOB_PARTITION", "SLURM_JOB_NODELIST",
    "SLURM_CPUS_PER_TASK", "SLURM_CPUS_ON_NODE", "SLURM_NTASKS",
    "SLURM_MEM_PER_NODE", "SLURM_MEM_PER_CPU", "SLURM_JOB_GPUS", "SLURM_GPUS_ON_NODE",
    "CUDA_VISIBLE_DEVICES", "SLURMD_NODENAME", "SLURM_JOB_ACCOUNT",
)


def _scontrol_fields(kind: str, name: Optional[str], keys) -> Optional[dict]:
    """Selected ``Key=Value`` fields of ``scontrol show <kind> <name>``."""
    if not name:
        return None
    out = _run(["scontrol", "show", kind, str(name)])
    if out is None:
        return None
    fields = {}
    for token in out.split():
        if "=" in token:
            k, v = token.split("=", 1)
            if k in keys:
                fields[k] = v
    return fields


def capture_scheduler_info() -> dict:
    """The SLURM allocation this run executed under (``{"slurm": False}``
    on a workstation) -- what a timing on a shared cluster node actually
    had to work with, which the node's hardware alone doesn't say. Adds the
    node's type (its features, GPUs, cores, memory) and whether the job held
    the node exclusively (``OverSubscribe=NO``), from ``scontrol``.

    ``holds_whole_node``: the job has every core and all the memory of its
    node, so no other job can be placed there -- the timing condition. From
    wave 2 on, the ``timed`` class gets it without ``--exclusive`` (one A100,
    48 cores, 360G; the advisor's reply to wave 1, item 2.3; Grace still
    charges it 192 SU/h, waves 2-3), so ``exclusive`` is then false and
    ``holds_whole_node`` true.
    ``gpus_allocated`` is the job's ``gres/gpu`` count from ``AllocTRES``."""
    if "SLURM_JOB_ID" not in os.environ:
        return {"slurm": False}
    info = {"slurm": True, **{k: os.environ.get(k) for k in _SLURM_ENV_VARS}}
    info["node"] = _scontrol_fields("node", os.environ.get("SLURMD_NODENAME"),
                                    ("NodeName", "AvailableFeatures", "ActiveFeatures", "Gres",
                                     "CPUTot", "RealMemory", "Partitions"))
    job = _scontrol_fields("job", os.environ.get("SLURM_JOB_ID"),
                           ("OverSubscribe", "Account", "Partition", "TRES", "ReqTRES", "AllocTRES",
                            "NumCPUs", "MinMemoryNode"))
    info["job"] = job
    info["exclusive"] = (job or {}).get("OverSubscribe") == "NO" if job else None
    info["holds_whole_node"] = _holds_whole_node(info)
    tres = (job or {}).get("AllocTRES") or (job or {}).get("TRES") or ""
    gpus = [t.split("=", 1)[1] for t in tres.split(",") if t.startswith("gres/gpu=")]
    info["gpus_allocated"] = int(gpus[0]) if gpus and gpus[0].isdigit() else None
    return info


def _holds_whole_node(info: dict) -> Optional[bool]:
    """Every core and all the memory of the node (None if unknown)."""
    node, job = info.get("node") or {}, info.get("job") or {}
    try:
        cores = int(job.get("NumCPUs") or info.get("SLURM_CPUS_ON_NODE")) == int(node["CPUTot"])
        memory = int(info.get("SLURM_MEM_PER_NODE")) >= int(node["RealMemory"])
    except (KeyError, TypeError, ValueError):
        return None
    return cores and memory


def capture_thread_info() -> dict:
    """Threads actually in effect: PyTorch's intra- and inter-op pools, and
    every native thread pool loaded in the process (BLAS, OpenMP) as
    ``threadpoolctl`` reports it -- what the libraries use, not only what the
    environment asked for (``blas_thread_env``; Addendum v2.2 Section 2.12)."""
    info = {"torch_num_threads": torch.get_num_threads(),
            "torch_num_interop_threads": torch.get_num_interop_threads()}
    try:
        from threadpoolctl import threadpool_info
        info["threadpools"] = [{k: pool.get(k) for k in ("user_api", "internal_api", "num_threads",
                                                        "version", "filepath")}
                               for pool in threadpool_info()]
    except Exception as e:           # threadpoolctl missing or failing: say so, never crash a run
        info["threadpools"] = f"unavailable: {type(e).__name__}"
    return info


# Which OpenMP runtime a process loaded. PyTorch's wheel ships its own (torch/lib/libgomp.so.1 on Linux);
# numpy's and scipy's BLAS bring the GCC module's on Grace. Whichever package is imported first decides,
# for the whole process. Package 1's runs loaded the module's; the item 3 CPU set's network processes
# loaded the wheel's, and that changed their arithmetic and their speed (DECISIONS.md, 17 November 2026).
OPENMP_KINDS = ('module', 'torch')


def openmp_libraries() -> list:
    """The file paths of the OpenMP runtimes loaded in this process (threadpoolctl)."""
    from threadpoolctl import threadpool_info
    return [p['filepath'] for p in threadpool_info() if p.get('internal_api') == 'openmp']


def openmp_library_kind(paths) -> Optional[str]:
    """'torch' if the PyTorch wheel's OpenMP library is among ``paths``, 'module' if only another one,
    None if there is none."""
    if not paths:
        return None
    return 'torch' if any('site-packages' in p and 'torch' in p for p in paths) else 'module'


def require_openmp(kind: str) -> list:
    """Stop the process (SystemExit) unless the OpenMP library it loaded is of ``kind`` (OPENMP_KINDS).

    numpy and torch are both loaded by this module's own imports, numpy first, so the check sees what the
    process will compute with: if neither was loaded before, the order is Package 1's; if torch was, the
    check reports the wheel's library. Returns the library paths."""
    if kind not in OPENMP_KINDS:
        raise ValueError(f'kind must be one of {OPENMP_KINDS}, not {kind!r}')
    libs = openmp_libraries()
    found = openmp_library_kind(libs)
    if found != kind:
        raise SystemExit(f'OPENMP LIBRARY CHECK FAILED: this process loaded the {found} OpenMP library '
                         f'({libs}), not the {kind} one: stopping before any run')
    print(f'OpenMP library: {kind} ({", ".join(libs)})', flush=True)
    return libs


def capture_gpu_info() -> dict:
    """GPU name, driver version, and total memory via nvidia-smi.

    Returns ``{"available": False}`` on a CPU-only machine or any
    non-NVIDIA setup -- nvidia-smi absent/failing is expected there, not
    an error.
    """
    output = _run([
        "nvidia-smi", "--query-gpu=name,driver_version,memory.total",
        "--format=csv,noheader",
    ])
    if output is None:
        return {"available": False}

    gpus = []
    for line in output.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 3:
            gpus.append({"name": parts[0], "driver_version": parts[1], "memory_total": parts[2]})
    return {
        "available": bool(gpus),
        "gpus": gpus,
        "cuda_available_to_torch": torch.cuda.is_available(),
        "torch_cuda_build_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
    }


def capture_package_versions() -> dict:
    return {
        "python": sys.version,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "torch": torch.__version__,
    }


def capture_hardware_json(repo_root: Optional[Path] = None) -> dict:
    """Everything Section 2 of the package spec asks for in ``hardware.json``,
    except the BLAS/LAPACK build details (those go verbatim in
    ``environment.txt`` via :func:`capture_environment_text` -- they're
    multi-line structured text, not a clean JSON field).
    """
    return {
        "cpu": capture_cpu_info(),
        "gpu": capture_gpu_info(),
        "scheduler": capture_scheduler_info(),
        "blas_thread_env": capture_blas_thread_env(),
        "threads": capture_thread_info(),
        "packages": capture_package_versions(),
        "git": capture_git_info(repo_root),
    }


def capture_environment_text() -> str:
    """Verbatim ``numpy.show_config()`` and ``scipy.show_config()`` output
    -- the BLAS/LAPACK backend detail the package spec asks for, which
    doesn't reduce cleanly to JSON -- and PyTorch's version and
    ``torch.__config__.show()`` (Addendum v2.2 Section 2.4).
    """
    parts = []
    for label, module in (("numpy.show_config()", np), ("scipy.show_config()", scipy)):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            module.show_config()
        parts.append(f"{'=' * 20} {label} {'=' * 20}\n{buf.getvalue()}")
    parts.append(f"{'=' * 20} torch {torch.__version__} (from {torch.__file__}) {'=' * 20}\n"
                 f"{torch.__config__.show()}")
    return "\n\n".join(parts)


# Addendum v2.2 Section 2.4: the L-BFGS evaluation counts and the 16x cap
# (lilq.solvers) assume PyTorch 2.10, whose strong-Wolfe line search is
# bounded by the step's remaining max_eval; 2.9.1's is not (checked on Grace).
REQUIRED_TORCH_VERSION = "2.10.0"


def assert_torch_version(required: str = REQUIRED_TORCH_VERSION) -> str:
    """Raise unless the imported torch is ``required`` (a local build suffix
    such as ``+cu126`` is allowed); returns the version."""
    version = torch.__version__
    if not (version == required or version.startswith(required + "+")):
        raise RuntimeError(f"torch {version} imported from {torch.__file__}; {required} is required "
                           f"(Addendum v2.2 Section 2.4). Is the venv first on PYTHONPATH?")
    return version


def job_dir(path) -> Path:
    """``path``, or ``path`` + ``_job<SLURM_JOB_ID>`` if a job already recorded its
    provenance there: a resubmitted job keeps the first job's record (the node its
    finished runs ran on) and writes its own beside it."""
    path = Path(path)
    if not (path / "hardware.json").exists():
        return path
    return path.with_name(f"{path.name}_job{os.environ.get('SLURM_JOB_ID') or os.getpid()}")


def save_provenance(output_dir: Path, repo_root: Optional[Path] = None) -> None:
    """Write ``hardware.json`` and ``environment.txt`` into ``output_dir``.

    Intended to be called once per experiment run, alongside whatever
    other results that run produces -- see any ``experiments/run_*.py``
    script for the call site.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Each file is written whole under a name of this process's own, then renamed: processes running
    # side by side that end together (Package 6's untimed job) leave one whole copy, never a torn one.
    hardware = json.dumps(capture_hardware_json(repo_root), indent=2)
    for name, text in (("hardware.json", hardware), ("environment.txt", capture_environment_text())):
        tmp = output_dir / f".{name}.{os.getpid()}.tmp"
        tmp.write_text(text)
        os.replace(tmp, output_dir / name)
