"""Hardware/software environment summary.

Usage (from the project root):
    python src/env_report.py                 # detects the platform (colab / local)
    python src/env_report.py --label local   # or set the label by hand

Output: results/env_<local|colab>.json, plus a short summary on the console.

Recorded: Python version, OS, CPU (model, core count), RAM, GPU (if any), versions
of the core packages, the BLAS/OpenMP libraries in use (threadpoolctl) and whether
this is Colab or a local machine. If local and Colab results differ in the last
float digits, the BLAS library and package versions are the first things to compare.
"""
from __future__ import annotations

import argparse
import datetime as dt
import importlib.metadata as md
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"

PACKAGES = [
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "matplotlib",
    "seaborn",
    "ucimlrepo",
    "joblib",
    "threadpoolctl",
]


def safe_console() -> None:
    """Keep print() from crashing on non-ASCII characters in a Windows console (cp1254, cp857, ...)."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass


def detect_platform() -> str:
    """Return 'colab' or 'local'."""
    if "google.colab" in sys.modules:
        return "colab"
    if os.environ.get("COLAB_RELEASE_TAG") or os.environ.get("COLAB_GPU") is not None:
        return "colab"
    try:
        if importlib.util.find_spec("google.colab") is not None:
            return "colab"
    except (ImportError, ValueError):
        pass
    return "local"


def cpu_model() -> str:
    system = platform.system()
    if system == "Linux":
        try:
            with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as f:
                for line in f:
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except OSError:
            pass
    elif system == "Windows":
        try:
            import winreg

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            )
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    elif system == "Darwin":
        try:
            out = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True, text=True, timeout=10,
            )
            if out.returncode == 0 and out.stdout.strip():
                return out.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
    return platform.processor() or "unknown"


def memory_info() -> dict:
    try:
        import psutil

        vm = psutil.virtual_memory()
        return {
            "total_gb": round(vm.total / 1024**3, 2),
            "physical_cores": psutil.cpu_count(logical=False),
        }
    except ImportError:
        pass
    if platform.system() == "Linux":
        try:
            with open("/proc/meminfo", encoding="utf-8") as f:
                info = {ln.split(":")[0]: ln.split(":")[1].strip() for ln in f if ":" in ln}
            kb = int(info["MemTotal"].split()[0])
            return {"total_gb": round(kb / 1024**2, 2)}
        except (OSError, KeyError, ValueError):
            pass
    return {}


def gpu_info() -> list[str]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    try:
        out = subprocess.run(
            [exe, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=20,
        )
        return [ln.strip() for ln in out.stdout.splitlines() if ln.strip()]
    except (OSError, subprocess.SubprocessError):
        return []


def package_versions() -> dict:
    vers = {}
    for name in PACKAGES:
        try:
            vers[name] = md.version(name)
        except md.PackageNotFoundError:
            vers[name] = None
    return vers


def blas_info() -> list[dict]:
    """BLAS/OpenMP libraries loaded by numpy, scipy and scikit-learn."""
    try:
        import numpy  # noqa: F401  (imported so that BLAS gets loaded)
        import scipy.linalg  # noqa: F401
        import sklearn  # noqa: F401
        from threadpoolctl import threadpool_info
    except ImportError:
        return []
    keep = ("user_api", "internal_api", "version", "num_threads", "threading_layer", "architecture")
    return [{k: d.get(k) for k in keep if k in d} for d in threadpool_info()]


def collect(label: str) -> dict:
    return {
        "label": label,
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "build": " ".join(platform.python_build()),
            "compiler": platform.python_compiler(),
        },
        "os": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "platform": platform.platform(),
        },
        "cpu": {
            "model": cpu_model(),
            "machine": platform.machine(),
            "logical_cores": os.cpu_count(),
        },
        "memory": memory_info(),
        "gpu": gpu_info(),
        "packages": package_versions(),
        "blas_openmp": blas_info(),
    }


def print_summary(env: dict, path: Path) -> None:
    print(f"=== Environment report: {env['label']} ===")
    print(f"Python   : {env['python']['version']} ({env['python']['implementation']})")
    print(f"OS       : {env['os']['platform']}")
    cores = env["cpu"]["logical_cores"]
    phys = env["memory"].get("physical_cores")
    print(f"CPU      : {env['cpu']['model']} | logical={cores} physical={phys}")
    if env["memory"].get("total_gb") is not None:
        print(f"RAM      : {env['memory']['total_gb']} GB")
    print(f"GPU      : {', '.join(env['gpu']) if env['gpu'] else 'none / not used'}")
    print("Packages :")
    for k, v in env["packages"].items():
        print(f"  {k:<14} {v if v else 'NOT INSTALLED'}")
    if env["blas_openmp"]:
        print("BLAS/OpenMP:")
        for d in env["blas_openmp"]:
            print(f"  {d.get('internal_api')} {d.get('version')} threads={d.get('num_threads')}")
    print(f"-> {path.relative_to(ROOT).as_posix()}")


def main(argv: list[str] | None = None) -> int:
    safe_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", choices=["local", "colab"], default=None,
                    help="Label used in the file name; detected automatically if omitted.")
    args = ap.parse_args(argv)

    label = args.label or detect_platform()
    env = collect(label)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"env_{label}.json"
    path.write_text(json.dumps(env, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print_summary(env, path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
