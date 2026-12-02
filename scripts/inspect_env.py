"""Environment and hardware inspection script for XRay Intelligence."""

from __future__ import annotations

import json
import os
import platform
import shutil
import sys
from pathlib import Path


def detect_gpus_windows() -> list[str]:
    """Query Windows display adapter names from registry without external tools."""
    gpus: list[str] = []
    if platform.system() != "Windows":
        return gpus
    try:
        import winreg

        base_key = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
        for idx in range(8):
            try:
                key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, f"{base_key}\\000{idx}")
                desc, _ = winreg.QueryValueEx(key, "DriverDesc")
                gpus.append(str(desc))
            except OSError:
                continue
    except Exception:
        pass
    return gpus


def check_package(name: str) -> str | None:
    """Return installed package version or None."""
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:
        return None


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    disk_d = shutil.disk_usage(str(project_root))

    info = {
        "os": platform.platform(),
        "python_version": sys.version,
        "python_executable": sys.executable,
        "in_virtualenv": sys.prefix != sys.base_prefix,
        "workspace_root": str(project_root),
        "workspace_disk_free_gb": round(disk_d.free / (1024**3), 2),
        "gpus_detected": detect_gpus_windows(),
        "tools_in_path": {
            "uv": shutil.which("uv"),
            "psql": shutil.which("psql"),
            "node": shutil.which("node"),
            "npm": shutil.which("npm"),
            "nvidia-smi": shutil.which("nvidia-smi"),
        },
        "packages": {
            pkg: check_package(pkg)
            for pkg in [
                "torch",
                "torchvision",
                "torchxrayvision",
                "pydicom",
                "PyMuPDF",
                "rapidocr",
                "fastapi",
                "SQLAlchemy",
                "pytest",
            ]
        },
        "directory_structure_present": {
            rel: (project_root / rel).is_dir()
            for rel in [
                "backend/app/api",
                "backend/app/core",
                "backend/app/services/imaging",
                "backend/app/services/report_analysis",
                "backend/app/models",
                "backend/app/schemas",
                "backend/app/database",
                "ml/datasets",
                "ml/preprocessing",
                "ml/training",
                "ml/evaluation",
                "ml/checkpoints",
                "frontend/src/components",
                "frontend/src/pages",
                "frontend/src/services",
                "frontend/src/hooks",
                "frontend/src/types",
                "tests",
                "docs",
            ]
        },
    }
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
