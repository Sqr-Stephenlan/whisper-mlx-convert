#!/usr/bin/env python3
from __future__ import annotations

import importlib
import importlib.metadata
import json
import platform
import shutil
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LOCK = json.loads((ROOT / "config/source-lock.json").read_text(encoding="utf-8"))
MIN_FREE_BYTES = 15 * 1024**3


def main() -> int:
    checks: list[tuple[str, bool, str]] = []
    expected_runtime = LOCK["runtime"]
    checks.append(
        (
            "platform",
            platform.machine() == expected_runtime["platform"],
            platform.machine(),
        )
    )
    actual_python = f"{sys.version_info.major}.{sys.version_info.minor}"
    checks.append(
        ("python", actual_python == expected_runtime["python"], platform.python_version())
    )
    free_bytes = shutil.disk_usage(ROOT).free
    checks.append(("free_disk", free_bytes >= MIN_FREE_BYTES, f"{free_bytes / 1024**3:.1f} GiB"))

    for module_name in ("huggingface_hub", "mlx", "safetensors", "torch", "tqdm"):
        try:
            module = importlib.import_module(module_name)
            version = getattr(module, "__version__", None) or importlib.metadata.version(
                module_name
            )
            checks.append((f"import:{module_name}", True, str(version)))
        except Exception as exc:  # noqa: BLE001 - doctor must report any import failure
            checks.append((f"import:{module_name}", False, repr(exc)))

    try:
        mlx = importlib.import_module("mlx")
        version = getattr(mlx, "__version__", None) or importlib.metadata.version("mlx")
        checks.append(("mlx_version", version == expected_runtime["mlx_version"], str(version)))
    except Exception:
        pass

    for name, passed, detail in checks:
        print(f"{'PASS' if passed else 'FAIL'} {name}: {detail}")

    return 0 if all(passed for _, passed, _ in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
