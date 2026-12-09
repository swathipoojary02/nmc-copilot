"""Build dist/nmc_tools_lambda.zip for the AgentCore Gateway target.

    python -m infra.package_lambda

Installs Linux-compatible wheels (pydantic, numpy) so the zip runs on Lambda even when
built on Windows/WSL/macOS, then adds app/ and the manuals. Needs internet (pip).
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

DIST = Path("dist")
BUILD = DIST / "lambda_build"
IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", "agents", "agentcore_app.py", "api.py")


def build() -> Path:
    shutil.rmtree(BUILD, ignore_errors=True)
    BUILD.mkdir(parents=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "--quiet", "--target", str(BUILD),
         "--platform", "manylinux2014_x86_64", "--python-version", "3.12", "--only-binary=:all:",
         "pydantic>=2.7", "numpy>=1.26"], check=True)
    shutil.copytree("app", BUILD / "app", ignore=IGNORE)
    shutil.copytree("docs/corpus", BUILD / "docs" / "corpus")
    out = DIST / "nmc_tools_lambda.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in BUILD.rglob("*"):
            if f.is_file():
                zf.write(f, f.relative_to(BUILD))
    print(f"built {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return out


if __name__ == "__main__":
    build()
