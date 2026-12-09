"""Install into an isolated environment without invoking system ensurepip."""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import subprocess
import sys


def environment_python(directory: Path) -> Path:
    return directory / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def pip_command(directory: Path) -> list[str]:
    # pip >=22.3 can manage a target interpreter even without pip in that
    # interpreter. This avoids Debian/Kaggle's unavailable ensurepip seeder.
    return [sys.executable, "-m", "pip", "--python", str(directory)]


def create_environment(directory: Path) -> Path:
    directory = directory.resolve()
    version = subprocess.run([sys.executable, "-m", "pip", "--version"],
                             text=True, capture_output=True, check=True)
    parsed = re.match(r"pip (\d+)\.(\d+)", version.stdout)
    if parsed is None or tuple(map(int, parsed.groups())) < (22, 3):
        raise RuntimeError("The notebook image needs pip >=22.3 to manage an isolated interpreter")
    if directory.exists() and any(directory.iterdir()) and not (directory / "pyvenv.cfg").exists():
        raise ValueError(f"Refusing to overwrite an unrelated nonempty directory: {directory}")
    # Re-running also repairs a partial environment left by the old ensurepip
    # failure. No directory deletion or replacement of the host CUDA build.
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", "--system-site-packages", str(directory)], check=True)
    python = environment_python(directory)
    probe = "import pathlib,sys; assert pathlib.Path(sys.prefix).resolve() == pathlib.Path(sys.argv[1]).resolve()"
    subprocess.run([str(python), "-c", probe, str(directory)], check=True)
    return python


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--venv", type=Path, default=Path("/kaggle/working/cf-venv"))
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--create-only", action="store_true", help="Check environment creation without installing model dependencies")
    args = parser.parse_args()
    directory = args.venv.resolve()
    python = create_environment(directory)
    if not args.create_only:
        subprocess.run([*pip_command(directory), "install", "-r",
                        str(args.repo.resolve() / "configs/benchmarks/kaggle-requirements.txt")], check=True)
        subprocess.run([*pip_command(directory), "install", "--no-deps", "-e", str(args.repo.resolve())], check=True)
    print(f"Isolated Python ready: {python}", flush=True)


if __name__ == "__main__":
    main()
