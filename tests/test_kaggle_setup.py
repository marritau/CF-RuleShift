import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import pytest


@pytest.fixture
def setup_script():
    path = Path(__file__).resolve().parents[1] / "scripts/kaggle_setup.py"
    spec = importlib.util.spec_from_file_location("kaggle_setup", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_pipless_environment_installs_into_target_without_ensurepip(tmp_path, setup_script):
    environment = tmp_path / "isolated"
    python = setup_script.create_environment(environment)
    cfg = (environment / "pyvenv.cfg").read_text().lower()
    assert "include-system-site-packages = true" in cfg
    # There is no seeded pip in this environment's own site-packages.
    assert not list(environment.rglob("pip-*.dist-info"))
    wheel = tmp_path / "cfbootstrap_probe-0.0.0-py3-none-any.whl"
    files = {
        "cfbootstrap_probe/__init__.py": "MARKER = 'installed-only-in-isolated-target'\n",
        "cfbootstrap_probe-0.0.0.dist-info/METADATA": "Metadata-Version: 2.1\nName: cfbootstrap-probe\nVersion: 0.0.0\n",
        "cfbootstrap_probe-0.0.0.dist-info/WHEEL": "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
    }
    files["cfbootstrap_probe-0.0.0.dist-info/RECORD"] = "\n".join(f"{name},," for name in [*files, "cfbootstrap_probe-0.0.0.dist-info/RECORD"])
    with ZipFile(wheel, "w") as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    subprocess.run([*setup_script.pip_command(environment), "install", "--no-index", "--no-deps", str(wheel)], check=True)
    probe = "import cfbootstrap_probe,pathlib,sys; assert pathlib.Path(cfbootstrap_probe.__file__).is_relative_to(pathlib.Path(sys.prefix)); print(cfbootstrap_probe.MARKER)"
    result = subprocess.run([str(python), "-c", probe], text=True, capture_output=True, check=True)
    assert result.stdout.strip() == "installed-only-in-isolated-target"
    host = subprocess.run([sys.executable, "-I", "-c", "import cfbootstrap_probe"], capture_output=True)
    assert host.returncode != 0


def test_partial_environment_can_be_repaired_without_deletion(tmp_path, setup_script):
    environment = tmp_path / "partial"
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(environment)], check=True)
    marker = environment / "preserved.marker"
    marker.write_text("preserve")
    python = setup_script.create_environment(environment)
    assert marker.read_text() == "preserve"
    subprocess.run([str(python), "-c", "import sys; assert sys.prefix != sys.base_prefix"], check=True)
    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()
    (unrelated / "data.txt").write_text("leave intact")
    with pytest.raises(ValueError, match="unrelated"):
        setup_script.create_environment(unrelated)
    assert (unrelated / "data.txt").read_text() == "leave intact"


def test_notebook_uses_repo_bootstrap_instead_of_builtin_ensurepip():
    path = Path(__file__).resolve().parents[1] / "notebooks/kaggle_missing_comparisons.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    source = "".join(next(cell for cell in notebook["cells"] if cell.get("id") == "checkout")["source"])
    assert "scripts/kaggle_setup.py" in source
    assert "'-m', 'venv'" not in source
