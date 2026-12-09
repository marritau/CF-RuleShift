from __future__ import annotations

import subprocess
from pathlib import Path

from cf_ruleshift.config import load_config

from .prepare import ROOT


def ensure_source(name):
    settings = load_config(ROOT / "configs/benchmarks/sources.yaml")["sources"][name]
    directory = ROOT / "outputs/benchmarks/vendor" / {
        "tabprobe": "tabprobe", "interaction_tabdistill": "interaction-tabdistill",
        "born_again_trees": "BA-Trees", "tabicl": "TabICL", "tabdpt": "TabDPT",
    }[name]
    if not directory.exists():
        directory.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", settings["repository"], str(directory)], check=True)
        subprocess.run(["git", "-C", str(directory), "checkout", "--detach", settings["commit"]], check=True)
    head = subprocess.check_output(["git", "-c", f"safe.directory={directory.as_posix()}",
                                   "-C", str(directory), "rev-parse", "HEAD"], text=True).strip()
    if head != settings["commit"]:
        raise ValueError(f"Wrong upstream revision for {name}: {head}")
    dirty = subprocess.check_output(["git", "-c", f"safe.directory={directory.as_posix()}",
                                    "-C", str(directory), "status", "--porcelain", "--untracked-files=no"], text=True)
    if dirty.strip():
        raise ValueError(f"Modified upstream source: {name}")
    return directory


def download_weights(name):
    from huggingface_hub import hf_hub_download
    settings = load_config(ROOT / "configs/benchmarks/sources.yaml")["sources"][name]
    return Path(hf_hub_download(repo_id=settings["hf_repository"], revision=settings["hf_revision"],
                               filename=settings["checkpoint"]))
