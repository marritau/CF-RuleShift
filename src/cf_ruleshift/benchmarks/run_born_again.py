"""Optional CPU retry of native BA-Trees; GPU does not accelerate the solver."""
import argparse
from pathlib import Path
import subprocess
import shutil

from cf_ruleshift.config import load_config
from .prepare import ROOT, prepare_dataset
from .run_extraction import run_bat
from .sources import ensure_source


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=300)
    args = parser.parse_args()
    if args.timeout < 1 or args.output.exists():
        raise ValueError("Positive timeout and fresh output directory required")
    vendor = ensure_source("born_again_trees") / "src/born_again_dp"
    compiler = shutil.which("g++")
    if compiler is None:
        raise RuntimeError("Native BA-Trees requires a C++11 compiler; GPU is not a substitute")
    args.output.mkdir(parents=True)
    executable = (args.output / "bornAgain").resolve()
    subprocess.run([compiler, "-std=c++11", "-O3", *[str(vendor / file) for file in
        ("main.cpp", "BornAgainDecisionTree.cpp", "FSpace.cpp", "RandomForest.cpp")], "-o", str(executable)], check=True)
    protocol = load_config(ROOT / "configs/benchmarks/protocol.yaml")
    _, experiment = prepare_dataset(protocol, "ieee_cis", ROOT.parent, args.output / "preparation", bundle=args.bundle)
    config = load_config(ROOT / "configs/benchmarks/extraction.yaml")["born_again_trees"]
    config["timeout_seconds"] = args.timeout
    run_bat(experiment, config, executable, args.output / "born_again")


if __name__ == "__main__":
    main()
