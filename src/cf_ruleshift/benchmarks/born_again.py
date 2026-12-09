from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
from scipy import sparse


def export_forest(forest, path: Path, dataset: str) -> None:
    """Serialize sklearn trees into the official BA-Trees input format."""
    lines = [f"DATASET_NAME: {dataset}", "ENSEMBLE: RF_HARD_VOTE",
             f"NB_TREES: {len(forest.estimators_)}", f"NB_FEATURES: {forest.n_features_in_}",
             "NB_CLASSES: 2", f"MAX_TREE_DEPTH: {max(t.tree_.max_depth for t in forest.estimators_)}",
             "Format: node type left right feature threshold depth majority_class", ""]
    for number, estimator in enumerate(forest.estimators_):
        tree = estimator.tree_
        depths = np.zeros(tree.node_count, dtype=int)
        for node in range(tree.node_count):
            if tree.children_left[node] >= 0:
                depths[tree.children_left[node]] = depths[node] + 1
                depths[tree.children_right[node]] = depths[node] + 1
        lines += [f"[TREE {number}]", f"NB_NODES: {tree.node_count}"]
        for node in range(tree.node_count):
            leaf = tree.children_left[node] == -1
            label = int(np.argmax(tree.value[node])) if leaf else -1
            lines.append(f"{node} {'LN' if leaf else 'IN'} {tree.children_left[node]} "
                         f"{tree.children_right[node]} {tree.feature[node]} "
                         f"{tree.threshold[node]:.17g} {depths[node]} {label}")
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def hard_vote_teacher(forest, features) -> np.ndarray:
    """Match the C++ engine: majority of per-tree leaf classes, ties go to 0.

    sklearn RandomForest.predict averages leaf probabilities instead; these are
    distinct teacher outputs whenever leaves are impure.
    """
    votes = np.vstack([tree.predict(features) for tree in forest.estimators_])
    return (np.mean(votes, axis=0) > .5).astype(int)


class BornAgainTree:
    def __init__(self, path: Path):
        lines = path.read_text(encoding="utf-8").splitlines()
        self.n_features = int(next(line.split(":")[1] for line in lines if line.startswith("NB_FEATURES:")))
        rows = [line.split() for line in lines if len(line.split()) == 8
                and line.split()[0].isdigit() and line.split()[1] in ("LN", "IN")]
        expected = int(next(line.split(":")[1] for line in lines if line.startswith("NB_NODES:")))
        if len(rows) != expected or [int(row[0]) for row in rows] != list(range(expected)):
            raise ValueError("Invalid BA tree node table")
        self.rows = rows
        self.leaf = np.array([row[1] == "LN" for row in rows])
        self.left = np.array([int(row[2]) for row in rows])
        self.right = np.array([int(row[3]) for row in rows])
        self.feature = np.array([int(row[4]) for row in rows])
        self.threshold = np.array([float(row[5]) for row in rows])
        self.depth = np.array([int(row[6]) for row in rows])
        self.label = np.array([int(row[7]) for row in rows])
        for node in np.flatnonzero(~self.leaf):
            if not (0 <= self.feature[node] < self.n_features):
                raise ValueError("Invalid BA tree feature")
            if not (node < self.left[node] < expected and node < self.right[node] < expected):
                raise ValueError("Invalid or cyclic BA tree child index")

    def predict(self, features):
        features = features.toarray() if sparse.issparse(features) else np.asarray(features)
        if features.shape[1] != self.n_features:
            raise ValueError("Feature count differs from BA tree")
        predictions = np.empty(features.shape[0], dtype=int)
        stack = [(0, np.arange(features.shape[0]))]
        while stack:
            node, positions = stack.pop()
            if self.leaf[node]:
                predictions[positions] = self.label[node]
            elif positions.size:
                mask = features[positions, self.feature[node]] <= self.threshold[node]
                stack.extend([(self.left[node], positions[mask]), (self.right[node], positions[~mask])])
        return predictions

    def complexity(self):
        return {"leaf_rules": int(self.leaf.sum()),
                "max_conditions_per_path": int(self.depth.max()),
                "total_path_conditions": int(self.depth[self.leaf].sum()),
                "used_encoded_features": int(np.unique(self.feature[~self.leaf]).size)}


def extract(executable: Path, forest_path: Path, prefix: Path, *, timeout: int = 300):
    command = [str(executable.resolve()), str(forest_path.resolve()), str(prefix.resolve()),
               "-obj", "4", "-seed", "42", "-trees", "10"]
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as error:
        (prefix.parent / "native_timeout.txt").write_text(str(error), encoding="utf-8")
        raise
    (prefix.parent / "native_stdout.txt").write_text(completed.stdout, encoding="utf-8")
    (prefix.parent / "native_stderr.txt").write_text(completed.stderr, encoding="utf-8")
    completed.check_returncode()
    tree_path = Path(str(prefix) + ".tree")
    if not tree_path.exists():
        raise RuntimeError("Official BA-Trees did not write an output tree")
    return BornAgainTree(tree_path)
