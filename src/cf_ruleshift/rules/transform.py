from __future__ import annotations

import numpy as np
from scipy import sparse

from .representation import Rule


class RuleTransformer:
    """Transform preprocessed features into a fixed binary rule matrix."""

    def __init__(self, rules: list[Rule]):
        self.rules = list(rules)

    def transform(self, matrix: np.ndarray | sparse.spmatrix) -> sparse.csr_matrix:
        if not self.rules:
            return sparse.csr_matrix((matrix.shape[0], 0), dtype=np.int8)
        columns = [sparse.csr_matrix(rule.evaluate(matrix).reshape(-1, 1)) for rule in self.rules]
        return sparse.hstack(columns, format="csr", dtype=np.int8)

    def fit_transform(self, matrix: np.ndarray | sparse.spmatrix) -> sparse.csr_matrix:
        return self.transform(matrix)
