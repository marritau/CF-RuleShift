import numpy as np
import pytest
from scipy import sparse

from cf_ruleshift.benchmarks.born_again import BornAgainTree, hard_vote_teacher


def test_native_tree_threshold_equality_and_sparse_input(tmp_path):
    path = tmp_path / "tree.txt"
    path.write_text("NB_FEATURES: 1\nNB_NODES: 3\n"
                    "0 IN 1 2 0 0.5 0 -1\n"
                    "1 LN -1 -1 -1 -2 1 0\n"
                    "2 LN -1 -1 -1 -2 1 1\n")
    tree = BornAgainTree(path)
    assert tree.predict(sparse.csr_matrix([[.5], [.6]])).tolist() == [0, 1]
    assert tree.complexity()["leaf_rules"] == 2
    path.write_text(path.read_text().replace("0 IN 1 2", "0 IN 0 2"))
    with pytest.raises(ValueError, match="cyclic"):
        BornAgainTree(path)


def test_native_teacher_is_hard_vote_with_ties_to_zero():
    class FixedTree:
        def __init__(self, value):
            self.value = np.array(value)

        def predict(self, features):
            return self.value

    forest = type("Forest", (), {"estimators_": [FixedTree([1, 0, 1]), FixedTree([0, 0, 1])]})()
    assert hard_vote_teacher(forest, np.zeros((3, 1))).tolist() == [0, 0, 1]
