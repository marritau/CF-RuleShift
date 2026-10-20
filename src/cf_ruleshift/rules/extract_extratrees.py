from __future__ import annotations

from collections.abc import Sequence

from sklearn.ensemble import ExtraTreesClassifier
from sklearn.tree import _tree

from .representation import Condition, Rule, deduplicate_rules


def extract_extratrees_rules(
    model: ExtraTreesClassifier,
    feature_names: Sequence[str],
    max_conditions: int,
) -> list[Rule]:
    """Extract every non-root path up to ``max_conditions`` from ExtraTrees."""
    rules: list[Rule] = []
    for tree_index, estimator in enumerate(model.estimators_):
        tree = estimator.tree_

        def visit(node: int, path: tuple[Condition, ...]) -> None:
            if path:
                rules.append(
                    Rule(
                        conditions=path,
                        source="extratrees",
                        tree_index=tree_index,
                        node_index=node,
                    )
                )
            if len(path) >= max_conditions or tree.feature[node] == _tree.TREE_UNDEFINED:
                return
            feature_index = int(tree.feature[node])
            threshold = float(tree.threshold[node])
            name = str(feature_names[feature_index])
            visit(
                int(tree.children_left[node]),
                path + (Condition(feature_index, name, "<=", threshold),),
            )
            visit(
                int(tree.children_right[node]),
                path + (Condition(feature_index, name, ">", threshold),),
            )

        visit(0, ())
    return deduplicate_rules(rules)

