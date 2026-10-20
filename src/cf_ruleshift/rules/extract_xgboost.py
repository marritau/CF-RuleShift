from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Protocol

from .representation import Condition, Rule, deduplicate_rules


class DumpableBooster(Protocol):
    def get_dump(self, *, dump_format: str) -> list[str]: ...


def _feature_index(split: str, feature_names: Sequence[str]) -> int:
    if split.startswith("f") and split[1:].isdigit():
        index = int(split[1:])
        if index >= len(feature_names):
            raise ValueError(f"XGBoost feature index out of range: {split}")
        return index
    try:
        return list(feature_names).index(split)
    except ValueError as error:
        raise ValueError(f"Unknown XGBoost feature: {split}") from error


def extract_xgboost_rules(
    booster: DumpableBooster,
    feature_names: Sequence[str],
    max_conditions: int,
) -> list[Rule]:
    """Extract non-root paths from an XGBoost JSON model dump."""
    rules: list[Rule] = []
    for tree_index, tree_json in enumerate(booster.get_dump(dump_format="json")):
        root = json.loads(tree_json)

        def visit(node: dict[str, object], path: tuple[Condition, ...]) -> None:
            node_index = int(node["nodeid"])
            if path:
                rules.append(
                    Rule(
                        conditions=path,
                        source="xgboost",
                        tree_index=tree_index,
                        node_index=node_index,
                    )
                )
            if len(path) >= max_conditions or "leaf" in node:
                return

            split = str(node["split"])
            index = _feature_index(split, feature_names)
            threshold = float(node["split_condition"])
            children = {int(child["nodeid"]): child for child in node["children"]}
            yes_node = int(node["yes"])
            no_node = int(node["no"])
            name = str(feature_names[index])
            visit(
                children[yes_node],
                path + (Condition(index, name, "<", threshold),),
            )
            visit(
                children[no_node],
                path + (Condition(index, name, ">=", threshold),),
            )

        visit(root, ())
    return deduplicate_rules(rules)
