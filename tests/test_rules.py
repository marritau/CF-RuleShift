import numpy as np
from scipy import sparse

import json

from cf_ruleshift.rules import (
    Condition,
    Rule,
    RuleTransformer,
    extract_xgboost_rules,
    filter_rules,
)


def test_rule_is_conjunction_of_conditions():
    matrix = np.array([[20.0, 0.02], [5.0, 0.2], [12.0, 0.3]])
    rule = Rule(
        (
            Condition(0, "PageValues", ">", 10.0),
            Condition(1, "BounceRates", "<=", 0.1),
        ),
        source="test",
    )
    assert rule.evaluate(matrix).tolist() == [1, 0, 0]


def test_contradictory_rule_is_detected():
    rule = Rule(
        (
            Condition(0, "x", ">", 10.0),
            Condition(0, "x", "<=", 5.0),
        ),
        source="test",
    )
    assert rule.is_contradictory()


def test_filter_and_transform_produce_binary_matrix():
    matrix = sparse.csr_matrix(np.array([[0.0], [1.0], [2.0], [3.0]]))
    rules = [
        Rule((Condition(0, "x", ">", 0.5),), source="test"),
        Rule((Condition(0, "x", ">", 0.5),), source="duplicate"),
        Rule((Condition(0, "x", ">", 10.0),), source="rare"),
    ]
    result = filter_rules(rules, matrix, 0.1, 0.9, max_conditions=3)
    transformed = RuleTransformer(result.rules).transform(matrix)
    assert len(result.rules) == 1
    assert result.removed["syntactic_duplicate"] == 1
    assert set(transformed.toarray().ravel()) <= {0, 1}


def test_functionally_duplicate_rules_keep_shortest_representation():
    matrix = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 1.0], [3.0, 1.0]])
    short = Rule((Condition(0, "x", ">", 0.5),), source="short")
    long_equivalent = Rule(
        (
            Condition(0, "x", ">", 0.5),
            Condition(1, "always_zero_or_one", ">=", 0.0),
        ),
        source="long",
    )
    result = filter_rules(
        [long_equivalent, short], matrix, min_support=0.1, max_support=0.9, max_conditions=3
    )
    assert result.rules == [short]
    assert result.removed["activation_duplicate"] == 1


def test_xgboost_json_paths_are_converted_to_rules():
    tree = {
        "nodeid": 0,
        "split": "f0",
        "split_condition": 10.0,
        "yes": 1,
        "no": 2,
        "missing": 1,
        "children": [
            {"nodeid": 1, "leaf": -0.3},
            {
                "nodeid": 2,
                "split": "f1",
                "split_condition": 0.1,
                "yes": 3,
                "no": 4,
                "missing": 3,
                "children": [
                    {"nodeid": 3, "leaf": 0.2},
                    {"nodeid": 4, "leaf": 0.8},
                ],
            },
        ],
    }

    class FakeBooster:
        def get_dump(self, *, dump_format):
            assert dump_format == "json"
            return [json.dumps(tree)]

    rules = extract_xgboost_rules(FakeBooster(), ["PageValues", "BounceRates"], 3)
    assert len(rules) == 4
    assert max(rule.length for rule in rules) == 2
    assert any(str(rule) == "PageValues >= 10 AND BounceRates >= 0.1" for rule in rules)
