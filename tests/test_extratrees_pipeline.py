import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier

from cf_ruleshift.data import build_preprocessor
from cf_ruleshift.models import SparseRuleLogisticBaseline
from cf_ruleshift.rules import RuleTransformer, extract_extratrees_rules, filter_rules


def test_synthetic_extratrees_to_sparse_rule_baseline():
    rng = np.random.default_rng(11)
    frame = pd.DataFrame(
        {
            "PageValues": rng.normal(10, 5, 400),
            "BounceRates": rng.uniform(0, 0.3, 400),
            "VisitorType": rng.choice(["New", "Returning"], 400),
        }
    )
    logit = (
        -1.4
        + 1.8 * (frame["PageValues"] > 11)
        + 1.0 * (frame["VisitorType"] == "Returning")
        - 1.5 * (frame["BounceRates"] > 0.15)
    )
    probability = 1 / (1 + np.exp(-logit))
    labels = rng.binomial(1, probability)
    train_x, validation_x = frame.iloc[:300], frame.iloc[300:]
    train_y, validation_y = labels[:300], labels[300:]

    preprocessor = build_preprocessor(train_x)
    transformed_train = preprocessor.fit_transform(train_x)
    transformed_validation = preprocessor.transform(validation_x)
    generator = ExtraTreesClassifier(
        n_estimators=20,
        max_depth=3,
        min_samples_leaf=5,
        random_state=42,
    ).fit(transformed_train, train_y)
    candidates = extract_extratrees_rules(
        generator, preprocessor.get_feature_names_out(), max_conditions=3
    )
    filtered = filter_rules(candidates, transformed_train, 0.02, 0.98, 3)
    transformer = RuleTransformer(filtered.rules)
    train_rules = transformer.transform(transformed_train)
    validation_rules = transformer.transform(transformed_validation)
    baseline = SparseRuleLogisticBaseline(
        max_active_rules=8,
        regularization_grid=(0.01, 0.03, 0.1, 0.3),
    ).fit(train_rules, train_y, validation_rules, validation_y)

    assert filtered.rules
    assert max(rule.length for rule in filtered.rules) <= 3
    assert len(baseline.active_rule_indices_) <= 8
    assert np.allclose(
        baseline.predict_logit(validation_rules),
        baseline.reconstructed_logit(validation_rules),
    )
