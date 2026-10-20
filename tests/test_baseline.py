import numpy as np
from scipy import sparse

from cf_ruleshift.models import SparseRuleLogisticBaseline


def test_budget_and_prediction_reconstruction():
    rng = np.random.default_rng(5)
    rules = sparse.csr_matrix(rng.integers(0, 2, size=(300, 12)))
    logit = -1.0 + 1.6 * rules[:, 2].toarray().ravel() - 1.2 * rules[:, 7].toarray().ravel()
    probability = 1.0 / (1.0 + np.exp(-logit))
    labels = rng.binomial(1, probability)
    train, validation = rules[:220], rules[220:]
    y_train, y_validation = labels[:220], labels[220:]

    model = SparseRuleLogisticBaseline(
        max_active_rules=4,
        regularization_grid=(0.01, 0.03, 0.1, 0.3, 1.0),
        random_state=42,
    ).fit(train, y_train, validation, y_validation)

    assert len(model.active_rule_indices_) <= 4
    assert np.allclose(model.predict_logit(validation), model.reconstructed_logit(validation))
    assert np.allclose(
        model.predict_proba(validation)[:, 1],
        1.0 / (1.0 + np.exp(-model.reconstructed_logit(validation))),
    )
