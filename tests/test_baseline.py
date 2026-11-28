import numpy as np
from scipy import sparse

from cf_ruleshift.models import ProbabilityCalibrator, SparseRuleLogisticBaseline


def test_budget_and_prediction_reconstruction():
    rng = np.random.default_rng(5)
    rules = sparse.csr_matrix(rng.integers(0, 2, size=(300, 12)))
    logit = -1.0 + 1.6 * rules[:, 2].toarray().ravel() - 1.2 * rules[:, 7].toarray().ravel()
    probability = 1.0 / (1.0 + np.exp(-logit))
    labels = rng.binomial(1, probability)
    train, validation = rules[:220], rules[220:]
    y_train = labels[:220]

    model = SparseRuleLogisticBaseline(
        max_active_rules=4,
        group_lasso_lambda=0.0025,
        ridge_rho=1e-4,
        max_iter=3000,
    ).fit(train, y_train, np.ones(rules.shape[1], dtype=int))

    assert len(model.active_rule_indices_) <= 4
    assert model.n_candidate_rules_ == rules.shape[1]
    assert model.full_nonzero_count_ >= len(model.active_rule_indices_)
    expected_top = np.argsort(-np.abs(model.full_coefficients_))[:4]
    assert set(model.active_rule_indices_) == set(expected_top)
    assert np.allclose(model.predict_logit(validation), model.reconstructed_logit(validation))
    assert np.allclose(
        model.predict_proba(validation)[:, 1],
        1.0 / (1.0 + np.exp(-model.reconstructed_logit(validation))),
    )


def test_longer_rules_receive_larger_group_penalty():
    rng = np.random.default_rng(12)
    base = rng.integers(0, 2, size=400)
    rules = sparse.csr_matrix(np.column_stack([base, base]))
    labels = np.where(rng.random(400) < (0.2 + 0.6 * base), 1, 0)
    model = SparseRuleLogisticBaseline(
        max_active_rules=2,
        group_lasso_lambda=0.01,
        ridge_rho=1e-4,
        max_iter=3000,
    ).fit(rules, labels, np.array([1, 4]))
    assert abs(model.full_coefficients_[0]) >= abs(model.full_coefficients_[1])


def test_calibration_selects_and_refits_supported_method():
    scores = np.linspace(-3, 3, 120)
    labels = (scores + np.sin(scores * 2) > 0).astype(int)
    calibrator = ProbabilityCalibrator(cv_folds=3, random_state=42).fit(scores, labels)
    probability = calibrator.predict(scores)
    assert calibrator.method_ in {"identity", "platt", "isotonic"}
    assert set(calibrator.cv_results_) == {"identity", "platt", "isotonic"}
    assert np.all((probability >= 0) & (probability <= 1))
