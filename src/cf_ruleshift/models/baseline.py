from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score


@dataclass(frozen=True)
class CandidateFit:
    c_value: float
    model: LogisticRegression
    active_count: int
    validation_score: float


class SparseRuleLogisticBaseline:
    """Label-only sparse logistic ensemble with a hard active-rule budget."""

    def __init__(
        self,
        max_active_rules: int = 64,
        regularization_grid: tuple[float, ...] = (0.001, 0.01, 0.1, 1.0),
        max_iter: int = 5000,
        tolerance: float = 1e-3,
        random_state: int = 42,
    ) -> None:
        if max_active_rules < 1:
            raise ValueError("max_active_rules must be positive")
        self.max_active_rules = max_active_rules
        self.regularization_grid = tuple(regularization_grid)
        self.max_iter = max_iter
        self.tolerance = tolerance
        self.random_state = random_state

    def fit(
        self,
        train_rules: np.ndarray | sparse.spmatrix,
        y_train: np.ndarray,
        validation_rules: np.ndarray | sparse.spmatrix,
        y_validation: np.ndarray,
    ) -> "SparseRuleLogisticBaseline":
        if train_rules.shape[1] == 0:
            raise ValueError("Cannot train baseline without candidate rules")
        candidates: list[CandidateFit] = []
        for c_value in self.regularization_grid:
            model = LogisticRegression(
                l1_ratio=1.0,
                solver="saga",
                C=float(c_value),
                max_iter=self.max_iter,
                tol=self.tolerance,
                random_state=self.random_state,
            )
            model.fit(train_rules, y_train)
            active = int(np.count_nonzero(model.coef_.ravel()))
            probability = model.predict_proba(validation_rules)[:, 1]
            score = float(average_precision_score(y_validation, probability))
            candidates.append(CandidateFit(c_value, model, active, score))

        within_budget = [fit for fit in candidates if 0 < fit.active_count <= self.max_active_rules]
        if within_budget:
            selected = max(within_budget, key=lambda fit: (fit.validation_score, -fit.active_count))
            active_indices = np.flatnonzero(selected.model.coef_.ravel())
            self.model_ = selected.model
            self.selected_c_ = selected.c_value
            self.validation_score_ = selected.validation_score
            self.selected_rule_indices_ = active_indices.astype(int)
            self.uses_full_rule_matrix_ = True
        else:
            source = max(candidates, key=lambda fit: (fit.validation_score, -fit.active_count))
            coefficients = np.abs(source.model.coef_.ravel())
            active_indices = np.flatnonzero(coefficients)
            if active_indices.size == 0:
                active_indices = np.argsort(coefficients)[-self.max_active_rules :]
            else:
                active_indices = active_indices[
                    np.argsort(coefficients[active_indices])[-self.max_active_rules :]
                ]
            active_indices = np.sort(active_indices)
            refit = LogisticRegression(
                C=np.inf,
                l1_ratio=0.0,
                solver="lbfgs",
                max_iter=self.max_iter,
                tol=self.tolerance,
                random_state=self.random_state,
            )
            refit.fit(train_rules[:, active_indices], y_train)
            self.model_ = refit
            self.selected_c_ = source.c_value
            self.validation_score_ = source.validation_score
            self.selected_rule_indices_ = active_indices.astype(int)
            self.uses_full_rule_matrix_ = False

        self.n_candidate_rules_ = int(train_rules.shape[1])
        self.intercept_ = float(self.model_.intercept_[0])
        self.n_iter_ = int(np.max(self.model_.n_iter_))
        if self.uses_full_rule_matrix_:
            self.active_rule_indices_ = np.flatnonzero(self.model_.coef_.ravel()).astype(int)
            self.active_coefficients_ = self.model_.coef_.ravel()[self.active_rule_indices_]
        else:
            self.active_rule_indices_ = self.selected_rule_indices_
            self.active_coefficients_ = self.model_.coef_.ravel().copy()
        if len(self.active_rule_indices_) > self.max_active_rules:
            raise RuntimeError("Active-rule budget was not enforced")
        return self

    def _model_matrix(self, rules: np.ndarray | sparse.spmatrix):
        return rules if self.uses_full_rule_matrix_ else rules[:, self.selected_rule_indices_]

    def predict_logit(self, rules: np.ndarray | sparse.spmatrix) -> np.ndarray:
        return np.asarray(self.model_.decision_function(self._model_matrix(rules))).ravel()

    def predict_proba(self, rules: np.ndarray | sparse.spmatrix) -> np.ndarray:
        positive = 1.0 / (1.0 + np.exp(-self.predict_logit(rules)))
        return np.column_stack([1.0 - positive, positive])

    def rule_contributions(self, rules: np.ndarray | sparse.spmatrix) -> np.ndarray:
        active_matrix = rules[:, self.active_rule_indices_]
        return active_matrix.multiply(self.active_coefficients_).toarray() if sparse.issparse(active_matrix) else np.asarray(active_matrix) * self.active_coefficients_

    def reconstructed_logit(self, rules: np.ndarray | sparse.spmatrix) -> np.ndarray:
        return self.intercept_ + self.rule_contributions(rules).sum(axis=1)
