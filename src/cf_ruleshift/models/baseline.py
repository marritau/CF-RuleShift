from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.special import expit


def _weighted_soft_threshold(
    values: np.ndarray, threshold: np.ndarray
) -> np.ndarray:
    return np.sign(values) * np.maximum(np.abs(values) - threshold, 0.0)


class SparseRuleLogisticBaseline:
    """Label-only rule ensemble fitted before applying the top-rule budget.

    The objective is binary cross-entropy plus a rule-length-weighted
    group-lasso term and a ridge term. The current model has one scalar
    coefficient per rule, so each group norm is ``abs(beta_j)``. Longer rules
    receive weight ``sqrt(rule_length)``.
    """

    def __init__(
        self,
        max_active_rules: int = 64,
        group_lasso_lambda: float = 0.0025,
        ridge_rho: float = 1e-4,
        max_iter: int = 5000,
        tolerance: float = 1e-6,
        coefficient_tolerance: float = 1e-10,
    ) -> None:
        if max_active_rules < 1:
            raise ValueError("max_active_rules must be positive")
        if group_lasso_lambda < 0 or ridge_rho < 0:
            raise ValueError("Regularisation weights must be non-negative")
        self.max_active_rules = int(max_active_rules)
        self.group_lasso_lambda = float(group_lasso_lambda)
        self.ridge_rho = float(ridge_rho)
        self.max_iter = int(max_iter)
        self.tolerance = float(tolerance)
        self.coefficient_tolerance = float(coefficient_tolerance)

    @staticmethod
    def _linear_predictor(
        matrix: np.ndarray | sparse.spmatrix,
        coefficients: np.ndarray,
        intercept: float,
    ) -> np.ndarray:
        return np.asarray(matrix @ coefficients).ravel() + intercept

    def _smooth_objective(
        self,
        matrix: np.ndarray | sparse.spmatrix,
        labels: np.ndarray,
        coefficients: np.ndarray,
        intercept: float,
    ) -> float:
        logits = self._linear_predictor(matrix, coefficients, intercept)
        cross_entropy = np.mean(np.logaddexp(0.0, logits) - labels * logits)
        ridge = 0.5 * self.ridge_rho * float(coefficients @ coefficients)
        return float(cross_entropy + ridge)

    def _objective(
        self,
        matrix: np.ndarray | sparse.spmatrix,
        labels: np.ndarray,
        coefficients: np.ndarray,
        intercept: float,
        group_weights: np.ndarray,
    ) -> float:
        penalty = self.group_lasso_lambda * float(
            np.sum(group_weights * np.abs(coefficients))
        )
        return self._smooth_objective(
            matrix, labels, coefficients, intercept
        ) + penalty

    def fit(
        self,
        train_rules: np.ndarray | sparse.spmatrix,
        y_train: np.ndarray,
        rule_lengths: np.ndarray,
    ) -> "SparseRuleLogisticBaseline":
        matrix = sparse.csr_matrix(train_rules, dtype=float)
        labels = np.asarray(y_train, dtype=float).ravel()
        lengths = np.asarray(rule_lengths, dtype=float).ravel()
        if matrix.shape[1] == 0:
            raise ValueError("Cannot train baseline without candidate rules")
        if matrix.shape[0] != labels.size:
            raise ValueError("Rule matrix and labels have incompatible sizes")
        if lengths.size != matrix.shape[1] or np.any(lengths < 1):
            raise ValueError("One positive rule length is required per candidate rule")
        if np.unique(labels).size != 2:
            raise ValueError("Binary training labels must contain both classes")

        group_weights = np.sqrt(lengths)
        coefficients = np.zeros(matrix.shape[1], dtype=float)
        prevalence = np.clip(labels.mean(), 1e-8, 1.0 - 1e-8)
        intercept = float(np.log(prevalence / (1.0 - prevalence)))
        accelerated_coefficients = coefficients.copy()
        accelerated_intercept = intercept
        momentum = 1.0
        step = 1.0
        objective_history: list[float] = []

        for iteration in range(1, self.max_iter + 1):
            logits = self._linear_predictor(
                matrix, accelerated_coefficients, accelerated_intercept
            )
            residual = expit(logits) - labels
            gradient = np.asarray(matrix.T @ residual).ravel() / labels.size
            gradient += self.ridge_rho * accelerated_coefficients
            intercept_gradient = float(residual.mean())
            smooth_before = self._smooth_objective(
                matrix, labels, accelerated_coefficients, accelerated_intercept
            )

            trial_step = step
            while True:
                candidate_coefficients = _weighted_soft_threshold(
                    accelerated_coefficients - trial_step * gradient,
                    trial_step * self.group_lasso_lambda * group_weights,
                )
                candidate_intercept = (
                    accelerated_intercept - trial_step * intercept_gradient
                )
                search_coefficient_delta = (
                    candidate_coefficients - accelerated_coefficients
                )
                search_intercept_delta = candidate_intercept - accelerated_intercept
                quadratic_bound = (
                    smooth_before
                    + float(gradient @ search_coefficient_delta)
                    + intercept_gradient * search_intercept_delta
                    + (
                        float(search_coefficient_delta @ search_coefficient_delta)
                        + search_intercept_delta * search_intercept_delta
                    )
                    / (2.0 * trial_step)
                )
                smooth_after = self._smooth_objective(
                    matrix, labels, candidate_coefficients, candidate_intercept
                )
                if smooth_after <= quadratic_bound + 1e-12:
                    break
                trial_step *= 0.5
                if trial_step < 1e-12:
                    raise RuntimeError("Proximal-gradient line search failed")

            coefficient_delta = candidate_coefficients - coefficients
            intercept_delta = candidate_intercept - intercept
            coefficients = candidate_coefficients
            intercept = candidate_intercept
            next_momentum = (1.0 + np.sqrt(1.0 + 4.0 * momentum * momentum)) / 2.0
            acceleration = (momentum - 1.0) / next_momentum
            accelerated_coefficients = coefficients + acceleration * coefficient_delta
            accelerated_intercept = intercept + acceleration * intercept_delta
            momentum = next_momentum
            step = min(trial_step * 1.05, 1.0)
            current_objective = self._objective(
                matrix, labels, coefficients, intercept, group_weights
            )
            objective_history.append(current_objective)
            if (
                len(objective_history) > 1
                and abs(objective_history[-2] - current_objective)
                <= self.tolerance * max(1.0, abs(objective_history[-2]))
            ):
                break

        coefficient_norms = np.abs(coefficients)
        nonzero = np.flatnonzero(coefficient_norms > self.coefficient_tolerance)
        ranked = nonzero[np.argsort(-coefficient_norms[nonzero], kind="stable")]
        selected = np.sort(ranked[: self.max_active_rules])
        if selected.size == 0:
            raise RuntimeError("Regularised student selected no rules")

        self.n_candidate_rules_ = int(matrix.shape[1])
        self.full_coefficients_ = coefficients
        self.full_rule_norms_ = coefficient_norms
        self.full_nonzero_count_ = int(nonzero.size)
        self.active_rule_indices_ = selected.astype(int)
        self.active_coefficients_ = coefficients[self.active_rule_indices_]
        self.intercept_ = float(intercept)
        self.n_iter_ = iteration
        self.converged_ = iteration < self.max_iter
        self.objective_history_ = objective_history
        self.rule_lengths_ = lengths.astype(int)
        return self

    def predict_logit(self, rules: np.ndarray | sparse.spmatrix) -> np.ndarray:
        active = rules[:, self.active_rule_indices_]
        return self._linear_predictor(active, self.active_coefficients_, self.intercept_)

    def predict_full_logit(self, rules: np.ndarray | sparse.spmatrix) -> np.ndarray:
        """Return the penalised pre-budget score for selection diagnostics."""
        return self._linear_predictor(rules, self.full_coefficients_, self.intercept_)

    def predict_proba(self, rules: np.ndarray | sparse.spmatrix) -> np.ndarray:
        positive = expit(self.predict_logit(rules))
        return np.column_stack([1.0 - positive, positive])

    def rule_contributions(self, rules: np.ndarray | sparse.spmatrix) -> np.ndarray:
        active_matrix = rules[:, self.active_rule_indices_]
        if sparse.issparse(active_matrix):
            return active_matrix.multiply(self.active_coefficients_).toarray()
        return np.asarray(active_matrix) * self.active_coefficients_

    def reconstructed_logit(self, rules: np.ndarray | sparse.spmatrix) -> np.ndarray:
        return self.intercept_ + self.rule_contributions(rules).sum(axis=1)
