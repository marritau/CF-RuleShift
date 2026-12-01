from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.special import expit

from .baseline import _weighted_soft_threshold


class ProbabilityTransferRuleStudent:
    """Sparse rule student trained on labels and teacher soft targets.

    The default objective follows the proposal's additive formulation:
    ``BCE(y, p_s) + alpha * BCE(p_t, p_s) + penalties``. The explicit
    ``loss_combination`` field prevents this from being confused with the
    alternative convex blend.
    """

    COMBINATIONS = {"additive", "convex"}

    def __init__(
        self,
        *,
        alpha: float = 0.5,
        temperature: float = 1.0,
        loss_combination: str = "additive",
        max_active_rules: int = 64,
        group_lasso_lambda: float = 0.0025,
        ridge_rho: float = 1e-4,
        max_iter: int = 5000,
        tolerance: float = 1e-6,
        coefficient_tolerance: float = 1e-10,
    ) -> None:
        if alpha < 0:
            raise ValueError("alpha must be non-negative")
        if loss_combination not in self.COMBINATIONS:
            raise ValueError(f"loss_combination must be one of {self.COMBINATIONS}")
        if loss_combination == "convex" and alpha > 1:
            raise ValueError("convex alpha must lie in [0, 1]")
        if temperature != 1.0:
            raise ValueError("The current fixed protocol requires temperature=1")
        if max_active_rules < 1:
            raise ValueError("max_active_rules must be positive")
        if group_lasso_lambda < 0 or ridge_rho < 0:
            raise ValueError("Regularisation weights must be non-negative")
        self.alpha = float(alpha)
        self.temperature = float(temperature)
        self.loss_combination = loss_combination
        self.max_active_rules = int(max_active_rules)
        self.group_lasso_lambda = float(group_lasso_lambda)
        self.ridge_rho = float(ridge_rho)
        self.max_iter = int(max_iter)
        self.tolerance = float(tolerance)
        self.coefficient_tolerance = float(coefficient_tolerance)

    @staticmethod
    def _linear_predictor(matrix, coefficients, intercept) -> np.ndarray:
        return np.asarray(matrix @ coefficients).ravel() + intercept

    def _loss_weights(self) -> tuple[float, float]:
        if self.loss_combination == "additive":
            return 1.0, self.alpha
        return 1.0 - self.alpha, self.alpha

    def _smooth_objective(self, matrix, labels, teacher, coefficients, intercept) -> float:
        logits = self._linear_predictor(matrix, coefficients, intercept)
        label_weight, teacher_weight = self._loss_weights()
        label_bce = np.mean(np.logaddexp(0.0, logits) - labels * logits)
        teacher_bce = np.mean(np.logaddexp(0.0, logits) - teacher * logits)
        ridge = 0.5 * self.ridge_rho * float(coefficients @ coefficients)
        return float(label_weight * label_bce + teacher_weight * teacher_bce + ridge)

    def _smooth_gradient(self, matrix, labels, teacher, coefficients, intercept):
        logits = self._linear_predictor(matrix, coefficients, intercept)
        probability = expit(logits)
        label_weight, teacher_weight = self._loss_weights()
        residual = (
            label_weight * (probability - labels)
            + teacher_weight * (probability - teacher)
        )
        coefficient_gradient = np.asarray(matrix.T @ residual).ravel() / labels.size
        coefficient_gradient += self.ridge_rho * coefficients
        return coefficient_gradient, float(residual.mean())

    def _objective(self, matrix, labels, teacher, coefficients, intercept, weights) -> float:
        penalty = self.group_lasso_lambda * float(np.sum(weights * np.abs(coefficients)))
        return self._smooth_objective(
            matrix, labels, teacher, coefficients, intercept
        ) + penalty

    def fit(self, train_rules, y_train, teacher_probability, rule_lengths):
        matrix = sparse.csr_matrix(train_rules, dtype=float)
        labels = np.asarray(y_train, dtype=float).ravel()
        teacher = np.asarray(teacher_probability, dtype=float).ravel()
        lengths = np.asarray(rule_lengths, dtype=float).ravel()
        if matrix.shape[1] == 0:
            raise ValueError("Cannot train student without candidate rules")
        if matrix.shape[0] != labels.size or labels.size != teacher.size:
            raise ValueError("Rule matrix, labels, and teacher targets have incompatible sizes")
        if lengths.size != matrix.shape[1] or np.any(lengths < 1):
            raise ValueError("One positive rule length is required per candidate rule")
        if np.unique(labels).size != 2 or np.any((labels < 0) | (labels > 1)):
            raise ValueError("Binary training labels must contain both classes")
        if not np.all(np.isfinite(teacher)) or np.any((teacher < 0) | (teacher > 1)):
            raise ValueError("Teacher targets must be finite probabilities")

        group_weights = np.sqrt(lengths)
        coefficients = np.zeros(matrix.shape[1], dtype=float)
        label_weight, teacher_weight = self._loss_weights()
        effective_prevalence = (
            label_weight * labels.mean() + teacher_weight * teacher.mean()
        ) / (label_weight + teacher_weight)
        prevalence = np.clip(effective_prevalence, 1e-8, 1.0 - 1e-8)
        intercept = float(np.log(prevalence / (1.0 - prevalence)))
        accelerated_coefficients = coefficients.copy()
        accelerated_intercept = intercept
        momentum = 1.0
        step = 1.0
        objective_history: list[float] = []

        for iteration in range(1, self.max_iter + 1):
            gradient, intercept_gradient = self._smooth_gradient(
                matrix,
                labels,
                teacher,
                accelerated_coefficients,
                accelerated_intercept,
            )
            smooth_before = self._smooth_objective(
                matrix, labels, teacher, accelerated_coefficients, accelerated_intercept
            )

            trial_step = step
            while True:
                candidate_coefficients = _weighted_soft_threshold(
                    accelerated_coefficients - trial_step * gradient,
                    trial_step * self.group_lasso_lambda * group_weights,
                )
                candidate_intercept = accelerated_intercept - trial_step * intercept_gradient
                coefficient_delta_search = candidate_coefficients - accelerated_coefficients
                intercept_delta_search = candidate_intercept - accelerated_intercept
                quadratic_bound = (
                    smooth_before
                    + float(gradient @ coefficient_delta_search)
                    + intercept_gradient * intercept_delta_search
                    + (
                        float(coefficient_delta_search @ coefficient_delta_search)
                        + intercept_delta_search * intercept_delta_search
                    )
                    / (2.0 * trial_step)
                )
                smooth_after = self._smooth_objective(
                    matrix, labels, teacher, candidate_coefficients, candidate_intercept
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
                matrix, labels, teacher, coefficients, intercept, group_weights
            )
            objective_history.append(current_objective)
            if (
                len(objective_history) > 1
                and abs(objective_history[-2] - current_objective)
                <= self.tolerance * max(1.0, abs(objective_history[-2]))
            ):
                break

        norms = np.abs(coefficients)
        nonzero = np.flatnonzero(norms > self.coefficient_tolerance)
        ranked = nonzero[np.argsort(-norms[nonzero], kind="stable")]
        selected = np.sort(ranked[: self.max_active_rules])
        if selected.size == 0:
            raise RuntimeError("Regularised student selected no rules")

        self.n_candidate_rules_ = int(matrix.shape[1])
        self.full_coefficients_ = coefficients
        self.full_rule_norms_ = norms
        self.full_nonzero_count_ = int(nonzero.size)
        self.active_rule_indices_ = selected.astype(int)
        self.active_coefficients_ = coefficients[selected]
        self.intercept_ = float(intercept)
        self.n_iter_ = iteration
        self.converged_ = iteration < self.max_iter
        self.objective_history_ = objective_history
        self.rule_lengths_ = lengths.astype(int)
        return self

    def predict_logit(self, rules) -> np.ndarray:
        return self._linear_predictor(
            rules[:, self.active_rule_indices_], self.active_coefficients_, self.intercept_
        )

    def predict_full_logit(self, rules) -> np.ndarray:
        return self._linear_predictor(rules, self.full_coefficients_, self.intercept_)

    def predict_proba(self, rules) -> np.ndarray:
        positive = expit(self.predict_logit(rules))
        return np.column_stack([1.0 - positive, positive])

    def rule_contributions(self, rules) -> np.ndarray:
        active = rules[:, self.active_rule_indices_]
        if sparse.issparse(active):
            return active.multiply(self.active_coefficients_).toarray()
        return np.asarray(active) * self.active_coefficients_

    def reconstructed_logit(self, rules) -> np.ndarray:
        return self.intercept_ + self.rule_contributions(rules).sum(axis=1)
