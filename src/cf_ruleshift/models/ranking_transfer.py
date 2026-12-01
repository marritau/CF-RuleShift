from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.special import expit

from .baseline import _weighted_soft_threshold


@dataclass(frozen=True)
class RankingPairs:
    positive_indices: np.ndarray
    negative_indices: np.ndarray
    weights: np.ndarray
    is_hard: np.ndarray

    def __post_init__(self) -> None:
        size = self.positive_indices.size
        if not (
            self.negative_indices.size == size
            and self.weights.size == size
            and self.is_hard.size == size
        ):
            raise ValueError("Ranking pair arrays must have equal length")
        if size == 0:
            raise ValueError("Ranking pairs must be non-empty")
        if not (
            np.issubdtype(self.positive_indices.dtype, np.integer)
            and np.issubdtype(self.negative_indices.dtype, np.integer)
        ):
            raise ValueError("Ranking pair indices must be integers")
        if np.any(self.positive_indices < 0) or np.any(self.negative_indices < 0):
            raise ValueError("Ranking pair indices must be non-negative")
        if not np.all(np.isfinite(self.weights)) or np.any(self.weights <= 0):
            raise ValueError("Ranking pair weights must be finite and positive")


def build_teacher_guided_pairs(
    labels: np.ndarray,
    teacher_probability: np.ndarray,
    *,
    hard_negatives: int = 16,
    random_negatives: int = 16,
    agreement_weight: float = 1.0,
    disagreement_weight: float = 0.25,
    random_state: int = 42,
) -> RankingPairs:
    """Pair every positive with hard and random negatives.

    Labels determine direction. The teacher chooses the negatives with highest
    positive-class probability and only changes pair weights according to
    whether its probability ordering agrees with the labels.
    """

    y = np.asarray(labels, dtype=int).ravel()
    teacher = np.asarray(teacher_probability, dtype=float).ravel()
    if y.size != teacher.size:
        raise ValueError("Labels and teacher probabilities have incompatible sizes")
    if set(np.unique(y)) - {0, 1}:
        raise ValueError("Ranking labels must be binary")
    if not np.all(np.isfinite(teacher)) or np.any((teacher < 0) | (teacher > 1)):
        raise ValueError("Teacher probabilities must be finite and lie in [0, 1]")
    if hard_negatives < 0 or random_negatives < 0:
        raise ValueError("Pair counts must be non-negative")
    if agreement_weight <= 0 or disagreement_weight <= 0:
        raise ValueError("Pair weights must be positive")

    positives = np.flatnonzero(y == 1)
    negatives = np.flatnonzero(y == 0)
    if positives.size == 0 or negatives.size == 0:
        raise ValueError("Ranking requires both positive and negative rows")
    requested = int(hard_negatives) + int(random_negatives)
    if negatives.size < requested:
        raise ValueError(
            f"Ranking requires at least {requested} distinct negative rows"
        )

    hard_count = int(hard_negatives)
    hard_order = np.argsort(-teacher[negatives], kind="stable")
    hard = negatives[hard_order[:hard_count]]
    random_pool = negatives[hard_order[hard_count:]]
    random_count = int(random_negatives)
    rng = np.random.default_rng(random_state)

    pair_positive: list[np.ndarray] = []
    pair_negative: list[np.ndarray] = []
    pair_hard: list[np.ndarray] = []
    for positive in positives:
        random = (
            rng.choice(random_pool, size=random_count, replace=False)
            if random_count
            else np.empty(0, dtype=int)
        )
        chosen = np.concatenate([hard, random]).astype(int, copy=False)
        pair_positive.append(np.full(chosen.size, positive, dtype=int))
        pair_negative.append(chosen)
        pair_hard.append(
            np.concatenate(
                [np.ones(hard.size, dtype=bool), np.zeros(random.size, dtype=bool)]
            )
        )

    positive_indices = np.concatenate(pair_positive)
    negative_indices = np.concatenate(pair_negative)
    is_hard = np.concatenate(pair_hard)
    agrees = teacher[positive_indices] > teacher[negative_indices]
    weights = np.where(agrees, agreement_weight, disagreement_weight).astype(float)
    return RankingPairs(positive_indices, negative_indices, weights, is_hard)


def build_label_only_pairs(
    labels: np.ndarray,
    *,
    negatives_per_positive: int = 32,
    random_state: int = 42,
) -> RankingPairs:
    """Build the no-teacher ranking control with the same pair count.

    Labels define pair direction exactly as in the teacher-guided variant. All
    negatives are sampled uniformly and every pair has unit weight, so the
    teacher affects neither pair selection nor weighting.
    """
    y = np.asarray(labels, dtype=int).ravel()
    positives = np.flatnonzero(y == 1)
    negatives = np.flatnonzero(y == 0)
    if positives.size == 0 or negatives.size == 0:
        raise ValueError("Ranking requires both positive and negative rows")
    if negatives_per_positive < 1:
        raise ValueError("negatives_per_positive must be positive")
    count = int(negatives_per_positive)
    if negatives.size < count:
        raise ValueError(
            f"Ranking control requires at least {count} distinct negative rows"
        )
    rng = np.random.default_rng(random_state)
    pair_positive = []
    pair_negative = []
    for positive in positives:
        chosen = rng.choice(negatives, size=count, replace=False)
        pair_positive.append(np.full(count, positive, dtype=int))
        pair_negative.append(chosen.astype(int, copy=False))
    positive_indices = np.concatenate(pair_positive)
    negative_indices = np.concatenate(pair_negative)
    return RankingPairs(
        positive_indices=positive_indices,
        negative_indices=negative_indices,
        weights=np.ones(positive_indices.size, dtype=float),
        is_hard=np.zeros(positive_indices.size, dtype=bool),
    )


class RankingTransferRuleStudent:
    """Sparse rule student with supervised and teacher-weighted pairwise loss."""

    def __init__(
        self,
        *,
        ranking_beta: float = 0.2,
        max_active_rules: int = 64,
        group_lasso_lambda: float = 0.0025,
        ridge_rho: float = 1e-4,
        max_iter: int = 5000,
        tolerance: float = 1e-6,
        coefficient_tolerance: float = 1e-10,
    ) -> None:
        if ranking_beta < 0:
            raise ValueError("ranking_beta must be non-negative")
        if max_active_rules < 1:
            raise ValueError("max_active_rules must be positive")
        self.ranking_beta = float(ranking_beta)
        self.max_active_rules = int(max_active_rules)
        self.group_lasso_lambda = float(group_lasso_lambda)
        self.ridge_rho = float(ridge_rho)
        self.max_iter = int(max_iter)
        self.tolerance = float(tolerance)
        self.coefficient_tolerance = float(coefficient_tolerance)

    @staticmethod
    def _linear_predictor(matrix, coefficients, intercept):
        return np.asarray(matrix @ coefficients).ravel() + intercept

    def _smooth_objective(self, matrix, labels, pairs, coefficients, intercept):
        logits = self._linear_predictor(matrix, coefficients, intercept)
        supervised = np.mean(np.logaddexp(0.0, logits) - labels * logits)
        difference = logits[pairs.positive_indices] - logits[pairs.negative_indices]
        ranking = np.mean(pairs.weights * np.logaddexp(0.0, -difference))
        ridge = 0.5 * self.ridge_rho * float(coefficients @ coefficients)
        return float(supervised + self.ranking_beta * ranking + ridge)

    def _smooth_gradient(self, matrix, labels, pairs, coefficients, intercept):
        logits = self._linear_predictor(matrix, coefficients, intercept)
        residual = expit(logits) - labels
        row_gradient = residual / labels.size
        difference = logits[pairs.positive_indices] - logits[pairs.negative_indices]
        pair_gradient = (
            -self.ranking_beta * pairs.weights * expit(-difference) / pairs.weights.size
        )
        np.add.at(row_gradient, pairs.positive_indices, pair_gradient)
        np.add.at(row_gradient, pairs.negative_indices, -pair_gradient)
        gradient = np.asarray(matrix.T @ row_gradient).ravel()
        gradient += self.ridge_rho * coefficients
        # Pairwise differences cancel the intercept exactly.
        return gradient, float(residual.mean())

    def _objective(self, matrix, labels, pairs, coefficients, intercept, weights):
        penalty = self.group_lasso_lambda * float(
            np.sum(weights * np.abs(coefficients))
        )
        return self._smooth_objective(
            matrix, labels, pairs, coefficients, intercept
        ) + penalty

    def fit(self, train_rules, y_train, pairs: RankingPairs, rule_lengths):
        matrix = sparse.csr_matrix(train_rules, dtype=float)
        labels = np.asarray(y_train, dtype=float).ravel()
        lengths = np.asarray(rule_lengths, dtype=float).ravel()
        if matrix.shape[1] == 0:
            raise ValueError("Cannot train ranking student without candidate rules")
        if matrix.shape[0] != labels.size or lengths.size != matrix.shape[1]:
            raise ValueError("Ranking training inputs have incompatible sizes")
        if np.any(lengths < 1):
            raise ValueError("One positive length is required per candidate rule")
        if set(np.unique(labels)) != {0.0, 1.0}:
            raise ValueError("Ranking training requires binary labels {0, 1}")
        if np.max(np.concatenate([pairs.positive_indices, pairs.negative_indices])) >= labels.size:
            raise ValueError("Ranking pair index is outside the training matrix")
        if not np.all(labels[pairs.positive_indices] == 1.0):
            raise ValueError("Every ranking pair must start with a positive row")
        if not np.all(labels[pairs.negative_indices] == 0.0):
            raise ValueError("Every ranking pair must end with a negative row")

        group_weights = np.sqrt(lengths)
        coefficients = np.zeros(matrix.shape[1], dtype=float)
        prevalence = np.clip(labels.mean(), 1e-8, 1.0 - 1e-8)
        intercept = float(np.log(prevalence / (1.0 - prevalence)))
        accelerated_coefficients = coefficients.copy()
        accelerated_intercept = intercept
        momentum = 1.0
        step = 1.0
        history: list[float] = []

        for iteration in range(1, self.max_iter + 1):
            gradient, intercept_gradient = self._smooth_gradient(
                matrix, labels, pairs, accelerated_coefficients, accelerated_intercept
            )
            smooth_before = self._smooth_objective(
                matrix, labels, pairs, accelerated_coefficients, accelerated_intercept
            )
            trial_step = step
            while True:
                candidate_coefficients = _weighted_soft_threshold(
                    accelerated_coefficients - trial_step * gradient,
                    trial_step * self.group_lasso_lambda * group_weights,
                )
                candidate_intercept = accelerated_intercept - trial_step * intercept_gradient
                coefficient_delta = candidate_coefficients - accelerated_coefficients
                intercept_delta = candidate_intercept - accelerated_intercept
                bound = (
                    smooth_before
                    + float(gradient @ coefficient_delta)
                    + intercept_gradient * intercept_delta
                    + (
                        float(coefficient_delta @ coefficient_delta)
                        + intercept_delta * intercept_delta
                    )
                    / (2.0 * trial_step)
                )
                smooth_after = self._smooth_objective(
                    matrix, labels, pairs, candidate_coefficients, candidate_intercept
                )
                if smooth_after <= bound + 1e-12:
                    break
                trial_step *= 0.5
                if trial_step < 1e-12:
                    raise RuntimeError("Ranking proximal-gradient line search failed")

            previous_coefficients = coefficients
            previous_intercept = intercept
            coefficients = candidate_coefficients
            intercept = candidate_intercept
            next_momentum = (1.0 + np.sqrt(1.0 + 4.0 * momentum * momentum)) / 2.0
            acceleration = (momentum - 1.0) / next_momentum
            accelerated_coefficients = coefficients + acceleration * (
                coefficients - previous_coefficients
            )
            accelerated_intercept = intercept + acceleration * (
                intercept - previous_intercept
            )
            momentum = next_momentum
            step = min(trial_step * 1.05, 1.0)
            objective = self._objective(
                matrix, labels, pairs, coefficients, intercept, group_weights
            )
            history.append(objective)
            if (
                len(history) > 1
                and abs(history[-2] - history[-1])
                <= self.tolerance * max(1.0, abs(history[-2]))
            ):
                break

        norms = np.abs(coefficients)
        nonzero = np.flatnonzero(norms > self.coefficient_tolerance)
        ranked = nonzero[np.argsort(-norms[nonzero], kind="stable")]
        selected = np.sort(ranked[: self.max_active_rules])
        if selected.size == 0:
            raise RuntimeError("Regularised ranking student selected no rules")
        self.full_coefficients_ = coefficients
        self.full_rule_norms_ = norms
        self.full_nonzero_count_ = int(nonzero.size)
        self.active_rule_indices_ = selected.astype(int)
        self.active_coefficients_ = coefficients[selected]
        self.intercept_ = float(intercept)
        self.n_iter_ = iteration
        self.converged_ = iteration < self.max_iter
        self.objective_history_ = history
        self.n_candidate_rules_ = int(matrix.shape[1])
        self.rule_lengths_ = lengths.astype(int)
        return self

    def predict_logit(self, rules):
        return self._linear_predictor(
            rules[:, self.active_rule_indices_], self.active_coefficients_, self.intercept_
        )

    def predict_full_logit(self, rules):
        return self._linear_predictor(rules, self.full_coefficients_, self.intercept_)

    def predict_proba(self, rules):
        positive = expit(self.predict_logit(rules))
        return np.column_stack([1.0 - positive, positive])

    def rule_contributions(self, rules):
        active = rules[:, self.active_rule_indices_]
        if sparse.issparse(active):
            return active.multiply(self.active_coefficients_).toarray()
        return np.asarray(active) * self.active_coefficients_

    def reconstructed_logit(self, rules):
        return self.intercept_ + self.rule_contributions(rules).sum(axis=1)
