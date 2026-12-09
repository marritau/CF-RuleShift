"""Streaming interface to the pinned TabProbe conditional-reconstruction method.

Only the class-consequent rules consumed by upstream CBA are materialised.
All single/pair queries and all per-feature reconstructions are retained.
"""
from __future__ import annotations

from itertools import combinations, islice, product

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder


class TrainingDiscretizer:
    """Native qcut labels, with bin boundaries frozen before held-out prediction."""

    def __init__(self, n_bins=5):
        self.n_bins = n_bins

    def fit(self, data):
        self.columns_ = list(data.columns)
        self.bins_ = {}
        for column in self.columns_:
            values = data[column]
            if (not pd.api.types.is_numeric_dtype(values.dtype)
                    or pd.api.types.is_bool_dtype(values.dtype) or values.nunique() < 10):
                continue
            try:
                categorical, edges = pd.qcut(values, self.n_bins, duplicates="drop", retbins=True)
            except ValueError:
                continue
            labels = [f"[{item.left:.2f},{item.right:.2f})" for item in categorical.cat.categories]
            self.bins_[column] = (edges, labels)
        return self

    def transform(self, data):
        result = data[self.columns_].copy()
        for column in self.columns_:
            if column not in self.bins_:
                result[column] = result[column].astype(str)
                continue
            edges, labels = self.bins_[column]
            # Extend the two outer training bins for unseen extremes. Internal
            # edges and labels stay frozen; test values never refit quantiles.
            extended = edges.copy()
            extended[0], extended[-1] = -np.inf, np.inf
            codes = pd.cut(data[column], extended, labels=False, include_lowest=True)
            result[column] = [labels[int(code)] if pd.notna(code) else "nan" for code in codes]
        return result


def query_count(sizes):
    dimension = sum(sizes)
    return dimension + (dimension * dimension - sum(size * size for size in sizes)) // 2


def descriptions(sizes):
    for length in (1, 2):
        for features in combinations(range(len(sizes)), length):
            for classes in product(*(range(sizes[feature]) for feature in features)):
                yield tuple(zip(features, classes))


def query_batches(sizes, batch_size):
    """Yield the native uniform-unmarked query rows in exactly native order."""
    if batch_size < 1 or any(size < 1 for size in sizes):
        raise ValueError("Positive batch size and category counts required")
    offsets = np.r_[0, np.cumsum(sizes)]
    base = np.concatenate([np.full(size, 1 / size) for size in sizes])
    iterator = descriptions(sizes)
    position = 0
    while batch := list(islice(iterator, batch_size)):
        matrix = np.tile(base, (len(batch), 1))
        for row, antecedents in enumerate(batch):
            for feature, value in antecedents:
                matrix[row, offsets[feature]:offsets[feature + 1]] = 0
                matrix[row, offsets[feature] + value] = 1
        yield position, matrix, batch
        position += len(batch)


class ClassRuleAccumulator:
    """Sufficient statistics for native extraction followed by class filtering."""

    def __init__(self, sizes, target, ant_similarity, cons_similarity):
        self.sizes, self.target = sizes, target
        self.ant_similarity, self.cons_similarity = ant_similarity, cons_similarity
        self.valid = np.ones(query_count(sizes), dtype=bool)
        self.target_probabilities = np.zeros((query_count(sizes), sizes[target]))
        self.completed_features = set()

    def update(self, feature, position, batch, probabilities):
        if probabilities.shape != (len(batch), self.sizes[feature]):
            raise ValueError("Reconstruction probabilities have wrong shape")
        if not np.all(np.isfinite(probabilities)):
            raise ValueError("Nonfinite reconstruction probabilities")
        for row, antecedents in enumerate(batch):
            for ant_feature, value in antecedents:
                if ant_feature == feature:
                    self.valid[position + row] &= probabilities[row, value] > self.ant_similarity
        if feature == self.target:
            self.target_probabilities[position:position + len(batch)] = probabilities

    def finish_feature(self, feature):
        if feature in self.completed_features:
            raise ValueError("Reconstruction feature already completed")
        self.completed_features.add(feature)

    def rules(self, names, categories):
        if self.completed_features != set(range(len(self.sizes))):
            raise ValueError("Cannot extract rules from incomplete feature reconstructions")
        for position, antecedents in enumerate(descriptions(self.sizes)):
            if not self.valid[position] or any(feature == self.target for feature, _ in antecedents):
                continue
            values = self.target_probabilities[position]
            consequent = int(np.argmax(values))
            if values[consequent] >= self.cons_similarity:
                yield {"antecedents": [{"feature": names[feature], "value": categories[feature][value]}
                                       for feature, value in antecedents],
                       "consequent": {"feature": names[self.target],
                                      "value": categories[self.target][consequent]}}


def reconstruct(categorical, target, config, *, model_factory, progress, state=None, stop_after_features=None,
                query_progress=None):
    """Fit each feature model once; stream its complete query population."""
    encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore").fit(categorical)
    sizes = [len(categories) for categories in encoder.categories_]
    names = list(categorical.columns)
    target_index = names.index(target)
    context = encoder.transform(categorical.iloc[:config["context_cap"]])
    rng = np.random.RandomState(config["seed"])
    noisy = np.clip(context + rng.normal(0, config["noise_factor"], context.shape), 0, 1)
    offsets = np.r_[0, np.cumsum(sizes)]
    accumulator = state or ClassRuleAccumulator(sizes, target_index, config["ant_similarity"], config["cons_similarity"])
    if accumulator.sizes != sizes or accumulator.target != target_index:
        raise ValueError("Resumed reconstruction has different categories")
    newly_completed = 0
    for feature, size in enumerate(sizes):
        if feature in accumulator.completed_features:
            continue
        keep = np.r_[np.arange(offsets[feature]), np.arange(offsets[feature + 1], offsets[-1])]
        labels = context[:, offsets[feature]:offsets[feature + 1]].argmax(axis=1)
        model = None
        if len(np.unique(labels)) > 1:
            model = model_factory(size)
            model.fit(noisy[:, keep], labels)
        for position, matrix, batch in query_batches(sizes, config["query_batch_size"]):
            if model is None:
                probabilities = np.full((len(batch), size), 1 / size)
            else:
                predicted = model.predict_proba(matrix[:, keep])
                probabilities = np.zeros((len(batch), size))
                probabilities[:, np.asarray(model.classes_, dtype=int)] = predicted
            accumulator.update(feature, position, batch, probabilities)
            if query_progress is not None:
                query_progress(feature, position + len(batch), query_count(sizes))
        accumulator.finish_feature(feature)
        progress(feature, names[feature], accumulator, encoder)
        newly_completed += 1
        if stop_after_features is not None and newly_completed >= stop_after_features:
            return None, encoder
    return list(accumulator.rules(names, encoder.categories_)), encoder


def matched_fast_factory(config):
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion

    def factory(n_classes):
        base = TabPFNClassifier.create_default_for_version(
            ModelVersion.V3_5_FAST, n_estimators=1, random_state=config["seed"],
            device=config["device"], average_before_softmax=True, inference_precision="auto")
        if n_classes > 10:
            from tabpfn_extensions.many_class import ManyClassClassifier
            return ManyClassClassifier(estimator=base, alphabet_size=10, random_state=config["seed"])
        return base
    return factory


class FrozenCBA:
    """Independent predictor exported from the native, train-fitted CBA list."""

    def __init__(self, classifier, target_values):
        self.class_map = target_values
        if classifier.default_class not in self.class_map:
            raise ValueError("Native CBA returned an invalid default class")
        self.default_class = self.class_map[classifier.default_class]
        self.default_confidence = float(classifier.default_class_confidence)
        self.rules = []
        for rule in classifier.rules:
            if rule.consequent.value not in self.class_map:
                raise ValueError("Native CBA returned an invalid class rule")
            items = sorted(rule.antecedent.frozenset)
            # Native converter uses percentages for CARs, while the default
            # confidence is a fraction. Convert both to P(predicted class).
            self.rules.append((items, self.class_map[rule.consequent.value], float(rule.confidence) / 100))

    def predict_with_probability(self, data):
        labels = np.full(len(data), self.default_class, dtype=int)
        probabilities = np.full(len(data), self.default_confidence if self.default_class else 1 - self.default_confidence)
        unmatched = np.ones(len(data), dtype=bool)
        # Native Item converts every value to a Python string, including NaN.
        # Reproduce that boundary rather than relying on NaN == NaN.
        used = {name for items, _, _ in self.rules for name, _ in items}
        encoded = {name: np.asarray([str(value) for value in data[name].to_numpy()], dtype=object)
                   for name in used}
        for items, label, confidence in self.rules:
            mask = unmatched.copy()
            for name, value in items:
                mask &= encoded[name] == value
            labels[mask] = label
            probabilities[mask] = confidence if label else 1 - confidence
            unmatched[mask] = False
        if not np.all(np.isfinite(probabilities)) or np.any((probabilities < 0) | (probabilities > 1)):
            raise ValueError("CBA confidence is outside [0,1]")
        return labels, probabilities


def build_cba(categorical, target, rules, target_values, *, seed):
    """Call the original M2 implementation; measure CAR support on full train."""
    import random
    from src.experiments.classification.cba.algorithms.m2algorithm import M2Algorithm
    from src.experiments.classification.cba.data_structures import (
        Antecedent, ClassAssocationRule, Consequent, Item, TransactionDB,
    )
    from src.utils.rule_quality import calculate_rule_metrics

    random.seed(seed)
    ClassAssocationRule.id = 0
    scored, _ = calculate_rule_metrics(rules, categorical.to_numpy(), list(categorical.columns),
                                     metric_names=["support", "confidence"])
    cars = [ClassAssocationRule(
        Antecedent([Item(item["feature"], item["value"]) for item in rule["antecedents"]]),
        Consequent(target, rule["consequent"]["value"]), rule["support"] * 100, rule["confidence"] * 100)
        for rule in scored]
    cars.sort(reverse=True)
    native = M2Algorithm(cars, TransactionDB.from_DataFrame(categorical, target=target)).build()
    return FrozenCBA(native, target_values), native
