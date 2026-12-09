from __future__ import annotations

import numpy as np
from scipy import sparse
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .contracts import validate_probability


class ReferenceModel:
    """Native predictor plus explicit model-specific input representation."""

    def __init__(self, estimator, *, dense: bool = False):
        self.estimator = estimator
        self.dense = dense

    def _features(self, features):
        if self.dense and sparse.issparse(features):
            return features.toarray()
        return features

    def fit(self, train_features, train_labels):
        labels = np.asarray(train_labels)
        if labels.ndim != 1 or set(np.unique(labels)) != {0, 1}:
            raise ValueError("Training requires binary labels {0, 1}")
        self.estimator.fit(self._features(train_features), labels)
        return self

    def predict_probability(self, features):
        classes = np.asarray(self.estimator.classes_)
        if set(classes) != {0, 1}:
            raise ValueError("Predictor must expose binary classes {0, 1}")
        positive = int(np.flatnonzero(classes == 1)[0])
        result = self.estimator.predict_proba(self._features(features))[:, positive]
        return validate_probability(result, features.shape[0])


def build_reference(name: str, config: dict, seed: int) -> ReferenceModel:
    parameters = dict(config["parameters"])
    if "random_state" in parameters:
        raise ValueError("Use the common protocol seed")
    parameters["random_state"] = seed
    if name == "logistic_regression":
        return ReferenceModel(make_pipeline(
            StandardScaler(with_mean=False), LogisticRegression(**parameters)
        ))
    if name == "extratrees":
        return ReferenceModel(ExtraTreesClassifier(**parameters))
    if name == "compact_tree":
        return ReferenceModel(DecisionTreeClassifier(**parameters))
    if name == "xgboost":
        from xgboost import XGBClassifier

        # Implicit sparse zeros must remain real zeros, not missing values.
        return ReferenceModel(XGBClassifier(**parameters), dense=True)
    if name == "rulefit":
        from imodels import RuleFitClassifier

        if parameters.get("cv") is not False or parameters.get("alpha") is None:
            raise ValueError("RuleFit requires explicit alpha and disabled CV")
        return ReferenceModel(RuleFitClassifier(**parameters), dense=True)
    raise ValueError(f"Unknown external reference: {name}")
