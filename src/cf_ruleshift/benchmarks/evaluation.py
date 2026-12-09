from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import logit

from cf_ruleshift.evaluation import classification_metrics, fit_prespecified_calibrators

from .contracts import validate_probability


def evaluate_probabilities(calibration_probability, calibration_labels,
                           test_probability, test_labels, test_indices):
    """Keep exact native probabilities; fit postprocessing only on calibration."""
    calibration = validate_probability(calibration_probability, len(calibration_labels))
    test = validate_probability(test_probability, len(test_labels))
    if len(test_indices) != test.size or len(set(test_indices)) != test.size:
        raise ValueError("Test identifiers must be unique and aligned")
    eps = 1e-12
    # Clipping is only for finite calibration inputs; identity is never replaced.
    calibrators = fit_prespecified_calibrators(
        logit(np.clip(calibration, eps, 1 - eps)), np.asarray(calibration_labels)
    )
    test_scores = logit(np.clip(test, eps, 1 - eps))
    probabilities = {"identity": test}
    probabilities.update({method: calibrators[method].predict(test_scores)
                          for method in ("platt", "isotonic")})
    metrics = {method: classification_metrics(np.asarray(test_labels), values)
               for method, values in probabilities.items()}
    predictions = pd.DataFrame({
        "row_index": test_indices, "y_true": test_labels,
        "probability_uncalibrated": test,
        **{f"probability_{method}": values for method, values in probabilities.items()},
    })
    return metrics, predictions, calibrators
