"""Teacher adapters and leakage-controlled prediction utilities."""

from .artifacts import (
    teacher_config_signature,
    teacher_metadata,
    validate_matching_teacher_configs,
    write_teacher_prediction_tables,
)
from .cross_fitting import TeacherPredictionBundle, generate_teacher_predictions
from .protocol import ProbabilityTeacher, TeacherFactory
from .tabpfn import TabPFNTeacher, build_tabpfn_factory

__all__ = [
    "ProbabilityTeacher",
    "TabPFNTeacher",
    "TeacherFactory",
    "TeacherPredictionBundle",
    "build_tabpfn_factory",
    "generate_teacher_predictions",
    "teacher_config_signature",
    "teacher_metadata",
    "validate_matching_teacher_configs",
    "write_teacher_prediction_tables",
]
