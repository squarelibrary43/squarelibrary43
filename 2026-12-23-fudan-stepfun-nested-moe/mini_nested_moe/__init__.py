"""Mini-Nested-MoE: Pure-NumPy recreation of Fudan/StepFun Nested-MoE (arXiv:2612.37744v1)."""

from .data import (
    Vocab,
    ReasoningSample,
    build_datasets,
    verify_response,
)
from .model import (
    NestedMoEConfig,
    NestedMoEModel,
    AdamW,
    train_teacher,
    evaluate_model,
)
from .stage1_ordering import (
    Stage1LayerDiagnostics,
    Stage1Result,
    recalibrated_backward_ordering,
    apply_expert_permutation,
    compute_gram_matrices,
    signed_deletion_margin,
    output_retention,
)
from .stage2_distill import (
    TeacherCache,
    Stage2Stats,
    build_teacher_cache,
    verifier_protected_joint_distillation,
)
from .baselines import (
    frequency_ordering,
    routing_norm_ordering,
    static_backward_ordering,
    evaluate_width_sliced_supernet,
    train_width_sliced_joint_kd,
)
from .export import (
    export_and_audit_prefixes,
)

__all__ = [
    "Vocab",
    "ReasoningSample",
    "build_datasets",
    "verify_response",
    "NestedMoEConfig",
    "NestedMoEModel",
    "AdamW",
    "train_teacher",
    "evaluate_model",
    "Stage1LayerDiagnostics",
    "Stage1Result",
    "recalibrated_backward_ordering",
    "apply_expert_permutation",
    "compute_gram_matrices",
    "signed_deletion_margin",
    "output_retention",
    "TeacherCache",
    "Stage2Stats",
    "build_teacher_cache",
    "verifier_protected_joint_distillation",
    "frequency_ordering",
    "routing_norm_ordering",
    "static_backward_ordering",
    "evaluate_width_sliced_supernet",
    "train_width_sliced_joint_kd",
    "export_and_audit_prefixes",
]
