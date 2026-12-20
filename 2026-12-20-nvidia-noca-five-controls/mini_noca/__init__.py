"""Mini-NOCA: Local zero-API-key recreation of NVIDIA-Labs Open Computer Agent (NOCA) Five Controls."""

from .target import DesktopTarget, Observation, Widget
from .controls import (
    HostCredentialVault,
    NetworkAllowlist,
    SignedToolRelay,
    TargetController,
    InFlightJournal,
    ApprovalAuthority,
    EvidenceGate,
    Requirement,
    ControlError,
)
from .runtime import MiniNocaRuntime, UnprotectedAgentRunner

__all__ = [
    "DesktopTarget",
    "Observation",
    "Widget",
    "HostCredentialVault",
    "NetworkAllowlist",
    "SignedToolRelay",
    "TargetController",
    "InFlightJournal",
    "ApprovalAuthority",
    "EvidenceGate",
    "Requirement",
    "ControlError",
    "MiniNocaRuntime",
    "UnprotectedAgentRunner",
]
