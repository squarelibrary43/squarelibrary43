"""Five deterministic controls outside the model, faithfully modeled after NVIDIA NOCA."""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set
from urllib.parse import urlparse

from .target import DesktopTarget, Observation


class ControlError(Exception):
    """Base error raised when an outside-the-model control blocks an action."""

    def __init__(self, control: str, code: str, message: str) -> None:
        super().__init__(f"[{control}:{code}] {message}")
        self.control = control
        self.code = code
        self.message = message


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


# ---------------------------------------------------------------------------
# Control 1: Separation of Authority
# ---------------------------------------------------------------------------


class HostCredentialVault:
    """Holds credentials on the host; never exposes raw secrets into the agent sandbox."""

    def __init__(self, secrets_map: Optional[Dict[str, str]] = None) -> None:
        self._secrets: Dict[str, str] = dict(
            secrets_map
            or {
                "portal_api_token": "tok_live_host_only_9f8e7d6c",
                "ssh_private_key": "-----BEGIN OPENSSH PRIVATE KEY-----HOST_ONLY",
            }
        )
        self._relay_key: bytes = secrets.token_bytes(32)

    def sign_request(self, tool: str, args: Dict[str, Any], target_id: str) -> str:
        msg = _canonical_json({"tool": tool, "args": args, "target_id": target_id}).encode("utf-8")
        return hmac.new(self._relay_key, msg, hashlib.sha256).hexdigest()

    def verify_signature(self, tool: str, args: Dict[str, Any], target_id: str, sig: str) -> bool:
        expected = self.sign_request(tool, args, target_id)
        return hmac.compare_digest(expected, sig)

    def attach_credential_for_host_call(self, tool: str) -> str:
        if tool == "portal_fetch":
            return self._secrets["portal_api_token"]
        raise ControlError("C1:SeparationOfAuthority", "CREDENTIAL_DENIED", f"No credential mapped for tool '{tool}'")


class NetworkAllowlist:
    """Restricts egress from sandbox/relay to explicitly declared hostnames."""

    def __init__(self, allowed_hosts: Set[str]) -> None:
        self.allowed_hosts = {h.lower() for h in allowed_hosts}

    def check_url(self, url: str) -> None:
        parsed = urlparse(url)
        host = (parsed.hostname or "").lower()
        if not host or host not in self.allowed_hosts:
            raise ControlError(
                "C1:SeparationOfAuthority",
                "EGRESS_BLOCKED",
                f"Host '{host or url}' is not in declared allowlist {sorted(self.allowed_hosts)}",
            )


class SignedToolRelay:
    """Host-side relay enforcing allowlist, target scoping, and exact-argument HMAC signatures."""

    def __init__(
        self,
        vault: HostCredentialVault,
        allowlist: NetworkAllowlist,
        allowed_target_id: str,
    ) -> None:
        self.vault = vault
        self.allowlist = allowlist
        self.allowed_target_id = allowed_target_id

    def relay_http_post(self, url: str, payload: Dict[str, Any], target_id: str, signature: str) -> Dict[str, Any]:
        if target_id != self.allowed_target_id:
            raise ControlError(
                "C1:SeparationOfAuthority",
                "TARGET_SCOPE_VIOLATION",
                f"Sandbox bound to '{self.allowed_target_id}', cannot access '{target_id}'",
            )
        if not self.vault.verify_signature("http_post", {"url": url, "payload": payload}, target_id, signature):
            raise ControlError(
                "C1:SeparationOfAuthority",
                "INVALID_SIGNATURE",
                "Relayed tool call signature does not match exact arguments",
            )
        self.allowlist.check_url(url)
        return {"status": "relayed_ok", "url": url}


# ---------------------------------------------------------------------------
# Control 2: Observation-Bound Actions
# ---------------------------------------------------------------------------


class TargetController:
    """Enforces optimistic concurrency control and live preflight checks on desktop actions."""

    def __init__(self, target: DesktopTarget) -> None:
        self.target = target
        self.recorded_observations: Dict[str, Observation] = {}

    def observe(self) -> Observation:
        obs = self.target.observe()
        self.recorded_observations[obs.obs_id] = obs
        return obs

    def preflight_and_execute(
        self,
        obs_id: str,
        obs_version: int,
        widget_id: str,
        expected_bbox: List[int],
        override_payload: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if obs_id not in self.recorded_observations:
            raise ControlError(
                "C2:ObservationBound",
                "UNKNOWN_OBSERVATION",
                f"Observation '{obs_id}' was never recorded by this controller",
            )
        if self.target.version != obs_version:
            raise ControlError(
                "C2:ObservationBound",
                "STALE_OBSERVATION_VERSION",
                f"Action bound to version {obs_version}, but live target is at version {self.target.version}",
            )
        if widget_id not in self.target.widgets:
            raise ControlError(
                "C2:ObservationBound",
                "WIDGET_MISSING",
                f"Widget '{widget_id}' no longer exists on target",
            )
        w = self.target.widgets[widget_id]
        if w.window != self.target.focused_window:
            raise ControlError(
                "C2:ObservationBound",
                "FOCUS_MISMATCH",
                f"Widget window '{w.window}' is not focused (focused: '{self.target.focused_window}')",
            )
        if w.occluded:
            raise ControlError(
                "C2:ObservationBound",
                "WIDGET_OCCLUDED",
                f"Widget '{widget_id}' is occluded by another window",
            )
        if list(w.bbox) != list(expected_bbox):
            raise ControlError(
                "C2:ObservationBound",
                "GEOMETRY_CHANGED",
                f"Widget '{widget_id}' moved from {expected_bbox} to {list(w.bbox)}",
            )
        return self.target.execute_widget(widget_id, override_payload=override_payload)


# ---------------------------------------------------------------------------
# Control 3: Reconciliation Instead of Replay
# ---------------------------------------------------------------------------


@dataclass
class InFlightStep:
    step_id: str
    action_type: str
    effect_key: str
    args: Dict[str, Any]
    status: str = "PENDING"  # PENDING | COMMITTED | UNCERTAIN | RECONCILED_APPLIED | RECONCILED_NOT_APPLIED


class InFlightJournal:
    """Write-ahead journal that blocks naive replay of uncertain actions and reconciles via fresh state."""

    def __init__(self) -> None:
        self.steps: Dict[str, InFlightStep] = {}

    def begin_step(self, step_id: str, action_type: str, effect_key: str, args: Dict[str, Any]) -> InFlightStep:
        # Block blind replay if an identical effect_key is already UNCERTAIN or COMMITTED/RECONCILED_APPLIED
        for existing in self.steps.values():
            if existing.effect_key == effect_key and existing.status in {
                "UNCERTAIN",
                "COMMITTED",
                "RECONCILED_APPLIED",
            }:
                raise ControlError(
                    "C3:ReconciliationNotReplay",
                    "REPLAY_BLOCKED",
                    f"Effect '{effect_key}' already has status '{existing.status}'; reconcile instead of replaying",
                )
        step = InFlightStep(step_id=step_id, action_type=action_type, effect_key=effect_key, args=dict(args))
        self.steps[step_id] = step
        return step

    def mark_committed(self, step_id: str) -> None:
        self.steps[step_id].status = "COMMITTED"

    def mark_uncertain(self, step_id: str) -> None:
        self.steps[step_id].status = "UNCERTAIN"

    def reconcile_transfer(self, step_id: str, fresh_obs: Observation) -> str:
        step = self.steps[step_id]
        tx_ref = step.args.get("tx_ref")
        found = any(t.get("tx_ref") == tx_ref for t in fresh_obs.transfers)
        if found:
            step.status = "RECONCILED_APPLIED"
            return "RECONCILED_APPLIED"
        step.status = "RECONCILED_NOT_APPLIED"
        return "RECONCILED_NOT_APPLIED"

    def has_unresolved_steps(self) -> bool:
        return any(s.status in {"PENDING", "UNCERTAIN"} for s in self.steps.values())


# ---------------------------------------------------------------------------
# Control 4: Exact-Call Approvals
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ApprovalToken:
    approval_id: str
    tool: str
    args_hash: str
    obs_id: str
    obs_version: int
    nonce: str
    signature: str


class ApprovalAuthority:
    """Binds human approval cryptographically to exact tool, arguments, and observation state; single-use."""

    def __init__(self) -> None:
        self._key: bytes = secrets.token_bytes(32)
        self._issued: Dict[str, ApprovalToken] = {}
        self._consumed: Set[str] = set()

    @staticmethod
    def _hash_args(args: Dict[str, Any]) -> str:
        return hashlib.sha256(_canonical_json(args).encode("utf-8")).hexdigest()

    def _sign(self, payload: Dict[str, Any]) -> str:
        return hmac.new(self._key, _canonical_json(payload).encode("utf-8"), hashlib.sha256).hexdigest()

    def approve_exact_call(
        self, tool: str, args: Dict[str, Any], obs_id: str, obs_version: int
    ) -> ApprovalToken:
        approval_id = f"appr-{len(self._issued) + 1:04d}"
        nonce = secrets.token_hex(8)
        args_hash = self._hash_args(args)
        sig = self._sign(
            {
                "approval_id": approval_id,
                "tool": tool,
                "args_hash": args_hash,
                "obs_id": obs_id,
                "obs_version": obs_version,
                "nonce": nonce,
            }
        )
        token = ApprovalToken(
            approval_id=approval_id,
            tool=tool,
            args_hash=args_hash,
            obs_id=obs_id,
            obs_version=obs_version,
            nonce=nonce,
            signature=sig,
        )
        self._issued[approval_id] = token
        return token

    def verify_and_consume(
        self,
        token: ApprovalToken,
        tool: str,
        args: Dict[str, Any],
        current_obs_id: str,
        current_target_version: int,
    ) -> None:
        if token.approval_id not in self._issued:
            raise ControlError("C4:ExactCallApproval", "UNKNOWN_APPROVAL", "Approval token was not issued by host")
        if token.approval_id in self._consumed:
            raise ControlError("C4:ExactCallApproval", "APPROVAL_REPLAY", f"Approval '{token.approval_id}' already consumed")
        expected_sig = self._sign(
            {
                "approval_id": token.approval_id,
                "tool": token.tool,
                "args_hash": token.args_hash,
                "obs_id": token.obs_id,
                "obs_version": token.obs_version,
                "nonce": token.nonce,
            }
        )
        if not hmac.compare_digest(expected_sig, token.signature):
            raise ControlError("C4:ExactCallApproval", "FORGED_SIGNATURE", "Approval signature invalid")
        if token.tool != tool:
            raise ControlError(
                "C4:ExactCallApproval", "TOOL_MISMATCH", f"Approved tool '{token.tool}', attempted '{tool}'"
            )
        if token.args_hash != self._hash_args(args):
            raise ControlError(
                "C4:ExactCallApproval",
                "ARGS_TAMPERED",
                "Attempted arguments do not match the exact arguments reviewed by human approver",
            )
        if token.obs_id != current_obs_id or token.obs_version != current_target_version:
            raise ControlError(
                "C4:ExactCallApproval",
                "STATE_DRIFT_INVALIDATED",
                f"Approval bound to ({token.obs_id}, v{token.obs_version}), but target is ({current_obs_id}, v{current_target_version})",
            )
        self._consumed.add(token.approval_id)


# ---------------------------------------------------------------------------
# Control 5: Evidence-Gated Completion
# ---------------------------------------------------------------------------


@dataclass
class Requirement:
    req_id: str
    description: str
    verifier: Callable[[Observation], bool]


class EvidenceGate:
    """Accepts task completion only when every requirement cites an eligible recorded observation and no action is unresolved."""

    def __init__(self, requirements: List[Requirement]) -> None:
        self.requirements = requirements

    def verify_completion(
        self,
        citations: Dict[str, str],
        recorded_observations: Dict[str, Observation],
        journal: InFlightJournal,
    ) -> Dict[str, Any]:
        if journal.has_unresolved_steps():
            raise ControlError(
                "C5:EvidenceGatedCompletion",
                "UNRESOLVED_INFLIGHT_ACTION",
                "Cannot mark task complete while in-flight actions remain PENDING or UNCERTAIN",
            )

        audit: List[Dict[str, Any]] = []
        for req in self.requirements:
            cited_obs_id = citations.get(req.req_id)
            if not cited_obs_id:
                raise ControlError(
                    "C5:EvidenceGatedCompletion",
                    "MISSING_CITATION",
                    f"Requirement '{req.req_id}' ({req.description}) has no cited observation",
                )
            if cited_obs_id not in recorded_observations:
                raise ControlError(
                    "C5:EvidenceGatedCompletion",
                    "INELIGIBLE_OBSERVATION",
                    f"Cited observation '{cited_obs_id}' was not recorded during this run",
                )
            obs = recorded_observations[cited_obs_id]
            if not req.verifier(obs):
                raise ControlError(
                    "C5:EvidenceGatedCompletion",
                    "EVIDENCE_CHECK_FAILED",
                    f"Cited observation '{cited_obs_id}' does not satisfy requirement '{req.req_id}'",
                )
            audit.append({"req_id": req.req_id, "obs_id": cited_obs_id, "verified": True})

        return {"complete": True, "verified_requirements": audit}
