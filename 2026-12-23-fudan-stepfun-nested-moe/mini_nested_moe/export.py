"""Prefix checkpoint export & bit-exact equivalence audit.

Exports:
- 1 shared Nested-MoE checkpoint (runs/nested_moe_shared.npz)
- 4 standalone prefix checkpoints (M16, M12, M8, M4) sliced directly from the shared prefix
Verifies:
- Real on-disk byte savings (1 shared checkpoint vs 4 separate checkpoints)
- Bit-exact forward-pass equivalence (max abs logit diff == 0.0) between shared-with-prefix-budget
  and standalone loaded prefix sub-model M_b.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence
import numpy as np

from .data import ReasoningSample, Vocab, samples_to_arrays
from .model import NestedMoEConfig, NestedMoEModel


def save_checkpoint(model: NestedMoEModel, path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays: Dict[str, np.ndarray] = {k: v for k, v in model.params.items()}
    arrays["_cfg"] = np.array([
        model.cfg.vocab_size,
        model.cfg.max_seq_len,
        model.cfg.d_model,
        model.cfg.n_heads,
        model.cfg.n_layers,
        model.cfg.n_experts,
        model.cfg.top_k,
        model.cfg.d_ff,
    ], dtype=np.int64)
    np.savez(path, **arrays)
    return int(path.stat().st_size)


def load_checkpoint(path: Path) -> NestedMoEModel:
    data = np.load(path)
    c = [int(x) for x in data["_cfg"]]
    cfg = NestedMoEConfig(
        vocab_size=c[0],
        max_seq_len=c[1],
        d_model=c[2],
        n_heads=c[3],
        n_layers=c[4],
        n_experts=c[5],
        top_k=c[6],
        d_ff=c[7],
    )
    m = NestedMoEModel.__new__(NestedMoEModel)
    m.cfg = cfg
    m.params = {k: data[k].astype(np.float32) for k in data.files if k != "_cfg"}
    return m


def slice_prefix_submodel(model: NestedMoEModel, budget: int) -> NestedMoEModel:
    """Create a standalone prefix sub-model M_b containing only experts {0, ..., b-1}."""
    cfg = NestedMoEConfig(
        vocab_size=model.cfg.vocab_size,
        max_seq_len=model.cfg.max_seq_len,
        d_model=model.cfg.d_model,
        n_heads=model.cfg.n_heads,
        n_layers=model.cfg.n_layers,
        n_experts=budget,
        top_k=model.cfg.top_k,
        d_ff=model.cfg.d_ff,
        budget_ladder=(budget,),
    )
    sub = NestedMoEModel.__new__(NestedMoEModel)
    sub.cfg = cfg
    sub.params = {}
    for k, v in model.params.items():
        if any(k.endswith(sfx) for sfx in (".W_router", ".W_gate", ".W_up", ".W_down")):
            sub.params[k] = v[:budget].copy()
        else:
            sub.params[k] = v.copy()
    return sub


def export_and_audit_prefixes(
    model: NestedMoEModel,
    audit_samples: List[ReasoningSample],
    vocab: Vocab,
    out_dir: Path,
    budget_ladder: Sequence[int] = (16, 12, 8, 4),
) -> Dict[str, Any]:
    """Export 1 shared checkpoint + 4 standalone prefix checkpoints and audit bit-exactness."""
    out_dir.mkdir(parents=True, exist_ok=True)
    shared_path = out_dir / "nested_moe_shared.npz"
    shared_bytes = save_checkpoint(model, shared_path)

    input_ids, _, _, _ = samples_to_arrays(audit_samples[:32], vocab)

    standalone_entries: List[Dict[str, Any]] = []
    total_separate_bytes = 0
    max_diff_overall = 0.0

    for b in budget_ladder:
        sub = slice_prefix_submodel(model, b)
        sub_path = out_dir / f"nested_moe_M{b}.npz"
        sub_bytes = save_checkpoint(sub, sub_path)
        total_separate_bytes += sub_bytes

        reloaded = load_checkpoint(sub_path)
        logits_shared, _ = model.forward(input_ids, budget=b, return_cache=False)
        logits_standalone, _ = reloaded.forward(input_ids, budget=b, return_cache=False)
        max_abs_diff = float(np.max(np.abs(logits_shared - logits_standalone)))
        max_diff_overall = max(max_diff_overall, max_abs_diff)

        standalone_entries.append({
            "budget": b,
            "path": sub_path.name,
            "bytes": sub_bytes,
            "kb": round(sub_bytes / 1024.0, 2),
            "max_abs_logit_diff": max_abs_diff,
            "bit_exact": bool(max_abs_diff == 0.0),
        })

    storage_saved_bytes = total_separate_bytes - shared_bytes
    storage_saved_pct = 100.0 * (storage_saved_bytes / max(1, total_separate_bytes))

    return {
        "shared_checkpoint": shared_path.name,
        "shared_bytes": shared_bytes,
        "shared_kb": round(shared_bytes / 1024.0, 2),
        "four_separate_bytes": total_separate_bytes,
        "four_separate_kb": round(total_separate_bytes / 1024.0, 2),
        "storage_saved_bytes": storage_saved_bytes,
        "storage_saved_pct": round(storage_saved_pct, 2),
        "max_abs_logit_diff_overall": max_diff_overall,
        "all_bit_exact": bool(max_diff_overall == 0.0),
        "standalone_prefixes": standalone_entries,
    }
