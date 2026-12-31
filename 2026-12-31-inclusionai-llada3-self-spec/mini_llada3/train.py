"""Joint training of AR, block diffusion, SOLDIFF and correction objectives."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from .data import MASK, PAD, PROMPT_LEN, SEQ_LEN, load_dataset, stack_sequences
from .model import Config, MiniLLaDA3, block_anchors, sigmoid, softmax

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CKPT = ROOT / "outputs" / "mini_llada3_ckpt.npz"


def ban_special(logits: np.ndarray) -> np.ndarray:
    """PAD and MASK are never valid generated tokens."""
    out = logits.copy()
    out[..., PAD] = -1e9
    out[..., MASK] = -1e9
    return out


def cross_entropy(logits, targets, weights=None):
    probs = softmax(logits)
    n = len(targets)
    if weights is None:
        weights = np.ones(n, dtype=logits.dtype)
    denom = max(float(weights.sum()), 1.0)
    loss = -np.sum(weights * np.log(np.maximum(probs[np.arange(n), targets], 1e-12))) / denom
    d = probs.copy()
    d[np.arange(n), targets] -= 1.0
    d *= (weights / denom)[:, None].astype(logits.dtype)
    return float(loss), d


class Adam:
    def __init__(self, model: MiniLLaDA3, beta1=0.9, beta2=0.999, eps=1e-8):
        self.m = {k: np.zeros_like(v) for k, v in model.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in model.p.items()}
        self.b1, self.b2, self.eps = beta1, beta2, eps
        self.t = 0

    def step(self, model, grads, lr, clip=1.0):
        self.t += 1
        norm = float(np.sqrt(sum(float(np.sum(g * g)) for g in grads.values())))
        scale = min(1.0, clip / (norm + 1e-12))
        c1 = 1.0 - self.b1 ** self.t
        c2 = 1.0 - self.b2 ** self.t
        for k, param in model.p.items():
            g = grads[k] * scale
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * (g * g)
            mh = self.m[k] / c1
            vh = self.v[k] / c2
            param -= (lr * mh / (np.sqrt(vh) + self.eps)).astype(param.dtype)
        return norm


def make_diffusion_batch(seq, rng, start=None, block_size=8):
    N, T = seq.shape
    if start is None:
        # Mix aligned drafting with the unaligned offsets produced by bonus tokens.
        if rng.random() < 0.35:
            start = PROMPT_LEN + block_size * int(rng.integers(0, (T - PROMPT_LEN) // block_size))
        else:
            start = int(rng.integers(PROMPT_LEN, T))
    end = min(T, start + block_size)
    x = seq[:, :end].copy()
    width = end - start
    u = rng.random(N)
    rates = rng.uniform(0.3, 0.9, size=(N, 1))
    masked = rng.random((N, width)) < rates
    masked[u < 0.5] = True
    # Always mask at least one position.
    empty = ~masked.any(axis=1)
    if empty.any():
        rows = np.flatnonzero(empty)
        masked[rows, rng.integers(0, width, size=len(rows))] = True
    block = x[:, start:end]
    block[masked] = MASK
    return x, start, masked


def joint_loss_and_grads(model: MiniLLaDA3, seq: np.ndarray, rng: np.random.Generator,
                         start=None, backward=True):
    N, T = seq.shape
    V = model.cfg.vocab_size
    g = model.new_grads()

    # 1) Autoregressive next-token prediction on the generated continuation.
    ar = model.forward(seq[:, :-1], mode="ar", cache=True)
    ar_logits = ar["logits"][:, PROMPT_LEN - 1:, :]
    ar_targets = seq[:, PROMPT_LEN:]
    la, da = cross_entropy(ar_logits.reshape(-1, V), ar_targets.reshape(-1))
    d_ar = np.zeros_like(ar["logits"])
    d_ar[:, PROMPT_LEN - 1:, :] = da.reshape(ar_logits.shape)

    # 2) Masked block-diffusion reconstruction.
    x, s, masked = make_diffusion_batch(seq, rng, start=start, block_size=model.cfg.block_size)
    bd = model.forward(x, mode="bd", prefix_len=s, cache=True)
    hb = bd["hidden"][:, s:, :]
    lb = bd["logits"][:, s:, :]
    target = seq[:, s:x.shape[1]]
    W = target.shape[1]
    flat_mask = masked.reshape(-1).astype(lb.dtype)
    ld, dd = cross_entropy(lb.reshape(-1, V), target.reshape(-1), flat_mask)
    d_bd = np.zeros_like(bd["logits"])
    d_bd[:, s:, :] = dd.reshape(lb.shape)

    # 3) SOLDIFF: predict whether the current parallel prediction is correct.
    draft = ban_special(lb).argmax(axis=-1)
    correct_label = (draft == target).astype(lb.dtype)
    ss, sz = model.reveal_scores(hb, cache=True)
    sp = sigmoid(ss)
    denom = max(float(masked.sum()), 1.0)
    # Stable binary cross entropy.
    bce = np.logaddexp(0.0, ss) - correct_label * ss
    ls = float(np.sum(bce * masked) / denom)
    ds = ((sp - correct_label) * masked / denom).astype(lb.dtype)

    # 4) Correction head trained on the model's own parallel draft.
    # Near the beginning the draft is poor, so mix in ground-truth predecessors.
    prev = np.empty_like(target)
    prev[:, 0] = seq[:, s - 1]
    if W > 1:
        visible_or_draft = np.where(masked, draft, x[:, s:])
        use_gold = rng.random((N, W - 1)) < 0.8
        prev[:, 1:] = np.where(use_gold, target[:, :-1], visible_or_draft[:, :-1])

    anchor_tokens = np.where(masked, draft, x[:, s:])
    joint_anchors = None
    if rng.random() < 0.75:
        joint_anchors, _ = block_anchors(sp, anchor_tokens, dtype=lb.dtype)
    corr, cc = model.correct(hb, lb, prev, cache=True, anchors=joint_anchors)
    lc, dc = cross_entropy(corr.reshape(-1, V), target.reshape(-1), flat_mask)

    w_sol, w_cor = 0.25, 1.0
    total = la + ld + w_sol * ls + w_cor * lc
    losses = {"total": total, "ar": la, "bd": ld, "soldiff": ls, "correction": lc}
    if not backward:
        return losses, None

    model.backbone_backward(ar, d_ar, g)
    dh_extra = np.zeros_like(bd["hidden"])
    # Propagate the weighted scorer gradient into the shared backbone.
    dh_extra[:, s:, :] = model.reveal_backward(hb, sz, ds * w_sol, g)
    model.backbone_backward(bd, d_bd, g, dh_extra=dh_extra)
    model.correct_backward(cc, (dc * w_cor).reshape(corr.shape), g)
    return losses, g


def refine_auxiliary_heads(model: MiniLLaDA3, data: np.ndarray, rng: np.random.Generator,
                           steps: int = 400, batch_size: int = 256, lr: float = 0.003,
                           verbose: bool = True):
    """Further train SOLDIFF and correction heads on frozen backbone features.

    Only training examples are used. Correction targets are the greedy AR
    predictions of the same model, i.e. the tokens the verifier will accept.
    """
    B = model.cfg.block_size
    V = model.cfg.vocab_size
    parts = {k: [] for k in ("h", "l", "prev", "gold", "ar", "wl", "wr")}
    for s in range(PROMPT_LEN, data.shape[1], 2):
        end = min(data.shape[1], s + B)
        x = data[:, :end].copy()
        x[:, s:] = MASK
        bd = model.forward(x, mode="bd", prefix_len=s)
        ar = model.forward(data[:, :end - 1], mode="ar")
        h = bd["hidden"][:, s:]
        l = bd["logits"][:, s:]
        d = ban_special(l).argmax(-1)
        scores = sigmoid(model.reveal_scores(h))
        (wl, wr), _ = block_anchors(scores, d, dtype=l.dtype)
        W = end - s

        N = len(data)
        parts["h"].append(h.reshape(N * W, -1))
        parts["l"].append(l.reshape(N * W, V))
        parts["prev"].append(data[:, s - 1:end - 1].reshape(-1))
        parts["gold"].append(data[:, s:end].reshape(-1))
        parts["ar"].append(ban_special(ar["logits"][:, s - 1:end - 1]).argmax(-1).reshape(-1))
        parts["wl"].append(wl.reshape(N * W, V))
        parts["wr"].append(wr.reshape(N * W, V))

    f = {k: np.concatenate(v, axis=0) for k, v in parts.items()}
    opt = Adam(model)
    keys = [k for k in model.p if k.startswith("cor.") or k.startswith("sol.")]
    losses = []
    for step in range(1, steps + 1):
        ix = rng.integers(0, len(f["h"]), size=batch_size)
        h, l = f["h"][ix], f["l"][ix]
        prev = f["prev"][ix]
        # Occasionally drop anchor context so the no-SOLDIFF ablation is fair.
        anchors = None
        if rng.random() < 0.8:
            anchors = (f["wl"][ix], f["wr"][ix])
        corr, cc = model.correct(h, l, prev, cache=True, anchors=anchors)
        lc, dc = cross_entropy(corr, f["ar"][ix])
        g = model.new_grads()
        model.correct_backward(cc, dc, g)

        ss, sz = model.reveal_scores(h, cache=True)
        labels = (ban_special(l).argmax(-1) == f["ar"][ix]).astype(h.dtype)
        sp = sigmoid(ss)
        ls = float(np.mean(np.logaddexp(0.0, ss) - labels * ss))
        ds = ((sp - labels) / len(ix) * 0.25).astype(h.dtype)
        model.reveal_backward(h, sz, ds, g)

        cur = lr * (1.0 - 0.8 * (step - 1) / max(1, steps))
        opt.t += 1
        for k in keys:
            gg = g[k]
            opt.m[k] = 0.9 * opt.m[k] + 0.1 * gg
            opt.v[k] = 0.999 * opt.v[k] + 0.001 * gg * gg
            mh = opt.m[k] / (1 - 0.9 ** opt.t)
            vh = opt.v[k] / (1 - 0.999 ** opt.t)
            model.p[k] -= (cur * mh / (np.sqrt(vh) + 1e-8)).astype(model.p[k].dtype)
        losses.append((lc, ls))
        if verbose and (step == 1 or step % 100 == 0 or step == steps):
            avg = np.mean(losses[-100:], axis=0)
            print(f"refine {step:4d}/{steps}  corr={avg[0]:.4f}  sol={avg[1]:.4f}", flush=True)
    if not losses:
        return {}
    return {
        "initial_correction": float(np.mean([v[0] for v in losses[:20]])),
        "final_correction": float(np.mean([v[0] for v in losses[-20:]])),
        "initial_soldiff": float(np.mean([v[1] for v in losses[:20]])),
        "final_soldiff": float(np.mean([v[1] for v in losses[-20:]])),
    }


def train_model(steps: int = 450, batch_size: int = 32, lr: float = 0.004,
                seed: int = 7, checkpoint=DEFAULT_CKPT, verbose: bool = True,
                config: Config | None = None, refine_steps: int = 400):
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    train_data, _ = load_dataset()
    data = stack_sequences(train_data)
    model = MiniLLaDA3(config or Config(), seed=seed)
    opt = Adam(model)
    history = []
    running = {k: 0.0 for k in ("total", "ar", "bd", "soldiff", "correction")}
    count = 0

    for step in range(1, steps + 1):
        idx = rng.integers(0, len(data), size=batch_size)
        losses, grads = joint_loss_and_grads(model, data[idx], rng)
        # Warmup followed by cosine decay.
        warm = max(1, min(20, steps // 10))
        if step <= warm:
            cur = lr * (0.2 + 0.8 * step / warm)
        else:
            frac = (step - warm) / max(1, steps - warm)
            cur = lr * (0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * frac)))
        opt.step(model, grads, cur)
        for k in running:
            running[k] += losses[k]
        count += 1
        if step == 1 or step % 50 == 0 or step == steps:
            row = {"step": step, **{k: running[k] / count for k in running}}
            history.append(row)
            if verbose:
                print(
                    f"step {step:4d}/{steps}  total={row['total']:.4f}  ar={row['ar']:.4f}  "
                    f"bd={row['bd']:.4f}  sol={row['soldiff']:.4f}  "
                    f"corr={row['correction']:.4f}  time={time.perf_counter()-t0:.2f}s",
                    flush=True,
                )
            running = {k: 0.0 for k in running}
            count = 0

    refinement = {}
    if refine_steps > 0:
        refinement = refine_auxiliary_heads(model, data, rng, steps=refine_steps, verbose=verbose)

    elapsed = time.perf_counter() - t0
    meta = {
        "seed": seed, "steps": steps, "batch_size": batch_size, "lr": lr,
        "train_seconds": elapsed, "history": history,
        "train_size": len(train_data), "parameters": model.num_params(),
        "refine_steps": refine_steps, "refinement": refinement,
    }
    model.metadata = meta
    if checkpoint is not None:
        model.save(checkpoint, meta)
        if verbose:
            print(f"saved checkpoint: {checkpoint}")
    model.forward_calls = 0
    model.correction_calls = 0
    return model


def load_or_train(checkpoint=DEFAULT_CKPT, retrain=False, verbose=True):
    checkpoint = Path(checkpoint)
    if checkpoint.exists() and not retrain:
        return MiniLLaDA3.load(checkpoint)
    if verbose and not retrain:
        print(f"checkpoint not found at {checkpoint}; training a new model.")
    return train_model(checkpoint=checkpoint, verbose=verbose)


def main():
    ap = argparse.ArgumentParser(description="Train Mini-LLaDA3 on CPU")
    ap.add_argument("--steps", type=int, default=450)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=0.004)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--refine-steps", type=int, default=400)
    args = ap.parse_args()
    train_model(args.steps, args.batch_size, args.lr, args.seed, args.checkpoint,
                refine_steps=args.refine_steps)


if __name__ == "__main__":
    main()
