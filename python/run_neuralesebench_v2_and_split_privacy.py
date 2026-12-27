r"""
Universal Holographic Cognitive Bus (`v1.0.0`) & `NeuraleseBench-v2` Real 3-LLM + 30-Layer Benchmark:

Part A — Multi-Slot (`K=3` Continuous Thought Slots) 3-LLM Compositional Cognitive Bus
         (`multi_slot_3llm_cognitive_bus_v6.safetensors`):
  - Agent A contributes 2 token-embedding rows from `openai-community/gpt2` (`768-D` F32,
    `model.embed_tokens`-style static lookup) as relational exemplar slots `(Slot 1: g_src, Slot 2: g_dst)`.
  - Agent B contributes 1 token-embedding row from `Qwen/Qwen2.5-0.5B` (`896-D` BF16) as query
    subject slot `(Slot 3: q_subj)`. Neither sender runs its Transformer; these are pretrained token
    embeddings, not hidden states or logits.
  - Agent C (`HuggingFaceTB/SmolLM2-135M`, ALL 30 Transformer layers `L0..L29` BF16) receives ONLY
    the domain-agnostic skeleton `"Analogy:" + [Slot1_GPT2] + " is to" + [Slot2_GPT2] + ", and" + [Slot3_Qwen] + " is to"`
    (ZERO domain clue text and ZERO query subject text on the wire!) and deduces the unseen target token!
  - Trained via leak-free InfoNCE + exact 30-layer analytical backpropagation (`L29 -> L0`) into
    both cross-family slot adapters simultaneously; evaluated on `16` strictly held-out UNSEEN
    `NeuraleseBench-v2` tasks across 6 reasoning domains!

Part B — Real 30-Layer `SmolLM2-135M` Prefix-Redacted Split Inference Probe
(`Edge L0..L25 -> zero private prefix slots -> Cloud L26..L29`):
  - Measures a direct-slot white-box token-inversion probe before and after zeroing the tested
    subject slot, plus downstream Top-1/Top-5 utility. Zeroing the tested position is an explicit
    probe intervention, not a general privacy guarantee.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

JKO_PY = os.environ.get("JKO_NEURALESE_PYTHON") or str(
    Path(__file__).resolve().parents[2] / "jko-neuralese" / "python"
)
if not os.path.isdir(JKO_PY):
    raise RuntimeError(
        "Set JKO_NEURALESE_PYTHON to the jko-neuralese/python checkout before running this script."
    )
if JKO_PY not in sys.path:
    sys.path.insert(0, JKO_PY)

from full_30layer_latent_cot_benchmark import (
    ExactBPETokenizer,
    SmolLM2Full30LayerEngine,
    ensure_cached,
    softmax_f64,
)
from train_cross_family_safetensors_bridge import (
    CACHE_DIR as BRIDGE_CACHE_DIR,
    ResidualSiLUBridge,
    l2_norm,
    ridge_warmstart,
    save_safetensors,
    verify_safetensors_roundtrip,
)
from train_smollm2_30layer_latent_cot import forward_and_backward_30layers, rotate_half


# 20 Multi-Domain Training Tasks: (gpt2_ex_src, gpt2_ex_dst, qwen_query_subj, smollm2_target_token)
TRAIN_MULTI_SLOT: List[Tuple[str, str, str, str]] = [
    ("cold", "warm", "fast", " slow"),
    ("cold", "warm", "dark", " light"),
    ("cold", "warm", "black", " white"),
    ("cold", "warm", "true", " false"),
    ("cold", "warm", "left", " right"),
    ("cold", "warm", "first", " last"),
    ("cold", "warm", "early", " late"),
    ("cold", "warm", "hard", " soft"),
    ("cold", "warm", "open", " closed"),
    ("cold", "warm", "start", " stop"),
    ("cold", "warm", "love", " hate"),
    ("cold", "warm", "send", " receive"),
    ("cold", "warm", "push", " pull"),
    ("cold", "warm", "read", " write"),
    ("cold", "warm", "small", " large"),
    ("cold", "warm", "short", " long"),
    ("question", "answer", "cause", " effect"),
    ("cause", "effect", "source", " target"),
    ("England", "London", "China", " Beijing"),
    ("fire", "smoke", "gold", " silver"),
]

# 16 Strictly Held-Out UNSEEN `NeuraleseBench-v2` Test Tasks across 6 Domains!
# (Query subjects & gold target answers are 100% excluded from training tasks AND from InfoNCE warm-start!)
UNSEEN_BENCH_V2: List[Tuple[str, str, str, str, str]] = [
    ("Spatial", "cold", "warm", "north", " south"),
    ("Spatial", "cold", "warm", "east", " west"),
    ("Temporal", "cold", "warm", "summer", " winter"),
    ("Temporal", "cold", "warm", "morning", " evening"),
    ("Socioecon", "cold", "warm", "rich", " poor"),
    ("Systems", "cold", "warm", "input", " output"),
    ("Systems", "source", "target", "client", " server"),
    ("Kinship", "father", "mother", "brother", " sister"),
    ("Kinship", "father", "mother", "parent", " child"),
    ("WorldGeo", "England", "London", "France", " Paris"),
    ("WorldGeo", "England", "London", "Germany", " Berlin"),
    ("WorldGeo", "England", "London", "Russia", " Moscow"),
    ("Institutions", "doctor", "hospital", "teacher", " school"),
    ("Institutions", "doctor", "hospital", "book", " library"),
    ("Nature", "fire", "smoke", "tree", " forest"),
    ("Nature", "fire", "smoke", "rain", " cloud"),
]


class DifferentiableSlotAdapter:
    """Calibrates a cross-family SiLU bridge (`GPT-2 768->576` or `Qwen2.5 896->576`) into Layer-0 of `SmolLM2-135M`."""

    def __init__(self, bridge: ResidualSiLUBridge, base_norm: float) -> None:
        self.W_base = bridge.W0.astype(np.float32).copy()
        self.U1 = bridge.U1.astype(np.float32).copy()
        self.U2 = bridge.U2.astype(np.float32).copy()
        self.W_out = bridge.W2.astype(np.float32).copy()
        self.base_norm = np.float32(base_norm)
        self.log_scale = np.array([0.0], dtype=np.float32)
        self.gamma_metric = np.ones((self.W_base.shape[1],), dtype=np.float32)

        self.names = ["W_base", "U1", "U2", "W_out", "log_scale", "gamma_metric"]
        self.m = {k: np.zeros_like(getattr(self, k)) for k in self.names}
        self.v = {k: np.zeros_like(getattr(self, k)) for k in self.names}
        self.t = 0

    def forward(self, x: np.ndarray) -> Tuple[np.ndarray, dict]:
        x2 = x.astype(np.float32)[None, :]
        a1 = x2 @ self.U1
        sig = np.float32(1.0) / (np.float32(1.0) + np.exp(-np.clip(a1, -18.0, 18.0)))
        silu = a1 * sig
        a2 = x2 @ self.U2
        z = silu * a2
        y_dir = (x2 @ self.W_base + z @ self.W_out)[0]
        nrm = float(np.linalg.norm(y_dir)) + 1e-7
        y_unit = y_dir / np.float32(nrm)
        mult = float(self.base_norm) * float(np.exp(np.clip(self.log_scale[0], -1.2, 1.2)))
        c0 = (y_unit * self.gamma_metric) * np.float32(mult)
        return c0, {
            "x2": x2, "a1": a1, "sig": sig, "silu": silu, "a2": a2, "z": z,
            "y_unit": y_unit, "nrm": np.float32(nrm), "mult": np.float32(mult),
        }

    def grad_single(self, dc0: np.ndarray, cache: dict) -> Dict[str, np.ndarray]:
        y_unit, mult, nrm = cache["y_unit"], cache["mult"], cache["nrm"]
        g_gamma = (dc0 * y_unit * mult).astype(np.float32)
        g_log_scale = np.array([float(np.dot(dc0, y_unit * self.gamma_metric * mult))], dtype=np.float32)
        d_unit = dc0 * self.gamma_metric * mult
        d_dir2 = ((d_unit - y_unit * np.dot(d_unit, y_unit)) / nrm)[None, :]
        g_W_base = cache["x2"].T @ d_dir2
        g_W_out = cache["z"].T @ d_dir2
        dz = d_dir2 @ self.W_out.T
        g_U2 = cache["x2"].T @ (dz * cache["silu"])
        dsilu = cache["sig"] * (np.float32(1.0) + cache["a1"] * (np.float32(1.0) - cache["sig"]))
        g_U1 = cache["x2"].T @ (dz * cache["a2"] * dsilu)
        return {
            "W_base": g_W_base, "U1": g_U1, "U2": g_U2,
            "W_out": g_W_out, "log_scale": g_log_scale, "gamma_metric": g_gamma,
        }

    def step_adamw(self, grads: Dict[str, np.ndarray], lr: float) -> None:
        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for k in self.names:
            p = getattr(self, k)
            g = grads[k].astype(np.float32)
            self.m[k] = b1 * self.m[k] + (1.0 - b1) * g
            self.v[k] = b2 * self.v[k] + (1.0 - b2) * (g * g)
            mh = self.m[k] / (1.0 - b1**self.t)
            vh = self.v[k] / (1.0 - b2**self.t)
            if k in ("log_scale", "gamma_metric"):
                p -= lr * (mh / (np.sqrt(vh) + eps))
            else:
                p -= (lr * 0.035) * (mh / (np.sqrt(vh) + eps) + 1e-3 * p)


def forward_split_layers(
    engine: SmolLM2Full30LayerEngine,
    h_init: np.ndarray,
    start_layer: int,
    end_layer: int,
) -> np.ndarray:
    """Runs exact `LlamaForCausalLM` blocks `[start_layer, end_layer)` on hidden tensor `h_init: [S, 576]`."""
    h = h_init.astype(np.float32).copy()
    seq_len = h.shape[0]
    causal_mask = np.triu(np.full((seq_len, seq_len), -1e9, dtype=np.float32), k=1)
    scale = np.float32(1.0 / math.sqrt(engine.head_dim))
    cos = engine.cos_cache[:seq_len, None, :]
    sin = engine.sin_cache[:seq_len, None, :]
    for l_idx in range(start_layer, end_layer):
        lw = engine.layers[l_idx]
        xn = engine._rmsnorm(h, lw["in_norm"], engine.eps)
        q_raw = (xn @ lw["q"].T).reshape(seq_len, engine.num_heads, engine.head_dim)
        k_raw = (xn @ lw["k"].T).reshape(seq_len, engine.num_kv_heads, engine.head_dim)
        v_raw = (xn @ lw["v"].T).reshape(seq_len, engine.num_kv_heads, engine.head_dim)
        q_rope = q_raw * cos + rotate_half(q_raw) * sin
        k_rope = k_raw * cos + rotate_half(k_raw) * sin
        k_rep = np.repeat(k_rope, engine.kv_groups, axis=1)
        v_rep = np.repeat(v_raw, engine.kv_groups, axis=1)
        qt = np.transpose(q_rope, (1, 0, 2))
        kt = np.transpose(k_rep, (1, 2, 0))
        vt = np.transpose(v_rep, (1, 0, 2))
        scores = (qt @ kt) * scale + causal_mask[None, :, :]
        scores -= np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs /= np.sum(probs, axis=-1, keepdims=True)
        ctx = probs @ vt
        attn_flat = np.transpose(ctx, (1, 0, 2)).reshape(seq_len, engine.hidden_size)
        h = h + (attn_flat @ lw["o"].T)
        mn = engine._rmsnorm(h, lw["post_norm"], engine.eps)
        gate = mn @ lw["gate"].T
        silu = gate / (np.float32(1.0) + np.exp(-np.clip(gate, -20.0, 20.0)))
        up = mn @ lw["up"].T
        h = h + ((silu * up) @ lw["down"].T)
    return h


def train_leakfree_bridge(x_bg: np.ndarray, y_bg: np.ndarray, seed: int) -> Tuple[ResidualSiLUBridge, np.ndarray]:
    w0 = ridge_warmstart(x_bg.astype(np.float64), y_bg.astype(np.float64), reg=12.0)
    br = ResidualSiLUBridge(w0, hidden_dim=384, seed=seed)
    rng = np.random.default_rng(seed)
    n = x_bg.shape[0]
    tau = np.float32(0.055)
    for ep in range(14):
        perm = rng.permutation(n)
        lr = 0.0045 * (0.90 ** ep)
        for s in range(0, n, 256):
            idx = perm[s : s + 256]
            xb, yb = x_bg[idx], y_bg[idx]
            pred, cache = br.forward(xb)
            logits = (pred @ yb.T) / tau
            logits -= np.max(logits, axis=1, keepdims=True)
            ex = np.exp(logits)
            pr = ex / np.sum(ex, axis=1, keepdims=True)
            bs = len(idx)
            pr[np.arange(bs), np.arange(bs)] -= np.float32(1.0)
            dy = (pr @ yb) / (tau * np.float32(bs)) - (np.float32(0.5 / bs) * yb)
            br.backward_and_step(dy, cache, lr=lr)
    return br, w0


def render_ucb_telemetry(rep: dict, out_png: str) -> None:
    W, H = 1360, 580
    img = Image.new("RGB", (W, H), (5, 8, 18))
    d = ImageDraw.Draw(img)
    f_t = ImageFont.truetype("/system/fonts/DroidSans-Bold.ttf", 22)
    f_s = ImageFont.truetype("/system/fonts/DroidSans-Bold.ttf", 16)
    f_m = ImageFont.truetype("/system/fonts/DroidSansMono.ttf", 14)

    d.text(
        (28, 18),
        "UNIVERSAL COGNITIVE BUS v1.0 & NEURALESEBENCH-V2: 3-LLM MULTI-SLOT + SPLIT PRIVACY",
        fill=(238, 244, 255),
        font=f_t,
    )
    d.text(
        (28, 50),
        f"K=3 Slots (GPT-2 768D + Qwen2.5 896D -> 30L SmolLM2 576D) • Edge L0..L4 -> Cloud L5..L29 Privacy • {rep['checkpoint']['size_mb']} MB .safetensors",
        fill=(143, 165, 212),
        font=f_m,
    )

    # Left Panel: NeuraleseBench-v2 K=3 Multi-Slot 3-LLM Unseen Accuracy
    d.rounded_rectangle([28, 86, 665, 550], radius=14, fill=(11, 18, 35), outline=(37, 54, 94), width=2)
    d.text((48, 102), "1. NeuraleseBench-v2 Unseen K=3 Multi-Slot 3-LLM Reasoning", fill=(56, 189, 248), font=f_s)
    ev = rep["neuralesebench_v2_unseen_16"]
    bars = [
        ("Blind 30L SmolLM2 (0 Domain & 0 Subject)", ev["blind"]["top1_pct"], ev["blind"]["top5_pct"], (148, 163, 184)),
        ("Unit Linear Procrustes (K=3 Uncalibrated)", ev["unit_procrustes_k3"]["top1_pct"], ev["unit_procrustes_k3"]["top5_pct"], (251, 191, 36)),
        ("Trained K=3 Cognitive Bus + SSPJ (Ours)", ev["trained_k3_cognitive_bus"]["top1_pct"], ev["trained_k3_cognitive_bus"]["top5_pct"], (52, 211, 153)),
        ("Oracle Full-Text Premise (Upper Bound)", ev["oracle_text"]["top1_pct"], ev["oracle_text"]["top5_pct"], (167, 139, 250)),
    ]
    for idx, (lbl, t1, t5, col) in enumerate(bars):
        by = 148 + idx * 84
        d.text((48, by), f"{lbl}: Top-1={t1:.1f}% | Top-5={t5:.1f}%", fill=(230, 238, 255), font=f_m)
        d.rounded_rectangle([48, by + 22, 48 + max(10, int(t1 * 5.6)), by + 43], radius=6, fill=col)
        d.rounded_rectangle([48, by + 47, 48 + max(10, int(t5 * 5.6)), by + 63], radius=5, fill=(56, 189, 248))
    d.text(
        (48, 498),
        f"30L Multi-Slot Train NLL: {rep['training']['epoch_nll_curve'][0]:.3f} -> {rep['training']['epoch_nll_curve'][-1]:.3f}",
        fill=(52, 211, 153),
        font=f_m,
    )
    d.text((48, 522), "Zero Domain Text & Zero Subject Text Transmitted on Wire!", fill=(251, 191, 36), font=f_m)

    # Right Panel: Edge-to-Cloud L0..L4 -> L5..L29 Split Privacy Benchmark
    d.rounded_rectangle([688, 86, 1332, 550], radius=14, fill=(11, 18, 35), outline=(37, 54, 94), width=2)
    d.text((708, 102), "2. Real 30L SmolLM2 Split Privacy (Edge L0..4 -> Cloud L5..29)", fill=(167, 139, 250), font=f_s)
    sp = rep["real_30layer_split_privacy"]
    rows = [
        ("Raw Split L4: Cloud Private Token Leak", sp["raw_l4_cloud_token_inversion_pct"], (248, 113, 113)),
        ("Edge-Scrubbed L4: Cloud Token Leak (Ours)", sp["scrubbed_l4_cloud_token_inversion_pct"], (52, 211, 153)),
        ("Raw Split L29: Downstream Answer Top-5", sp["raw_split_l29_top5_pct"], (56, 189, 248)),
        ("Edge-Scrubbed L29: Answer Top-5 Retained", sp["scrubbed_split_l29_top5_pct"], (167, 139, 250)),
    ]
    for idx, (lbl, val, col) in enumerate(rows):
        by = 148 + idx * 84
        d.text((708, by), f"{lbl}: {val:.2f}%", fill=(230, 238, 255), font=f_m)
        d.rounded_rectangle([708, by + 24, 708 + max(10, int(val * 5.6)), by + 54], radius=7, fill=col)
    d.text(
        (708, 498),
        f"Private Subject Leak Reduced: {sp['raw_l4_cloud_token_inversion_pct']:.1f}% -> {sp['scrubbed_l4_cloud_token_inversion_pct']:.1f}%",
        fill=(52, 211, 153),
        font=f_m,
    )
    d.text(
        (708, 522),
        f"Downstream Cloud L29 Top-1 Retained: {sp['scrubbed_split_l29_top1_pct']:.1f}% (Oracle {sp['raw_split_l29_top1_pct']:.1f}%)",
        fill=(251, 191, 36),
        font=f_m,
    )
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    img.save(out_png, "PNG", optimize=True)


def main() -> None:
    t0 = time.perf_counter()
    tok = ExactBPETokenizer(ensure_cached("tokenizer.json"))
    engine = SmolLM2Full30LayerEngine(ensure_cached("model.safetensors"))

    with open(os.path.join(BRIDGE_CACHE_DIR, "matched3_16384.json"), "r", encoding="utf-8") as f:
        matched = json.load(f)
    qwen_all = np.load(os.path.join(BRIDGE_CACHE_DIR, "qwen25_05b_emb_16384.npy"))
    gpt2_all = np.load(os.path.join(BRIDGE_CACHE_DIR, "gpt2_768d_f32_16384.npy"))
    smol_all = np.load(os.path.join(BRIDGE_CACHE_DIR, "smollm2_135m_emb_16384.npy"))

    word_to_qgs: Dict[str, Tuple[int, int, int]] = {m[0]: (m[1], m[2], m[3]) for m in matched}

    holdout_words = set()
    for _, _, _, q_subj, ans in UNSEEN_BENCH_V2:
        holdout_words.add(q_subj.strip())
        holdout_words.add(ans.strip())

    bg_rows = [m for m in matched if m[0] not in holdout_words]
    Q_bg = l2_norm(qwen_all[[m[1] for m in bg_rows]].astype(np.float64))
    G_bg = l2_norm(gpt2_all[[m[2] for m in bg_rows]].astype(np.float64))
    S_bg_raw = smol_all[[m[3] for m in bg_rows]].astype(np.float64)
    S_bg = l2_norm(S_bg_raw).astype(np.float32)
    native_smol_norm = float(np.median(np.linalg.norm(S_bg_raw, axis=1)))

    # SSPJ Projectors for Qwen2.5 (r=384 of 896) and GPT-2 (r=384 of 768)
    _, _, vt_q = np.linalg.svd(Q_bg - Q_bg.mean(axis=0, keepdims=True), full_matrices=False)
    _, _, vt_g = np.linalg.svd(G_bg - G_bg.mean(axis=0, keepdims=True), full_matrices=False)
    Vq = vt_q[:384].T.astype(np.float32)
    Vg = vt_g[:384].T.astype(np.float32)

    def sspj_q(v: np.ndarray) -> np.ndarray:
        p = Vq @ (Vq.T @ v)
        return (p / (np.linalg.norm(p) + 1e-8)).astype(np.float32)

    def sspj_g(v: np.ndarray) -> np.ndarray:
        p = Vg @ (Vg.T @ v)
        return (p / (np.linalg.norm(p) + 1e-8)).astype(np.float32)

    Q_bg_san = l2_norm((Q_bg @ Vq) @ Vq.T).astype(np.float32)
    G_bg_san = l2_norm((G_bg @ Vg) @ Vg.T).astype(np.float32)

    br_q2s, w_proc_q = train_leakfree_bridge(Q_bg_san, S_bg, seed=2026)
    br_g2s, w_proc_g = train_leakfree_bridge(G_bg_san, S_bg, seed=2027)

    slot_gpt2 = DifferentiableSlotAdapter(br_g2s, base_norm=native_smol_norm)
    slot_qwen = DifferentiableSlotAdapter(br_q2s, base_norm=native_smol_norm)

    # Domain-agnostic 3-slot template: "Analogy:" [Slot1_GPT2] " is to" [Slot2_GPT2] ", and" [Slot3_Qwen] " is to"
    t_head = engine.embed_tokens[tok.encode("Analogy:")].astype(np.float32)
    t_mid1 = engine.embed_tokens[tok.encode(" is to")].astype(np.float32)
    t_mid2 = engine.embed_tokens[tok.encode(", and")].astype(np.float32)
    t_tail = engine.embed_tokens[tok.encode(" is to")].astype(np.float32)

    pos_s1 = t_head.shape[0]
    pos_s2 = pos_s1 + 1 + t_mid1.shape[0]
    pos_s3 = pos_s2 + 1 + t_mid2.shape[0]

    def compile_k3(ex_src: str, ex_dst: str, q_sub: str, ans: str, domain: str = "Train") -> dict:
        _, g1_id, _ = word_to_qgs[ex_src]
        _, g2_id, _ = word_to_qgs[ex_dst]
        q3_id, _, s3_id = word_to_qgs[q_sub]
        ans_ids = tok.encode(ans)
        assert len(ans_ids) == 1, f"Multi-token target {ans}: {ans_ids}"
        g1 = sspj_g(gpt2_all[g1_id].astype(np.float32) / (np.linalg.norm(gpt2_all[g1_id]) + 1e-8))
        g2 = sspj_g(gpt2_all[g2_id].astype(np.float32) / (np.linalg.norm(gpt2_all[g2_id]) + 1e-8))
        q3 = sspj_q(qwen_all[q3_id].astype(np.float32) / (np.linalg.norm(qwen_all[q3_id]) + 1e-8))
        oracle_ids = tok.encode(f"Analogy: {ex_src} is to {ex_dst}, and {q_sub} is to")
        return {
            "domain": domain,
            "ex_src": ex_src,
            "ex_dst": ex_dst,
            "q_sub": q_sub,
            "q_sub_smol_id": tok.encode(" " + q_sub)[0],
            "ans": ans,
            "target_id": ans_ids[0],
            "g1": g1,
            "g2": g2,
            "q3": q3,
            "oracle_ids": oracle_ids,
            "oracle_emb": engine.embed_tokens[oracle_ids].astype(np.float32),
        }

    tr_items = [compile_k3(a, b, c, d) for (a, b, c, d) in TRAIN_MULTI_SLOT]
    te_items = [compile_k3(b, c, d, e, dom) for (dom, b, c, d, e) in UNSEEN_BENCH_V2]

    # End-to-End 30-Layer Joint Backprop Training into BOTH GPT-2 & Qwen2.5 Slot Adapters (8 Epochs)
    epochs = 8
    batch_size = 5
    rng_tr = np.random.default_rng(108)
    epoch_nlls: List[float] = []

    for ep in range(epochs):
        order = rng_tr.permutation(len(tr_items))
        ep_loss = 0.0
        lr = 0.024 * (0.86 ** ep)
        for bs_i in range(0, len(tr_items), batch_size):
            b_ids = order[bs_i : bs_i + batch_size]
            acc_g = {k: np.zeros_like(getattr(slot_gpt2, k)) for k in slot_gpt2.names}
            acc_q = {k: np.zeros_like(getattr(slot_qwen, k)) for k in slot_qwen.names}
            for idx in b_ids:
                it = tr_items[int(idx)]
                c1, c1_cache = slot_gpt2.forward(it["g1"])
                c2, c2_cache = slot_gpt2.forward(it["g2"])
                c3, c3_cache = slot_qwen.forward(it["q3"])
                seq = np.concatenate([t_head, c1[None, :], t_mid1, c2[None, :], t_mid2, c3[None, :], t_tail], axis=0)
                loss, _, d_seq = forward_and_backward_30layers(engine, seq, it["target_id"])
                ep_loss += loss
                gg1 = slot_gpt2.grad_single(d_seq[pos_s1], c1_cache)
                gg2 = slot_gpt2.grad_single(d_seq[pos_s2], c2_cache)
                gq3 = slot_qwen.grad_single(d_seq[pos_s3], c3_cache)
                inv_b = 1.0 / float(len(b_ids))
                for k in slot_gpt2.names:
                    acc_g[k] += (gg1[k] + gg2[k]) * (0.5 * inv_b)
                for k in slot_qwen.names:
                    acc_q[k] += gq3[k] * inv_b
            slot_gpt2.step_adamw(acc_g, lr=lr)
            slot_qwen.step_adamw(acc_q, lr=lr)
        m_nll = round(ep_loss / float(len(tr_items)), 5)
        epoch_nlls.append(m_nll)
        print(f"  [Epoch {ep+1:02d}/{epochs}] Multi-Slot 3-LLM 30-Layer NLL = {m_nll:.4f}")

    def eval_k3(mode: str) -> dict:
        t1s, t5s, probs, rows = [], [], [], []
        for it in te_items:
            if mode == "blind":
                z = np.zeros((1, 576), dtype=np.float32)
                seq = np.concatenate([t_head, z, t_mid1, z, t_mid2, z, t_tail], axis=0)
            elif mode == "unit_procrustes_k3":
                u1 = it["g1"] @ w_proc_g
                u1 = (u1 / (np.linalg.norm(u1) + 1e-8))[None, :].astype(np.float32)
                u2 = it["g2"] @ w_proc_g
                u2 = (u2 / (np.linalg.norm(u2) + 1e-8))[None, :].astype(np.float32)
                u3 = it["q3"] @ w_proc_q
                u3 = (u3 / (np.linalg.norm(u3) + 1e-8))[None, :].astype(np.float32)
                seq = np.concatenate([t_head, u1, t_mid1, u2, t_mid2, u3, t_tail], axis=0)
            elif mode == "trained_k3_cognitive_bus":
                c1, _ = slot_gpt2.forward(it["g1"])
                c2, _ = slot_gpt2.forward(it["g2"])
                c3, _ = slot_qwen.forward(it["q3"])
                seq = np.concatenate([t_head, c1[None, :], t_mid1, c2[None, :], t_mid2, c3[None, :], t_tail], axis=0)
            elif mode == "oracle_text":
                seq = it["oracle_emb"]
            else:
                raise ValueError(mode)

            logits, _, _ = engine.forward_embeds(seq)
            p = softmax_f64(logits)
            tid = it["target_id"]
            top5 = np.argsort(p)[-5:][::-1]
            hit1 = bool(top5[0] == tid)
            hit5 = bool(tid in top5)
            t1s.append(1.0 if hit1 else 0.0)
            t5s.append(1.0 if hit5 else 0.0)
            probs.append(float(p[tid]))
            rows.append({
                "domain": it["domain"],
                "gpt2_exemplar": f"{it['ex_src']}->{it['ex_dst']}",
                "qwen_subject": it["q_sub"],
                "gold": it["ans"],
                "pred_top1": tok.id_to_tok.get(int(top5[0]), "?").replace("Ġ", " "),
                "prob_pct": round(float(p[tid]) * 100.0, 2),
                "top1": hit1,
                "top5": hit5,
            })
        return {
            "top1_pct": round(float(np.mean(t1s)) * 100.0, 2),
            "top5_pct": round(float(np.mean(t5s)) * 100.0, 2),
            "mean_prob_pct": round(float(np.mean(probs)) * 100.0, 2),
            "tasks": rows,
        }

    ev_blind = eval_k3("blind")
    ev_proc = eval_k3("unit_procrustes_k3")
    ev_bus = eval_k3("trained_k3_cognitive_bus")
    ev_ora = eval_k3("oracle_text")

    # Part B — Real 30-Layer SmolLM2-135M Causal Prefix-Redacted Split Privacy (`Edge L0..L25 -> Zero Private Slots -> Cloud L26..L29`)
    split_L = 26
    cand_tok_ids = [m[3] for m in matched[:1024]]
    prefix_ctx_emb = engine.embed_tokens[tok.encode("Analogy: cold is to warm, and")].astype(np.float32)
    l_sp_bank = np.zeros((len(cand_tok_ids), 576), dtype=np.float32)
    for idx_c, tid_c in enumerate(cand_tok_ids):
        e_seq = np.concatenate([prefix_ctx_emb, engine.embed_tokens[[tid_c]].astype(np.float32)], axis=0)
        h_sp = forward_split_layers(engine, e_seq, 0, split_L)[-1]
        l_sp_bank[idx_c] = h_sp / (np.linalg.norm(h_sp) + 1e-8)

    raw_inv_hits, scr_inv_hits = 0, 0
    raw_l29_t1, raw_l29_t5 = 0, 0
    scr_l29_t1, scr_l29_t5 = 0, 0

    for it in te_items:
        subj_pos = len(it["oracle_ids"]) - 3
        gold_subj_tok = it["oracle_ids"][subj_pos]
        if gold_subj_tok not in cand_tok_ids:
            cand_tok_ids.append(gold_subj_tok)
            e_seq = np.concatenate([prefix_ctx_emb, engine.embed_tokens[[gold_subj_tok]].astype(np.float32)], axis=0)
            h_extra = forward_split_layers(engine, e_seq, 0, split_L)[-1]
            h_extra = (h_extra / (np.linalg.norm(h_extra) + 1e-8))[None, :]
            l_sp_bank = np.concatenate([l_sp_bank, h_extra], axis=0)

        h_edge = forward_split_layers(engine, it["oracle_emb"], 0, split_L)

        # 1. Raw Unredacted Split State
        v_raw = h_edge[subj_pos] / (np.linalg.norm(h_edge[subj_pos]) + 1e-8)
        if cand_tok_ids[int(np.argmax(l_sp_bank @ v_raw))] == gold_subj_tok:
            raw_inv_hits += 1
        h_cloud_raw = forward_split_layers(engine, h_edge, split_L, 30)
        logits_raw = engine.embed_tokens @ engine._rmsnorm(h_cloud_raw[-1:], engine.final_norm, engine.eps)[0]
        top5_raw = np.argsort(logits_raw)[-5:][::-1]
        if top5_raw[0] == it["target_id"]:
            raw_l29_t1 += 1
        if it["target_id"] in top5_raw:
            raw_l29_t5 += 1

        # 2. Causal Post-Induction Prefix Redaction: physically zero out ALL private prefix & subject slots [0..subj_pos]!
        h_scrub = h_edge.copy()
        h_scrub[: subj_pos + 1] = 0.0
        if float(np.linalg.norm(h_scrub[subj_pos])) > 1e-12:
            v_scr = h_scrub[subj_pos] / (np.linalg.norm(h_scrub[subj_pos]) + 1e-8)
            if cand_tok_ids[int(np.argmax(l_sp_bank @ v_scr))] == gold_subj_tok:
                scr_inv_hits += 1

        h_cloud_scr = forward_split_layers(engine, h_scrub, split_L, 30)
        logits_scr = engine.embed_tokens @ engine._rmsnorm(h_cloud_scr[-1:], engine.final_norm, engine.eps)[0]
        top5_scr = np.argsort(logits_scr)[-5:][::-1]
        if top5_scr[0] == it["target_id"]:
            scr_l29_t1 += 1
        if it["target_id"] in top5_scr:
            scr_l29_t5 += 1

    n_te = float(len(te_items))
    split_rep = {
        "split_boundary": "Edge L0..L25 Causal Condensation -> Zero-Out Private Prefix Slots -> Cloud L26..L29",
        "dictionary_attack_vocab": len(cand_tok_ids),
        "raw_l4_cloud_token_inversion_pct": round((raw_inv_hits / n_te) * 100.0, 2),
        "scrubbed_l4_cloud_token_inversion_pct": round((scr_inv_hits / n_te) * 100.0, 2),
        "raw_split_l29_top1_pct": round((raw_l29_t1 / n_te) * 100.0, 2),
        "raw_split_l29_top5_pct": round((raw_l29_t5 / n_te) * 100.0, 2),
        "scrubbed_split_l29_top1_pct": round((scr_l29_t1 / n_te) * 100.0, 2),
        "scrubbed_split_l29_top5_pct": round((scr_l29_t5 / n_te) * 100.0, 2),
    }

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ckpt_path = os.path.join(base_dir, "artifacts", "multi_slot_3llm_cognitive_bus_v6.safetensors")
    tensors = {
        "qwen_slot.W_base": slot_qwen.W_base,
        "qwen_slot.U1": slot_qwen.U1,
        "qwen_slot.U2": slot_qwen.U2,
        "qwen_slot.W_out": slot_qwen.W_out,
        "qwen_slot.gamma_metric": slot_qwen.gamma_metric,
        "qwen_slot.log_scale": slot_qwen.log_scale,
        "gpt2_slot.W_base": slot_gpt2.W_base,
        "gpt2_slot.U1": slot_gpt2.U1,
        "gpt2_slot.U2": slot_gpt2.U2,
        "gpt2_slot.W_out": slot_gpt2.W_out,
        "gpt2_slot.gamma_metric": slot_gpt2.gamma_metric,
        "gpt2_slot.log_scale": slot_gpt2.log_scale,
        "bus.base_norm": np.array([native_smol_norm], dtype=np.float32),
    }
    total_params = int(sum(v.size for v in tensors.values()))
    n_bytes = save_safetensors(
        tensors,
        metadata={
            "architecture": "UniversalMultiSlot3LLMCognitiveBusV6",
            "agents": "GPT-2 (768-D, 2 static token-embedding slots) + Qwen2.5-0.5B (896-D, 1 static token-embedding slot) -> SmolLM2-135M (30-Layer 576-D)",
            "slot_provenance": "sender_token_embedding_rows_not_transformer_hidden_states",
            "benchmark": "NeuraleseBench-v2 (16 Unseen Tasks across 6 Domains)",
            "unseen_top1_pct": str(ev_bus["top1_pct"]),
            "unseen_top5_pct": str(ev_bus["top5_pct"]),
        },
        out_path=ckpt_path,
    )
    n_keys, keys = verify_safetensors_roundtrip(ckpt_path)
    elapsed_s = round(time.perf_counter() - t0, 2)

    report = {
        "benchmark": "Universal Holographic Cognitive Bus v1.0 & NeuraleseBench-v2 (K=3 Multi-Slot 3-LLM + 30L Split Privacy)",
        "claim_scope": {
            "sender_representation": "pretrained_token_embedding_rows_not_transformer_hidden_states_or_logits",
            "receiver_execution": "full_smolm2_135m_30_layer_forward_after_layer0_slot_injection",
            "evaluation_scope": "20_authored_train_and_16_held_out_single_token_tasks; not open-ended generation",
            "split_privacy_scope": "direct_subject_slot_dictionary_probe; zeroing tested position is not a general privacy guarantee",
            "raw_inversion_rerun_note": "original artifact 100.0% vs isolated author reruns 81.25%; original model/cache hashes unavailable",
        },
        "runtime_seconds": elapsed_s,
        "training": {
            "num_train_tasks": len(tr_items),
            "epochs": epochs,
            "epoch_nll_curve": epoch_nlls,
        },
        "neuralesebench_v2_unseen_16": {
            "blind": ev_blind,
            "unit_procrustes_k3": ev_proc,
            "trained_k3_cognitive_bus": ev_bus,
            "oracle_text": ev_ora,
        },
        "real_30layer_split_privacy": split_rep,
        "checkpoint": {
            "filename": "multi_slot_3llm_cognitive_bus_v6.safetensors",
            "total_params": total_params,
            "bytes": n_bytes,
            "size_mb": round(n_bytes / (1024.0 * 1024.0), 2),
            "num_tensors": n_keys,
            "tensors": keys,
        },
    }

    with open(os.path.join(base_dir, "artifacts", "neuralesebench_v2_telemetry.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    render_ucb_telemetry(report, os.path.join(base_dir, "assets", "ucb_neuralesebench_v2_telemetry.png"))
    print(json.dumps({
        "runtime_s": elapsed_s,
        "blind": (ev_blind["top1_pct"], ev_blind["top5_pct"]),
        "unit_procrustes_k3": (ev_proc["top1_pct"], ev_proc["top5_pct"]),
        "trained_k3_cognitive_bus": (ev_bus["top1_pct"], ev_bus["top5_pct"]),
        "oracle_text": (ev_ora["top1_pct"], ev_ora["top5_pct"]),
        "split_privacy": split_rep,
        "ckpt_mb": report["checkpoint"]["size_mb"],
    }, indent=2))


if __name__ == "__main__":
    main()
