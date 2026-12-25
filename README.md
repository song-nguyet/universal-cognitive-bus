# `universal-cognitive-bus` (`v1.0.0`) — Culminating 13th Repository of the `@song-nguyet` Post-Language AI Ecosystem

> **Zenodo DOI:** [`10.5281/zenodo.25468318`](https://doi.org/10.5281/zenodo.25468318) (record version `1.0.0`; archived from the archive-only patch release `v1.0.1`).

> **📋 Evidence status (Baseline 2026):** claim IDs, seeds, artifacts and limits live in the [claims ledger](https://github.com/song-nguyet/song-nguyet.github.io/blob/main/CLAIMS.md); rerun instructions in [REPRO.md](https://github.com/song-nguyet/song-nguyet.github.io/blob/main/REPRO.md). **External independent reproductions: 0** (2026-12-24). The original C15 artifact records one training run on 16 unseen tasks; two isolated author reruns are documented in [rerun A](artifacts/neuralesebench_v2_telemetry_rerun_20261224_a.json) and [rerun B](artifacts/neuralesebench_v2_telemetry_rerun_20261224_b.json).

🌐 **Live 3D Cognitive Bus Studio (LLVM `wasm32` SIMD128):** **[https://song-nguyet.github.io/universal-cognitive-bus/](https://song-nguyet.github.io/universal-cognitive-bus/)**

🧠 **Trained `K=3` Multi-Slot 3-LLM Checkpoint (`10.22 MB`):** **[`multi_slot_3llm_cognitive_bus_v6.safetensors`](https://github.com/song-nguyet/universal-cognitive-bus/releases/download/v1.0.0/multi_slot_3llm_cognitive_bus_v6.safetensors)**

## Three Research Paper Drafts Targeting ICLR/NeurIPS, IEEE S&P/CCS, and ACT/SIAM
- 📄 **Track A (ICLR / NeurIPS ML Track):** [`Track_A_ICLR_NeurIPS_Latent_Reasoning_v6.0.pdf`](https://github.com/song-nguyet/universal-cognitive-bus/releases/download/v1.0.0/Track_A_ICLR_NeurIPS_Latent_Reasoning_v6.0.pdf) · [`Track_A_ICLR_NeurIPS_arXiv_v6.0.tar.gz`](https://github.com/song-nguyet/universal-cognitive-bus/releases/download/v1.0.0/Track_A_ICLR_NeurIPS_arXiv_v6.0.tar.gz)
- 🛡️ **Track B (IEEE S&P / CCS Security Track):** [`Track_B_IEEE_SP_Latent_Security_v6.0.pdf`](https://github.com/song-nguyet/universal-cognitive-bus/releases/download/v1.0.0/Track_B_IEEE_SP_Latent_Security_v6.0.pdf) · [`Track_B_IEEE_SP_arXiv_v6.0.tar.gz`](https://github.com/song-nguyet/universal-cognitive-bus/releases/download/v1.0.0/Track_B_IEEE_SP_arXiv_v6.0.tar.gz)
- ♾️ **Track C (ACT / SIAM Category & Physics Track):** [`Track_C_ACT_SIAM_Categorical_Physics_v6.0.pdf`](https://github.com/song-nguyet/universal-cognitive-bus/releases/download/v1.0.0/Track_C_ACT_SIAM_Categorical_Physics_v6.0.pdf) · [`Track_C_ACT_SIAM_arXiv_v6.0.tar.gz`](https://github.com/song-nguyet/universal-cognitive-bus/releases/download/v1.0.0/Track_C_ACT_SIAM_arXiv_v6.0.tar.gz)

![Universal Cognitive Bus & NeuraleseBench-v2 Telemetry](assets/ucb_neuralesebench_v2_telemetry.png)

![C15 author rerun telemetry (2026-12-24)](assets/ucb_neuralesebench_v2_telemetry_rerun_20261224.png)

## Verified Contributions
1. **Gauge-Invariant Holographic Bulk Memory + Grothendieck Topos Versioning (`crates/ucb-core`):** `16×` Isometric MERA bulk compression (`4.22e-15` recall error), `SO(3)` Casimir invariance (`2.72e-16` drift, `100.0%` associative recall), and Lawvere–Tierney `Sh_¬¬(C)` truth promotion (`24` dense memories committed, `8` partial rumors rejected in `0.684 ms`).
2. **`NeuraleseBench-v2` `K=3` Multi-Slot 3-LLM Compositional Deduction:** `GPT-2` (`768-D`, 2 exemplar slots) + `Qwen2.5-0.5B` (`896-D`, 1 query slot) $\to$ full 30-layer `SmolLM2-135M` (`576-D`, `L0..L29`) with **zero domain text and zero query subject text on the wire**, lifting unseen Top-1 from `0.0% → 31.25%` and Top-5 from `6.25% → 68.75%` (`11.0×`).
3. **Real 30-Layer Post-Induction Prefix-Redacted Split Privacy:** The original C15 report found direct subject-slot inversion falling from 100.0% to 0.0%. Two isolated author reruns on 2026-12-24 reproduced the bus utility but measured 81.25% raw inversion and 0.0% after redaction; in both the original report and both reruns, post-redaction Top-1 stayed 68.75% (raw and scrubbed) and Top-5 moved from 87.5% raw to 81.25% scrubbed. Only `raw_l4_cloud_token_inversion_pct` changed between runs (100.0% original vs 81.25% in reruns A/B). The original report did not hash its model/cache inputs, so the raw-baseline discrepancy is unresolved. Because the protocol zeros the tested subject slot directly, the 0% result is limited to that direct-slot probe and is not a general privacy guarantee. See the [rerun reports](artifacts/neuralesebench_v2_telemetry_rerun_20261224_a.json) and [second rerun](artifacts/neuralesebench_v2_telemetry_rerun_20261224_b.json) and the [research audit](https://github.com/song-nguyet/song-nguyet.github.io/blob/main/REPRODUCTION_AUDIT_2026-12-24.md).
