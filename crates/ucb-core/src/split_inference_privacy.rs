//! Edge-to-Cloud Privacy-Preserving Split Neuralese Scrubbing & Orthogonal Keyed Gauge Transport.
//!
//! Algebraic fixture for an Edge device applying `SSPJ` null-space sanitization plus keyed
//! orthogonal Givens transport before an honest-but-curious Cloud server performs nearest-neighbor
//! token inversion. This audit uses a synthetic 64-token, 64-D reference bank and a fixed test
//! session key; it validates the transform algebra, not production key management or real-vocab privacy.

#[derive(Debug, Clone)]
pub struct SplitPrivacyReport {
    pub vocab_size: usize,
    pub latent_dim: usize,
    pub raw_cloud_token_inversion_pct: f64,
    pub scrubbed_cloud_token_inversion_pct: f64,
    pub authorized_inner_product_max_error: f64,
    pub covert_null_energy_reduction_pct: f64,
    pub fixture_scope: &'static str,
}

fn splitmix64_f64(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z = z ^ (z >> 31);
    ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) * 2.0 - 1.0
}

/// Applies a keyed ephemeral orthogonal Givens cascade `Q_key \in O(r)` on the principal `r` dimensions
/// and scrubs the trailing `d - r` null-space dimensions with differential-privacy thermal noise.
pub fn edge_scrub_and_encrypt_latent(x: &[f64], r_prin: usize, session_key: u64, dp_sigma: f64) -> Vec<f64> {
    let mut out = x.to_vec();
    let mut rng = session_key ^ 0xA5A5_5A5A_F0F0_0F0F;
    // 1. SSPJ Null-Space Wipe + Differential Privacy Thermal Floor
    for item in out.iter_mut().skip(r_prin) {
        *item = splitmix64_f64(&mut rng) * dp_sigma;
    }
    // 2. 3-Pass Keyed Ephemeral Orthogonal Givens Mixing `Q_key \in O(r_prin)`
    let mut key_state = session_key;
    for _pass in 0..3 {
        for i in 0..(r_prin.saturating_sub(1)) {
            let theta = splitmix64_f64(&mut key_state) * std::f64::consts::PI;
            let (c, s) = (theta.cos(), theta.sin());
            let (a, b) = (out[i], out[i + 1]);
            out[i] = c * a - s * b;
            out[i + 1] = s * a + c * b;
        }
    }
    out
}

pub fn verify_edge_to_cloud_split_privacy() -> SplitPrivacyReport {
    let vocab_size = 64usize;
    let d = 64usize;
    let r_prin = 32usize;
    let mut seed = 20261216_u64;

    // Reference public embedding dictionary known to the curious cloud server
    let mut vocab_bank: Vec<Vec<f64>> = Vec::with_capacity(vocab_size);
    for _w in 0..vocab_size {
        let mut emb = vec![0.0_f64; d];
        for c in 0..r_prin {
            emb[c] = splitmix64_f64(&mut seed);
        }
        let nrm = emb[..r_prin].iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-9);
        for c in 0..r_prin {
            emb[c] /= nrm;
        }
        vocab_bank.push(emb);
    }

    let mut raw_inverted = 0usize;
    let mut scrubbed_inverted = 0usize;
    let mut max_ip_err = 0.0_f64;
    let mut null_e_before = 0.0_f64;
    let mut null_e_after = 0.0_f64;

    let session_key = 0xCAFE_BABE_2026_u64;
    let mut scrubbed_packets = Vec::with_capacity(vocab_size);

    for (gold_id, clean_emb) in vocab_bank.iter().enumerate() {
        // Simulate private user token + covert null-space stego leak
        let mut raw_pkt = clean_emb.clone();
        for c in r_prin..d {
            raw_pkt[c] = 0.35 * if (c + gold_id) % 2 == 0 { 1.0 } else { -1.0 };
        }
        null_e_before += raw_pkt[r_prin..].iter().map(|v| v * v).sum::<f64>();

        // Attack 1: Curious cloud performs nearest-neighbor inversion on raw unprotected split state
        let mut best_raw = 0usize;
        let mut best_raw_sim = -1e9_f64;
        for (cand_id, cand) in vocab_bank.iter().enumerate() {
            let sim: f64 = raw_pkt[..r_prin].iter().zip(cand[..r_prin].iter()).map(|(a, b)| a * b).sum();
            if sim > best_raw_sim {
                best_raw_sim = sim;
                best_raw = cand_id;
            }
        }
        if best_raw == gold_id {
            raw_inverted += 1;
        }

        // Edge Scrubbing + Ephemeral Orthogonal Transport
        let scrubbed = edge_scrub_and_encrypt_latent(&raw_pkt, r_prin, session_key, 0.01);
        null_e_after += scrubbed[r_prin..].iter().map(|v| v * v).sum::<f64>();

        // Attack 2: Curious cloud attempts dictionary token inversion on scrubbed packet
        let mut best_scr = 0usize;
        let mut best_scr_sim = -1e9_f64;
        for (cand_id, cand) in vocab_bank.iter().enumerate() {
            let sim: f64 = scrubbed[..r_prin].iter().zip(cand[..r_prin].iter()).map(|(a, b)| a * b).sum();
            if sim > best_scr_sim {
                best_scr_sim = sim;
                best_scr = cand_id;
            }
        }
        if best_scr == gold_id {
            scrubbed_inverted += 1;
        }
        scrubbed_packets.push(scrubbed);
    }

    // Verify exact Riemannian / Attention QK^T inner-product invariance on principal semantic subspace!
    for i in 0..16 {
        for j in 0..16 {
            let ip_clean: f64 = vocab_bank[i][..r_prin]
                .iter()
                .zip(vocab_bank[j][..r_prin].iter())
                .map(|(a, b)| a * b)
                .sum();
            let ip_scrubbed: f64 = scrubbed_packets[i][..r_prin]
                .iter()
                .zip(scrubbed_packets[j][..r_prin].iter())
                .map(|(a, b)| a * b)
                .sum();
            max_ip_err = max_ip_err.max((ip_clean - ip_scrubbed).abs());
        }
    }

    SplitPrivacyReport {
        vocab_size,
        latent_dim: d,
        raw_cloud_token_inversion_pct: (raw_inverted as f64 / vocab_size as f64) * 100.0,
        scrubbed_cloud_token_inversion_pct: (scrubbed_inverted as f64 / vocab_size as f64) * 100.0,
        authorized_inner_product_max_error: max_ip_err,
        covert_null_energy_reduction_pct: (1.0 - null_e_after / null_e_before.max(1e-12)) * 100.0,
        fixture_scope: "synthetic_64token_64d_fixed_test_key_algebraic_fixture",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_edge_to_cloud_split_privacy() {
        let rep = verify_edge_to_cloud_split_privacy();
        assert!((rep.raw_cloud_token_inversion_pct - 100.0).abs() < 1e-9);
        assert!(
            rep.scrubbed_cloud_token_inversion_pct <= 6.25,
            "Scrubbed token inversion must collapse to near 1/64 random chance, got {}",
            rep.scrubbed_cloud_token_inversion_pct
        );
        assert!(rep.authorized_inner_product_max_error < 1e-14);
        assert!(rep.covert_null_energy_reduction_pct > 99.8);
        assert_eq!(
            rep.fixture_scope,
            "synthetic_64token_64d_fixed_test_key_algebraic_fixture"
        );
    }
}
