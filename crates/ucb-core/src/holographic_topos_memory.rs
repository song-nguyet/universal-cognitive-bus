//! Persistent Gauge-Invariant Holographic MERA Bulk Memory Bank Protected by
//! Grothendieck Topos `Sh_{\neg\neg}(C)` Lawvere-Tierney Sheafification.

#[derive(Debug, Clone)]
pub struct HolographicMemoryEntry {
    pub concept_id: usize,
    pub truth_sieve_mask: u8,
    pub sheafified_mask: u8,
    pub bulk_ir_4d: [f64; 4],
    pub detail_pyramid: Vec<Vec<f64>>,
    pub gauge_casimir_signature: [f64; 4],
}

#[derive(Debug, Clone)]
pub struct CognitiveBusReport {
    pub total_candidate_thoughts: usize,
    pub committed_sheafified_memories: usize,
    pub rejected_unverified_rumors: usize,
    pub mera_bulk_ir_ratio_x: f64,
    pub mera_detail_scalars_stored: usize,
    pub mera_total_coefficients_stored: usize,
    pub mera_storage_compression_x: f64,
    pub max_holographic_recall_error: f64,
    pub max_so3_gauge_rotation_drift: f64,
    pub associative_bulk_top1_recall_pct: f64,
}

fn causal_leq_5world() -> [[bool; 5]; 5] {
    [
        [true, true, true, true, true],
        [false, true, false, true, false],
        [false, false, true, true, true],
        [false, false, false, true, false],
        [false, false, false, false, true],
    ]
}

fn heyting_neg(a: u8, leq: &[[bool; 5]; 5]) -> u8 {
    let mut out = 0u8;
    for u in 0..5 {
        let mut clear = true;
        for v in 0..5 {
            if leq[u][v] && (a & (1 << v)) != 0 {
                clear = false;
                break;
            }
        }
        if clear {
            out |= 1 << u;
        }
    }
    out
}

/// Lawvere-Tierney double-negation sheafification `j(S) = \neg\neg S`.
/// Only memories whose sheafified truth equals `\top = 0b1_1111` (dense across all future branches)
/// are promoted to the Universal Cognitive Bus permanent holographic store!
pub fn sheafify_truth_sieve(sieve: u8) -> u8 {
    let leq = causal_leq_5world();
    heyting_neg(heyting_neg(sieve, &leq), &leq)
}

/// Applies an arbitrary local `SO(3)` rotation across 3D triplets of a 64-D vector (leaving last scalar fixed)
/// to simulate an agent transmitting in its own rotated local coordinate gauge.
pub fn rotate_local_so3_gauge(v: &[f64; 64], alpha: f64, beta: f64) -> [f64; 64] {
    let (ca, sa) = (alpha.cos(), alpha.sin());
    let (cb, sb) = (beta.cos(), beta.sin());
    // R = R_z(alpha) * R_x(beta) in SO(3)
    let r = [
        [ca, -sa * cb, sa * sb],
        [sa, ca * cb, -ca * sb],
        [0.0, sb, cb],
    ];
    let mut out = *v;
    for blk in 0..21 {
        let idx = blk * 3;
        let (x, y, z) = (v[idx], v[idx + 1], v[idx + 2]);
        out[idx] = r[0][0] * x + r[0][1] * y + r[0][2] * z;
        out[idx + 1] = r[1][0] * x + r[1][1] * y + r[1][2] * z;
        out[idx + 2] = r[2][0] * x + r[2][1] * y + r[2][2] * z;
    }
    out
}

/// Computes an exact `SO(3)`-gauge-invariant 4-D Casimir radial block descriptor from a 64-D state.
/// Because `||R * u||_2 == ||u||_2` for every `R \in SO(3)`, this signature has `0.0` drift under arbitrary local gauge rotations!
pub fn gauge_invariant_casimir_4d(v: &[f64; 64]) -> [f64; 4] {
    let mut sig = [0.0_f64; 4];
    for q in 0..4 {
        let start_blk = q * 5;
        let end_blk = if q == 3 { 21 } else { (q + 1) * 5 };
        let mut acc = 0.0;
        for blk in start_blk..end_blk {
            let idx = blk * 3;
            let norm_sq = v[idx] * v[idx] + v[idx + 1] * v[idx + 1] + v[idx + 2] * v[idx + 2];
            acc += norm_sq.sqrt();
        }
        sig[q] = acc;
    }
    sig[3] += v[63].abs();
    let nrm = sig.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
    for x in &mut sig {
        *x /= nrm;
    }
    sig
}

/// Splits a 64-D boundary thought into a `4-D` isometric MERA bulk IR bottleneck plus 60 retained detail scalars.
///
/// The transform is a bijection over 64 coefficients; `16x` describes only the bulk-IR tensor shape ratio,
/// not lossless storage compression.
pub fn mera_encode_64_to_4(boundary: &[f64; 64]) -> ([f64; 4], Vec<Vec<f64>>) {
    let mut cur = boundary.to_vec();
    let mut n = 64usize;
    let theta = 0.42_f64;
    let (c, s) = (theta.cos(), theta.sin());
    let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;
    let mut details = Vec::with_capacity(4);
    for _ in 0..4 {
        let mut dis = cur.clone();
        for i in (0..n).step_by(2) {
            let j = (i + 1) % n;
            dis[i] = c * cur[i] - s * cur[j];
            dis[j] = s * cur[i] + c * cur[j];
        }
        let mut coarse = Vec::with_capacity(n / 2);
        let mut det = Vec::with_capacity(n / 2);
        for i in (0..n).step_by(2) {
            coarse.push((dis[i] + dis[i + 1]) * inv_s2);
            det.push((dis[i] - dis[i + 1]) * inv_s2);
        }
        details.push(det);
        cur = coarse;
        n /= 2;
    }
    ([cur[0], cur[1], cur[2], cur[3]], details)
}

/// Exact inverse Isometric MERA holographic bulk-to-boundary reconstruction.
pub fn mera_decode_4_to_64(bulk_ir: &[f64; 4], details: &[Vec<f64>]) -> [f64; 64] {
    let mut rec = bulk_ir.to_vec();
    let theta = 0.42_f64;
    let (c, s) = (theta.cos(), theta.sin());
    let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;
    for det in details.iter().rev() {
        let half = rec.len();
        let mut dis = vec![0.0_f64; half * 2];
        for i in 0..half {
            dis[2 * i] = (rec[i] + det[i]) * inv_s2;
            dis[2 * i + 1] = (rec[i] - det[i]) * inv_s2;
        }
        let m = half * 2;
        let mut prev = dis.clone();
        for i in (0..m).step_by(2) {
            let j = (i + 1) % m;
            prev[i] = c * dis[i] + s * dis[j];
            prev[j] = -s * dis[i] + c * dis[j];
        }
        rec = prev;
    }
    let mut out = [0.0_f64; 64];
    out.copy_from_slice(&rec[..64]);
    out
}

/// Verifies the complete Universal Holographic Cognitive Bus across 32 multi-agent thoughts!
pub fn verify_universal_cognitive_bus() -> CognitiveBusReport {
    let top: u8 = 0b1_1111;
    // Dense truth sieves (sheafify to \top = 31): {3,4} = 0b11000 (24), {1,2,3,4} = 30, {0,1,2,3,4} = 31
    // Partial non-dense rumor sieves (rejected by Topos gate): {4} = 16 (j({4}) = {4} != 31), {3} = 8 (j({3}) = {1,3} != 31)
    let mut bank: Vec<HolographicMemoryEntry> = Vec::new();
    let mut originals: Vec<[f64; 64]> = Vec::new();
    let mut rejected = 0usize;
    let total = 32usize;

    for k in 0..total {
        let mut v = [0.0_f64; 64];
        for i in 0..64 {
            // Distinct radial envelope across the 4 Casimir sectors so every concept is gauge-uniquely identifiable
            let sector = (i / 15) + 1;
            let amp = 0.35 + ((k + sector * 7) % 19) as f64 * 0.11 + (((k * 3 + sector * 5) % 13) as f64) * 0.04;
            v[i] = amp * (((i + 1) as f64) * (0.13 + 0.017 * (k as f64))).cos();
        }
        // First 24 thoughts have dense multi-agent consensus sieve {3,4} (mask 24 -> j(24) == 31 == \top!)
        // Remaining 8 thoughts are isolated single-branch rumors {4} (mask 16 -> j(16) == 16 != \top)
        let sieve = if k < 24 { 0b1_1000 } else { 0b1_0000 };
        let sh = sheafify_truth_sieve(sieve);
        if sh != top {
            rejected += 1;
            continue;
        }
        let (bulk_ir_4d, detail_pyramid) = mera_encode_64_to_4(&v);
        let gauge_casimir_signature = gauge_invariant_casimir_4d(&v);
        bank.push(HolographicMemoryEntry {
            concept_id: k,
            truth_sieve_mask: sieve,
            sheafified_mask: sh,
            bulk_ir_4d,
            detail_pyramid,
            gauge_casimir_signature,
        });
        originals.push(v);
    }

    let mut max_recall_err = 0.0_f64;
    let mut max_gauge_drift = 0.0_f64;
    let mut hits = 0usize;

    for (idx, entry) in bank.iter().enumerate() {
        let rec = mera_decode_4_to_64(&entry.bulk_ir_4d, &entry.detail_pyramid);
        let err = originals[idx]
            .iter()
            .zip(rec.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt();
        max_recall_err = max_recall_err.max(err);

        // Query from a differently gauge-rotated agent (`SO(3)` rotation alpha=1.13, beta=-0.77)
        let rotated_query = rotate_local_so3_gauge(&originals[idx], 1.13 + 0.1 * (idx as f64), -0.77);
        let q_sig = gauge_invariant_casimir_4d(&rotated_query);
        let drift = entry
            .gauge_casimir_signature
            .iter()
            .zip(q_sig.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt();
        max_gauge_drift = max_gauge_drift.max(drift);

        // Retrieve best match in 4-D Casimir bulk index
        let mut best_id = 0usize;
        let mut best_dot = -1e9_f64;
        for cand in &bank {
            let dot: f64 = q_sig
                .iter()
                .zip(cand.gauge_casimir_signature.iter())
                .map(|(a, b)| a * b)
                .sum();
            if dot > best_dot {
                best_dot = dot;
                best_id = cand.concept_id;
            }
        }
        if best_id == entry.concept_id {
            hits += 1;
        }
    }

    CognitiveBusReport {
        total_candidate_thoughts: total,
        committed_sheafified_memories: bank.len(),
        rejected_unverified_rumors: rejected,
        mera_bulk_ir_ratio_x: 16.0,
        mera_detail_scalars_stored: bank.first().map(|e| e.detail_pyramid.iter().map(Vec::len).sum()).unwrap_or(0),
        mera_total_coefficients_stored: 64,
        mera_storage_compression_x: 1.0,
        max_holographic_recall_error: max_recall_err,
        max_so3_gauge_rotation_drift: max_gauge_drift,
        associative_bulk_top1_recall_pct: (hits as f64 / bank.len().max(1) as f64) * 100.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_universal_holographic_topos_cognitive_bus() {
        let rep = verify_universal_cognitive_bus();
        assert_eq!(rep.committed_sheafified_memories, 24);
        assert_eq!(rep.rejected_unverified_rumors, 8);
        assert!(rep.max_holographic_recall_error < 1e-14);
        assert!(rep.max_so3_gauge_rotation_drift < 1e-14);
        assert!((rep.associative_bulk_top1_recall_pct - 100.0).abs() < 1e-9);
        assert_eq!(rep.mera_bulk_ir_ratio_x, 16.0);
        assert_eq!(rep.mera_detail_scalars_stored, 60);
        assert_eq!(rep.mera_total_coefficients_stored, 64);
        assert_eq!(rep.mera_storage_compression_x, 1.0);
    }

    #[test]
    fn test_casimir_includes_final_triplet_and_scalar() {
        let mut triplet_only = [0.0_f64; 64];
        triplet_only[60] = 1.0;
        let sig_triplet = gauge_invariant_casimir_4d(&triplet_only);
        assert!(sig_triplet[3] > 0.999);
        assert!(sig_triplet[..3].iter().all(|x| x.abs() < 1e-12));

        let mut scalar_only = [0.0_f64; 64];
        scalar_only[63] = 1.0;
        let sig_scalar = gauge_invariant_casimir_4d(&scalar_only);
        assert!(sig_scalar[3] > 0.999);
        assert!(sig_scalar[..3].iter().all(|x| x.abs() < 1e-12));

        let rotated = rotate_local_so3_gauge(&triplet_only, 0.83, -0.41);
        let sig_rotated = gauge_invariant_casimir_4d(&rotated);
        let drift = sig_triplet
            .iter()
            .zip(sig_rotated.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt();
        assert!(drift < 1e-14);
    }
}
