use std::env;
use std::fs;
use std::path::Path;
use std::time::Instant;

use ucb_core::holographic_topos_memory::verify_universal_cognitive_bus;
use ucb_core::split_inference_privacy::verify_edge_to_cloud_split_privacy;

fn main() {
    let args: Vec<String> = env::args().collect();
    let cmd = args.get(1).map(|s| s.as_str()).unwrap_or("verify-all");
    if cmd != "verify-all" {
        eprintln!("Usage: ucb-cli verify-all [output_dir]");
        std::process::exit(1);
    }
    let out_dir = args.get(2).map(|s| s.as_str()).unwrap_or("./artifacts");
    let t0 = Instant::now();

    let bus = verify_universal_cognitive_bus();
    let priv_rep = verify_edge_to_cloud_split_privacy();
    let ms = t0.elapsed().as_secs_f64() * 1000.0;

    let ok = bus.committed_sheafified_memories == 24
        && bus.rejected_unverified_rumors == 8
        && bus.max_holographic_recall_error < 1e-13
        && bus.max_so3_gauge_rotation_drift < 1e-13
        && (bus.associative_bulk_top1_recall_pct - 100.0).abs() < 1e-9
        && bus.mera_detail_scalars_stored == 60
        && bus.mera_total_coefficients_stored == 64
        && (bus.mera_storage_compression_x - 1.0).abs() < 1e-12
        && priv_rep.scrubbed_cloud_token_inversion_pct <= 6.25
        && priv_rep.authorized_inner_product_max_error < 1e-13;

    let json = format!(
        "{{\n  \"flagship\": \"UNIVERSAL-COGNITIVE-BUS v1.0.0 (Culminating 13th Repository)\",\n  \"runtime_ms\": {:.3},\n  \"all_invariants_certified\": {},\n  \"holographic_topos_memory_bank\": {{\n    \"total_candidate_thoughts\": {},\n    \"committed_sheafified_memories\": {},\n    \"rejected_unverified_rumors\": {},\n    \"mera_bulk_ir_ratio_x\": {:.2},\n    \"mera_detail_scalars_stored\": {},\n    \"mera_total_coefficients_stored\": {},\n    \"mera_storage_compression_x\": {:.2},\n    \"max_holographic_recall_error\": {:.3e},\n    \"max_so3_gauge_rotation_drift\": {:.3e},\n    \"associative_bulk_top1_recall_pct\": {:.2}\n  }},\n  \"edge_to_cloud_split_privacy\": {{\n    \"fixture_scope\": \"{}\",\n    \"vocab_size\": {},\n    \"latent_dim\": {},\n    \"raw_cloud_token_inversion_pct\": {:.2},\n    \"scrubbed_cloud_token_inversion_pct\": {:.2},\n    \"authorized_inner_product_max_error\": {:.3e},\n    \"covert_null_energy_reduction_pct\": {:.4}\n  }}\n}}\n",
        ms,
        ok,
        bus.total_candidate_thoughts,
        bus.committed_sheafified_memories,
        bus.rejected_unverified_rumors,
        bus.mera_bulk_ir_ratio_x,
        bus.mera_detail_scalars_stored,
        bus.mera_total_coefficients_stored,
        bus.mera_storage_compression_x,
        bus.max_holographic_recall_error,
        bus.max_so3_gauge_rotation_drift,
        bus.associative_bulk_top1_recall_pct,
        priv_rep.fixture_scope,
        priv_rep.vocab_size,
        priv_rep.latent_dim,
        priv_rep.raw_cloud_token_inversion_pct,
        priv_rep.scrubbed_cloud_token_inversion_pct,
        priv_rep.authorized_inner_product_max_error,
        priv_rep.covert_null_energy_reduction_pct
    );

    let _ = fs::create_dir_all(out_dir);
    fs::write(Path::new(out_dir).join("ucb_telemetry.json"), &json).expect("write ucb_telemetry.json");
    print!("{json}");
    if !ok {
        std::process::exit(2);
    }
}
