//! StemRoute-RS: High-Performance Native Rust CLI for Dual-Subspace Routing & Sinkhorn OT.

mod dsr;
mod io;
mod linalg;
mod ot;

use dsr::{compute_swpc_gain, route_single_target, top_k_genes, SwpcParams};
use io::{atomic_write_string, read_csv_matrix, write_csv_matrix};
use linalg::{orthonormalize_rows, Matrix, Rng64};
use ot::{energy_distance, integrate_ot_flow, sinkhorn_barycentric_map};
use std::env;
use std::path::{Path, PathBuf};
use std::process;
use std::time::Instant;

const VERSION: &str = env!("CARGO_PKG_VERSION");

fn print_help() {
    println!(
        "stemroute-rs {} — Native Rust engine for StemRoute Dual-Subspace Routing & Sinkhorn OT

USAGE:
    stemroute-rs <COMMAND> [OPTIONS]

COMMANDS:
    demo        Run self-contained end-to-end DSR + SWPC + Sinkhorn OT demo with QC metrics
    route       Route batch perturbation matrices from CSV inputs through S (+) S^perp
    sinkhorn    Solve log-domain entropic Sinkhorn OT between control & perturbed CSV clouds
    benchmark   Run native latency & orthogonality throughput benchmark
    --version   Print version
    --help      Print help",
        VERSION
    );
}

fn get_arg(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn get_usize(args: &[String], flag: &str, default: usize) -> usize {
    get_arg(args, flag)
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(default)
}

fn get_f64(args: &[String], flag: &str, default: f64) -> f64 {
    get_arg(args, flag)
        .and_then(|v| v.parse::<f64>().ok())
        .unwrap_or(default)
}

fn cmd_demo(args: &[String]) -> Result<(), String> {
    let t0 = Instant::now();
    let workdir = PathBuf::from(get_arg(args, "--workdir").unwrap_or_else(|| "stemroute_rs_work".into()));
    let project = get_arg(args, "--project-name").unwrap_or_else(|| "demo_run".into());
    let n_targets = get_usize(args, "--targets", 16);
    let n_genes = get_usize(args, "--genes", 256);
    let rank = get_usize(args, "--rank", 32).min(n_genes - 1);
    let n_cells = get_usize(args, "--cells", 128);
    let top_k = get_usize(args, "--top-k", 8);

    let proj_dir = workdir.join(&project);
    let mut rng = Rng64::new(42);

    let raw_basis = Matrix::from_vec(rank, n_genes, (0..rank * n_genes).map(|_| rng.normal()).collect())?;
    let vt = orthonormalize_rows(&raw_basis)?;
    let s_norm: Vec<f64> = (0..vt.rows).map(|k| (-0.08 * k as f64).exp()).collect();
    let gamma = compute_swpc_gain(&s_norm, &SwpcParams::default());
    let lam: Vec<f64> = (0..n_genes).map(|j| 0.15 + 0.75 * (j as f64 / n_genes as f64)).collect();
    let bias = vec![0.0; n_genes];

    let mut max_orth_err = 0.0_f64;
    let mut csv_lines = vec![
        "target,l2_norm,shared_energy_frac,orth_energy_frac,orthogonality_residual,top_upregulated,top_downregulated"
            .to_string(),
    ];
    let mut pred_mat = Matrix::zeros(n_targets, n_genes);

    for t in 0..n_targets {
        let y_cons: Vec<f64> = (0..n_genes).map(|_| rng.normal() * 0.06).collect();
        let y_nat: Vec<f64> = (0..n_genes).map(|_| rng.normal() * 0.06).collect();
        let y_null: Vec<f64> = (0..n_genes).map(|_| rng.normal() * 0.03).collect();
        let routed = route_single_target(&y_cons, &y_nat, &y_null, &lam, &bias, &vt, &gamma)?;
        max_orth_err = max_orth_err.max(routed.orthogonality_residual);
        for g in 0..n_genes {
            pred_mat.set(t, g, routed.delta_full[g]);
        }
        let (up, dn) = top_k_genes(&routed.delta_full, top_k);
        let up_s = up
            .iter()
            .map(|(i, v)| format!("GENE_{:04}:{:+.4}", i, v))
            .collect::<Vec<_>>()
            .join(";");
        let dn_s = dn
            .iter()
            .map(|(i, v)| format!("GENE_{:04}:{:+.4}", i, v))
            .collect::<Vec<_>>()
            .join(";");
        csv_lines.push(format!(
            "TARGET_{:03},{:.6},{:.4},{:.4},{:.3e},\"{}\",\"{}\"",
            t, routed.l2_norm, routed.shared_energy_frac, routed.orth_energy_frac, routed.orthogonality_residual, up_s, dn_s
        ));
    }

    // Single-cell Sinkhorn OT + Heun ODE demonstration
    let sc_dim = 16;
    let z0 = Matrix::from_vec(n_cells, sc_dim, (0..n_cells * sc_dim).map(|_| rng.normal() * 0.6).collect())?;
    let delta_pca: Vec<f64> = (0..sc_dim).map(|c| if c == 0 { 0.8 } else { rng.normal() * 0.15 }).collect();
    let z_ode = integrate_ot_flow(&z0, &delta_pca, 0.08, 8)?;
    let z_ot = sinkhorn_barycentric_map(&z0, &z_ode, 0.04, 40)?;
    let ed_before = energy_distance(&z0, &z_ode)?;
    let ed_after = energy_distance(&z_ot, &z_ode)?;

    let summary_csv = proj_dir.join("top_predicted_responses.csv");
    let pred_csv = proj_dir.join("predicted_shifts.csv");
    let cells_csv = proj_dir.join("transported_cells.csv");
    let qc_json = proj_dir.join("qc_metrics.json");

    atomic_write_string(&summary_csv, &(csv_lines.join("\n") + "\n"))?;
    write_csv_matrix(&pred_csv, &pred_mat, None)?;
    write_csv_matrix(&cells_csv, &z_ode, None)?;

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let qc = format!(
        "{{\n  \"engine\": \"stemroute-rs\",\n  \"version\": \"{}\",\n  \"project\": \"{}\",\n  \"n_targets\": {},\n  \"n_genes\": {},\n  \"basis_rank\": {},\n  \"n_cells\": {},\n  \"max_orthogonality_residual\": {:.3e},\n  \"ot_energy_dist_before\": {:.6},\n  \"ot_energy_dist_after_sinkhorn\": {:.6},\n  \"elapsed_ms\": {:.3}\n}}\n",
        VERSION, project, n_targets, n_genes, vt.rows, n_cells, max_orth_err, ed_before, ed_after, elapsed_ms
    );
    atomic_write_string(&qc_json, &qc)?;
    print!("{}", qc);
    Ok(())
}

fn cmd_route(args: &[String]) -> Result<(), String> {
    let t0 = Instant::now();
    let req = |flag: &str| -> Result<PathBuf, String> {
        get_arg(args, flag)
            .map(PathBuf::from)
            .ok_or_else(|| format!("Missing required argument {}", flag))
    };
    let vt_raw = read_csv_matrix(&req("--basis")?)?;
    let vt = orthonormalize_rows(&vt_raw)?;
    let cons = read_csv_matrix(&req("--cons")?)?;
    let nat = read_csv_matrix(&req("--nat")?)?;
    let null = read_csv_matrix(&req("--null")?)?;
    let lam_m = read_csv_matrix(&req("--lambda")?)?;
    let bias_m = read_csv_matrix(&req("--bias")?)?;
    let out_dir = req("--out")?;
    let top_k = get_usize(args, "--top-k", 10);

    if cons.rows != nat.rows || cons.rows != null.rows {
        return Err("Target row count mismatch across --cons, --nat, and --null.".into());
    }
    let s_norm: Vec<f64> = (0..vt.rows).map(|k| (-0.08 * k as f64).exp()).collect();
    let gamma = compute_swpc_gain(&s_norm, &SwpcParams::default());

    let mut pred_mat = Matrix::zeros(cons.rows, cons.cols);
    let mut max_orth = 0.0_f64;
    let mut csv_lines = vec!["target_idx,l2_norm,shared_energy_frac,orth_energy_frac,top_up,top_down".to_string()];

    for i in 0..cons.rows {
        let r = route_single_target(
            cons.row(i),
            nat.row(i),
            null.row(i),
            &lam_m.data,
            &bias_m.data,
            &vt,
            &gamma,
        )?;
        max_orth = max_orth.max(r.orthogonality_residual);
        for g in 0..cons.cols {
            pred_mat.set(i, g, r.delta_full[g]);
        }
        let (up, dn) = top_k_genes(&r.delta_full, top_k);
        let up_s = up.iter().map(|(g, v)| format!("G{}:{:+.4}", g, v)).collect::<Vec<_>>().join(";");
        let dn_s = dn.iter().map(|(g, v)| format!("G{}:{:+.4}", g, v)).collect::<Vec<_>>().join(";");
        csv_lines.push(format!(
            "{},{:.6},{:.4},{:.4},\"{}\",\"{}\"",
            i, r.l2_norm, r.shared_energy_frac, r.orth_energy_frac, up_s, dn_s
        ));
    }

    write_csv_matrix(&out_dir.join("predicted_shifts.csv"), &pred_mat, None)?;
    atomic_write_string(&out_dir.join("top_predicted_responses.csv"), &(csv_lines.join("\n") + "\n"))?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let qc = format!(
        "{{\n  \"n_targets\": {},\n  \"n_genes\": {},\n  \"basis_rank\": {},\n  \"max_orthogonality_residual\": {:.3e},\n  \"elapsed_ms\": {:.3}\n}}\n",
        cons.rows, cons.cols, vt.rows, max_orth, elapsed_ms
    );
    atomic_write_string(&out_dir.join("qc_metrics.json"), &qc)?;
    print!("{}", qc);
    Ok(())
}

fn cmd_sinkhorn(args: &[String]) -> Result<(), String> {
    let t0 = Instant::now();
    let src = get_arg(args, "--source").ok_or("Missing --source")?;
    let tgt = get_arg(args, "--target").ok_or("Missing --target")?;
    let out = PathBuf::from(get_arg(args, "--out").ok_or("Missing --out")?);
    let eps = get_f64(args, "--eps", 0.25);
    let iters = get_usize(args, "--iters", 25);

    let z0 = read_csv_matrix(Path::new(&src))?;
    let z1 = read_csv_matrix(Path::new(&tgt))?;
    let mapped = sinkhorn_barycentric_map(&z0, &z1, eps, iters)?;
    let ed_before = energy_distance(&z0, &z1)?;
    let ed_after = energy_distance(&mapped, &z1)?;

    write_csv_matrix(&out.join("transported_cells.csv"), &mapped, None)?;
    let qc = format!(
        "{{\n  \"n_source\": {},\n  \"n_target\": {},\n  \"dim\": {},\n  \"eps\": {},\n  \"iters\": {},\n  \"energy_distance_before\": {:.6},\n  \"energy_distance_after\": {:.6},\n  \"elapsed_ms\": {:.3}\n}}\n",
        z0.rows, z1.rows, z0.cols, eps, iters, ed_before, ed_after, t0.elapsed().as_secs_f64() * 1000.0
    );
    atomic_write_string(&out.join("sinkhorn_qc.json"), &qc)?;
    print!("{}", qc);
    Ok(())
}

fn cmd_benchmark(args: &[String]) -> Result<(), String> {
    let n_targets = get_usize(args, "--targets", 100);
    let n_genes = get_usize(args, "--genes", 2500);
    let rank = get_usize(args, "--rank", 128);
    let mut rng = Rng64::new(123);

    let raw = Matrix::from_vec(rank, n_genes, (0..rank * n_genes).map(|_| rng.normal()).collect())?;
    let vt = orthonormalize_rows(&raw)?;
    let s_norm: Vec<f64> = (0..rank).map(|k| (-0.05 * k as f64).exp()).collect();
    let gamma = compute_swpc_gain(&s_norm, &SwpcParams::default());
    let lam = vec![0.6; n_genes];
    let bias = vec![0.0; n_genes];
    let y_cons: Vec<f64> = (0..n_genes).map(|_| rng.normal() * 0.05).collect();
    let y_nat: Vec<f64> = (0..n_genes).map(|_| rng.normal() * 0.05).collect();
    let y_null: Vec<f64> = (0..n_genes).map(|_| rng.normal() * 0.02).collect();

    let t0 = Instant::now();
    let mut max_orth = 0.0_f64;
    for _ in 0..n_targets {
        let out = route_single_target(&y_cons, &y_nat, &y_null, &lam, &bias, &vt, &gamma)?;
        max_orth = max_orth.max(out.orthogonality_residual);
    }
    let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "{{\n  \"engine\": \"stemroute-rs\",\n  \"n_targets\": {},\n  \"n_genes\": {},\n  \"rank\": {},\n  \"total_ms\": {:.3},\n  \"ms_per_target\": {:.4},\n  \"targets_per_sec\": {:.1},\n  \"max_orthogonality_residual\": {:.3e}\n}}",
        n_targets,
        n_genes,
        rank,
        total_ms,
        total_ms / (n_targets as f64),
        (n_targets as f64) / (total_ms / 1000.0).max(1e-9),
        max_orth
    );
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 || args[1] == "--help" || args[1] == "-h" {
        print_help();
        return;
    }
    if args[1] == "--version" || args[1] == "-V" {
        println!("stemroute-rs {}", VERSION);
        return;
    }

    let res = match args[1].as_str() {
        "demo" => cmd_demo(&args[2..]),
        "route" => cmd_route(&args[2..]),
        "sinkhorn" => cmd_sinkhorn(&args[2..]),
        "benchmark" => cmd_benchmark(&args[2..]),
        other => Err(format!("Unknown command '{}'. Run `stemroute-rs --help`.", other)),
    };

    if let Err(err) = res {
        eprintln!("Error: {}", err);
        process::exit(1);
    }
}
