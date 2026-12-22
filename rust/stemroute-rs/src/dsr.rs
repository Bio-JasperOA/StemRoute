//! Dual-Subspace Conservation Routing (DSR-OGD) and Spectral Wiener-Precision Calibration (SWPC).

use crate::linalg::{dot, l2_norm, project_orthogonal, project_shared_weighted, Matrix};

#[derive(Clone, Debug)]
pub struct SwpcParams {
    pub a0: f64,
    pub a1: f64,
    pub tau: f64,
    pub hub_damp: f64,
    pub vcyc_start: usize,
    pub vcyc_end: usize,
}

impl Default for SwpcParams {
    fn default() -> Self {
        Self {
            a0: 1.0,
            a1: 0.12,
            tau: 0.18,
            hub_damp: 0.0,
            vcyc_start: 2,
            vcyc_end: 6,
        }
    }
}

/// Smooth monotonic SWPC gain curve `gamma(k)` with protected `V_cyc` modes.
pub fn compute_swpc_gain(s_norm: &[f64], params: &SwpcParams) -> Vec<f64> {
    let r = s_norm.len();
    if r == 0 {
        return Vec::new();
    }
    let a1 = params.a1.max(0.03);
    let mut raw: Vec<f64> = s_norm
        .iter()
        .map(|&s| (s.max(0.0) + a1).powf(-params.tau))
        .collect();
    let anchor = raw[8.min(r - 1)].max(1e-8);
    for (k, v) in raw.iter_mut().enumerate() {
        *v = params.a0 * (*v / anchor);
        if k < 4 && (k < params.vcyc_start || k >= params.vcyc_end) {
            *v *= 1.0 - 0.14 * params.hub_damp.tanh();
        }
        // Strictly protect unsupervised cell-cycle eigenmodes V_cyc
        if k >= params.vcyc_start && k < params.vcyc_end {
            *v = 1.0;
        }
    }
    raw
}

#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct RoutedPrediction {
    pub delta_full: Vec<f64>,
    pub y_shared: Vec<f64>,
    pub y_orth: Vec<f64>,
    pub orthogonality_residual: f64,
    pub shared_energy_frac: f64,
    pub orth_energy_frac: f64,
    pub l2_norm: f64,
}

/// Route a single target through `S (+) S^perp` with per-gene conservation gate `lambda`
/// and SWPC spectral gain `gamma`.
pub fn route_single_target(
    y_cons: &[f64],
    y_nat: &[f64],
    y_null_raw: &[f64],
    lambda: &[f64],
    bias: &[f64],
    vt: &Matrix,
    gamma: &[f64],
) -> Result<RoutedPrediction, String> {
    let g = vt.cols;
    if y_cons.len() != g || y_nat.len() != g || y_null_raw.len() != g || lambda.len() != g || bias.len() != g {
        return Err(format!("Gene dimension mismatch in route_single_target (expected G={})", g));
    }

    let mut y_mix = vec![0.0; g];
    for j in 0..g {
        let lam = lambda[j].clamp(0.0, 1.0);
        y_mix[j] = lam * y_cons[j] + (1.0 - lam) * y_nat[j];
    }

    let y_shared = project_shared_weighted(&y_mix, vt, gamma);
    let y_orth = project_orthogonal(y_null_raw, vt);
    let orth_res = dot(&y_shared, &y_orth).abs();

    let e_s = dot(&y_shared, &y_shared);
    let e_p = dot(&y_orth, &y_orth);
    let e_tot = (e_s + e_p).max(1e-12);

    let mut delta_full = vec![0.0; g];
    for j in 0..g {
        delta_full[j] = bias[j] + y_shared[j] + y_orth[j];
    }
    let norm = l2_norm(&delta_full);

    Ok(RoutedPrediction {
        delta_full,
        y_shared,
        y_orth,
        orthogonality_residual: orth_res,
        shared_energy_frac: e_s / e_tot,
        orth_energy_frac: e_p / e_tot,
        l2_norm: norm,
    })
}

#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct BasalDecoupledPrediction {
    pub delta_full: Vec<f64>,
    pub y_basal: Vec<f64>,
    pub y_hub: Vec<f64>,
    pub y_prog: Vec<f64>,
    pub y_null: Vec<f64>,
    pub max_orthogonality_residual: f64,
    pub basal_coeff: f64,
    pub l2_norm: f64,
}

/// Route a single target through the 4-way mutually orthogonal decomposition
/// `u_b (+) S_hub (+) S_prog (+) S_perp` with negative basal-shrinkage decoupling.
///
/// Requires `vt_orth` rows to be orthonormal and orthogonal to `u_b`.
#[allow(clippy::too_many_arguments)]
pub fn route_single_target_basal_decoupled(
    y_cons: &[f64],
    y_nat: &[f64],
    y_null_raw: &[f64],
    lambda: &[f64],
    bias: &[f64],
    vt_orth: &Matrix,
    gamma: &[f64],
    r_hub: usize,
    b_neg_gain: f64,
) -> Result<BasalDecoupledPrediction, String> {
    let g = vt_orth.cols;
    if y_cons.len() != g || y_nat.len() != g || y_null_raw.len() != g || lambda.len() != g || bias.len() != g {
        return Err(format!("Gene dimension mismatch in route_single_target_basal_decoupled (expected G={})", g));
    }
    if gamma.len() != vt_orth.rows {
        return Err(format!("SWPC gain length mismatch ({} != {})", gamma.len(), vt_orth.rows));
    }

    let b_norm = l2_norm(bias);
    let u_b: Vec<f64> = if b_norm > 1e-12 {
        bias.iter().map(|&v| v / b_norm).collect()
    } else {
        let mut u = vec![0.0; g];
        if g > 0 {
            u[0] = 1.0;
        }
        u
    };

    let mut y_mix = vec![0.0; g];
    for j in 0..g {
        let lam = lambda[j].clamp(0.0, 1.0);
        y_mix[j] = lam * y_cons[j] + (1.0 - lam) * y_nat[j];
    }

    // 1. Basal axis u_b with negative-shrinkage decoupling
    let cb = dot(&y_mix, &u_b);
    let cb_cal = if cb < 0.0 { b_neg_gain.clamp(0.0, 1.05) * cb } else { cb };
    let y_basal: Vec<f64> = u_b.iter().map(|&u| cb_cal * u).collect();

    // Orthogonalize y_mix against u_b before spectral projection
    let y_orth_b: Vec<f64> = (0..g).map(|j| y_mix[j] - cb * u_b[j]).collect();

    // 2 & 3. Split spectral modes into S_hub (0..rh) and S_prog (rh..R)
    let rh = r_hub.min(vt_orth.rows);
    let mut y_hub = vec![0.0; g];
    let mut y_prog = vec![0.0; g];
    let mut y_mix_spec = vec![0.0; g];
    for k in 0..vt_orth.rows {
        let row = vt_orth.row(k);
        let c_k = dot(&y_orth_b, row);
        let scaled = c_k * gamma[k];
        for j in 0..g {
            y_mix_spec[j] += c_k * row[j];
            if k < rh {
                y_hub[j] += scaled * row[j];
            } else {
                y_prog[j] += scaled * row[j];
            }
        }
    }

    // 4. Full-rank orthogonal nullspace S_perp (strictly orthogonal to u_b and span(vt_orth))
    let y_mix_null: Vec<f64> = (0..g).map(|j| y_orth_b[j] - y_mix_spec[j]).collect();
    let c_nb = dot(y_null_raw, &u_b);
    let y_nr_b: Vec<f64> = (0..g).map(|j| y_null_raw[j] - c_nb * u_b[j]).collect();
    let y_nr_orth = project_orthogonal(&y_nr_b, vt_orth);
    let y_null: Vec<f64> = (0..g).map(|j| y_mix_null[j] + y_nr_orth[j]).collect();

    // Verify pairwise mutual orthogonality across all 6 pairs
    let pairs = [
        dot(&y_basal, &y_hub).abs(),
        dot(&y_basal, &y_prog).abs(),
        dot(&y_basal, &y_null).abs(),
        dot(&y_hub, &y_prog).abs(),
        dot(&y_hub, &y_null).abs(),
        dot(&y_prog, &y_null).abs(),
    ];
    let max_orth = pairs.into_iter().fold(0.0_f64, f64::max);

    let mut delta_full = vec![0.0; g];
    for j in 0..g {
        delta_full[j] = bias[j] + y_basal[j] + y_hub[j] + y_prog[j] + y_null[j];
    }
    let norm = l2_norm(&delta_full);

    Ok(BasalDecoupledPrediction {
        delta_full,
        y_basal,
        y_hub,
        y_prog,
        y_null,
        max_orthogonality_residual: max_orth,
        basal_coeff: cb_cal,
        l2_norm: norm,
    })
}

/// Return top-K upregulated and top-K downregulated `(gene_idx, value)` pairs.
pub fn top_k_genes(delta: &[f64], k: usize) -> (Vec<(usize, f64)>, Vec<(usize, f64)>) {
    let k_eff = k.min(delta.len());
    let mut idx: Vec<usize> = (0..delta.len()).collect();
    idx.sort_by(|&a, &b| delta[b].partial_cmp(&delta[a]).unwrap_or(std::cmp::Ordering::Equal));
    let up = idx[..k_eff].iter().map(|&i| (i, delta[i])).collect();
    let dn = idx[delta.len() - k_eff..]
        .iter()
        .rev()
        .map(|&i| (i, delta[i]))
        .collect();
    (up, dn)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::{orthonormalize_rows, Rng64};

    #[test]
    fn test_dual_subspace_routing_orthogonality_and_vcyc_protection() {
        let mut rng = Rng64::new(7);
        let (r, g) = (12, 96);
        let raw = Matrix::from_vec(r, g, (0..r * g).map(|_| rng.normal()).collect()).unwrap();
        let vt = orthonormalize_rows(&raw).unwrap();
        let s_norm: Vec<f64> = (0..r).map(|k| (-0.2 * k as f64).exp()).collect();
        let gamma = compute_swpc_gain(&s_norm, &SwpcParams::default());
        assert!((gamma[2] - 1.0).abs() < 1e-12);
        assert!((gamma[5] - 1.0).abs() < 1e-12);

        let y_cons: Vec<f64> = (0..g).map(|_| rng.normal() * 0.1).collect();
        let y_nat: Vec<f64> = (0..g).map(|_| rng.normal() * 0.1).collect();
        let y_null: Vec<f64> = (0..g).map(|_| rng.normal() * 0.05).collect();
        let lam: Vec<f64> = (0..g).map(|j| 0.1 + 0.8 * (j as f64 / g as f64)).collect();
        let bias = vec![0.0; g];

        let out = route_single_target(&y_cons, &y_nat, &y_null, &lam, &bias, &vt, &gamma).unwrap();
        assert!(out.orthogonality_residual < 1e-11);
        assert!((out.shared_energy_frac + out.orth_energy_frac - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_basal_decoupled_triband_4way_orthogonality() {
        let mut rng = Rng64::new(19);
        let (r, g) = (12, 96);
        let bias: Vec<f64> = (0..g).map(|_| rng.normal() * 0.05).collect();
        let b_norm = l2_norm(&bias);
        let u_b: Vec<f64> = bias.iter().map(|&v| v / b_norm).collect();

        // Build basis rows strictly orthogonal to u_b, then orthonormalize
        let mut raw_data = vec![0.0; r * g];
        for k in 0..r {
            let mut row: Vec<f64> = (0..g).map(|_| rng.normal()).collect();
            let proj = dot(&row, &u_b);
            for j in 0..g {
                row[j] -= proj * u_b[j];
                raw_data[k * g + j] = row[j];
            }
        }
        let raw = Matrix::from_vec(r, g, raw_data).unwrap();
        let vt_orth = orthonormalize_rows(&raw).unwrap();
        let s_norm: Vec<f64> = (0..r).map(|k| (-0.2 * k as f64).exp()).collect();
        let gamma = compute_swpc_gain(&s_norm, &SwpcParams::default());

        let y_cons: Vec<f64> = (0..g).map(|_| rng.normal() * 0.1).collect();
        let y_nat: Vec<f64> = (0..g).map(|_| rng.normal() * 0.1).collect();
        let y_null: Vec<f64> = (0..g).map(|_| rng.normal() * 0.05).collect();
        let lam: Vec<f64> = (0..g).map(|j| 0.15 + 0.7 * (j as f64 / g as f64)).collect();

        let out = route_single_target_basal_decoupled(
            &y_cons, &y_nat, &y_null, &lam, &bias, &vt_orth, &gamma, 4, 0.72,
        ).unwrap();
        assert!(
            out.max_orthogonality_residual < 1e-11,
            "4-way orthogonality residual too large: {}",
            out.max_orthogonality_residual
        );
    }
}
