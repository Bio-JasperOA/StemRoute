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
}
