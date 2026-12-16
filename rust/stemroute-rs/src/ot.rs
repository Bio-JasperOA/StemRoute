//! Numerically stable Log-Domain Entropic Sinkhorn Optimal Transport & Heun ODE Integrator.

use crate::linalg::Matrix;

#[inline]
fn logsumexp(xs: &[f64]) -> f64 {
    let m = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !m.is_finite() {
        return m;
    }
    let s: f64 = xs.iter().map(|&x| (x - m).exp()).sum();
    m + s.ln()
}

/// Pairwise squared Euclidean distance matrix `C[i, j] = ||z0[i] - z1[j]||^2`.
pub fn squared_cdist(z0: &Matrix, z1: &Matrix) -> Result<Matrix, String> {
    if z0.cols != z1.cols {
        return Err(format!("Dimension mismatch in squared_cdist: {} vs {}", z0.cols, z1.cols));
    }
    let mut out = Matrix::zeros(z0.rows, z1.rows);
    for i in 0..z0.rows {
        let a = z0.row(i);
        for j in 0..z1.rows {
            let b = z1.row(j);
            let d2: f64 = a.iter().zip(b.iter()).map(|(x, y)| (x - y) * (x - y)).sum();
            out.set(i, j, d2);
        }
    }
    Ok(out)
}

/// Compute entropic Sinkhorn coupling matrix `P` in log-domain (immune to underflow).
pub fn sinkhorn_plan(z0: &Matrix, z1: &Matrix, eps: f64, n_iters: usize) -> Result<Matrix, String> {
    if eps <= 0.0 || !eps.is_finite() {
        return Err(format!("Sinkhorn eps must be positive finite, got {}", eps));
    }
    let c_mat = squared_cdist(z0, z1)?;
    let (n, m) = (z0.rows, z1.rows);

    let mut vals = c_mat.data.clone();
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let scale = vals[vals.len() / 2].max(1e-6);

    let mut k_log = Matrix::zeros(n, m);
    for i in 0..n * m {
        k_log.data[i] = -c_mat.data[i] / (eps * scale);
    }

    let log_a = -(n as f64).ln();
    let log_b = -(m as f64).ln();
    let mut u = vec![0.0; n];
    let mut v = vec![0.0; m];
    let mut row_buf = vec![0.0; m];
    let mut col_buf = vec![0.0; n];

    for _ in 0..n_iters {
        for i in 0..n {
            let k_row = k_log.row(i);
            for j in 0..m {
                row_buf[j] = k_row[j] + v[j];
            }
            u[i] = log_a - logsumexp(&row_buf);
        }
        for j in 0..m {
            for i in 0..n {
                col_buf[i] = k_log.get(i, j) + u[i];
            }
            v[j] = log_b - logsumexp(&col_buf);
        }
    }

    let mut plan = Matrix::zeros(n, m);
    for i in 0..n {
        for j in 0..m {
            plan.set(i, j, (k_log.get(i, j) + u[i] + v[j]).exp());
        }
    }
    Ok(plan)
}

/// Barycentric Sinkhorn OT map transporting `z0` onto `z1` using coupling `P`.
pub fn sinkhorn_barycentric_map(z0: &Matrix, z1: &Matrix, eps: f64, n_iters: usize) -> Result<Matrix, String> {
    let p = sinkhorn_plan(z0, z1, eps, n_iters)?;
    let (n, m, d) = (z0.rows, z1.rows, z1.cols);
    let mut mapped = Matrix::zeros(n, d);
    for i in 0..n {
        let p_row = p.row(i);
        let row_sum: f64 = p_row.iter().sum::<f64>().max(1e-12);
        for j in 0..m {
            let w = p_row[j] / row_sum;
            let tgt = z1.row(j);
            for c in 0..d {
                let cur = mapped.get(i, c);
                mapped.set(i, c, cur + w * tgt[c]);
            }
        }
    }
    Ok(mapped)
}

/// 2nd-order Heun ODE integrator transporting control cells `z0` along a mean-anchored
/// + zero-mean dispersion-preserving velocity field.
pub fn integrate_ot_flow(z0: &Matrix, delta_pca: &[f64], scale_gain: f64, n_steps: usize) -> Result<Matrix, String> {
    if z0.cols != delta_pca.len() {
        return Err(format!("PCA dim mismatch: z0 has {}, delta has {}", z0.cols, delta_pca.len()));
    }
    let steps = n_steps.max(1);
    let dt = 1.0 / (steps as f64);
    let (n, d) = (z0.rows, z0.cols);
    let mut z = z0.clone();

    let eval_v = |cur: &Matrix| -> Matrix {
        let mut mean = vec![0.0; d];
        for i in 0..n {
            for c in 0..d {
                mean[c] += cur.get(i, c);
            }
        }
        for c in 0..d {
            mean[c] /= n as f64;
        }
        let mut vel = Matrix::zeros(n, d);
        for i in 0..n {
            for c in 0..d {
                let centered = cur.get(i, c) - mean[c];
                vel.set(i, c, delta_pca[c] + scale_gain * centered);
            }
        }
        vel
    };

    for _ in 0..steps {
        let v0 = eval_v(&z);
        let mut z_eu = z.clone();
        for idx in 0..n * d {
            z_eu.data[idx] += dt * v0.data[idx];
        }
        let v1 = eval_v(&z_eu);
        for idx in 0..n * d {
            z.data[idx] += 0.5 * dt * (v0.data[idx] + v1.data[idx]);
        }
    }
    Ok(z)
}

/// Exact two-sample Energy Distance `E(X, Y) = 2 E||X-Y|| - E||X-X'|| - E||Y-Y'||`.
pub fn energy_distance(x: &Matrix, y: &Matrix) -> Result<f64, String> {
    let mean_dist = |a: &Matrix, b: &Matrix| -> Result<f64, String> {
        let c = squared_cdist(a, b)?;
        let sum: f64 = c.data.iter().map(|&d2| d2.max(0.0).sqrt()).sum();
        Ok(sum / ((a.rows * b.rows) as f64).max(1.0))
    };
    let d_xy = mean_dist(x, y)?;
    let d_xx = mean_dist(x, x)?;
    let d_yy = mean_dist(y, y)?;
    Ok((2.0 * d_xy - d_xx - d_yy).max(0.0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::Rng64;

    #[test]
    fn test_sinkhorn_doubly_stochastic_and_energy_distance() {
        let mut rng = Rng64::new(99);
        let (n, d) = (32, 8);
        let z0 = Matrix::from_vec(n, d, (0..n * d).map(|_| rng.normal()).collect()).unwrap();
        let mut z1 = z0.clone();
        for i in 0..n {
            z1.set(i, 0, z1.get(i, 0) + 1.5);
        }
        let p = sinkhorn_plan(&z0, &z1, 0.25, 30).unwrap();
        let target_marg = 1.0 / (n as f64);
        for i in 0..n {
            let rsum: f64 = p.row(i).iter().sum();
            assert!((rsum - target_marg).abs() < 1e-4);
        }
        let mapped = sinkhorn_barycentric_map(&z0, &z1, 0.05, 40).unwrap();
        let ed_before = energy_distance(&z0, &z1).unwrap();
        let ed_after = energy_distance(&mapped, &z1).unwrap();
        assert!(ed_after < ed_before * 0.25, "ed_before={}, ed_after={}", ed_before, ed_after);
    }
}
