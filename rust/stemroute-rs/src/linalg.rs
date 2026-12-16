//! Core dense linear algebra and exact orthogonal subspace projection operators.

#[derive(Clone, Debug)]
pub struct Matrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f64>,
}

impl Matrix {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }

    pub fn from_vec(rows: usize, cols: usize, data: Vec<f64>) -> Result<Self, String> {
        if data.len() != rows * cols {
            return Err(format!(
                "Matrix size mismatch: expected {}x{}={} elements, got {}",
                rows,
                cols,
                rows * cols,
                data.len()
            ));
        }
        if let Some((i, v)) = data.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(format!("Non-finite value {} at matrix index {}", v, i));
        }
        Ok(Self { rows, cols, data })
    }

    #[inline]
    pub fn get(&self, r: usize, c: usize) -> f64 {
        self.data[r * self.cols + c]
    }

    #[inline]
    pub fn set(&mut self, r: usize, c: usize, val: f64) {
        self.data[r * self.cols + c] = val;
    }

    #[inline]
    pub fn row(&self, r: usize) -> &[f64] {
        let start = r * self.cols;
        &self.data[start..start + self.cols]
    }
}

#[inline]
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

#[inline]
pub fn l2_norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

/// Deterministic XorShift64* PRNG for zero-dependency reproducible demos/benchmarks.
pub struct Rng64 {
    state: u64,
}

impl Rng64 {
    pub fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed },
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    #[inline]
    pub fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Standard Gaussian via Box-Muller transform.
    pub fn normal(&mut self) -> f64 {
        let u1 = self.uniform().max(1e-12);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

/// Modified Gram-Schmidt row orthonormalization returning `V_S` of shape `(R, G)`.
pub fn orthonormalize_rows(mat: &Matrix) -> Result<Matrix, String> {
    let mut rows: Vec<Vec<f64>> = (0..mat.rows).map(|r| mat.row(r).to_vec()).collect();
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(mat.rows);

    for mut v in rows.drain(..) {
        // Two-pass MGS for near-machine-precision orthogonality
        for _ in 0..2 {
            for q in &basis {
                let proj = dot(&v, q);
                for (vi, qi) in v.iter_mut().zip(q.iter()) {
                    *vi -= proj * qi;
                }
            }
        }
        let nrm = l2_norm(&v);
        if nrm > 1e-10 {
            for vi in &mut v {
                *vi /= nrm;
            }
            basis.push(v);
        }
    }

    if basis.is_empty() {
        return Err("Basis matrix has numerical rank 0.".to_string());
    }
    let r = basis.len();
    let mut out = Vec::with_capacity(r * mat.cols);
    for b in basis {
        out.extend_from_slice(&b);
    }
    Matrix::from_vec(r, mat.cols, out)
}

/// Project vector `x` onto shared subspace `S = span(vt)` with per-mode gains `gamma`.
pub fn project_shared_weighted(x: &[f64], vt: &Matrix, gamma: &[f64]) -> Vec<f64> {
    debug_assert_eq!(x.len(), vt.cols);
    debug_assert_eq!(gamma.len(), vt.rows);
    let mut out = vec![0.0; vt.cols];
    for k in 0..vt.rows {
        let uk = vt.row(k);
        let coeff = gamma[k] * dot(x, uk);
        for (o, &u) in out.iter_mut().zip(uk.iter()) {
            *o += coeff * u;
        }
    }
    out
}

/// Exact orthogonal complement projection `P_{S^perp}(x) = x - V^T (V x)`.
pub fn project_orthogonal(x: &[f64], vt: &Matrix) -> Vec<f64> {
    debug_assert_eq!(x.len(), vt.cols);
    let mut out = x.to_vec();
    for k in 0..vt.rows {
        let uk = vt.row(k);
        let coeff = dot(&out, uk);
        for (o, &u) in out.iter_mut().zip(uk.iter()) {
            *o -= coeff * u;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_exact_pythagorean_orthogonality() {
        let mut rng = Rng64::new(42);
        let (r, g) = (16, 128);
        let raw = Matrix::from_vec(r, g, (0..r * g).map(|_| rng.normal()).collect()).unwrap();
        let vt = orthonormalize_rows(&raw).unwrap();
        assert_eq!(vt.rows, r);
        // Check V V^T == I
        for i in 0..r {
            for j in 0..r {
                let d = dot(vt.row(i), vt.row(j));
                let target = if i == j { 1.0 } else { 0.0 };
                assert!((d - target).abs() < 1e-11);
            }
        }
        let x: Vec<f64> = (0..g).map(|_| rng.normal()).collect();
        let ones = vec![1.0; r];
        let y_s = project_shared_weighted(&x, &vt, &ones);
        let y_p = project_orthogonal(&x, &vt);
        assert!(dot(&y_s, &y_p).abs() < 1e-11);
        let err_recon: f64 = x
            .iter()
            .zip(y_s.iter().zip(y_p.iter()))
            .map(|(&xi, (&si, &pi))| (xi - (si + pi)).abs())
            .fold(0.0, f64::max);
        assert!(err_recon < 1e-11);
    }
}
