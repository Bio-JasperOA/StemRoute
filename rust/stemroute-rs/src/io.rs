//! Atomic file I/O and validated CSV readers/writers.

use crate::linalg::Matrix;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Write};
use std::path::Path;

pub fn atomic_write_string(path: &Path, content: &str) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("Failed creating dir {}: {}", parent.display(), e))?;
    }
    let tmp = path.with_extension(format!(
        "{}.tmp.{}",
        path.extension().and_then(|s| s.to_str()).unwrap_or("out"),
        std::process::id()
    ));
    {
        let mut fh = File::create(&tmp).map_err(|e| format!("Failed creating {}: {}", tmp.display(), e))?;
        fh.write_all(content.as_bytes())
            .map_err(|e| format!("Failed writing {}: {}", tmp.display(), e))?;
        fh.sync_all().map_err(|e| format!("Failed fsync {}: {}", tmp.display(), e))?;
    }
    fs::rename(&tmp, path).map_err(|e| format!("Failed renaming {} -> {}: {}", tmp.display(), path.display(), e))
}

/// Read a numeric CSV matrix (auto-skips header if first row contains non-numeric tokens).
pub fn read_csv_matrix(path: &Path) -> Result<Matrix, String> {
    let fh = File::open(path).map_err(|e| format!("Cannot open {}: {}", path.display(), e))?;
    let reader = BufReader::new(fh);
    let mut rows: Vec<Vec<f64>> = Vec::new();
    let mut expected_cols: Option<usize> = None;

    for (line_idx, line_res) in reader.lines().enumerate() {
        let line = line_res.map_err(|e| format!("Read error in {}: {}", path.display(), e))?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let parsed: Result<Vec<f64>, _> = trimmed.split(',').map(|s| s.trim().parse::<f64>()).collect();
        match parsed {
            Ok(vals) => {
                if let Some(c) = expected_cols {
                    if vals.len() != c {
                        return Err(format!(
                            "Inconsistent column count at {}:{} (expected {}, got {})",
                            path.display(),
                            line_idx + 1,
                            c,
                            vals.len()
                        ));
                    }
                } else {
                    expected_cols = Some(vals.len());
                }
                rows.push(vals);
            }
            Err(_) if rows.is_empty() => continue, // Skip CSV header line
            Err(e) => {
                return Err(format!(
                    "Invalid float at {}:{} ({})",
                    path.display(),
                    line_idx + 1,
                    e
                ))
            }
        }
    }

    let r = rows.len();
    let c = expected_cols.ok_or_else(|| format!("Empty numeric CSV: {}", path.display()))?;
    let mut flat = Vec::with_capacity(r * c);
    for row in rows {
        flat.extend_from_slice(&row);
    }
    Matrix::from_vec(r, c, flat)
}

pub fn write_csv_matrix(path: &Path, mat: &Matrix, header: Option<&[String]>) -> Result<(), String> {
    let mut buf = String::with_capacity(mat.rows * mat.cols * 10);
    if let Some(hdr) = header {
        buf.push_str(&hdr.join(","));
        buf.push('\n');
    }
    for r in 0..mat.rows {
        let row = mat.row(r);
        for (c, &v) in row.iter().enumerate() {
            if c > 0 {
                buf.push(',');
            }
            buf.push_str(&format!("{:.6}", v));
        }
        buf.push('\n');
    }
    atomic_write_string(path, &buf)
}
