//! Quantitative frame inspection metrics for the agent self-critique loop.
//!
//! Computes exposure, dynamic range, contrast, color balance, center-vs-border sharpness (to
//! detect blurred foreground occlusion), quadrant balance, and actionable typed warnings with
//! concrete document knob suggestions.

/// Actionable critique warning emitted by [`analyze_rgb`].
#[derive(Debug, Clone, PartialEq)]
pub struct InspectWarning {
    pub code: &'static str,
    pub message: String,
    pub suggestion: String,
}

/// Quantitative critique report for a single RGB8 frame.
#[derive(Debug, Clone, PartialEq)]
pub struct FrameReport {
    pub width: usize,
    pub height: usize,
    pub mean_luma: f32,
    pub p05_luma: f32,
    pub p50_luma: f32,
    pub p95_luma: f32,
    pub contrast_std: f32,
    pub shadow_clip_pct: f32,
    pub highlight_clip_pct: f32,
    pub mean_saturation: f32,
    pub warmth: f32,
    pub center_sharpness: f32,
    pub border_sharpness: f32,
    pub center_to_border_focus: f32,
    /// Mean luminance of `[top_left, top_right, bottom_left, bottom_right]`.
    pub quadrant_luma: [f32; 4],
    pub lr_balance: f32,
    pub tb_balance: f32,
    pub score: u32,
    pub warnings: Vec<InspectWarning>,
}

/// Analyzes a row-major RGB8 image buffer (`width * height * 3` bytes).
pub fn analyze_rgb(rgb: &[u8], width: usize, height: usize) -> FrameReport {
    let n = width.saturating_mul(height);
    if n == 0 || rgb.len() < n * 3 {
        return FrameReport {
            width,
            height,
            mean_luma: 0.0,
            p05_luma: 0.0,
            p50_luma: 0.0,
            p95_luma: 0.0,
            contrast_std: 0.0,
            shadow_clip_pct: 100.0,
            highlight_clip_pct: 0.0,
            mean_saturation: 0.0,
            warmth: 0.0,
            center_sharpness: 0.0,
            border_sharpness: 0.0,
            center_to_border_focus: 1.0,
            quadrant_luma: [0.0; 4],
            lr_balance: 0.0,
            tb_balance: 0.0,
            score: 0,
            warnings: vec![InspectWarning {
                code: "empty_frame",
                message: "frame has no pixels".to_string(),
                suggestion: "ensure width and height are greater than zero".to_string(),
            }],
        };
    }

    let mut luma = Vec::with_capacity(n);
    let mut sum_l = 0.0_f64;
    let mut sum_sat = 0.0_f64;
    let mut sum_warm = 0.0_f64;
    let mut shadow_clip = 0usize;
    let mut high_clip = 0usize;
    let mut quad_sum = [0.0_f64; 4];
    let mut quad_cnt = [0usize; 4];
    let mut hist = [0usize; 256];

    let mid_x = width / 2;
    let mid_y = height / 2;
    for y in 0..height {
        for x in 0..width {
            let i = (y * width + x) * 3;
            let r = f32::from(rgb[i]) / 255.0;
            let g = f32::from(rgb[i + 1]) / 255.0;
            let b = f32::from(rgb[i + 2]) / 255.0;
            let y_val = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            luma.push(y_val);
            sum_l += f64::from(y_val);
            let max_c = r.max(g).max(b);
            let min_c = r.min(g).min(b);
            if max_c > 1e-4 {
                sum_sat += f64::from((max_c - min_c) / max_c);
            }
            sum_warm += f64::from(r - b);
            if y_val < 0.02 {
                shadow_clip += 1;
            }
            if y_val > 0.98 {
                high_clip += 1;
            }
            let bin = (y_val * 255.0).round().clamp(0.0, 255.0) as usize;
            hist[bin] += 1;
            let q = usize::from(y >= mid_y) * 2 + usize::from(x >= mid_x);
            quad_sum[q] += f64::from(y_val);
            quad_cnt[q] += 1;
        }
    }

    let nf = n as f64;
    let mean_luma = (sum_l / nf) as f32;
    let mut var_sum = 0.0_f64;
    for &lv in &luma {
        let d = f64::from(lv) - sum_l / nf;
        var_sum += d * d;
    }
    let contrast_std = (var_sum / nf).sqrt() as f32;
    let p05_luma = percentile(&hist, n, 0.05);
    let p50_luma = percentile(&hist, n, 0.50);
    let p95_luma = percentile(&hist, n, 0.95);
    let shadow_clip_pct = (shadow_clip as f64 / nf * 100.0) as f32;
    let highlight_clip_pct = (high_clip as f64 / nf * 100.0) as f32;
    let mean_saturation = (sum_sat / nf) as f32;
    let warmth = (sum_warm / nf) as f32;

    let mut quadrant_luma = [0.0_f32; 4];
    for i in 0..4 {
        quadrant_luma[i] = if quad_cnt[i] > 0 {
            (quad_sum[i] / quad_cnt[i] as f64) as f32
        } else {
            mean_luma
        };
    }
    let left = (quadrant_luma[0] + quadrant_luma[2]) * 0.5;
    let right = (quadrant_luma[1] + quadrant_luma[3]) * 0.5;
    let top = (quadrant_luma[0] + quadrant_luma[1]) * 0.5;
    let bottom = (quadrant_luma[2] + quadrant_luma[3]) * 0.5;
    let lr_balance = right - left;
    let tb_balance = bottom - top;

    // Laplacian energy in center 50% vs outer border detects blurred foreground occlusion.
    let (cx0, cx1) = (width / 4, width.saturating_mul(3) / 4);
    let (cy0, cy1) = (height / 4, height.saturating_mul(3) / 4);
    let mut center_e = 0.0_f64;
    let mut center_n = 0usize;
    let mut border_e = 0.0_f64;
    let mut border_n = 0usize;
    if width >= 3 && height >= 3 {
        for y in 1..(height - 1) {
            for x in 1..(width - 1) {
                let c = luma[y * width + x];
                let lap = (4.0 * c
                    - luma[y * width + (x - 1)]
                    - luma[y * width + (x + 1)]
                    - luma[(y - 1) * width + x]
                    - luma[(y + 1) * width + x])
                    .abs();
                let e = f64::from(lap * lap);
                if x >= cx0 && x < cx1 && y >= cy0 && y < cy1 {
                    center_e += e;
                    center_n += 1;
                } else {
                    border_e += e;
                    border_n += 1;
                }
            }
        }
    }
    let center_sharpness = if center_n > 0 {
        (center_e / center_n as f64 * 1000.0) as f32
    } else {
        0.0
    };
    let border_sharpness = if border_n > 0 {
        (border_e / border_n as f64 * 1000.0) as f32
    } else {
        0.0
    };
    let center_to_border_focus = if border_sharpness > 1e-4 {
        center_sharpness / border_sharpness
    } else {
        1.0
    };

    let mut warnings = Vec::new();
    let mut score: i32 = 100;

    if mean_luma < 0.14 {
        score -= 18;
        warnings.push(InspectWarning {
            code: "underexposed",
            message: format!("mean luminance is low ({mean_luma:.3})"),
            suggestion: "raise --exposure (e.g. 1.3-1.6) or brighten the look".to_string(),
        });
    } else if mean_luma > 0.84 {
        score -= 18;
        warnings.push(InspectWarning {
            code: "overexposed",
            message: format!("mean luminance is high ({mean_luma:.3})"),
            suggestion: "lower --exposure (e.g. 0.7-0.85) or try --tonemap agx".to_string(),
        });
    }
    if shadow_clip_pct > 25.0 {
        score -= 10;
        warnings.push(InspectWarning {
            code: "shadow_crushed",
            message: format!("{shadow_clip_pct:.1}% of pixels are near black"),
            suggestion: "raise --exposure or switch to --tonemap agx".to_string(),
        });
    }
    if highlight_clip_pct > 8.0 {
        score -= 12;
        warnings.push(InspectWarning {
            code: "highlights_clipped",
            message: format!("{highlight_clip_pct:.1}% of pixels are clipped white"),
            suggestion: "lower --exposure or use --tonemap agx-punchy".to_string(),
        });
    }
    if contrast_std < 0.08 {
        score -= 14;
        warnings.push(InspectWarning {
            code: "low_contrast",
            message: format!("contrast std dev is flat ({contrast_std:.3})"),
            suggestion: "try --tonemap agx-punchy or increase key light contrast".to_string(),
        });
    }
    if border_sharpness > 0.1 && center_to_border_focus < 0.55 {
        score -= 15;
        warnings.push(InspectWarning {
            code: "foreground_occlusion_risk",
            message: format!(
                "center focus ({center_sharpness:.2}) is much softer than border ({border_sharpness:.2})"
            ),
            suggestion: "reduce camera.aperture, adjust camera.around/above, or clear foreground geometry".to_string(),
        });
    }
    if lr_balance.abs() > 0.28 {
        score -= 8;
        warnings.push(InspectWarning {
            code: "unbalanced_frame",
            message: format!("left-right luminance skew is {lr_balance:+.3}"),
            suggestion: "adjust camera.around or scene layout balance".to_string(),
        });
    }

    FrameReport {
        width,
        height,
        mean_luma,
        p05_luma,
        p50_luma,
        p95_luma,
        contrast_std,
        shadow_clip_pct,
        highlight_clip_pct,
        mean_saturation,
        warmth,
        center_sharpness,
        border_sharpness,
        center_to_border_focus,
        quadrant_luma,
        lr_balance,
        tb_balance,
        score: score.clamp(0, 100) as u32,
        warnings,
    }
}

fn percentile(hist: &[usize; 256], total: usize, p: f32) -> f32 {
    let target = ((total as f32) * p).round() as usize;
    let mut acc = 0usize;
    for (bin, &cnt) in hist.iter().enumerate() {
        acc += cnt;
        if acc >= target {
            return bin as f32 / 255.0;
        }
    }
    1.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn analyzes_dark_flat_and_balanced_frames() {
        let dark = vec![4u8; 32 * 32 * 3];
        let r = analyze_rgb(&dark, 32, 32);
        assert!(r.warnings.iter().any(|w| w.code == "underexposed"));
        assert!(r.warnings.iter().any(|w| w.code == "low_contrast"));
        assert!(r.score < 80);

        let mut crisp = vec![120u8; 64 * 64 * 3];
        for y in 16..48 {
            for x in 16..48 {
                let v = if (x + y) % 2 == 0 { 220 } else { 40 };
                let i = (y * 64 + x) * 3;
                crisp[i] = v;
                crisp[i + 1] = v;
                crisp[i + 2] = v;
            }
        }
        let cr = analyze_rgb(&crisp, 64, 64);
        assert!(cr.center_to_border_focus > 2.0, "{cr:?}");
        assert!(cr.score >= 90, "{cr:?}");
    }
}
