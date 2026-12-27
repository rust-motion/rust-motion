//! Procedural billboard signage atlas baked from `rust-motion-typeface` (zero font or image files).

use ab_glyph::{Font, FontVec, PxScale, ScaleFont};
use rust_motion_typeface::{fallback_font_for, text_font_for, Style};

pub const BAND_W: u32 = 768;
pub const BAND_H: u32 = 192;

pub struct SignageAtlas {
    pub rgba: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub count: u32,
}

/// Builds a vertical RGBA8 atlas where each `768x192` band holds one sharp bold backlit lightbox
/// sign. Supports Latin, digits, punctuation, Greek, Cyrillic and Hangul via `rust-motion-typeface`.
pub fn build_atlas(labels: &[String]) -> SignageAtlas {
    let fallback_labels = [
        "MEGA CORP".to_string(),
        "FUTURE".to_string(),
        "미래도시".to_string(),
        "85".to_string(),
    ];
    let list: &[String] = if labels.is_empty() {
        &fallback_labels
    } else {
        labels
    };
    let count = list.len().min(16) as u32;
    let width = BAND_W;
    let height = BAND_H * count;
    let mut rgba = vec![0u8; (width * height * 4) as usize];

    let all_text: String = list
        .iter()
        .map(String::as_str)
        .collect::<Vec<_>>()
        .join(" ");
    let style = Style::new(800, 100).unwrap_or_else(|_| Style::new(700, 100).unwrap_or_default());
    let latin_font = FontVec::try_from_vec(text_font_for(style, &all_text)).ok();
    let hangul_font = FontVec::try_from_vec(fallback_font_for(style, &all_text)).ok();

    for (band_idx, label) in list.iter().take(count as usize).enumerate() {
        let y_off = band_idx as u32 * BAND_H;
        // Crisp inset lightbox bezel lines (R channel = glyph mask, G channel = frame accent).
        for x in 10..(width - 10) {
            for dy in [10u32, 11, 12, BAND_H - 13, BAND_H - 12, BAND_H - 11] {
                let idx = (((y_off + dy) * width + x) * 4) as usize;
                rgba[idx + 1] = 220;
                rgba[idx + 3] = 255;
            }
        }
        for y in 10..(BAND_H - 10) {
            for dx in [10u32, 11, 12, width - 13, width - 12, width - 11] {
                let idx = (((y_off + y) * width + dx) * 4) as usize;
                rgba[idx + 1] = 220;
                rgba[idx + 3] = 255;
            }
        }
        let chars: Vec<char> = label.chars().collect();
        if chars.is_empty() {
            continue;
        }
        let approx_px =
            ((width as f32 * 0.80) / chars.len().max(1) as f32 * 1.48).clamp(44.0, 138.0);
        let scale = PxScale::from(approx_px);

        let mut total_adv = 0.0_f32;
        for &ch in &chars {
            if let Some(f) = pick_font(ch, latin_font.as_ref(), hangul_font.as_ref()) {
                let sf = f.as_scaled(scale);
                total_adv += sf.h_advance(sf.glyph_id(ch));
            }
        }
        let mut cursor_x = ((width as f32 - total_adv) * 0.5).max(28.0);
        let baseline_y = y_off as f32 + BAND_H as f32 * 0.5 + approx_px * 0.34;

        for &ch in &chars {
            let Some(f) = pick_font(ch, latin_font.as_ref(), hangul_font.as_ref()) else {
                continue;
            };
            let sf = f.as_scaled(scale);
            let gid = sf.glyph_id(ch);
            let adv = sf.h_advance(gid);
            let glyph = gid.with_scale_and_position(scale, ab_glyph::point(cursor_x, baseline_y));
            if let Some(outlined) = f.outline_glyph(glyph) {
                let bounds = outlined.px_bounds();
                outlined.draw(|gx, gy, cov| {
                    let px = bounds.min.x as i32 + gx as i32;
                    let py = bounds.min.y as i32 + gy as i32;
                    if px >= 0
                        && py >= y_off as i32
                        && (px as u32) < width
                        && (py as u32) < y_off + BAND_H
                    {
                        let idx = ((py as u32 * width + px as u32) * 4) as usize;
                        let v = (cov.clamp(0.0, 1.0) * 255.0).round() as u8;
                        rgba[idx] = rgba[idx].max(v);
                        rgba[idx + 2] = rgba[idx + 2].max(v);
                        rgba[idx + 3] = 255;
                    }
                });
            }
            cursor_x += adv;
        }
    }

    SignageAtlas {
        rgba,
        width,
        height,
        count,
    }
}

fn pick_font<'a>(
    ch: char,
    latin: Option<&'a FontVec>,
    hangul: Option<&'a FontVec>,
) -> Option<&'a FontVec> {
    if rust_motion_typeface::covers(ch) {
        hangul.or(latin)
    } else if let Some(f) = latin {
        if f.glyph_id(ch).0 != 0 {
            Some(f)
        } else {
            hangul.or(Some(f))
        }
    } else {
        hangul
    }
}
