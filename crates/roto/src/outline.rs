//! Convert a SAM prediction to an editable outline. The adjusted threshold
//! applies only to the display path. The model's recurrent memory stays intact.
use crate::contour::{contains, trace_near};
use hopecut_pro_geom::Vec2;

/// Only tighten the edge of a small, resolved subject. Keep at least eight
/// ninths of its foreground samples, even if the model is uncertain overall.
fn edge_level(mask: &[f32], quality: f32) -> f32 {
    let count = mask.iter().filter(|&&v| v > 0.).count();
    if count < 32 || count > mask.len() / 50 {
        return 0.;
    }
    let mut positive: Vec<f32> = mask.iter().copied().filter(|&v| v > 0.).collect();
    let (_, median, _) = positive.select_nth_unstable_by(count / 2, f32::total_cmp);
    let cap = (*median * 0.2).min(1.5);
    let (_, low, _) = positive.select_nth_unstable_by(count / 9, f32::total_cmp);
    // A crisp boundary and a high model score leave little evidence of
    // spill. Fade the correction rather than switching it on/off as a
    // subject moves. These scores are estimates, never ground truth.
    let confidence = ((quality - 0.90) / 0.05).clamp(0., 1.);
    let sharpness = ((*low - 2.) / 2.).clamp(0., 1.);
    cap.min(*low) * (1. - confidence * sharpness)
}

fn area(path: &[Vec2]) -> f64 {
    path.iter().zip(path.iter().cycle().skip(1)).map(|(a, b)| a.x * b.y - b.x * a.y).sum::<f64>().abs() * 0.5
}

/// Points are positive prompts in mask coordinates. Use the same path on
/// hover, first click and subsequent frames. Leave hand-drawn corrections alone.
pub fn object_outline(mask: &[f32], w: usize, h: usize, prompts: &[Vec2], quality: f32) -> Option<Vec<Vec2>> {
    if mask.len() != w.checked_mul(h)? || mask.iter().any(|v| !v.is_finite()) || !mask.iter().any(|&v| v > 0.) {
        return None;
    }
    let original = trace_near(mask, w, h, 0., 0.35, prompts)?;
    let level = if quality.is_finite() { edge_level(mask, quality) } else { 0. };
    if level > 0.
        && let Some(tight) = trace_near(mask, w, h, level, 0.25, prompts)
    {
        // A weak bridge may disappear, leaving only a head or a wheel.
        // Reject such changes and never retract the outline past a click.
        let before = area(&original);
        let after = area(&tight);
        if after >= before * 0.8 && after <= before * 1.02 && prompts.iter().all(|&p| contains(&tight, p)) {
            return Some(tight);
        }
    }
    Some(original)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn invisible_and_invalid_predictions_do_not_select_the_whole_frame() {
        assert!(object_outline(&[0.; 16], 4, 4, &[], 0.8).is_none());
        assert!(object_outline(&[f32::NAN; 16], 4, 4, &[], 0.8).is_none());
        assert!(object_outline(&[1.; 15], 4, 4, &[], 0.8).is_none());
        assert_eq!(area(&object_outline(&[1.; 16], 4, 4, &[], 0.8).unwrap()), 16.);
    }

    #[test]
    fn reliable_solid_masks_keep_their_original_edges() {
        let mut m = vec![-8.; 128 * 128];
        m[500..600].fill(8.);
        assert_eq!(edge_level(&m, 0.98), 0.);
        assert!(edge_level(&m, 0.75) > 0.);
    }

    #[test]
    fn weak_fringe_trims_without_crossing_the_pointer() {
        let mut m = vec![-6.; 128 * 128];
        for y in 50..60 {
            m[y * 128 + 50..y * 128 + 60].fill(8.);
            m[y * 128 + 60] = 0.1;
        }
        let base = trace_near(&m, 128, 128, 0., 0.35, &[]).unwrap();
        let t = object_outline(&m, 128, 128, &[], 0.8).unwrap();
        assert!(area(&t) < area(&base));
        let edge = Vec2::new(60.45, 55.0);
        assert!(!contains(&t, edge));
        assert!(contains(&object_outline(&m, 128, 128, &[edge], 0.8).unwrap(), edge));
    }

    #[test]
    fn weak_connection_cannot_drop_a_lobe() {
        let mut m = vec![-6.; 128 * 128];
        for y in 40..49 {
            m[y * 128 + 50..y * 128 + 59].fill(8.);
            m[y * 128 + 62..y * 128 + 71].fill(8.);
        }
        m[44 * 128 + 59..44 * 128 + 62].fill(0.2);
        let left = Vec2::new(52., 44.);
        let path = object_outline(&m, 128, 128, &[left], 0.8).unwrap();
        assert!(contains(&path, left));
        assert!(contains(&path, Vec2::new(66., 44.)));
    }
}
