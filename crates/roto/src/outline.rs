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

/// Reuse the last accepted compound silhouette to identify smaller components
/// in the current prediction. No pixels are copied from the previous frame.
/// A single positive point leaves ordinary tracking unchanged.
#[derive(Default)]
pub struct PartMemory {
    selected: Vec<u8>,
    width: usize,
}

impl PartMemory {
    pub fn observe(
        &mut self,
        mask: &[f32],
        w: usize,
        h: usize,
        seed: Option<&[Vec2]>,
    ) -> Vec<Vec2> {
        if w < 2 || h < 2 || w.checked_mul(h) != Some(mask.len()) {
            return vec![];
        }
        if let Some(clicks) = seed {
            self.selected.clear();
            if clicks.len() < 2 {
                return vec![];
            }
            self.width = w;
            self.selected.resize(mask.len(), 0);
            for p in clicks {
                if p.x >= 0. && p.x < w as f64 && p.y >= 0. && p.y < h as f64 {
                    self.selected[p.y as usize * w + p.x as usize] = 1;
                }
            }
        } else if self.width != w || self.selected.len() != mask.len() {
            return vec![];
        }

        let mut seen = vec![false; mask.len()];
        // Remember support for up to two missing frames, never paint stale pixels.
        let mut next: Vec<_> = self.selected.iter().map(|v| v.saturating_sub(1)).collect();
        let mut anchors = Vec::new();
        let mut support = 0;
        let mut accepted = 0;
        let mut part = Vec::new();
        for start in 0..mask.len() {
            if self.selected[start] == 0 || seen[start] || mask[start] <= 0. {
                continue;
            }
            part.clear();
            part.push(start);
            seen[start] = true;
            let mut count = 0;
            let mut peak = start;
            let mut cursor = 0;
            while cursor < part.len() {
                let i = part[cursor];
                cursor += 1;
                if self.selected[i] > 0 {
                    count += 1;
                    if mask[i] > mask[peak] {
                        peak = i;
                    }
                }
                let x = i % w;
                let mut visit = |j: usize| {
                    if !seen[j] && mask[j] > 0. {
                        seen[j] = true;
                        part.push(j);
                    }
                };
                if x > 0 {
                    visit(i - 1);
                }
                if x + 1 < w {
                    visit(i + 1);
                }
                if i >= w {
                    visit(i - w);
                }
                if i + w < mask.len() {
                    visit(i + w);
                }
            }
            // Reject flecks and new regions touching only a sliver of the
            // previous selection. Retain the last compound reference while
            // regions merge or an object briefly disappears.
            if part.len() < 4 || (seed.is_none() && count * 5 < part.len()) {
                continue;
            }
            support += count;
            accepted += part.len();
            for &i in &part {
                next[i] = 3;
            }
            anchors.push(Vec2::new((peak % w) as f64 + 0.5, (peak / w) as f64 + 0.5));
            if anchors.len() == 64 {
                break;
            }
        }
        // The subjects can touch on the first frame or remain merged for
        // several seconds. Keep updating the evidence even when there is
        // only one outline to draw. Two distinct positive sites are needed
        // to start this mode, so a repeated click cannot opt into it.
        if seed.is_some() && support < 2 {
            self.selected.clear();
            return vec![];
        }
        // A temporary bridge to a large distractor can turn it into a
        // separate target as soon as the bridge disappears. Don't learn
        // abrupt growth on a merged frame.
        if seed.is_none() && anchors.len() == 1 && accepted * 2 > support * 3 {
            for age in &mut self.selected {
                *age = age.saturating_sub(1);
            }
            return vec![];
        }
        self.selected = next;
        if anchors.len() >= 2 { anchors } else { vec![] }
    }
}

#[cfg(test)]
mod part_tests {
    use super::*;

    #[test]
    fn touching_seed_can_split_after_sustained_contact() {
        let mut m = vec![-1.; 80 * 24];
        for y in 4..20 { m[y*80+2..y*80+38].fill(3.); }
        for y in 8..15 { m[y*80+61..y*80+68].fill(3.); }
        let mut joined = m.clone();
        joined[810..866].fill(3.);
        let clicks = [Vec2::new(10., 10.), Vec2::new(65., 10.)];
        let mut memory = PartMemory::default();
        memory.observe(&joined, 80, 24, Some(&clicks));
        for _ in 0..10 {
            assert!(memory.observe(&joined, 80, 24, None).is_empty());
        }
        let hits = memory.observe(&m, 80, 24, None);
        assert_eq!(hits.len(), 2);
        let path = object_outline(&m, 80, 24, &hits, 0.9).unwrap();
        assert!(contains(&path, clicks[1]));
        assert!(!contains(&path, Vec2::new(50., 10.)));
        memory.observe(&joined, 80, 24, Some(&[clicks[0]; 2]));
        assert!(memory.observe(&m, 80, 24, None).is_empty());
    }

    #[test]
    fn three_parts_recover_after_a_brief_occlusion_without_leaving_a_ghost() {
        let mut m = vec![-1.; 64 * 16];
        for y in 4..12 {
            for x in [5, 25, 45] {
                m[y * 64 + x..y * 64 + x + 7].fill(3.);
            }
        }
        let clicks = [8., 28., 48.].map(|x| Vec2::new(x, 7.));
        let mut memory = PartMemory::default();
        assert_eq!(memory.observe(&m, 64, 16, Some(&clicks)).len(), 3);
        let mut occluded = m.clone();
        for y in 4..12 {
            occluded[y * 64 + 45..y * 64 + 52].fill(-1.);
        }
        for _ in 0..2 {
            let hits = memory.observe(&occluded, 64, 16, None);
            assert_eq!(hits.len(), 2);
            let p = object_outline(&occluded, 64, 16, &hits, 0.9).unwrap();
            assert!(!contains(&p, clicks[2]));
        }
        assert_eq!(memory.observe(&m, 64, 16, None).len(), 3);
        for _ in 0..3 {
            memory.observe(&occluded, 64, 16, None);
        }
        assert_eq!(memory.observe(&m, 64, 16, None).len(), 2);
    }

    #[test]
    fn motion_preserves_small_separate_target_after_a_merge() {
        let mut m = vec![-3.; 100 * 32];
        for y in 3..28 {
            m[y * 100 + 5..y * 100 + 36].fill(4.);
        }
        for y in 8..14 {
            m[y * 100 + 85..y * 100 + 91].fill(4.);
        }
        for y in 3..24 {
            m[y * 100 + 52..y * 100 + 76].fill(4.);
        }
        let prompts = [Vec2::new(19., 15.), Vec2::new(88., 11.)];
        let mut memory = PartMemory::default();
        assert_eq!(memory.observe(&m, 100, 32, Some(&prompts)).len(), 2);
        let mut merged = m.clone();
        merged[1010..1090].fill(3.);
        assert!(memory.observe(&merged, 100, 32, None).is_empty());
        for y in 8..14 {
            m[y * 100 + 85..y * 100 + 88].fill(-3.);
            m[y * 100 + 91..y * 100 + 94].fill(4.);
        }
        let hits = memory.observe(&m, 100, 32, None);
        assert_eq!(hits.len(), 2);
        let p = object_outline(&m, 100, 32, &hits, 0.85).unwrap();
        assert!(contains(&p, Vec2::new(92., 11.)));
        assert!(!contains(&p, Vec2::new(86., 11.)));
        assert!(!contains(&p, Vec2::new(67., 11.)));
        assert!(memory.observe(&m, 100, 32, Some(&prompts[..1])).is_empty());
        assert!(memory.observe(&m, 100, 32, None).is_empty());
    }
}
