//! Offline motion highlights. Learn idle and active levels separately for each take.
use super::{ClipScenes, EngineError, ItemId, Result, Session, Value, json};
use crate::commands::{ItemPlacement, place_item};

#[derive(Default)]
pub(super) struct Activity {
    previous: Vec<u8>,
    motion: Vec<f32>,
}
impl Activity {
    pub(super) fn push(&mut self, rgba: &[u8]) {
        let mut sum = 0u64;
        let mut count = 0;
        for (i, p) in rgba.chunks_exact(4).step_by(7).enumerate() {
            let y = ((p[0] as u16 + 2 * p[1] as u16 + p[2] as u16) / 4) as u8;
            if let Some(old) = self.previous.get_mut(i) {
                sum += u64::from(old.abs_diff(y).saturating_sub(4).min(48));
                *old = y;
            } else {
                self.previous.push(y);
            }
            count += 1;
        }
        self.motion.push(sum as f32 / count.max(1) as f32);
    }
    pub(super) fn ranges(mut self, cuts: &[usize], fps: usize) -> Vec<(usize, usize)> {
        // Ignore the transition itself. One flash or hard cut isn't sustained movement.
        for &i in cuts {
            self.motion[i] = 0.;
        }
        let n = self.motion.len();
        let block = (fps / 2).max(3);
        let values: Vec<f32> = self
            .motion
            .chunks(block)
            .map(|chunk| {
                let peak = chunk.iter().copied().fold(0., f32::max);
                (chunk.iter().sum::<f32>() - peak) / (chunk.len().saturating_sub(1).max(1) as f32)
            })
            .collect();
        let mut low = values.iter().copied().fold(f32::MAX, f32::min);
        let mut high = values.iter().copied().fold(0., f32::max);
        // Two-centroid clustering, with a noise floor for static recordings.
        for _ in 0..12 {
            let mut sums = [0.; 2];
            let mut counts = [0usize; 2];
            for &v in &values {
                let k = usize::from(v > (low + high) * 0.5);
                sums[k] += v;
                counts[k] += 1;
            }
            if counts.contains(&0) {
                break;
            }
            low = sums[0] / counts[0] as f32;
            high = sums[1] / counts[1] as f32;
        }
        let threshold = if high - low < 0.3 { 0.15 } else { ((low + high) * 0.5).max(0.15) };
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        for (i, &v) in values.iter().enumerate() {
            if v < threshold {
                continue;
            }
            let a = (i * block).saturating_sub(fps / 3);
            let b = ((i + 1) * block + fps / 3).min(n);
            if let Some(last) = ranges.last_mut()
                && a <= last.1
            {
                last.1 = b;
            } else {
                ranges.push((a, b));
            }
        }
        ranges
    }
}

pub(super) fn assemble(s: &mut Session, seq: ItemId, results: Vec<ClipScenes>) -> Result<Value> {
    let count: usize = results.iter().map(|r| r.highlights.len()).sum();
    if count == 0 {
        s.toast("AI Auto Edit found no sustained motion. No sequence created.");
        return Ok(json!({"highlights":0}));
    }
    let original = s.project.sequence(seq).ok_or(EngineError::NoSequence)?;
    let settings = original.settings.clone();
    for r in &results {
        if original.find_item(r.clip).is_none_or(|(_, it)| {
            super::media_root(&s.project, it.item) != Some(r.media_item)
                || it.speed != 1.
                || it.reverse
                || it.frame_hold.is_some()
                || it.source_in != r.media_range.start
                || it.source_time_at(it.end()) < r.media_range.end()
        }) {
            return Err(EngineError::Other("Source changed during Auto Edit. Select the clips again.".into()));
        }
    }
    let label = "AI Auto Edit";
    let id = s.one_undo_step_or_none(label, |s| {
        let id = s.edit(label, |pr, st| {
            let id = pr.new_sequence("AI Auto Edit • Motion Highlights", settings, 1, 1, None);
            st.active_sequence = Some(id);
            st.open_sequences.push(id);
            st.selection.clear();
            Ok(id)
        })?;
        for r in results {
            for range in r.highlights {
                let q = s.active_sequence().ok_or(EngineError::NoSequence)?;
                let placement = ItemPlacement {
                    item: r.media_item,
                    range,
                    at: q.duration(),
                    vdest: Some(q.video_tracks[0].id),
                    adest: Some(q.audio_tracks[0].id),
                    insert: false,
                    label,
                    audio_split: None,
                };
                place_item(s, placement)?;
            }
        }
        Ok(id)
    })?;
    s.events.push(crate::Event::OpenSequence(id));
    s.toast(format!("AI Auto Edit created {count} motion highlights in a new sequence"));
    Ok(json!({"highlights":count,"sequence":id.0}))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_stills_and_shot_changes() {
        let mut a = Activity::default();
        for i in 0..120 {
            a.push(&[if i < 60 { 0 } else { 255 }; 4]);
        }
        assert!(a.ranges(&[60], 24).is_empty());
    }
    #[test]
    fn separates_action_and_pads_the_edges() {
        let mut a = Activity::default();
        for i in 0..144 {
            a.push(&[if ((24..48).contains(&i) || (96..120).contains(&i)) && i % 2 == 1 { 180 } else { 0 }; 4]);
        }
        assert_eq!(a.ranges(&[], 24), vec![(16, 56), (88, 128)]);
    }
}
