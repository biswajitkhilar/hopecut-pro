//! Rotoscope target-clip tests: an explicit `clip` must win over the selected mask's clip
//! and over the selection, so a Program-monitor click tracks the clip under the playhead —
//! never the clip a selected mask happens to sit on.

use serde_json::json;

use crate::Session;
use crate::masks::MaskSel;
use crate::roto::target_clip;
use hopecut_pro_project::ClipId;

fn demo_two_clips() -> (Session, ClipId, ClipId) {
    let mut s = Session::default();
    s.execute("file.openDemoProject", json!({})).unwrap();
    let q = s.active_sequence().unwrap();
    let a = q.video_tracks[0].items[0].id;
    let b = q.video_tracks[0].items[1].id;
    assert_ne!(a, b, "the demo project needs two different V1 clips");
    (s, a, b)
}

#[test]
fn explicit_clip_beats_selected_mask_and_selection() {
    let (mut s, a, b) = demo_two_clips();
    // The bug's setup: several clips selected, and a mask selected on a DIFFERENT clip
    // (clip B) than the one clicked (clip A). The click handler now passes the clicked
    // clip explicitly, and that must win.
    s.state.selection = vec![a, b];
    s.state.selected_mask = Some(MaskSel { clip: b, effect: 0, mask: 0 });
    assert_eq!(target_clip(&s, &json!({"clip": a.0})).unwrap(), a, "explicit clip must win over the selected mask's clip");
    // Without an explicit clip the old fallbacks are unchanged: selected mask first …
    assert_eq!(target_clip(&s, &json!({})).unwrap(), b);
    // … then the first selected video clip …
    s.state.selected_mask = None;
    assert_eq!(target_clip(&s, &json!({})).unwrap(), a);
    // … and an error when nothing is selected at all.
    s.state.selection = vec![];
    assert!(target_clip(&s, &json!({})).is_err());
}
