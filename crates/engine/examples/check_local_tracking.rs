//! End-to-end smoke test for the optional local tracking pack. Run with
//! --features roto and HOPECUT_PRO_DATA_DIR set to an isolated test profile.
//! Arguments: input video, new project path, one or more normalised x,y,x,y boxes.
//! Or pass --verify, an existing single-clip project and the expected mask key count.
use hopecut_pro_engine::{Session, ai_models};
use serde_json::json;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let input = args.next().ok_or("Missing local video")?;
    let output = args.next().ok_or("Missing new project path")?;
    if input == "--verify" {
        let count: usize = args.next().ok_or("Missing expected key count")?.parse()?;
        let mut s = Session::default();
        s.execute("file.open", json!({"path":output}))?;
        let keys = s
            .active_sequence()
            .and_then(|q| q.video_tracks.first())
            .and_then(|track| track.items.first())
            .and_then(|clip| clip.effects.iter().flat_map(|e| e.masks.iter()).next())
            .map(|mask| &mask.path.keyframes)
            .ok_or("Missing object mask")?;
        if keys.len() != count || !keys.windows(2).all(|pair| pair[0].time < pair[1].time) {
            return Err("Incorrect track count or order".into());
        }
        println!("Verified {} ordered keyframes", keys.len());
        return Ok(());
    }
    if std::path::Path::new(&output).exists() || std::env::var_os("HOPECUT_PRO_DATA_DIR").is_none() {
        return Err("Choose a new output path and an isolated test profile".into());
    }
    let mut s = Session::default();
    let model = ai_models::catalogue().into_iter().find(|m| m.id == "sam31-local").ok_or("Missing catalog entry")?;
    if model.check_update() != ai_models::ModelState::Current {
        return Err("Local pack failed verification".into());
    }
    let sampling = std::env::var("HOPECUT_TEST_SAMPLING").unwrap_or_else(|_| "adaptive".into());
    let active = s.execute("roto.model", json!({"model":model.id, "sampling":sampling}))?;
    if active["sampling"] != sampling || ai_models::every_frame() != (sampling == "dense") {
        return Err("Unexpected SAM sampling preference".into());
    }
    if active["installed"] != true {
        return Err("Activation failed".into());
    }
    let import = s.execute("file.import", json!({"paths":[input]}))?;
    let media = import["items"][0].as_u64().ok_or("Missing media")?;
    s.execute("file.newSequenceFromClip", json!({"items":[media]}))?;
    let item = s.active_sequence().and_then(|q| q.video_tracks.first()).and_then(|t| t.items.first()).ok_or("Missing video track")?;
    let clip = item.id;
    let (w, h) = s.project.source_size(item.item).ok_or("Missing dimensions")?;
    println!("Source {w} x {h}");
    let (w, h) = (w as f64, h as f64);
    for (i, b) in args.enumerate() {
        let xy = b.split(',').map(str::parse::<f64>).collect::<Result<Vec<_>, _>>()?;
        let &[x, y, r, b] = xy.as_slice() else { return Err("Expected four coordinates".into()) };
        let job = s.execute(
            "roto.seed",
            json!({"clip":clip.0,"point":[x*w,y*h],"brush":[[r*w,b*h]],"shape":"rectangle",
              "refine": i!=0,"selectionOnly":true,"wait":true}),
        )?;
        println!("Selection {i} · {}", job["status"]);
        if s.state.selected_mask.is_none() || job["status"]["error"].is_string() {
            return Err("Seed failed".into());
        }
    }
    let selected = s.state.selected_mask.ok_or("Provide at least one box")?;
    let frames = std::env::var("HOPECUT_TEST_FRAMES").map_or(Ok(8), |v| v.parse::<usize>())?;
    let report = s.execute("masks.track", json!({"method":"rotoscope","clip":clip.0,"frames":frames,"wait":true}))?;
    println!("Track · {}", report["status"]);
    s.execute("file.saveAs", json!({"path":output}))?;
    let mut reopened = Session::default();
    reopened.execute("file.open", json!({"path":output}))?;
    let (_, item) = reopened.active_sequence().and_then(|q| q.find_item(clip)).ok_or("Missing clip after reopen")?;
    let keys = &item.effects[selected.effect].masks[selected.mask].path.keyframes;
    if keys.len() != frames + 1 || !keys.windows(2).all(|w| w[1].time > w[0].time) {
        return Err("Invalid tracked keyframes after reopening".into());
    }
    println!("Reopened {} mask keys", keys.len());
    Ok(())
}
