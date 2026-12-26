# Local SAM 3.1 in HopeCUT Pro 0.21.8

This experimental Windows x64 option uses the **roto** build feature. It runs on the editing PC. Installation uses the network to download the model and its private environment. Selection and tracking send decoded frames to a local child process.

## Using the tracker

1. Open **Edit → Preferences → AI**. Find **Object tracking · SAM 3.1 (experimental)**. Review the linked model terms, choose **Download**, and wait for runtime installation to complete.
2. Choose **Use for tracking**. The selected model persists in the current user profile. SAM 2.1 remains the default for new profiles. Choose it again in the same panel to switch back.
3. Select the video clip and use Object Selection in the Program monitor. Allow time for the first hover preview. Start with a clear frame. Use additive selections for separate subjects. Negative prompts remove areas from the initial selection.
4. Start tracking in Effect Controls on the same frame. Each positive selection can carry its own tracking memory. The result is a single editable mask. Save the project to keep its paths.
5. Review crossings, motion blur and narrow gaps. When a subject reappears with a poor outline, correct the selection on a clear frame and track back toward the interruption. A saved or manually edited outline can seed a new track as one shape. Per-subject model memories live only during the session.

## Implementation and limitations

The [community ONNX conversion](https://huggingface.co/promc/sam3.1-onnx/tree/a36cd450dce5e9f4a766f5708877aa94bf723833) is an optional external download under its own SAM License. No model weights or test footage are included here. See `crates/engine/src/sam31_catalog.rs` for file sizes, revision and digests. The Python packages are pinned by hash in `sam31-requirements.txt`. The setup log is in the model folder.

The 504-pixel encoder and fixed-memory tracking step can use DirectML. Dynamic graphs and warm-up use CPU. The local worker propagates masks by backward optical flow between model evaluations, refreshing at least every five frames and earlier on motion or weak alignment. It filters uncertain edges using image colour. For multi-object tracking, it learns distinctive foreground colours from the first frame and limits gap repairs to the selected group's convex hull and previously supported surfaces. These repairs never enter the model memory.

Fast occlusions, similar colours, thin shapes and small holes can still cause errors. The saved polygon approximates a soft matte. Independent contours share a single even-odd path. A long tracked clip can substantially increase project size.

## Keeping small attachments selected

Start on a frame where both the rim and attachments are visible. Include the paddles in the selection before tracking. A later clear frame can be a better starting point for backward tracking. Confirm the outline on that frame. The rotation helper can preserve selected detail only when the reference mask contains it.

For a near-circular subject with openings, the worker compares radial samples of the hub across frames to estimate rotation around a fixed centre. It restores portions of the rotated reference only where the live selection still covers most of the reference and remains close to the missing portion. Low contrast, an ambiguous turn, or a cut leaves the ordinary mask in place. A moving camera, a moving axle and strong changes of perspective can defeat registration.

Multi-object selection also remembers stationary regions across frames. Restoration requires nearby live foreground and agreement with the local luminance history. Only the model output updates this history. Under long occlusions the support fades out.

## Reproducing the checks

Use an isolated `HOPECUT_PRO_DATA_DIR` and a verified pack in its `models/sam31-local` folder. Set the profile before starting the editor or test process. Run from the repository root.

```powershell
cargo test --locked -p hopecut-pro-engine --features roto --lib -- roto_tests object_preview ai_models
cargo test --locked -p hopecut-pro-ui-egui --features hopecut-pro-engine/roto --test it -- settings_ui::ai_preferences --test-threads=1
& "$env:HOPECUT_PRO_DATA_DIR/models/sam31-local/env/Scripts/python.exe" -I -B crates/engine/tests/sam31_local.py
cargo run --locked -p hopecut-pro-engine --features roto --example check_local_tracking -- input.mp4 new-test.fcproj "0.2,0.2,0.6,0.8"
cargo run --locked -p hopecut-pro-engine --features roto --example check_local_tracking -- --verify new-test.fcproj 9
```

Use a new output path and adjust the normalised box to a visible subject. Additional boxes add subjects. The example imports the file, seeds the mask, tracks eight more frames, saves and reopens it. The verification mode reads the first clip's first mask and checks the expected key count and time ordering.

Automation commands include `roto.download` and `roto.model` with `{"model":"sam31-local"}`, `roto.status`, `roto.seed`, and `masks.track` with method `rotoscope`. Use `sam2.1-large-video` for the original backend.

A local development run used a 47.088-second 4K variable-frame-rate clip, tracked at 960 × 540 with four prompt groups for two hands, a wheel and a shifter. The worker produced 2,814 masks with 789 model evaluations including the first frame. The remaining 2,025 frames used motion propagation. Replaying the stored predictions allowed the crossing filter to be tested independently. This is a timing and visual review case without hand-labelled ground truth.

The follow-up test reused the stored frame predictions and decoded the original video again. A separate backward registration test from a clear reference including both paddle outlines obtained an orientation on 2,796 frames and fell back on 18. The reviewed project used shot-specific wheel and paddle contours, rotation corrections and hand refinements. These edits are local to that project. Neither the number of orientation estimates nor the retained area of a traced outline measures segmentation accuracy.
