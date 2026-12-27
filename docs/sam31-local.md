# Local SAM 3.1 in HopeCUT Pro 0.21.8

This experimental Windows x64 option uses the **roto** build feature. It runs on the editing PC. Installation uses the network to download the model and its private environment. Selection and tracking send decoded frames to a local child process.

## Using the tracker

1. Open **Edit → Preferences → AI**. Find **Object tracking · SAM 3.1 (experimental)**. Review the linked model terms, choose **Download**, and wait for runtime installation to complete.
2. Choose **Use for tracking**. The selected model persists in the current user profile. SAM 2.1 remains the default for new profiles. Choose it again in the same panel to switch back.
3. Select the video clip and use Object Selection in the Program monitor. Allow time for the first hover preview. Start with a clear frame. Use additive selections for separate subjects. Negative prompts remove areas from the initial selection.
4. Choose a tracking speed in **Preferences → AI** under the active SAM 3.1 model. The default **Adaptive** mode uses motion between SAM checks. Choose **Run SAM on every frame** for the most frequent checks. The setting takes effect on the next job. Start tracking in Effect Controls on the same frame. Each positive selection can carry its own tracking memory. The result is a single editable mask. Save the project to keep its paths.
5. Review crossings, motion blur and narrow gaps. When a subject reappears with a poor outline, correct the selection on a clear frame and track back toward the interruption. A saved or manually edited outline can seed a new track as one shape. Per-subject model memories live only during the session.

## Implementation and limitations

The [community ONNX conversion](https://huggingface.co/promc/sam3.1-onnx/tree/a36cd450dce5e9f4a766f5708877aa94bf723833) is an optional external download under its own SAM License. No model weights or test footage are included here. See `crates/engine/src/sam31_catalog.rs` for file sizes, revision and digests. The Python packages are pinned by hash in `sam31-requirements.txt`. The setup log is in the model folder.

The 504-pixel encoder and fixed-memory tracking step can use DirectML. Dynamic graphs and warm-up use CPU. The editor requests source frames up to 4,096 pixels on the long side. Adaptive mode uses backward optical flow between evaluations. It refreshes immediately on rapid motion, poor alignment or a recent tracking loss. The interval is at most five frames during moderate movement and twelve on steady shots. Every frame still gets a path. You can set the mode with `roto.model` using `{"model":"sam31-local","sampling":"adaptive"}` or `"dense"`. Check the current setting with `roto.status`.

The encoder samples the source frame directly. Motion estimation uses up to 1,280 pixels on the long side. For larger sources the tracker fits the resulting outlines to local colour changes in the source image before smoothing and tracing them. It checks both sides of each boundary to reduce clipping on narrow features. This extra work increases processing time. For multi-object tracking, it learns distinctive foreground colours from the first frame and limits gap repairs to the selected group's convex hull and previously supported surfaces. These repairs never enter the model memory.

The tracker searches a wider strip when both sides of a boundary have distinct colours and enough room. It limits corrections near reflections, thin parts and small openings. Still areas share a short mask history. Local colour changes discard that history. These corrections do not modify model memory. On large frames, the editor places path vertices between pixels at the half-coverage boundary.

Fast occlusions, similar colours, thin shapes and small holes can still cause errors. Adaptive tracking may drift between checks. The saved polygon approximates a soft matte. Independent contours share one path with opposite winding for holes. A long tracked clip can substantially increase project size.

## Keeping small attachments selected

Select the rim and any other subjects as usual. For tracks of 24 steps or more with live selection prompts, the worker can use the far endpoint as a second view. It applies up to four of the original prompt groups to that frame. It checks for a nearly circular foreground with openings, overlap with the original selection and matching hub features. It then samples the gaps around the spokes using the local prompt decoder. It adds a pair of likely attachments only if their size, separation and repeated detections agree. Explicit subtraction groups disable this extra search. Reopening a saved outline does not recreate the prompt groups.

The tracker compares the rotating hub against its reference. During occlusion it can follow a distinctive mark on the rim, or use weaker image agreement supported by the previous motion. With insufficient evidence it keeps the underlying mask. Wheel detail recovery assumes a fixed axle. It can fail under camera movement, abrupt cuts, extreme blur or when neither endpoint shows the paddles.

Multi-object tracking compares the current image to short and long foreground histories. Both brightness and colour must agree before a stationary patch is restored. A separate pass checks for small foreground fragments such as fingertips seen through an opening. Only uncorrected frame predictions update these histories. Subjects and backgrounds with similar colours can still be confused.

## Reproducing the checks

Use an isolated `HOPECUT_PRO_DATA_DIR` and a verified pack in its `models/sam31-local` folder. Set the profile before starting the editor or test process. Run from the repository root.

```powershell
cargo test --locked -p hopecut-pro-engine --features roto --lib -- roto_tests object_preview ai_models
cargo test --locked -p hopecut-pro-ui-egui --features hopecut-pro-engine/roto --test it -- settings_ui::ai_preferences --test-threads=1
& "$env:HOPECUT_PRO_DATA_DIR/models/sam31-local/env/Scripts/python.exe" -I -B crates/engine/tests/sam31_local.py
cargo run --locked -p hopecut-pro-engine --features roto --example check_local_tracking -- input.mp4 new-test.fcproj "0.2,0.2,0.6,0.8"
cargo run --locked -p hopecut-pro-engine --features roto --example check_local_tracking -- --verify new-test.fcproj 9
```

Use a new output path and adjust the normalised box to a visible subject. Additional boxes add subjects. The example imports the file, seeds the mask, tracks eight more frames by default, saves and reopens it. Set `HOPECUT_TEST_FRAMES` to 24 to exercise endpoint handling and verify 25 keys. Set `HOPECUT_TEST_SAMPLING` to `adaptive` (default) or `dense` to test the two modes. The verification mode reads the first clip's first mask and checks the expected key count and time ordering.

Automation commands include `roto.download` and `roto.model` with `{"model":"sam31-local"}`, `roto.status`, `roto.seed`, and `masks.track` with method `rotoscope`. Use `sam2.1-large-video` for the original backend.

A local development test decoded a 47.088-second variable-frame-rate clip at 3,840 × 2,160. Four initial prompt groups covered two hands, a wheel and a shifter. The test ran fresh inference on all 2,814 frames, with motion estimation at 1,280 × 720. A second pass fitted those new masks to the original 4K frames. The engine reopened all 2,814 editable keys in time order. On a stationary shifter crop over 98 transitions, the mean count of pixels changing selection fell from 1,264 to 813. This measures flicker in that crop. The clip has no hand-labelled ground truth for measuring selection accuracy.

On the first 211 frames of this clip, the adaptive tracker evaluated SAM 52 times. The initial tracking pass took 97 seconds compared with 290 seconds in the dense run on the same development PC. These timings include startup and decoding. They exclude subsequent native edge fitting, path generation and video encoding. The tests ran at different times. Hardware, competing workloads and motion affect results. Average mask intersection over union between the two modes was 0.981 at the motion resolution.

An earlier rotation check could not resolve 18 orientations. A follow-up replay used the original frame predictions and the same starting prompts. The decoder selected the attachment pair automatically from the far endpoint. No manually drawn attachment outlines or frame-specific adjustments entered this replay. The orientation test, path round trip and frame timing checks do not establish pixel accuracy.
