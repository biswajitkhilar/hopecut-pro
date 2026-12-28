# Changelog

## HopeCUT Pro 0.21.9

- On Windows x64, **Edit → Preferences → AI** offers SAM 3.1 as the only tracking model download. Once installed, it activates automatically for selection, hover previews and tracking. [Setup and tracking options](docs/sam31-local.md)

- The top row of modes now reads **Home → Import → Edit → Export**. Open **Window → Lumetri Color** to grade a clip in Edit. The panel sits beside Properties in Editing and beside Effect Controls in Vertical. Existing grades and saved custom layouts stay available.
- Double-click the Windows title bar to maximize the editor. Double-click again to restore the previous size and position.
- The local SAM 3.1 tracker now refines the top of the wheel housing, both paddle tips and the small openings between the paddles and the grip when it can identify their edges.

- Select normal-speed video clips on the timeline and choose **Clip → AI Auto Edit — Motion Highlights**. HopeCUT learns two motion levels per clip, skips isolated transitions, and adds short handles around active sections. It assembles source footage with its original audio in a new sequence in timeline order. Undo removes the rough cut in one step. Clips with no sustained motion may contribute nothing. This mode does not interpret dialogue or copy timeline effects.
- **Object Selection 2.0** shortens the hover delay, keeps nearby previews visible inside their mask during pointer travel and checks the exact position again after settling. Local detection considers smaller candidates and filters disconnected bystanders. Dense scenes and very small objects can still need manual correction.
- Both features work locally. Auto Edit needs no model download. Object Selection uses the local tracker under **Edit → Preferences → AI**.

## HopeCUT Pro 0.21.7 - Test release

- Generate media in Edit → Preferences → AI. Cloudflare FLUX.1 Schnell sends a text prompt only when you choose the cloud action. Your Cloudflare plan determines charges. Wan 2.1 generates silent video locally after an optional 6.8 GB download.
- The latest generated file can be imported into the current project. See [AI setup and testing](docs/ai-217.md).

- Object Selection now uses a white precision ring over the Program picture. The centre shows + to add and − to subtract, including while holding Alt. The mask outline and gesture lines are thinner.
- Optional local object detection uses Grounding DINO Tiny, SAM-HQ Base and ViTMatte Small to prepare outlines for a paused frame. Hover across detected objects to preview the cached shapes, then click to keep the visible outline. SAM 2.1 handles tracking and selections outside the detected regions.
- In Edit → Preferences → AI, install Rotoscope, the Object Selection runtime and the three new models. Frame analysis runs locally on the CPU and may take tens of seconds. The eye button turns hover previews off for direct SAM selection.
- Edge refinement produces editable polygon outlines. Semi-transparent hair detail is not retained as a separate alpha channel.

## HopeCUT Pro 0.21.6 - 2026-12-24

- Uncovered areas of the Program canvas now appear off-white around scaled or moved clips. Black footage, the transparency grid and exports retain their original appearance. The editable composite view uses live frames to preserve transparency.
- In Object Selection, use Rectangle or Lasso to guide SAM, or toggle the eye to preview a new object while paused. Click the active shape again for the brush. Use Add and Subtract to correct an outline.
- Single clicks now retry uncertain selections with nearby points and favour the region you clicked. Inference stays on your PC.
- Edit → Preferences → AI can check installed files against this release’s model catalogue and update or repair mismatched files.

## HopeCUT Pro 0.21.5 - 2026-12-23

- Select an object in the Program monitor with a click or short brush stroke. Refine the red selection with Add or Subtract before applying a cutout.
- Use Effect Controls to step a frame, track backward, forward or both directions, stop tracking and edit the mask. Tracking starts from the corrected outline.
- Empty spaces on the timeline now appear off-white in the Program monitor. The preview color does not change exported frames.

- Added a three-row header with the original HopeCUT Pro logo, a separate menu bar and highlighted Import, Edit, Color and Export tabs.
- Added Edit → Preferences → AI for Rotoscope, Whisper transcription and Kokoro natural voices. Check installation status, download models in the background, cancel or retry.
- Selecting a Rotoscope target without the model opens AI preferences. Model downloads can start without an open sequence.

- Updated the desktop editor, command line tools, browser, themes and installer to use HopeCUT Pro by WebYT.
- Windows update detection recognizes the WebYT publisher and the previous installer name. Update checks go directly to the HopeCUT Pro GitHub releases.
- New installations use the HopeCUT Pro data folder. Existing profiles and project formats remain readable.

## HopeCUT Pro 0.21.4 - 2026-12-22

### Added

- Local automatic rotoscoping. Choose the Rotoscope tool and click an object in the Program monitor to create a tracked mask and Roto Brush effect. The SAM 2.1 Large model is downloaded separately for local tracking.
- Reset controls for individual Lumetri Color sections and for the complete effect.
- Windows release downloads: a signed MSI installer, a portable ZIP, and SHA-256 checksums.

### Changed

- Applied WebYT and HopeCUT Pro branding to the app identity, icons, profile paths, and Windows installer.

