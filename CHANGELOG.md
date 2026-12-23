# Changelog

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

