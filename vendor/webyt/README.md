# WebYT shared libraries

This directory contains a modified subset of https://github.com/storytold/craft-libs at
52b9746cbc2f5e2952f63bedda247643cd0614fa, selected from the HopeCUT Pro 0.21.4 lockfile.
WebYT renamed the Cargo packages and adapted product identity, profile paths and installer
detection for HopeCUT Pro. Internal Rust dependency aliases and interchange identifiers preserve
compatibility. Vendored third-party code retains its original package names and notices.
See LICENSE-MIT, LICENSE-APACHE, NOTICE, ATTRIBUTION.md and the individual package licenses.

Additional modified packages (original licenses alongside each package):
- webyt-ai-agents from storytold/craft-ai-integrations at d94a3593adcff504eaaad9e5aee4c84fd2f07a72
- webyt-winprint-gdi from storytold/winprint.rs at 08c5460c2874b07cb05ac77a593db10803ac6b05
