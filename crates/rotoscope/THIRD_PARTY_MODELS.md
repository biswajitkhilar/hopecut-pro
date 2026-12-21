# Rotoscope model notices

HopeCUT Pro downloads the following model only when the user selects **Download Model** in the Rotoscope panel.

- **SAM 2.1 Hiera-Small**, image encoder and prompt/mask decoder, converted to ONNX. Model publisher and revision: [QtMeshEditor-sam2-onnx](https://huggingface.co/fernandotonon/QtMeshEditor-sam2-onnx/tree/91561031ae32ba17e88cc91aa754e58ff74c945b). The download is pinned to that revision and checked against SHA-256 digests in `src/download.rs`.
- **License:** Apache-2.0. The ONNX files are a format conversion of Meta's SAM 2.1 weights. See [Meta's SAM 2 source](https://github.com/facebookresearch/sam2) and the included [LICENSE-SAM2.txt](licenses/LICENSE-SAM2.txt).
- Inference runs locally with [ONNX Runtime](https://github.com/microsoft/onnxruntime), licensed MIT. HopeCUT's Windows release includes the verified ONNX Runtime 1.31.0 CPU DLL; see [LICENSE-ONNXRUNTIME.txt](licenses/LICENSE-ONNXRUNTIME.txt).

The source video is decoded locally and is not sent to the model publisher or to an inference service.
