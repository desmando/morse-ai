# ONNX export

`export_onnx.py` exports a trained `.pt` checkpoint to a self-contained dynamic-shape
ONNX model (embedding `vocab_chars` in ONNX metadata, or a `.vocab.json` sidecar if
the `onnx` package isn't installed):

```bash
python export/export_onnx.py --checkpoint <path to decoder_epochNNN.pt>
```

The exported `.onnx` model can be loaded directly by `morse-ai` and `morse-decode`
using only `onnxruntime` (no PyTorch needed at runtime).

`benchmark_export.py` sanity-checks that decoded output matches the original PyTorch
checkpoint and measures streaming CPU throughput against real audio (resampling to
8 kHz automatically).
