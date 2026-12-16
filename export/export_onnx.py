"""Export a trained checkpoint to a self-contained ONNX model for CPU inference.

Embeds `vocab_chars` into the ONNX model's custom metadata (when `onnx` is
installed) and writes a fallback `<stem>.vocab.json` sidecar if `onnx` is not
available, so `inference/` can load the `.onnx` file without a separate vocab.txt.

Usage:
  python export/export_onnx.py --checkpoint <path to decoder_epochNNN.pt>
"""
import argparse
import json
from pathlib import Path

import torch

from model.decoder import CWDecoder


def export_checkpoint_to_onnx(checkpoint_path: str | Path, out_path: str | Path | None = None,
                              opset: int = 17) -> Path:
    ckpt_path = Path(checkpoint_path)
    model, vocab = CWDecoder.from_checkpoint(ckpt_path, device="cpu")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    out_path = Path(out_path) if out_path else ckpt_path.with_suffix(".onnx")
    dummy = torch.zeros(1, 200, 32, dtype=torch.float32)  # (batch, T, n_freq_bins)

    torch.onnx.export(
        model, dummy, str(out_path),
        input_names=["features"], output_names=["log_probs"],
        dynamic_axes={"features": {0: "batch", 1: "time"}, "log_probs": {0: "batch", 1: "time"}},
        opset_version=opset,
        dynamo=False,
    )

    vocab_json = json.dumps(vocab.chars)
    try:
        import onnx

        onnx_model = onnx.load(str(out_path))
        entry = onnx_model.metadata_props.add()
        entry.key = "vocab_chars"
        entry.value = vocab_json
        onnx.save(onnx_model, str(out_path))
    except ImportError:
        sidecar = out_path.with_suffix(".vocab.json")
        sidecar.write_text(vocab_json, encoding="utf-8")
        print(f"Note: `onnx` package not installed; wrote vocab sidecar to {sidecar}")

    print(f"Exported to {out_path} (vocab_size={len(vocab)}, epoch={ckpt.get('epoch')})")
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Export a trained .pt checkpoint to ONNX.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", default=None, help="default: <checkpoint stem>.onnx next to the checkpoint")
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()
    export_checkpoint_to_onnx(args.checkpoint, args.out, args.opset)


if __name__ == "__main__":
    main()
