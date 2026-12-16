"""CNN-BiLSTM-CTC acoustic model and PyTorch dataset utilities.

Pure CTC decoding, forced alignment, sliding-window stitching, and CER/WER
metrics live in model/ctc.py (re-exported here for backwards compatibility).
"""
import csv
import random
from pathlib import Path

import soundfile as sf
import torch
from torch import nn
from torch.utils.data import Dataset

from model.ctc import (  # noqa: F401 - re-exported for callers importing from model.decoder
    cer,
    ctc_beam_decode,
    ctc_forced_align,
    ctc_greedy_decode,
    ctc_greedy_decode_with_times,
    decode_stream,
    decode_window_core,
    edit_distance,
    wer,
)
from model.features import MODEL_SAMPLE_RATE, N_FREQ_BINS, extract_features, resample_to_model_rate, spec_augment
from model.vocab import Vocab
from paths import DATA_ROOT


def resolve_device(device: str = "auto") -> str:
    """Resolve 'auto' to 'cuda' if available, else 'cpu'."""
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def load_manifest_rows(manifest_path: str | Path) -> list[dict]:
    with open(manifest_path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def split_rows_by_source(rows: list[dict], val_fraction: float, seed: int = 0):
    """Hold out whole source recordings (not individual rows) for validation,
    so augmented variants of the same clip never end up split across train/val."""
    if not val_fraction:
        return rows, []
    sources = sorted(set(r["source"] for r in rows))
    rng = random.Random(seed)
    rng.shuffle(sources)
    n_val = max(1, int(len(sources) * val_fraction))
    val_sources = set(sources[:n_val])
    train_rows = [r for r in rows if r["source"] not in val_sources]
    val_rows = [r for r in rows if r["source"] in val_sources]
    return train_rows, val_rows


class MorseClipDataset(Dataset):
    def __init__(self, rows: list[dict], vocab: Vocab, *, use_spec_augment: bool = False,
                 online_augment_prob: float = 0.0,
                 snr_db_range: tuple[float, float] = (-3.0, 20.0)):
        self.vocab = vocab
        self.rows = rows
        self.use_spec_augment = use_spec_augment
        self.online_augment_prob = online_augment_prob
        self.snr_db_range = snr_db_range

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        # Manifests may have been generated on Windows; normalize separators.
        clip_path = row["clip_path"].replace("\\", "/")
        audio, sr = sf.read(DATA_ROOT / clip_path)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        audio = resample_to_model_rate(audio, sr)
        if self.online_augment_prob > 0.0 and random.random() < self.online_augment_prob:
            import numpy as np
            from dataprep.augment_hf_channel import augment_clip

            audio, _snr = augment_clip(audio, MODEL_SAMPLE_RATE, np.random.default_rng(), self.snr_db_range)
        features = extract_features(audio, MODEL_SAMPLE_RATE)  # (T, F)
        if self.use_spec_augment:
            features = spec_augment(features)
        target = self.vocab.encode(row["label"])
        return torch.from_numpy(features), torch.tensor(target, dtype=torch.long)


def collate_batch(batch):
    features, targets = zip(*batch, strict=True)
    input_lengths = torch.tensor([f.shape[0] for f in features], dtype=torch.long)
    target_lengths = torch.tensor([len(t) for t in targets], dtype=torch.long)

    max_t = int(input_lengths.max())
    feat_dim = features[0].shape[1]
    padded = torch.zeros(len(features), max_t, feat_dim, dtype=torch.float32)
    for i, f in enumerate(features):
        padded[i, : f.shape[0]] = f

    targets_concat = torch.cat(targets) if len(targets) else torch.tensor([], dtype=torch.long)
    return padded, targets_concat, input_lengths, target_lengths


class CWDecoder(nn.Module):
    def __init__(self, n_freq_bins: int = N_FREQ_BINS, vocab_size: int = 48,
                 cnn_channels: int = 32, lstm_hidden: int = 128, lstm_layers: int = 2,
                 cnn_groups: int = 8, dropout: float = 0.0):
        super().__init__()
        # GroupNorm instead of BatchNorm2d: no running stats to drift at low LR
        # and unaffected by zero-padding in variable-length batches.
        self.cnn = nn.Sequential(
            nn.Conv2d(1, cnn_channels, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=min(cnn_groups, cnn_channels), num_channels=cnn_channels),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(1, 2)),  # downsample frequency axis only
            nn.Conv2d(cnn_channels, cnn_channels, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=min(cnn_groups, cnn_channels), num_channels=cnn_channels),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(1, 2)),
        )
        cnn_out_freq = n_freq_bins // 4
        lstm_input_size = cnn_channels * cnn_out_freq

        self.lstm = nn.LSTM(
            input_size=lstm_input_size,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )
        self.head_dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(lstm_hidden * 2, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, T, F)
        x = x.unsqueeze(1)  # (batch, 1, T, F)
        x = self.cnn(x)  # (batch, C, T, F')
        b, c, t, f = x.shape
        x = x.permute(0, 2, 1, 3).reshape(b, t, c * f)  # (batch, T, C*F')
        x, _ = self.lstm(x)
        logits = self.fc(self.head_dropout(x))  # (batch, T, vocab_size)
        return logits.log_softmax(dim=-1)

    @classmethod
    def from_checkpoint(cls, checkpoint_path: str | Path, device: str = "cpu",
                        vocab_path: str | Path | None = None,
                        use_ema: bool = True) -> tuple["CWDecoder", Vocab]:
        """Load a CWDecoder and its Vocab from a saved .pt checkpoint.

        Reads vocab_chars embedded in the checkpoint by default so end-users
        don't need to maintain a separate vocab.txt file. When `use_ema=True`
        and the checkpoint includes `ema_state`, loads the smoother EMA weights.
        """
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if vocab_path is not None:
            vocab = Vocab.from_file(vocab_path)
        elif "vocab_chars" in ckpt:
            vocab = Vocab(ckpt["vocab_chars"])
        else:
            vocab = Vocab.from_file(DATA_ROOT / "manifests" / "vocab.txt")

        model = cls(vocab_size=len(vocab))
        state = ckpt["ema_state"] if (use_ema and ckpt.get("ema_state")) else ckpt["model_state"]
        model.load_state_dict(state)
        model.to(device)
        model.eval()
        return model, vocab
