"""Train the CW acoustic decoder (CNN-BiLSTM-CTC).

Supports optional on-the-fly HF channel augmentation with smooth per-epoch
curriculum ramping (--online-augment), SpecAugment (--spec-augment), dropout
(--dropout), AdamW, and EMA shadow weights (--ema-decay).

Usage:
  python model/train.py --epochs 30
  python model/train.py --manifest <path> --dry-run
"""
import argparse
import copy
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from model.decoder import (
    CWDecoder,
    MorseClipDataset,
    cer,
    collate_batch,
    ctc_greedy_decode,
    load_manifest_rows,
    resolve_device,
    split_rows_by_source,
)
from model.vocab import Vocab
from paths import DATA_ROOT


class ModelEMA:
    """Exponential Moving Average of model weights for smoother CTC generalization."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        for ema_p, p in zip(self.shadow.parameters(), model.parameters(), strict=True):
            ema_p.mul_(self.decay).add_(p, alpha=1.0 - self.decay)
        for ema_b, b in zip(self.shadow.buffers(), model.buffers(), strict=True):
            ema_b.copy_(b)

    def state_dict(self):
        return self.shadow.state_dict()

    def load_state_dict(self, state_dict) -> None:
        self.shadow.load_state_dict(state_dict)


def online_augment_prob_for_epoch(epoch: int, start_prob: float, end_prob: float,
                                  ramp_epochs: int) -> float:
    """Linearly ramp on-the-fly HF augmentation probability from start_prob to end_prob."""
    if ramp_epochs <= 1:
        return end_prob
    progress = min(1.0, max(0.0, (epoch - 1) / (ramp_epochs - 1)))
    return start_prob + progress * (end_prob - start_prob)


def write_run_status(checkpoint_dir: Path, status: str, epoch: int, reason: str) -> None:
    """Write structured status for orchestrators (converged/diverged/stopped_manually/epochs_reached)."""
    with open(checkpoint_dir / "RUN_STATUS.json", "w", encoding="utf-8") as f:
        json.dump({"status": status, "epoch": epoch, "reason": reason}, f, indent=2)


def save_checkpoint(path: Path, model: CWDecoder, optimizer, scheduler, plateau_scheduler,
                    epoch: int, vocab: Vocab, ema: ModelEMA | None = None) -> None:
    torch.save({
        "model_state": model.state_dict(),
        "ema_state": ema.state_dict() if ema is not None else None,
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "plateau_scheduler_state": plateau_scheduler.state_dict() if plateau_scheduler else None,
        "epoch": epoch,
        "vocab_chars": vocab.chars,
    }, path)


def train_one_epoch(model: CWDecoder, loader: DataLoader, optimizer, scheduler, ctc_loss,
                    device: str, epoch: int, *, grad_clip: float, warmup_steps: int,
                    ema: ModelEMA | None = None,
                    max_steps: int | None = None, vocab: Vocab | None = None) -> tuple[float, int]:
    """Run one training epoch (or `max_steps` batches for --dry-run). Returns (avg_loss, n_skipped)."""
    model.train()
    total_loss, n_batches, n_skipped = 0.0, 0, 0

    for step, (features, targets, input_lengths, target_lengths) in enumerate(loader):
        features, targets = features.to(device), targets.to(device)
        log_probs = model(features)  # (batch, T, vocab)
        loss = ctc_loss(log_probs.permute(1, 0, 2), targets, input_lengths, target_lengths)

        if not torch.isfinite(loss):
            n_skipped += 1
            print(f"  WARNING: non-finite loss ({loss.item()}) at epoch {epoch}, "
                  f"batch {n_batches + n_skipped} - skipping")
            continue

        optimizer.zero_grad()
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        if ema is not None:
            ema.update(model)
        if scheduler.last_epoch < warmup_steps:
            scheduler.step()  # warmup only; ReduceLROnPlateau takes over afterward

        total_loss += loss.item()
        n_batches += 1

        if max_steps is not None:
            if vocab is not None:
                preds = ctc_greedy_decode(log_probs.detach(), vocab)
                print(f"[dry-run step {step}] loss={loss.item():.3f} sample_pred={preds[0]!r}")
            if step + 1 >= max_steps:
                break

    return total_loss / max(n_batches, 1), n_skipped


def validate_one_epoch(model: CWDecoder, val_loader: DataLoader, ctc_loss, vocab: Vocab,
                       device: str, decode_check_clips: int) -> tuple[float, float | None, list[tuple[str, str]]]:
    """Evaluate val_loss and spot-check greedy CER on up to `decode_check_clips` clips."""
    model.eval()
    val_loss, val_batches = 0.0, 0
    decode_cer_total, decode_n = 0.0, 0
    decode_examples: list[tuple[str, str]] = []

    with torch.no_grad():
        for features, targets, input_lengths, target_lengths in val_loader:
            features, targets = features.to(device), targets.to(device)
            log_probs = model(features)
            loss = ctc_loss(log_probs.permute(1, 0, 2), targets, input_lengths, target_lengths)
            val_loss += loss.item()
            val_batches += 1

            if decode_check_clips > 0 and decode_n < decode_check_clips:
                preds = ctc_greedy_decode(log_probs.cpu(), vocab)
                offset = 0
                for i, pred in enumerate(preds):
                    tlen = int(target_lengths[i])
                    ref = vocab.decode(targets[offset: offset + tlen].tolist())
                    offset += tlen
                    decode_cer_total += cer(pred, ref)
                    decode_n += 1
                    if len(decode_examples) < 3:
                        decode_examples.append((ref, pred))

    avg_val_loss = val_loss / max(val_batches, 1)
    decode_cer = (decode_cer_total / decode_n) if decode_n > 0 else None
    return avg_val_loss, decode_cer, decode_examples


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the CW CNN-BiLSTM-CTC acoustic decoder.")
    parser.add_argument("--manifest", default=str(DATA_ROOT / "manifests" / "augmented_manifest.csv"))
    parser.add_argument("--vocab", default=str(DATA_ROOT / "manifests" / "vocab.txt"))
    parser.add_argument("--checkpoint-dir", default=str(DATA_ROOT / "checkpoints"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5, help="weight decay (0 to disable)")
    parser.add_argument("--optimizer", default="adamw", choices=["adamw", "adam"],
                        help="optimizer type (adamw uses decoupled weight decay)")
    parser.add_argument("--dropout", type=float, default=0.0,
                        help="dropout on BiLSTM/output head during training (e.g. 0.15)")
    parser.add_argument("--spec-augment", action="store_true",
                        help="apply random time/frequency SpecAugment masking to training spectrograms")
    parser.add_argument("--ema-decay", type=float, default=0.0,
                        help="EMA weight decay (e.g. 0.999) to smooth single-epoch CER spikes (0 = disabled)")
    parser.add_argument("--online-augment", action="store_true",
                        help="apply HF channel augmentation on-the-fly during training instead of pre-rendered WAVs")
    parser.add_argument("--augment-prob-start", type=float, default=0.0,
                        help="starting probability for --online-augment at epoch 1")
    parser.add_argument("--augment-prob-end", type=float, default=0.85,
                        help="final probability for --online-augment after --augment-ramp-epochs")
    parser.add_argument("--augment-ramp-epochs", type=int, default=40,
                        help="epochs over which to smoothly ramp --online-augment probability")
    parser.add_argument("--snr-db-range", default="-3,20",
                        help="min,max SNR in dB for --online-augment")
    parser.add_argument("--warmup-steps", type=int, default=1000, help="linear LR warmup steps (0 to disable)")
    parser.add_argument("--grad-clip", type=float, default=5.0, help="max gradient norm (0 to disable)")
    parser.add_argument("--lr-decay-factor", type=float, default=0.5, help="plateau LR multiplier (0 to disable)")
    parser.add_argument("--lr-decay-patience", type=int, default=5, help="val_loss plateau patience in epochs")
    parser.add_argument("--lr-min", type=float, default=1e-5, help="LR floor that triggers convergence stop")
    parser.add_argument("--decode-check-clips", type=int, default=200,
                        help="held-out clips greedy-decoded each epoch to catch silent CTC collapse (0 to disable)")
    parser.add_argument("--decode-check-threshold", type=float, default=0.5,
                        help="halt training if spot-check CER exceeds this threshold")
    parser.add_argument("--val-fraction", type=float, default=0.02,
                        help="fraction of source recordings held out for validation (0 to disable)")
    parser.add_argument("--seed", type=int, default=0, help="train/val split seed")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--resume-from", default=None, help="checkpoint path to resume from")
    parser.add_argument("--reset-optimizer", action="store_true",
                        help="with --resume-from, load weights only and reset optimizer/schedulers/epoch")
    parser.add_argument("--stop-file", default=str(DATA_ROOT / "STOP_TRAINING"),
                        help="checked once per epoch; if present, removes it and exits cleanly")
    parser.add_argument("--dry-run", action="store_true",
                        help="run 3 CPU batches to smoke-test shapes/loss, then exit without saving")
    return parser


def main():
    args = build_arg_parser().parse_args()
    device = "cpu" if args.dry_run else resolve_device(args.device)
    print(f"device: {device}")

    vocab = Vocab.from_file(args.vocab)
    rows = load_manifest_rows(args.manifest)
    train_rows, val_rows = split_rows_by_source(rows, 0 if args.dry_run else args.val_fraction, args.seed)
    snr_lo, snr_hi = (float(x) for x in args.snr_db_range.split(","))
    dataset = MorseClipDataset(
        train_rows, vocab,
        use_spec_augment=args.spec_augment,
        online_augment_prob=args.augment_prob_start if args.online_augment else 0.0,
        snr_db_range=(snr_lo, snr_hi),
    )
    print(f"dataset: {len(dataset)} train clips, {len(val_rows)} held-out val clips, "
          f"vocab size {len(vocab)} (incl. blank)")

    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=not args.dry_run,
        collate_fn=collate_batch, num_workers=0 if args.dry_run else 8,
    )
    val_loader = (
        DataLoader(MorseClipDataset(val_rows, vocab), batch_size=args.batch_size,
                   shuffle=False, collate_fn=collate_batch)
        if val_rows else None
    )

    model = CWDecoder(vocab_size=len(vocab), dropout=args.dropout).to(device)
    ema = ModelEMA(model, decay=args.ema_decay) if args.ema_decay > 0 else None
    opt_cls = torch.optim.AdamW if args.optimizer == "adamw" else torch.optim.Adam
    optimizer = opt_cls(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    ctc_loss = torch.nn.CTCLoss(blank=0, zero_infinity=True)

    def lr_lambda(step):
        return min(1.0, (step + 1) / args.warmup_steps) if args.warmup_steps > 0 else 1.0

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    plateau_scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=args.lr_decay_factor,
            patience=args.lr_decay_patience, min_lr=args.lr_min,
        )
        if (val_loader is not None and args.lr_decay_factor > 0) else None
    )

    start_epoch = 1
    if args.resume_from:
        ckpt = torch.load(args.resume_from, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        if args.reset_optimizer:
            if ema is not None:
                ema = ModelEMA(model, decay=args.ema_decay)
            print(f"resumed from {args.resume_from} (weights only; optimizer/schedulers reset, epoch=1)")
        else:
            if ema is not None and ckpt.get("ema_state"):
                ema.load_state_dict(ckpt["ema_state"])
            if "optimizer_state" in ckpt:
                optimizer.load_state_dict(ckpt["optimizer_state"])
            if "scheduler_state" in ckpt:
                scheduler.load_state_dict(ckpt["scheduler_state"])
            if plateau_scheduler is not None and ckpt.get("plateau_scheduler_state"):
                plateau_scheduler.load_state_dict(ckpt["plateau_scheduler_state"])
            start_epoch = ckpt.get("epoch", 0) + 1
            print(f"resumed from {args.resume_from}, continuing at epoch {start_epoch}")

    if args.dry_run:
        train_one_epoch(
            model, loader, optimizer, scheduler, ctc_loss, device, epoch=1,
            grad_clip=args.grad_clip, warmup_steps=args.warmup_steps, max_steps=3, vocab=vocab,
        )
        print("dry-run OK: forward/backward/step all completed without error.")
        return

    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    floor_best_val_loss = None
    floor_bad_epochs = 0

    for epoch in range(start_epoch, args.epochs + 1):
        if args.online_augment:
            dataset.online_augment_prob = online_augment_prob_for_epoch(
                epoch, args.augment_prob_start, args.augment_prob_end, args.augment_ramp_epochs,
            )
        epoch_start = time.time()
        avg_loss, n_skipped = train_one_epoch(
            model, loader, optimizer, scheduler, ctc_loss, device, epoch,
            grad_clip=args.grad_clip, warmup_steps=args.warmup_steps, ema=ema,
        )
        elapsed = time.time() - epoch_start

        val_msg = ""
        decode_cer = None
        avg_val_loss = None
        decode_examples: list[tuple[str, str]] = []
        if val_loader is not None:
            eval_model = ema.shadow if ema is not None else model
            avg_val_loss, decode_cer, decode_examples = validate_one_epoch(
                eval_model, val_loader, ctc_loss, vocab, device, args.decode_check_clips,
            )
            val_msg = f"  val_loss={avg_val_loss:.3f}"
            if plateau_scheduler is not None:
                plateau_scheduler.step(avg_val_loss)
            if decode_cer is not None:
                val_msg += f"  decode_cer={decode_cer:.3f}"

        aug_msg = f"  aug_p={dataset.online_augment_prob:.2f}" if args.online_augment else ""
        skip_msg = f"  skipped={n_skipped}" if n_skipped else ""
        cur_lr = optimizer.param_groups[0]["lr"]
        print(f"epoch {epoch}/{args.epochs}  avg_loss={avg_loss:.3f}{val_msg}  "
              f"lr={cur_lr:.2e}{aug_msg}{skip_msg}  ({elapsed:.1f}s)")

        save_checkpoint(checkpoint_dir / f"decoder_epoch{epoch:03d}.pt",
                        model, optimizer, scheduler, plateau_scheduler, epoch, vocab, ema=ema)

        if decode_cer is not None and args.decode_check_threshold > 0 and decode_cer > args.decode_check_threshold:
            print(f"  WARNING: decode CER {decode_cer:.3f} exceeds --decode-check-threshold "
                  f"{args.decode_check_threshold} at epoch {epoch}. Examples: {decode_examples}")
            print(f"Stopping after epoch {epoch} (checkpoint saved) - resume from an earlier checkpoint.")
            write_run_status(checkpoint_dir, "diverged", epoch,
                             f"decode_cer {decode_cer:.3f} exceeded --decode-check-threshold {args.decode_check_threshold}")
            break

        if plateau_scheduler is not None and args.lr_min > 0 and cur_lr <= args.lr_min and avg_val_loss is not None:
            if floor_best_val_loss is None or avg_val_loss < floor_best_val_loss:
                floor_best_val_loss = avg_val_loss
                floor_bad_epochs = 0
            else:
                floor_bad_epochs += 1
            if floor_bad_epochs > args.lr_decay_patience:
                print(f"LR at floor ({args.lr_min:.1e}) for >{args.lr_decay_patience} epochs with no "
                      f"val_loss improvement - stopping cleanly after epoch {epoch}.")
                write_run_status(checkpoint_dir, "converged", epoch,
                                 f"LR at floor {args.lr_min:.1e} for >{args.lr_decay_patience} epochs with no improvement")
                break

        stop_file = Path(args.stop_file)
        if stop_file.exists():
            stop_file.unlink()
            print(f"{stop_file} found - stopping cleanly after epoch {epoch} (checkpoint saved)")
            write_run_status(checkpoint_dir, "stopped_manually", epoch, "stop-file found")
            break
    else:
        write_run_status(checkpoint_dir, "epochs_reached", args.epochs, f"reached --epochs {args.epochs}")

    print(f"Training complete. Checkpoints in {checkpoint_dir}")


if __name__ == "__main__":
    main()
