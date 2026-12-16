# inference/

Real-time CW decode, operating session controller, and live TUI console.

- **`tui.py`** (`morse-ai`): Full-screen `prompt_toolkit` operating console
  with scrollable transcript, live QSO/tone/band status strip, edit-protected
  response input, hotkeys, and slash commands.
- **`session.py`**: Pure, thread-safe `OperatingSession` / `QsoState` /
  `StationConfig` controller (handles QSO state, responders, FCC verification,
  duplicate checks, slash commands, TOML config loading, and ADIF/JSONL logs).
- **`realtime_decode.py`** (`morse-decode`): Standalone streaming CW decoder
  supporting both `.onnx` (CPU via `onnxruntime`, no PyTorch required) and
  `.pt` checkpoints with embedded vocabularies.
- **`cat_keyer.py`**: Thread-safe RTS/DTR CW keying and Icom CI-V frequency
  polling with configurable `log_fn` for dry-run logging inside the TUI.
- **`rig_control.py`**: Minimal Hamlib `rigctld` TCP client for rig-agnostic
  frequency/mode polling (`--rigctld 127.0.0.1:4532`).
- **`fcc_uls.py`** (`morse-fcc-sync`): Downloads and indexes active US amateur
  callsigns from the FCC ULS bulk archive.
