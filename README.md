# morse-ai

Real-time CW decoder and operating console. Listens to your radio's audio
output, decodes Morse code as it arrives, and suggests the next transmission
in an editable field — press Enter to key it out as CW.

Works for **ARRL Field Day** (contest exchange), **normal HF contacts**
(RST, name, QTH), and **rag chewing** (decoder and logging active; response
field pre-fills the other station's callsign so you can type from there).

## Hardware you need

- An HF radio capable of CW
- Audio from the radio into the computer (built-in USB audio such as the
  IC-7300, or a USB sound card connected to audio out)
- Optional: a serial/USB connection for CW keying via RTS or DTR (`--key-line
  rts` or `--key-line dtr`). Without a serial port, the console runs in
  receive + assist + logging mode.

## Installation

**Python 3.10 or later required** (3.11+ recommended for `--config` TOML files).

```bash
git clone https://github.com/desmando/morse-ai.git
cd morse-ai
python -m venv .venv

# Windows
.venv\Scripts\activate
# Mac/Linux
source .venv/bin/activate

# Lightweight ONNX CPU inference (no PyTorch needed):
pip install -e ".[onnx]"

# Or for PyTorch (.pt checkpoints / training):
pip install -e .
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or cu124 for NVIDIA GPU
```

Installing with `pip install -e .` registers five CLI commands:
- `morse-ai` — full operating console (`inference/tui.py`)
- `morse-decode` — standalone streaming CW decoder (`inference/realtime_decode.py`)
- `morse-fcc-sync` — download/index the FCC active US callsign database (`inference/fcc_uls.py`)
- `morse-log` — summarize ADIF logs and export ARRL Field Day Cabrillo 3.0 (`lm/adif_log.py`)
- `morse-capture-tci` — capture real off-air HF CW audio + NCDXF/W1AW manifests via RHR LocalMate / TCI (`dataprep/capture_tci.py`)

## Get the model

Trained model weights are not checked into git. Download a `.onnx` or `.pt`
model from the [Releases page](../../releases) and pass it via `--checkpoint`.

Both `.pt` checkpoints and newly exported `.onnx` models embed the character
vocabulary directly, so no separate `vocab.txt` or `MORSE_AI_DATA` setup is
required for inference. (Legacy checkpoints can still pass `--vocab`.)

Logs and optional data default to `C:\morse-ai-data` on Windows or
`~/morse-ai-data` on macOS/Linux; override with `MORSE_AI_DATA`.

## Station config file (recommended)

Generate a `station.toml` interactively with the setup wizard (or copy
`station.example.toml`), then launch with a single command:

```bash
morse-ai --init-config station.toml
morse-ai --config station.toml

# Override any field from the CLI:
morse-ai --config station.toml --mode contact
```

## Optional: FCC callsign verification

Downloads the FCC active amateur license database (~175 MB zip) and builds a
local index so decoded US callsigns not matching an active license are flagged
in the transcript:

```bash
morse-fcc-sync --download
```

## Operating modes

### Field Day

```bash
morse-ai --checkpoint /path/to/model.onnx \
    --my-call W1ABC --my-class 3A --my-section ENY
```

### Normal HF contact

```bash
morse-ai --checkpoint /path/to/model.onnx \
    --mode contact --my-call W1ABC --my-name Mike --my-qth "Chicago IL"
```

### Rag chew

```bash
morse-ai --checkpoint /path/to/model.onnx \
    --mode ragchew --my-call W1ABC
```

### Dry-run keying, audio-file replay & testing without hardware

```bash
# List available audio devices and serial ports
morse-ai --list-devices --list-ports

# Replay a recorded .wav/.mp3 file through the full live TUI (no radio needed)
morse-ai --checkpoint /path/to/model.onnx --audio-file recording.wav --realtime-replay \
    --my-call W1ABC --my-class 3A --my-section ENY

# Dry-run CAT keying (logs key-down/up timestamps cleanly into the transcript pane)
morse-ai --checkpoint /path/to/model.onnx --serial-port COM5 --cat-dry-run \
    --my-call W1ABC --my-class 3A --my-section ENY

# Fake-decode mode (no radio, audio device, or checkpoint needed)
morse-ai --fake-decode --mode contact \
    --my-call W1ABC --my-name Mike --my-qth "Chicago IL"
```

## TUI controls & slash commands

- **Live status bar**: shows operating mode, currently tracked station &
  exchange, band/frequency, live audio level (dBFS) & detected CW pitch in Hz,
  TX WPM, and total QSO count (restored from your ADIF log on restart).
- **Edit protection**: incoming decodes never overwrite a response you have
  started editing; new suggestions appear in the hint bar and can be pulled in
  with `Ctrl+R`.
- **Signal & decoding controls**:
  - `--tone-hz 650 --tone-lock-bw 150` (or `/tone 650` live) locks tone tracking
    around your radio's CW sidetone pitch so louder adjacent QRM cannot hijack
    the crop window.
  - `--min-tone-snr-db 6.0` suppresses phantom character hallucinations during
    pure-static pauses.
  - `--lm <ham_char_lm.json> --lm-weight 0.3 --lm-beta 0.2 --lexicon-bonus 1.0`
    enables multi-order stupid-backoff LM beam search with cross-window prefix
    carryover and word-boundary boosting for CW prosigns, ARRL sections, and
    active FCC US callsigns.
- **Low-latency silence flush & live preview**: pass `--silence-flush 1.2`
  (optionally with `--silence-margin-db 6.0` for adaptive noise-floor tracking
  on noisy HF bands) to flush buffered audio early on pauses, and `--live-preview`
  to show a tentative preview of the trailing buffer between commits.
- **Hotkeys**:
  - `F1` / `F2` / `F3` / `F4` — fill response with CQ / Exchange / AGN? / 73 macro (customizable under `[macros]` in `station.toml`)
  - `F5` / `F6` — step TX speed down / up by `--tx-wpm-step`
  - `Enter` — transmit response (or execute slash command)
  - `Esc` — abort transmission in progress (forces key up)
  - `Tab` / `Shift+Tab` — cycle focus (including the scrollable transcript pane)
  - `Ctrl+R` — apply latest auto-suggestion into the response field
  - `Ctrl+L` — manually log the current QSO
  - `Ctrl+X` — clear the current QSO state
  - `Ctrl+Q` / `Ctrl+C` — quit
- **Slash commands** (typed in the response box, never keyed over CW):
  - `/band 20m` (or `/band clear`) — set manual band for non-Icom rigs
  - `/wpm 22` — set transmit WPM directly
  - `/match` — match your TX WPM to the heard station's estimated RX WPM
  - `/tone 650` (or `/tone auto`) — lock/unlock CW pitch tracking live
  - `/mode field-day|contact|ragchew` — switch operating mode live
  - `/log` — log current QSO immediately
  - `/clear` — clear current QSO state
  - `/stats` — show total QSOs, per-band unique counts, WPM, and CI-V state
  - `/civ` (or `/rig`) — re-enable / retry frequency polling
  - `/help` — show commands and hotkeys

## Frequency polling (Icom CI-V & Hamlib `rigctld`)

After sign-off (or when checking duplicates), frequency polling reads the
operating frequency via either:
- **Hamlib `rigctld`** (any radio brand — Yaesu, Kenwood, Elecraft, Icom, Flex,
  SDRs): pass `--rigctld 127.0.0.1:4532` (works even without a serial keyer).
- **Icom CI-V** (default over the CAT serial port, address `0x94` for IC-7300).

On rigs without either, pass `--no-civ` and optionally `--band 20m` (or `/band 20m`).
If frequency polling times out, auto-polling pauses automatically so decoding isn't
stalled, and QSOs still log cleanly to ADIF.

## RemoteHamRadio (LocalMate / TCI) live operating & real-data capture

Install the optional `websockets` extra (`pip install -e ".[tci]"`), enable **TCI**
in RHR LocalMate (`Tools → Integrations → TCI`, default `ws://127.0.0.1:40001`),
and connect directly without virtual soundcards or COM ports:

```bash
# Live operating over RHR LocalMate (RX audio + VFO freq + CW keying)
morse-ai --checkpoint /path/to/model.onnx --tci ws://127.0.0.1:40001 \
    --my-call W1ABC --my-class 3A --my-section ENY

# Capture auto-labeled real-HF NCDXF/IARU beacon clips (10s UTC slots, 22 WPM)
morse-capture-tci --ncdxf --band 20m --duration 180

# Capture a scheduled W1AW CW broadcast over real HF propagation
morse-capture-tci --tune-w1aw 40m --duration 600 --segment-seconds 60
```

## Log summary & Cabrillo export

```bash
# Print QSO totals, unique callsigns, per-band breakdown, and duplicate count
morse-log --adif /path/to/qso_log.adi --summary

# Export an ARRL Field Day Cabrillo 3.0 log
morse-log --adif /path/to/qso_log.adi --cabrillo field_day.cbr \
    --my-call W1ABC --my-class 3A --my-section ENY
```

## Running tests & lint

```bash
pip install -e ".[dev]"
ruff check .
pytest
```
