"""Character n-gram language model with stupid-backoff smoothing and CW lexicon
builder for CTC beam search rescoring.

Trained on the QSO corpus (contest/contact exchanges, prosigns, Q-codes) plus
real ARRL W1AW transcripts. Uppercase-only to match the acoustic model's vocab.

Uses multi-order stupid-backoff (4-gram -> 3-gram -> 2-gram -> 1-gram) so unseen
3-character contexts (common inside unfamiliar callsigns) gracefully fall back
to lower-order statistics instead of a flat uniform distribution. Legacy JSON
files containing only full-order contexts are automatically marginalized on load.

Usage:
  python lm/ngram_lm.py --build              # train from local data, save
  python lm/ngram_lm.py --test "CQ TEST DE"  # show next-char probabilities
"""
import argparse
import json
import math
from pathlib import Path

from dataprep.build_manifest import clean_transcript
from lm.generate_qso_corpus import ARRL_SECTIONS, QCODES, US_STATES
from paths import DATA_ROOT

DEFAULT_LM_PATH = DATA_ROOT / "models" / "ham_char_lm.json"
ORDER = 4            # 4-gram: conditions on up to last 3 characters
SMOOTHING = 0.1      # add-k smoothing for matched contexts
BACKOFF_ALPHA = 0.4  # standard stupid-backoff penalty per order step

# Characters the acoustic model can produce — restrict LM to the same set
# so we never score characters the decoder can't actually emit.
CW_CHARS = set(" ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,?/=-'\"()<>")

CW_PROSIGNS_AND_ABBREVS = {
    "CQ", "DE", "KN", "AR", "SK", "BK", "BT", "TU", "TNX", "TKS",
    "RST", "5NN", "599", "579", "559", "73", "88", "QTH", "NAME",
    "RIG", "ANT", "PWR", "AGN", "PSE", "FB", "ES", "HR", "UR", "WX",
    "OM", "YL", "GM", "GA", "GE", "GL", "TEST", "FD", "POTA", "SOTA",
    "QSO", "QRZ", "QSL", "QRM", "QRN", "QSB", "QSY", "QRT", "QRV",
    "QRP", "QRQ", "QRS", "QRU", "QRX", "CUL", "CUAGN", "HW", "NR",
    "SRI", "CFM", "RPT", "TEMP", "DIPOLE", "YAGI", "VERTICAL",
}


def build_cw_lexicon(active_callsigns: set[str] | None = None) -> set[str]:
    """Build a domain lexicon of CW prosigns, Q-codes, sections, states, and callsigns."""
    lex = set(CW_PROSIGNS_AND_ABBREVS)
    lex.update(QCODES)
    lex.update(ARRL_SECTIONS)
    lex.update(US_STATES)
    if active_callsigns:
        lex.update(active_callsigns)
    return lex


def _preprocess(text: str) -> str:
    return "".join(c for c in text.upper() if c in CW_CHARS)


def _context(prefix: str, ctx_len: int) -> str:
    if ctx_len <= 0:
        return ""
    pad = "\x00" * ctx_len
    return (pad + prefix)[-ctx_len:]


class CharNgramLM:
    """Multi-order stupid-backoff character n-gram language model.

    Caches per-context totals so log_prob() is O(order) inside CTC beam search.
    """

    def __init__(self, order: int = ORDER, smoothing: float = SMOOTHING,
                 backoff_alpha: float = BACKOFF_ALPHA):
        self.order = order
        self.smoothing = smoothing
        self.backoff_alpha = backoff_alpha
        self._log_alpha = math.log(backoff_alpha)
        self._counts: dict[str, dict[str, float]] = {}
        self._context_totals: dict[str, float] = {}
        self._vocab: set[str] = set()

    def _rebuild_totals(self) -> None:
        self._context_totals = {ctx: sum(counts.values()) for ctx, counts in self._counts.items()}

    def _populate_backoff_orders_from_top_order(self) -> None:
        """Backfill lower-order contexts from legacy JSON files that only saved full-order counts."""
        top_len = self.order - 1
        if top_len <= 0 or "" in self._counts:
            return
        lower: dict[str, dict[str, float]] = {}
        for ctx, char_counts in self._counts.items():
            if len(ctx) != top_len:
                continue
            for sub_len in range(top_len):
                sub_ctx = ctx[top_len - sub_len:] if sub_len > 0 else ""
                if "\x00" in sub_ctx and sub_ctx.strip("\x00") == "":
                    # Keep padded start-of-string contexts cleanly aligned.
                    pass
                dst = lower.setdefault(sub_ctx, {})
                for ch, cnt in char_counts.items():
                    dst[ch] = dst.get(ch, 0.0) + cnt
        for sub_ctx, char_counts in lower.items():
            if sub_ctx not in self._counts:
                self._counts[sub_ctx] = char_counts

    def train(self, texts):
        max_ctx = self.order - 1
        for text in texts:
            text = _preprocess(text)
            if not text:
                continue
            padded = "\x00" * max_ctx + text
            for i, char in enumerate(text):
                self._vocab.add(char)
                full_ctx = padded[i: i + max_ctx]
                for ctx_len in range(max_ctx + 1):
                    ctx = full_ctx[max_ctx - ctx_len:] if ctx_len > 0 else ""
                    ctx_counts = self._counts.setdefault(ctx, {})
                    ctx_counts[char] = ctx_counts.get(char, 0) + 1
        self._rebuild_totals()

    def log_prob(self, prefix: str, char: str) -> float:
        """Stupid-backoff log probability of `char` given the tail of `prefix`."""
        if char not in CW_CHARS:
            return math.log(self.smoothing / (self.smoothing * len(CW_CHARS) + 1))
        vocab_size = max(len(self._vocab), 1)
        max_ctx = self.order - 1

        backoff_penalty = 0.0
        for ctx_len in range(max_ctx, -1, -1):
            ctx = _context(prefix, ctx_len)
            counts = self._counts.get(ctx)
            if counts is not None:
                # Prefer a context where `char` was actually observed; otherwise
                # back off to shorter contexts until unigram (ctx_len == 0).
                if char in counts or ctx_len == 0:
                    total = self._context_totals[ctx] + self.smoothing * vocab_size
                    char_count = counts.get(char, 0.0) + self.smoothing
                    return backoff_penalty + math.log(char_count / total)
            backoff_penalty += self._log_alpha

        return backoff_penalty + math.log(1.0 / vocab_size)

    def top_next(self, prefix: str, k: int = 10) -> list[tuple[str, float]]:
        """Return the k most probable next characters given prefix."""
        scored = [(c, self.log_prob(prefix, c)) for c in CW_CHARS if c != "\x00"]
        return sorted(scored, key=lambda x: -x[1])[:k]

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "order": self.order,
            "smoothing": self.smoothing,
            "backoff_alpha": self.backoff_alpha,
            "vocab": sorted(self._vocab),
            "counts": {ctx: counts for ctx, counts in self._counts.items()},
        }
        path.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
        print(f"saved LM to {path} ({len(self._counts)} contexts, {len(self._vocab)} chars)")

    @classmethod
    def load(cls, path=None) -> "CharNgramLM":
        path = Path(path or DEFAULT_LM_PATH)
        if not path.exists():
            raise FileNotFoundError(
                f"LM not found at {path} — run: python lm/ngram_lm.py --build")
        data = json.loads(path.read_text(encoding="utf-8"))
        lm = cls(
            order=data["order"],
            smoothing=data["smoothing"],
            backoff_alpha=data.get("backoff_alpha", BACKOFF_ALPHA),
        )
        lm._vocab = set(data["vocab"])
        lm._counts = data["counts"]
        lm._populate_backoff_orders_from_top_order()
        lm._rebuild_totals()
        return lm


def _iter_training_texts():
    """Yield text strings from all available local training sources."""
    corpus_path = DATA_ROOT / "text_corpus" / "qso_corpus.txt"
    if corpus_path.exists():
        n = 0
        for line in corpus_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                yield line
                n += 1
        print(f"  QSO corpus: {n} lines")
    else:
        print(f"  warning: QSO corpus not found at {corpus_path}")

    arrl_dir = DATA_ROOT / "raw" / "arrl"
    if arrl_dir.exists():
        n = 0
        for txt_path in sorted(arrl_dir.rglob("*.txt")):
            try:
                raw = txt_path.read_text(encoding="utf-8", errors="replace")
                text = clean_transcript(raw)
                if text:
                    yield text
                    n += 1
            except Exception:
                pass
        print(f"  ARRL transcripts: {n} files")
    else:
        print(f"  warning: ARRL transcripts not found at {arrl_dir}")


def build(out_path=None, order=ORDER):
    print(f"building {order}-gram backoff character LM from local training data ...")
    lm = CharNgramLM(order=order)
    lm.train(_iter_training_texts())
    lm.save(out_path or DEFAULT_LM_PATH)
    return lm


def main():
    parser = argparse.ArgumentParser(description="Build or test the ham-domain character n-gram LM.")
    parser.add_argument("--build", action="store_true", help="train from local data and save")
    parser.add_argument("--out", default=str(DEFAULT_LM_PATH))
    parser.add_argument("--order", type=int, default=ORDER)
    parser.add_argument("--test", default=None, metavar="PREFIX",
                        help="show top next-character predictions given this prefix")
    args = parser.parse_args()

    if args.build:
        lm = build(args.out, args.order)
    else:
        lm = CharNgramLM.load(args.out)

    if args.test is not None:
        prefix = args.test
        print(f"\ntop next chars after {prefix!r}:")
        for char, lp in lm.top_next(prefix, k=15):
            print(f"  {char!r}: {math.exp(lp):.4f}")


if __name__ == "__main__":
    main()
