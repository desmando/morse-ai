"""Character n-gram language model for CTC beam search rescoring.

Trained on the QSO corpus (contest/contact exchanges, prosigns, Q-codes) plus
real ARRL W1AW transcripts. Uppercase-only to match the acoustic model's vocab.

Usage:
  python lm/ngram_lm.py --build              # train from local data, save
  python lm/ngram_lm.py --test "CQ TEST DE"  # show next-char probabilities
"""
import argparse
import json
import math
from pathlib import Path

from dataprep.build_manifest import clean_transcript
from paths import DATA_ROOT

DEFAULT_LM_PATH = DATA_ROOT / "models" / "ham_char_lm.json"
ORDER = 4           # 4-gram: conditions on last 3 characters
SMOOTHING = 0.1     # add-k smoothing; small k keeps counts dominant

# Characters the acoustic model can produce — restrict LM to the same set
# so we never score characters the decoder can't actually emit.
CW_CHARS = set(" ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,?/=-'\"()<>")


def _preprocess(text: str) -> str:
    return "".join(c for c in text.upper() if c in CW_CHARS)


def _context(prefix: str, order: int) -> str:
    pad = "\x00" * (order - 1)
    full = pad + prefix
    return full[-(order - 1):]


class CharNgramLM:
    """Smoothed character n-gram language model.

    Caches per-context totals so log_prob() is O(1) inside CTC beam search.
    """

    def __init__(self, order: int = ORDER, smoothing: float = SMOOTHING):
        self.order = order
        self.smoothing = smoothing
        self._counts: dict[str, dict[str, float]] = {}
        self._context_totals: dict[str, float] = {}
        self._vocab: set[str] = set()

    def _rebuild_totals(self) -> None:
        self._context_totals = {ctx: sum(counts.values()) for ctx, counts in self._counts.items()}

    def train(self, texts):
        for text in texts:
            text = _preprocess(text)
            if not text:
                continue
            padded = "\x00" * (self.order - 1) + text
            for i, char in enumerate(text):
                ctx = padded[i: i + self.order - 1]
                self._vocab.add(char)
                ctx_counts = self._counts.setdefault(ctx, {})
                ctx_counts[char] = ctx_counts.get(char, 0) + 1
        self._rebuild_totals()

    def log_prob(self, prefix: str, char: str) -> float:
        """Log probability of char given the tail of prefix."""
        if char not in CW_CHARS:
            return math.log(self.smoothing / (self.smoothing * len(CW_CHARS) + 1))
        vocab_size = max(len(self._vocab), 1)
        ctx = _context(prefix, self.order)
        counts = self._counts.get(ctx)
        if counts is None:
            return math.log(1.0 / vocab_size)
        total = self._context_totals[ctx] + self.smoothing * vocab_size
        char_count = counts.get(char, 0) + self.smoothing
        return math.log(char_count / total)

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
        lm = cls(order=data["order"], smoothing=data["smoothing"])
        lm._vocab = set(data["vocab"])
        lm._counts = data["counts"]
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
    print(f"building {order}-gram character LM from local training data ...")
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
