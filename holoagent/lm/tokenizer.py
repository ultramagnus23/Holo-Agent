"""Byte-level BPE tokenizer with no third-party dependency.

Byte-level means every input can be encoded (no unknown tokens): text is first turned into
UTF-8 bytes, each byte is mapped to a printable character (the GPT-2 table), and merges are
learned on top. The saved files are the standard ones:

* ``vocab.json`` and ``merges.txt`` (GPT-2 format), and
* ``tokenizer.json`` in the Hugging Face ``tokenizers`` format,

so a bundle can be loaded later by ``transformers`` or converted for llama.cpp. Training is
pure Python and meant for a sample of the corpus (tens of megabytes), not all of it.

Pre-tokenization uses a simplified GPT-2 pattern with ASCII letter classes, because the
standard library ``re`` has no Unicode property classes. Non-ASCII letters still encode
(byte-level), they just merge less well.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path

PAT = re.compile(r"'(?:[sdmt]|ll|ve|re)| ?[A-Za-z]+| ?[0-9]{1,3}| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+")
SPECIAL_TOKENS = ("<|bos|>", "<|eos|>", "<|pad|>")


@lru_cache(maxsize=1)
def bytes_to_unicode() -> dict[int, str]:
    """GPT-2's reversible byte -> printable character table."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs], strict=True))


def _to_symbols(word: str) -> tuple[str, ...]:
    table = bytes_to_unicode()
    return tuple(table[b] for b in word.encode("utf-8"))


class BPETokenizer:
    def __init__(self, vocab: dict[str, int], merges: list[tuple[str, str]], special: tuple[str, ...] = SPECIAL_TOKENS):
        self.vocab = vocab
        self.merges = merges
        self.ranks = {pair: i for i, pair in enumerate(merges)}
        self.special = {s: vocab[s] for s in special}
        self.inv = {i: s for s, i in vocab.items()}
        self.byte_dec = {c: b for b, c in bytes_to_unicode().items()}
        self._cache: dict[str, list[int]] = {}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @property
    def bos_id(self) -> int:
        return self.special["<|bos|>"]

    @property
    def eos_id(self) -> int:
        return self.special["<|eos|>"]

    @property
    def pad_id(self) -> int:
        return self.special["<|pad|>"]

    # ---------------------------------------------------------------- training
    @classmethod
    def train(cls, texts: Iterable[str], vocab_size: int = 16384, min_frequency: int = 2) -> BPETokenizer:
        """Learn merges from ``texts`` until the vocabulary reaches ``vocab_size``."""
        base = sorted(set(bytes_to_unicode().values()))
        n_merges = vocab_size - len(base) - len(SPECIAL_TOKENS)
        if n_merges < 0:
            raise ValueError(f"vocab_size must be at least {len(base) + len(SPECIAL_TOKENS)}")
        words: Counter[tuple[str, ...]] = Counter()
        for t in texts:
            for w in PAT.findall(t):
                words[_to_symbols(w)] += 1
        seqs = [list(w) for w in words]
        freq = list(words.values())
        pairs: Counter[tuple[str, str]] = Counter()
        where: defaultdict[tuple[str, str], set[int]] = defaultdict(set)
        for i, s in enumerate(seqs):
            for a, b in zip(s, s[1:], strict=False):
                pairs[(a, b)] += freq[i]
                where[(a, b)].add(i)
        merges: list[tuple[str, str]] = []
        for _ in range(n_merges):
            if not pairs:
                break
            best, count = max(pairs.items(), key=lambda kv: (kv[1], kv[0]))
            if count < min_frequency:
                break
            merges.append(best)
            new = best[0] + best[1]
            for i in list(where[best]):
                s = seqs[i]
                f = freq[i]
                for a, b in zip(s, s[1:], strict=False):  # remove old pair counts
                    pairs[(a, b)] -= f
                    if pairs[(a, b)] <= 0:
                        del pairs[(a, b)]
                    where[(a, b)].discard(i)
                j, out = 0, []
                while j < len(s):
                    if j < len(s) - 1 and s[j] == best[0] and s[j + 1] == best[1]:
                        out.append(new)
                        j += 2
                    else:
                        out.append(s[j])
                        j += 1
                seqs[i] = out
                for a, b in zip(out, out[1:], strict=False):
                    pairs[(a, b)] += f
                    where[(a, b)].add(i)
            where.pop(best, None)
        vocab: dict[str, int] = {}
        for tok in base:
            vocab[tok] = len(vocab)
        for a, b in merges:
            vocab.setdefault(a + b, len(vocab))
        for s in SPECIAL_TOKENS:
            vocab[s] = len(vocab)
        return cls(vocab, merges)

    # ---------------------------------------------------------------- encoding
    def _bpe(self, word: str) -> list[int]:
        hit = self._cache.get(word)
        if hit is not None:
            return hit
        sym = list(_to_symbols(word))
        while len(sym) > 1:
            ranked = [(self.ranks.get((a, b), 1 << 30), i) for i, (a, b) in enumerate(zip(sym, sym[1:], strict=False))]
            r, i = min(ranked)
            if r == 1 << 30:
                break
            sym[i : i + 2] = [sym[i] + sym[i + 1]]
        ids = [self.vocab[s] for s in sym]
        if len(self._cache) < 200_000:
            self._cache[word] = ids
        return ids

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        out = [self.bos_id] if add_bos else []
        for w in PAT.findall(text):
            out.extend(self._bpe(w))
        if add_eos:
            out.append(self.eos_id)
        return out

    def decode(self, ids: Iterable[int]) -> str:
        special = set(self.special.values())
        chars = "".join(self.inv[i] for i in ids if i not in special)
        return bytes(self.byte_dec[c] for c in chars).decode("utf-8", errors="replace")

    # ---------------------------------------------------------------- files
    def save(self, directory: str | Path) -> list[str]:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        (d / "vocab.json").write_text(json.dumps(self.vocab, ensure_ascii=False), encoding="utf-8")
        (d / "merges.txt").write_text(
            "#version: 0.2\n" + "".join(f"{a} {b}\n" for a, b in self.merges), encoding="utf-8"
        )
        hf = {
            "version": "1.0",
            "truncation": None,
            "padding": None,
            "added_tokens": [
                {
                    "id": self.vocab[s],
                    "content": s,
                    "single_word": False,
                    "lstrip": False,
                    "rstrip": False,
                    "normalized": False,
                    "special": True,
                }
                for s in SPECIAL_TOKENS
            ],
            "normalizer": None,
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True},
            "post_processor": None,
            "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
            "model": {
                "type": "BPE",
                "dropout": None,
                "unk_token": None,
                "continuing_subword_prefix": None,
                "end_of_word_suffix": None,
                "fuse_unk": False,
                "byte_fallback": False,
                "vocab": self.vocab,
                "merges": [f"{a} {b}" for a, b in self.merges],
            },
        }
        (d / "tokenizer.json").write_text(json.dumps(hf, ensure_ascii=False), encoding="utf-8")
        (d / "tokenizer_config.json").write_text(
            json.dumps(
                {
                    "tokenizer_class": "PreTrainedTokenizerFast",
                    "bos_token": "<|bos|>",
                    "eos_token": "<|eos|>",
                    "pad_token": "<|pad|>",
                    "model_max_length": 1 << 20,
                }
            ),
            encoding="utf-8",
        )
        return ["vocab.json", "merges.txt", "tokenizer.json", "tokenizer_config.json"]

    @classmethod
    def load(cls, directory: str | Path) -> BPETokenizer:
        d = Path(directory)
        vocab = json.loads((d / "vocab.json").read_text(encoding="utf-8"))
        lines = (d / "merges.txt").read_text(encoding="utf-8").splitlines()
        merges = [tuple(line.split(" ")) for line in lines if line and not line.startswith("#version")]
        return cls(vocab, [(a, b) for a, b in merges])
