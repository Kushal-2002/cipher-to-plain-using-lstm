from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class CharVocab:
    stoi: dict[str, int]
    itos: list[str]
    pad_token: str = "<pad>"

    @property
    def pad_id(self) -> int:
        return self.stoi[self.pad_token]

    def encode(self, text: str) -> list[int]:
        return [self.stoi.get(ch, self.pad_id) for ch in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos[i] for i in ids if i != self.pad_id)


def build_char_vocab(texts: list[str]) -> CharVocab:
    chars = sorted(set("".join(texts)))
    itos = ["<pad>"] + chars
    stoi = {ch: i for i, ch in enumerate(itos)}
    return CharVocab(stoi=stoi, itos=itos)


def chunk_sequence(ids: list[int], seq_len: int) -> torch.Tensor:
    n = len(ids) // seq_len
    if n == 0:
        raise ValueError("Sequence too short for the provided seq_len.")
    trimmed = ids[: n * seq_len]
    return torch.tensor(trimmed, dtype=torch.long).view(n, seq_len)


@dataclass
class TokenVocab:
    stoi: dict[str, int]
    itos: list[str]
    pad_token: str = "<pad>"
    unk_token: str = "<unk>"

    @property
    def pad_id(self) -> int:
        return self.stoi[self.pad_token]

    @property
    def unk_id(self) -> int:
        return self.stoi[self.unk_token]

    def encode(self, tokens: list[str]) -> list[int]:
        return [self.stoi.get(tok, self.unk_id) for tok in tokens]

    def decode(self, ids: list[int]) -> list[str]:
        return [self.itos[i] for i in ids if i != self.pad_id]


def build_token_vocab(tokens: list[str]) -> TokenVocab:
    uniq = sorted(set(tokens))
    itos = ["<pad>", "<unk>"] + uniq
    stoi = {tok: i for i, tok in enumerate(itos)}
    return TokenVocab(stoi=stoi, itos=itos)


def parse_cipher_tokens(cipher_text: str) -> list[str]:
    digits = "".join(ch for ch in cipher_text if ch.isdigit())
    tokens: list[str] = []
    i = 0
    while i < len(digits):
        if digits[i] == "9":
            tokens.append("9")
            i += 1
        else:
            if i + 1 >= len(digits):
                break
            tokens.append(digits[i : i + 2])
            i += 2
    return tokens


def simple_word_tokenize(text: str) -> list[str]:
    return text.strip().split()


@dataclass
class WordVocab:
    stoi: dict[str, int]
    itos: list[str]
    pad_token: str = "<pad>"
    unk_token: str = "<unk>"
    mask_token: str = "<mask>"

    @property
    def pad_id(self) -> int:
        return self.stoi[self.pad_token]

    @property
    def unk_id(self) -> int:
        return self.stoi[self.unk_token]

    @property
    def mask_id(self) -> int:
        return self.stoi[self.mask_token]

    def encode(self, tokens: list[str]) -> list[int]:
        return [self.stoi.get(tok, self.unk_id) for tok in tokens]

    def decode(self, ids: list[int]) -> list[str]:
        return [self.itos[i] for i in ids if i != self.pad_id]


def build_word_vocab(tokens: list[str], min_freq: int = 1, max_vocab_size: int | None = None) -> WordVocab:
    freq: dict[str, int] = {}
    for tok in tokens:
        freq[tok] = freq.get(tok, 0) + 1

    if max_vocab_size is not None and max_vocab_size <= 0:
        raise ValueError("max_vocab_size must be > 0 when provided")

    # Deterministic order: sort by frequency desc, then token asc.
    kept = [(w, c) for w, c in freq.items() if c >= min_freq]
    kept.sort(key=lambda x: (-x[1], x[0]))
    if max_vocab_size is not None:
        kept = kept[:max_vocab_size]
    words = [w for w, _ in kept]

    itos = ["<pad>", "<unk>", "<mask>"] + words
    stoi = {w: i for i, w in enumerate(itos)}
    return WordVocab(stoi=stoi, itos=itos)
