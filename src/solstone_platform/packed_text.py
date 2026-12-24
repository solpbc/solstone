# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 sol pbc

"""Shorten one language's installer text with a list of the pieces it repeats.

The installer has to stay under the size released updaters accept, and every
language adds a full set of messages. Each repeated piece is stored once, and
two characters stand for it wherever it appears. A stored piece can hold other
pieces. The installer puts them back with shell string operations alone, so
reading a language needs no extra tool and runs none of its text.
"""

from collections import Counter
from functools import lru_cache
import heapq

RECORD = "\x1c"
WORD = "\x1d"
GROUP = "\x19"
# Control characters a message can't contain. Those that change a terminal's
# state, that bash 3.2 keeps for itself, or that end a file are left out.
LEADS = "\x02\x03\x04\x06\x10\x12\x14\x15\x16\x17\x18"
CODES = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz!#%+,-./:;<=>@_~^"
CAPACITY = len(LEADS) * len(CODES)
RESERVED = frozenset(LEADS + WORD + GROUP)
CODE_SIZE = 2

Symbol = str | int


def _order(symbol: Symbol) -> tuple[int, int]:
    return (1, symbol) if isinstance(symbol, int) else (0, ord(symbol))


def _size(symbols: list[Symbol]) -> int:
    return sum(CODE_SIZE if isinstance(symbol, int) else len(symbol.encode("utf-8")) for symbol in symbols)


def _join_repeated_pairs(text: str) -> tuple[list[Symbol], dict[int, list[Symbol]]]:
    """Replace the most repeated neighbors with a new piece until none repeats enough."""
    sequence: list[Symbol] = list(text)
    pieces: dict[int, list[Symbol]] = {}
    while True:
        counts = Counter(pair for pair in zip(sequence, sequence[1:]) if RECORD not in pair)
        frequent = heapq.nsmallest(
            12,
            (pair for pair, count in counts.items() if count > 2),
            key=lambda pair: (-counts[pair], _order(pair[0]), _order(pair[1])),
        )
        if not frequent:
            return sequence, pieces
        joined: dict[tuple[Symbol, Symbol], int] = {}
        taken: set[Symbol] = set()
        for pair in frequent:
            if taken.isdisjoint(pair):
                taken.update(pair)
                joined[pair] = len(pieces)
                pieces[len(pieces)] = list(pair)
        shorter: list[Symbol] = []
        index = 0
        while index < len(sequence):
            piece = joined.get((sequence[index], sequence[index + 1])) if index + 1 < len(sequence) else None
            shorter.append(sequence[index] if piece is None else piece)
            index += 1 if piece is None else 2
        sequence = shorter


def _uses(sequence: list[Symbol], pieces: dict[int, list[Symbol]]) -> Counter:
    uses = Counter(symbol for symbol in sequence if isinstance(symbol, int))
    for body in pieces.values():
        uses.update(symbol for symbol in body if isinstance(symbol, int))
    return uses


def _drop_pieces_that_cost_more(
    sequence: list[Symbol], pieces: dict[int, list[Symbol]],
) -> tuple[list[Symbol], dict[int, list[Symbol]]]:
    while True:
        uses = _uses(sequence, pieces)
        saved = {
            piece: uses[piece] * (_size(body) - CODE_SIZE) - _size(body) - len(WORD)
            for piece, body in pieces.items()
        }
        worst = sorted(pieces, key=lambda piece: (saved[piece], piece))
        losing = sum(1 for piece in worst if saved[piece] <= 0)
        # Dropping a piece changes what the others save, so go a quarter at a time.
        count = max((losing + 3) // 4, len(pieces) - CAPACITY)
        if count <= 0:
            return sequence, pieces
        dropped = set(worst[:count])

        def spell(symbols: list[Symbol]) -> list[Symbol]:
            out: list[Symbol] = []
            for symbol in symbols:
                out.extend(spell(pieces[symbol]) if symbol in dropped else [symbol])
            return out

        sequence, pieces = spell(sequence), {
            piece: spell(body) for piece, body in pieces.items() if piece not in dropped
        }


@lru_cache(maxsize=None)
def pack_text(text: str) -> str:
    """The pieces, then the records. The caller's text starts at the first record mark."""
    if not RESERVED.isdisjoint(text):
        raise ValueError("text contains a character the packing uses")
    sequence, pieces = _drop_pieces_that_cost_more(*_join_repeated_pairs(text))
    uses = _uses(sequence, pieces)
    # The reader walks to a piece, so the most used ones go first.
    ordered = sorted(pieces, key=lambda piece: (-uses[piece], piece))
    codes = {
        piece: LEADS[index // len(CODES)] + CODES[index % len(CODES)] for index, piece in enumerate(ordered)
    }

    def write(symbols: list[Symbol]) -> str:
        return "".join(codes[symbol] if isinstance(symbol, int) else symbol for symbol in symbols)

    groups = [
        WORD.join(write(pieces[piece]) for piece in ordered[start:start + len(CODES)])
        for start in range(0, len(ordered), len(CODES))
    ]
    packed = GROUP.join(groups) + RECORD + write(sequence)
    if unpack_text(packed) != text:
        raise ValueError("packed text does not read back")
    return packed


def unpack_text(packed: str) -> str:
    """What the installer's reader does, for the build to check itself against."""
    listed, _, body = packed.partition(RECORD)
    words = [group.split(WORD) for group in listed.split(GROUP)]
    out: list[str] = []
    pending = list(reversed(body))
    while pending:
        char = pending.pop()
        if char in LEADS:
            pending.extend(reversed(words[LEADS.index(char)][CODES.index(pending.pop())]))
        else:
            out.append(char)
    return "".join(out)
