"""Small exact binary-linear-code kernel used by independent semantic verifiers."""

from __future__ import annotations


def binary_rank(rows: tuple[int, ...]) -> int:
    """Return GF(2) rank by deterministic Gaussian elimination on integer bit rows."""
    pivots: dict[int, int] = {}
    for row in rows:
        value = row
        while value:
            pivot = value.bit_length() - 1
            if pivot in pivots:
                value ^= pivots[pivot]
            else:
                pivots[pivot] = value
                break
    return len(pivots)


def binary_codewords(rows: tuple[int, ...]) -> tuple[int, ...]:
    """Enumerate the finite linear span in deterministic coefficient order."""
    return tuple(_xor_selected(rows, coefficient) for coefficient in range(1 << len(rows)))


def _xor_selected(rows: tuple[int, ...], coefficient: int) -> int:
    word = 0
    for index, row in enumerate(rows):
        if coefficient & (1 << index):
            word ^= row
    return word
