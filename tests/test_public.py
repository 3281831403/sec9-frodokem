"""Public smoke tests for the FrodoKEM framing."""

from __future__ import annotations

import pytest

from frodokem import (
    BOUND,
    CT_LEN,
    MU_LEN,
    N,
    PK_LEN,
    Q,
    SEED_LEN,
    STAGES,
    decode_ct,
    decode_pk,
    decapsulate,
    encapsulate,
    encode_pk,
    keygen,
    matrix,
    multiply,
    parameters,
)

SEED_A = b"\xa1" * SEED_LEN
SEED_S = b"\xa2" * SEED_LEN
SEED_E = b"\xa3" * SEED_LEN


def setup():
    pair = keygen(SEED_A, SEED_S)
    sealed = encapsulate(pair["pk"], SEED_E)
    return pair, sealed


def shift_c2(ciphertext, delta):
    data = bytearray(ciphertext)
    for offset in range(2 * N * N, len(data), 2):
        value = (int.from_bytes(data[offset : offset + 2], "big") + delta) % Q
        data[offset : offset + 2] = value.to_bytes(2, "big")
    return bytes(data)


def test_key_and_seed_widths() -> None:
    pair = keygen(SEED_A, SEED_S)
    assert len(pair["pk"]) == PK_LEN == SEED_LEN + 2 * N * N
    with pytest.raises(ValueError):
        decode_pk(pair["pk"] + b"\x00")
    with pytest.raises(ValueError):
        decode_pk(pair["pk"][:-2])
    with pytest.raises(ValueError):
        encode_pk(SEED_A[: SEED_LEN - 1], pair["b"])
    with pytest.raises(ValueError):
        keygen(SEED_A[:8], SEED_S)
    assert parameters()["pk_len"] == PK_LEN


def test_uniform_matrix_and_reduced_product() -> None:
    cells = [value for row in matrix(SEED_A) for value in row]
    assert max(cells) >= 256
    assert max(cells) < Q and min(cells) >= 0
    assert matrix(SEED_A) != matrix(SEED_A, b"B")
    product = multiply(matrix(SEED_A), matrix(SEED_S))
    assert all(0 <= value < Q for row in product for value in row)
    assert product != multiply(matrix(SEED_A), matrix(SEED_S, b"B"))


def test_ciphertext_width_and_entries() -> None:
    pair, sealed = setup()
    assert len(sealed["ct"]) == CT_LEN == 4 * N * N
    with pytest.raises(ValueError):
        decode_ct(sealed["ct"] + b"\x00")
    with pytest.raises(ValueError):
        decode_ct(sealed["ct"][:-2])
    broken = bytearray(sealed["ct"])
    broken[2 * N * N] = 0x7F
    with pytest.raises(ValueError):
        decode_ct(bytes(broken))
    parts = decode_ct(sealed["ct"])
    assert len(parts["c1"]) == N and len(parts["c2"]) == N


def test_public_key_entries_and_keygen_window() -> None:
    pair = keygen(SEED_A, SEED_S)
    broken = bytearray(pair["pk"])
    broken[SEED_LEN : SEED_LEN + 2] = (Q + 5).to_bytes(2, "big")
    with pytest.raises(ValueError):
        decode_pk(bytes(broken))
    with pytest.raises(ValueError):
        keygen(SEED_A, SEED_S + b"\x00")
    good = decode_pk(pair["pk"])
    assert good["seed"] == SEED_A and len(good["b"]) == N


def test_round_trip_and_noise_bound() -> None:
    pair, sealed = setup()
    opened = decapsulate(pair["pk"], pair["sk"], sealed["ct"])
    assert opened["state"] == "decapsulated"
    assert opened["stages"] == STAGES
    assert opened["mu"] == sealed["mu"] and len(opened["mu"]) == MU_LEN
    assert opened["ss"] == sealed["ss"]
    assert opened["digest"] is not None
    noisy = decapsulate(pair["pk"], pair["sk"], shift_c2(sealed["ct"], Q // 4))
    assert (noisy["stage"], noisy["reason"]) == ("ciphertext", "too_much_noise")
    assert noisy["ss"] is None
    assert BOUND == 256 and parameters()["bound"] == BOUND