"""FrodoKEM framing and decapsulation.

Eight by eight matrices over a small modulus.  The public matrix A is uniform
and derived from the seed in the public key; the secret and error matrices are
narrow (values zero to three).  A public key is a sixteen byte seed followed by
B packed as big endian sixteen bit entries; a ciphertext is C1 and C2, each
packed the same way.

Encapsulation samples three narrow matrices from one seed, builds
C1 = Sp * A + Ep and V = Sp * B + Epp, hides eight message bytes in the high bit
of V entries, and seals the shared secret from message, ciphertext and public
key.  Decapsulation rebuilds the narrow secret from the seed, subtracts
S * C1 from C2, reads the message bits back, and refuses a ciphertext whose
residuals stray further than the error bound.
"""

from __future__ import annotations

import hashlib

ERROR = "invalid frodokem object"

N = 8
Q = 2048
HALF = Q // 2
QUARTER = Q // 4
SEED_LEN = 16
MU_LEN = (N * N) // 8
PK_LEN = SEED_LEN + 2 * N * N
CT_LEN = 2 * (2 * N * N)
BOUND = 256
SMALL = 4

STAGES = ["parse", "key", "sample", "ciphertext", "decode", "verdict"]


def parameters():
    """Sizes of the toy parameter set."""
    return {
        "n": N,
        "q": Q,
        "seed_len": SEED_LEN,
        "mu_len": MU_LEN,
        "pk_len": PK_LEN,
        "ct_len": CT_LEN,
        "bound": BOUND,
        "stages": list(STAGES),
    }


def matrix(seed, label=b"A"):
    """Uniform matrix, sixteen bit little endian samples reduced into the ring."""
    stream = hashlib.shake_128(bytes(label) + b"|" + bytes(seed)).digest(2 * N * N)
    rows = []
    for row in range(N):
        cells = []
        for column in range(N):
            offset = 2 * (row * N + column)
            cells.append(int.from_bytes(stream[offset : offset + 2], "little") % Q)
        rows.append(cells)
    return rows


def small(seed, label=b"E"):
    """Narrow matrix with entries between zero and three."""
    stream = hashlib.shake_128(bytes(label) + b"|" + bytes(seed)).digest(N * N)
    return [
        [stream[row * N + column] & (SMALL - 1) for column in range(N)]
        for row in range(N)
    ]


def multiply(left, right):
    """Matrix product reduced into the ring."""
    rows = []
    for row in range(N):
        cells = []
        for column in range(N):
            total = sum(left[row][k] * right[k][column] for k in range(N))
            cells.append(total % Q)
        rows.append(cells)
    return rows


def _combine(left, right, sign):
    return [
        [(left[row][column] + sign * right[row][column]) % Q for column in range(N)]
        for row in range(N)
    ]


def add(left, right):
    """Entry wise sum in the ring."""
    return _combine(left, right, 1)


def subtract(left, right):
    """Entry wise difference in the ring."""
    return _combine(left, right, -1)


def pack(matrix_value):
    """Big endian sixteen bit entries, row major."""
    return b"".join(
        value.to_bytes(2, "big") for row in matrix_value for value in row
    )


def unpack(blob):
    """Row major matrix from packed entries."""
    data = bytes(blob)
    return [
        [
            int.from_bytes(data[2 * (row * N + column) : 2 * (row * N + column) + 2], "big")
            for column in range(N)
        ]
        for row in range(N)
    ]


def _in_ring(matrix_value):
    return all(0 <= value < Q for row in matrix_value for value in row)


def encode_pk(seed, b_matrix):
    """Seed and packed B."""
    seed_bytes = bytes(seed)
    if len(seed_bytes) != SEED_LEN:
        raise ValueError(ERROR)
    return seed_bytes + pack(b_matrix)


def decode_pk(public_key):
    """Split a public key, insisting on the exact width and entry range."""
    data = bytes(public_key)
    if len(data) != PK_LEN:
        raise ValueError(ERROR)
    seed = data[:SEED_LEN]
    b_matrix = unpack(data[SEED_LEN:])
    if not _in_ring(b_matrix):
        raise ValueError(ERROR)
    return {"seed": seed, "b": b_matrix}


def encode_ct(c1, c2):
    """Two packed matrices, C1 first."""
    return pack(c1) + pack(c2)


def decode_ct(ciphertext):
    """Split a ciphertext, insisting on the exact width and entry range."""
    data = bytes(ciphertext)
    if len(data) != CT_LEN:
        raise ValueError(ERROR)
    c1 = unpack(data[: 2 * N * N])
    c2 = unpack(data[2 * N * N :])
    if not _in_ring(c1) or not _in_ring(c2):
        raise ValueError(ERROR)
    return {"c1": c1, "c2": c2}


def keygen(seed_a, seed_s):
    """Public and secret material from two seeds."""
    if len(bytes(seed_a)) != SEED_LEN or len(bytes(seed_s)) != SEED_LEN:
        raise ValueError(ERROR)
    a_matrix = matrix(seed_a, b"A")
    secret = small(seed_s, b"S")
    noise = small(seed_s, b"E")
    b_matrix = add(multiply(a_matrix, secret), noise)
    return {
        "pk": encode_pk(seed_a, b_matrix),
        "sk": bytes(seed_s),
        "b": b_matrix,
    }


def _bits(message):
    bits = []
    for byte in bytes(message):
        for shift in range(7, -1, -1):
            bits.append((byte >> shift) & 1)
    return bits


def _pack_bits(bits):
    out = bytearray()
    for start in range(0, len(bits), 8):
        value = 0
        for bit in bits[start : start + 8]:
            value = (value << 1) | bit
        out.append(value)
    return bytes(out)


def seal(message, ciphertext, public_key):
    """Shared secret over message, ciphertext and public key."""
    return hashlib.shake_256(
        b"ss|" + bytes(message) + bytes(ciphertext) + bytes(public_key)
    ).digest(32)


def encapsulate(public_key, seed):
    """Ciphertext and shared secret for one public key and seed."""
    spec = decode_pk(public_key)
    a_matrix = matrix(spec["seed"], b"A")
    secret = small(seed, b"Sp")
    error = small(seed, b"Ep")
    noise = small(seed, b"Epp")
    c1 = add(multiply(secret, a_matrix), error)
    v_matrix = add(multiply(secret, spec["b"]), noise)
    message = hashlib.shake_128(b"mu|" + bytes(seed)).digest(MU_LEN)
    bits = _bits(message)
    c2 = [
        [
            (v_matrix[row][column] + (HALF if bits[row * N + column] else 0)) % Q
            for column in range(N)
        ]
        for row in range(N)
    ]
    ciphertext = encode_ct(c1, c2)
    return {
        "ct": ciphertext,
        "mu": message,
        "ss": seal(message, ciphertext, bytes(public_key)),
        "c1": c1,
        "c2": c2,
    }


def decapsulate(public_key, secret_key, ciphertext):
    """Every stage in order; a refusal keeps only the stages it reached."""
    return _session(public_key, secret_key, ciphertext)


def _session(public_key, secret_key, ciphertext):
    stages = list(STAGES)
    result = {
        "state": "rejected",
        "stage": "parse",
        "reason": "",
        "stages": ["parse"],
        "mu": None,
        "ss": None,
        "digest": None,
    }
    try:
        spec = decode_pk(public_key)
    except ValueError:
        result["reason"] = "bad_public_key"
        return result

    result["stage"] = "key"
    if len(bytes(secret_key)) != SEED_LEN:
        result["stages"] = stages[:2]
        result["reason"] = "bad_secret_key"
        return result

    result["stage"] = "sample"
    secret = small(secret_key, b"S")
    for row in secret:
        for value in row:
            if not 0 <= value < SMALL:
                result["stages"] = stages[:3]
                result["reason"] = "bad_sample"
                return result

    result["stage"] = "ciphertext"
    try:
        parts = decode_ct(ciphertext)
    except ValueError:
        result["stages"] = stages[:4]
        result["reason"] = "bad_ciphertext"
        return result
    residual = subtract(parts["c2"], multiply(parts["c1"], secret))
    bits = []
    worst = 0
    for row in range(N):
        for column in range(N):
            value = residual[row][column] % Q
            bit = 1 if QUARTER <= value <= 3 * QUARTER else 0
            bits.append(bit)
            ideal = HALF if bit else 0
            distance = abs(value - ideal)
            if distance > Q - distance:
                distance = Q - distance
            if distance > worst:
                worst = distance
    if worst > BOUND:
        result["stages"] = stages[:4]
        result["reason"] = "too_much_noise"
        return result

    result["stage"] = "decode"
    message = _pack_bits(bits)
    if len(message) != MU_LEN:
        result["stages"] = stages[:5]
        result["reason"] = "bad_length"
        return result

    result["state"] = "decapsulated"
    result["stage"] = "verdict"
    result["stages"] = stages
    result["mu"] = message
    result["ss"] = seal(message, bytes(ciphertext), bytes(public_key))
    result["digest"] = hashlib.sha256(
        message + bytes(ciphertext) + bytes(public_key)
    ).digest()
    return result