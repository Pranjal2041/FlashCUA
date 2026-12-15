"""Client side of the server's raw-frame transports (vllm/multimodal/media/image.py): key frames and lossless deltas."""
import struct
import zlib

import numpy as np

MIME = "image/x-raw-rgb"


def key_frame(cur: np.ndarray, key: str, deflate: bool = True) -> tuple[str, bytes]:
    """(media type, payload) of a whole frame, kept by the server under `key`."""
    h, w, _ = cur.shape
    raw = cur.tobytes()
    if deflate:
        return f"{MIME};width={w};height={h};key={key};enc=zlib", zlib.compress(raw, 1)
    return f"{MIME};width={w};height={h};key={key}", raw


def delta_frame(cur: np.ndarray, prev: np.ndarray, key: str, base: str, tile: int = 32) -> tuple[str, bytes, float]:
    """(media type, payload, share of tiles changed) of `cur` as the tiles that differ from `prev` (the server's `base`)."""
    h, w, _ = cur.shape
    th, tw = h // tile, w // tile
    tc = cur.reshape(th, tile, tw, tile, 3).swapaxes(1, 2)
    tp = prev.reshape(th, tile, tw, tile, 3).swapaxes(1, 2)
    mask = np.zeros((th, tw), bool)
    for y in range(th):  # a band of tiles at a time: one comparison of the band, per-tile only where it differs
        diff = cur[y * tile:(y + 1) * tile] != prev[y * tile:(y + 1) * tile]
        if diff.any():
            mask[y] = diff.reshape(tile, tw, tile, 3).any(axis=(0, 2, 3))
    n = int(mask.sum())
    data = np.ascontiguousarray(tc[mask]).tobytes() if n else b""
    flags = 0
    if len(data) > 2048:
        z = zlib.compress(data, 1)
        if len(z) < 0.9 * len(data):
            data, flags = z, 1
    payload = b"RTD1" + struct.pack("<HHI", tile, flags, n) + np.packbits(mask.ravel(), bitorder="little").tobytes() + data
    return f"{MIME};width={w};height={h};key={key};base={base}", payload, n / (th * tw)
