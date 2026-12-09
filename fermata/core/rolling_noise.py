"""Benchmark-agnostic blake2b rolling flow noise for flow-matching (PI) action heads.

Every System 1 flow pass draws its initial noise from a seed derived deterministically from
``(episode_key, episode_seed, replan_idx)`` with ``hashlib.blake2b(digest_size=8)`` (little-endian,
63-bit). :func:`rolling_noise_scope` forks the global CPU/CUDA RNG for the duration of the pass, seeds
it, and restores it afterwards, so

* identical replans reproduce bit-exactly (Gate 0 / golden-cache replay), and
* the caller's global RNG state is never changed (safe under concurrent multi-worker serving).
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
from typing import Any, Iterator, Sequence

DEFAULT_SALT = "fermata_flow_noise"


def derive_rolling_seed(episode_key: str, episode_seed: int | str, replan_idx: int, *, salt: str = DEFAULT_SALT) -> int:
    """Deterministic non-negative 63-bit seed via blake2b (8-byte little-endian digest)."""
    key = f"{salt}|{episode_key}|{episode_seed}|{int(replan_idx)}".encode("utf-8")
    digest = hashlib.blake2b(key, digest_size=8).digest()
    return int.from_bytes(digest, byteorder="little", signed=False) & ((1 << 63) - 1)


@contextmanager
def rolling_noise_scope(
    episode_key: str,
    episode_seed: int | str,
    replan_idx: int,
    *,
    salt: str = DEFAULT_SALT,
    devices: Sequence[Any] | None = None,
) -> Iterator[int]:
    """Seed torch's RNG inside an isolated ``fork_rng`` scope; yields the derived seed."""
    import torch

    seed = derive_rolling_seed(episode_key, episode_seed, replan_idx, salt=salt)
    if devices is None:
        devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=list(devices)):
        torch.manual_seed(seed)
        yield seed
