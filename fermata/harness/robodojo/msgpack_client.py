"""Keep-alive HTTP/1.1 MsgPack RPC Client for DualModeWallXServer."""

from __future__ import annotations

import http.client
from typing import Any

import msgpack
import msgpack_numpy as m

m.patch()


class MsgPackRPCClient:
    """Persistent keep-alive MsgPack RPC client supporting /reset_episode, /predict_s1, /probe_turn0, /decide_code."""

    def __init__(self, host: str = "127.0.0.1", port: int = 22100, *, timeout_s: float = 180.0) -> None:
        self.host = str(host)
        self.port = int(port)
        self.timeout_s = float(timeout_s)
        self._conn: http.client.HTTPConnection | None = None

    def _ensure_conn(self) -> http.client.HTTPConnection:
        if self._conn is None:
            self._conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout_s)
        return self._conn

    def _call(self, method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        body = msgpack.packb(payload, use_bin_type=True) if payload is not None else b""
        headers = {"Content-Type": "application/x-msgpack", "Connection": "keep-alive"}
        last_exc: Exception | None = None
        for _ in range(2):
            try:
                conn = self._ensure_conn()
                conn.request(method, path, body=body if method == "POST" else None, headers=headers)
                resp = conn.getresponse()
                raw = resp.read()
                if resp.status != 200:
                    raise RuntimeError(f"HTTP {resp.status} on {path}: {raw[:300]!r}")
                return msgpack.unpackb(raw, raw=False, strict_map_key=False)
            except Exception as exc:
                last_exc = exc
                self.close()
        assert last_exc is not None
        raise last_exc

    def health(self) -> dict[str, Any]:
        return self._call("GET", "/health")

    def reset_episode(self, episode_id: str, task_id: str, *, episode_seed: int | str = 0) -> dict[str, Any]:
        return self._call(
            "POST",
            "/reset_episode",
            {"episode_id": str(episode_id), "task_id": str(task_id), "episode_seed": episode_seed},
        )

    def predict_s1(self, req: dict[str, Any]) -> dict[str, Any]:
        return self._call("POST", "/predict_s1", req)

    def probe_turn0(self, req: dict[str, Any]) -> dict[str, Any]:
        return self._call("POST", "/probe_turn0", req)

    def decide_code(self, req: dict[str, Any]) -> dict[str, Any]:
        return self._call("POST", "/decide_code", req)

    def decide_code_batch(self, req: dict[str, Any]) -> dict[str, Any]:
        return self._call("POST", "/decide_code_batch", req)

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None


__all__ = ["MsgPackRPCClient"]
