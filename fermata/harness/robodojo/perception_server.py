"""Shared Per-GPU Perception Server for RoboDojo harness: SAM3 + Traced Depth-Anything-V2-Small.

Runs on host in the SAM3 Python environment (`.worktrees/captain_official_325342b/harness/.venv-sam3/bin/python`),
serving containerized RoboDojo Isaac Sim 5.1 workers over `--network host` loopback HTTP:
- `GET /health`
- `POST /perceive_dojo`: returns packed 224x224 binary masks + native 640x480 bboxes/centroids/scores
  for `(cam_head, cam_left_wrist, cam_right_wrist)` AND 224x224 fp16 inverse depth for `cam_head`.
- `POST /detect_2d`: backward-compatible drop-in endpoint matching the standalone SAM3 `/detect_2d` server.
"""

from __future__ import annotations

import argparse
import base64
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
import time
from typing import Any
import urllib.request

for _tk in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "TORCH_NUM_THREADS"):
    os.environ.setdefault(_tk, "2")

import cv2
import numpy as np
from PIL import Image

try:
    import msgpack  # type: ignore
    import msgpack_numpy as _mp_np  # type: ignore

    _mp_np.patch()
    _HAS_MSGPACK = True
except Exception:
    msgpack = None
    _HAS_MSGPACK = False

from fermata.paths import depth_anything_traced, env, sam3_checkpoint

# Interpreter of the SAM3 environment that hosts the perception server (defaults to the current one).
SAM_PYTHON = Path(env("SAM3_PYTHON", sys.executable) or sys.executable)
SAM3_WEIGHTS = sam3_checkpoint()
DEPTH_TRACED_PATH = depth_anything_traced()

DOJO_CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
MASK_SIZE = 224
MIN_SCORE = 0.28
FALLBACK_MIN_SCORE = 0.12
SAM3_INTERNAL_THRESH = 0.10
MAX_INSTANCES = 4
NMS_IOU_THRESH = 0.65
MIN_MASK_PIXELS = 6

PART_SUFFIXES = frozenset(
    {
        "handle",
        "edge",
        "button",
        "hook",
        "lid",
        "knob",
        "rim",
        "top",
        "cap",
        "door",
        "tip",
        "spout",
        "grip",
        "lever",
        "switch",
        "slot",
        "mouth",
        "base",
        "neck",
        "head",
    }
)


def extract_parent_noun_dojo(phrase: str) -> str | None:
    tokens = phrase.replace("_", " ").strip().split()
    if len(tokens) < 2:
        return None
    end = len(tokens)
    while end > 1 and tokens[end - 1].lower() in PART_SUFFIXES:
        end -= 1
    if end == len(tokens):
        return None
    parent = " ".join(tokens[:end]).strip()
    return parent if parent and parent.lower() != phrase.strip().lower() else None


def pack_mask_224(mask: np.ndarray) -> bytes:
    m = (mask > 0).astype(np.uint8)
    if m.shape != (MASK_SIZE, MASK_SIZE):
        m = cv2.resize(m, (MASK_SIZE, MASK_SIZE), interpolation=cv2.INTER_NEAREST)
    return np.packbits(m.reshape(-1)).tobytes()


def unpack_mask_224(packed: bytes) -> np.ndarray:
    bits = np.unpackbits(np.frombuffer(packed, dtype=np.uint8))[: MASK_SIZE * MASK_SIZE]
    return bits.reshape((MASK_SIZE, MASK_SIZE)).astype(np.uint8)


def _extract_top_instances_dojo(
    output: dict[str, Any],
    *,
    orig_w: int,
    orig_h: int,
    min_score: float = MIN_SCORE,
    max_instances: int = MAX_INSTANCES,
    binary_out: bool = False,
) -> list[dict[str, Any]]:
    scores = output["scores"].float().cpu().numpy()
    if len(scores) == 0:
        return []
    order = np.argsort(scores)[::-1]
    sx = float(orig_w) / float(MASK_SIZE)
    sy = float(orig_h) / float(MASK_SIZE)

    kept: list[dict[str, Any]] = []
    kept_masks: list[np.ndarray] = []

    for idx in order:
        sc = float(scores[idx])
        if sc < min_score:
            break
        raw_mask = output["masks"][idx].squeeze(0).cpu().numpy() > 0
        m224 = cv2.resize(raw_mask.astype(np.uint8), (MASK_SIZE, MASK_SIZE), interpolation=cv2.INTER_NEAREST) > 0
        pix = int(m224.sum())
        if pix < MIN_MASK_PIXELS:
            continue
        duplicate = False
        for prev in kept_masks:
            inter = int(np.logical_and(m224, prev).sum())
            if inter > 0:
                union = int(np.logical_or(m224, prev).sum())
                if inter / max(1, union) > NMS_IOU_THRESH:
                    duplicate = True
                    break
        if duplicate:
            continue
        ys, xs = np.nonzero(m224)
        x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
        cx224, cy224 = float(xs.mean()), float(ys.mean())
        bx0, by0, bx1, by1 = x0 * sx, y0 * sy, x1 * sx, y1 * sy
        cx_n, cy_n = cx224 * sx, cy224 * sy
        kept_masks.append(m224)
        packed_m = pack_mask_224(m224)
        item_d: dict[str, Any] = {
            "score": round(sc, 4),
            "bbox_2d": [x0, y0, x1, y1],
            "centroid_2d": [round(cx224, 1), round(cy224, 1)],
            "bbox_xyxy": [round(bx0, 1), round(by0, 1), round(bx1, 1), round(by1, 1)],
            "center_uv": [round(cx_n, 1), round(cy_n, 1)],
            "top_uv": [round(cx_n, 1), round(by0 + 0.15 * max(1.0, by1 - by0), 1)],
            "mask_pixels": pix,
        }
        if binary_out:
            item_d["mask_packed"] = packed_m
        else:
            item_d["mask_packed_b64"] = base64.b64encode(packed_m).decode("ascii")
        kept.append(item_d)
        if len(kept) >= max_instances:
            break

    kept.sort(key=lambda item: (item["centroid_2d"][0], -item["score"]))
    for inst_id, item in enumerate(kept):
        item["instance_id"] = inst_id
    return kept


class SharedPerceptionEngineDojo:
    """In-GPU engine combining SAM3 (bf16) + traced Depth-Anything-V2-Small for RoboDojo."""

    def __init__(
        self,
        *,
        sam3_weights: Path = SAM3_WEIGHTS,
        depth_traced: Path = DEPTH_TRACED_PATH,
        device: str = "cuda:0",
    ) -> None:
        import torch
        from sam3.model.sam3_image_processor import Sam3Processor  # type: ignore
        from sam3.model_builder import build_sam3_image_model  # type: ignore

        self._lock = threading.Lock()
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.sam3_weights = Path(sam3_weights)
        self.depth_traced = Path(depth_traced)

        t0 = time.monotonic()
        self.sam3_model = build_sam3_image_model(
            checkpoint_path=str(self.sam3_weights),
            load_from_HF=False,
            device="cuda" if self.device.type == "cuda" else "cpu",
            eval_mode=True,
        )
        self.sam3_model.to(self.device).eval()
        self.sam3_proc = Sam3Processor(
            self.sam3_model,
            device="cuda" if self.device.type == "cuda" else "cpu",
            confidence_threshold=SAM3_INTERNAL_THRESH,
        )
        self.depth_model = torch.jit.load(str(self.depth_traced), map_location=self.device).eval()
        # Warmup both models once at startup
        dummy = {c: np.zeros((224, 224, 3), dtype=np.uint8) for c in DOJO_CAMERAS}
        _ = self.perceive(dummy, ["object"], need_depth=True)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self.load_seconds = round(time.monotonic() - t0, 3)

    def perceive(
        self,
        images_rgb: dict[str, np.ndarray],
        queries: list[str],
        *,
        need_depth: bool = True,
        min_score: float = MIN_SCORE,
        max_instances: int = MAX_INSTANCES,
        binary_out: bool = False,
    ) -> dict[str, Any]:
        import torch

        t0 = time.monotonic()
        with self._lock, torch.inference_mode():
            inv_depth_b64: str | None = None
            inv_depth_f16: np.ndarray | None = None
            if need_depth and "cam_head" in images_rgb:
                head_raw = np.asarray(images_rgb["cam_head"], dtype=np.uint8)
                head_224 = (
                    cv2.resize(head_raw, (MASK_SIZE, MASK_SIZE), interpolation=cv2.INTER_AREA)
                    if head_raw.shape[:2] != (MASK_SIZE, MASK_SIZE)
                    else head_raw
                )
                inp = (
                    torch.from_numpy(head_224.astype(np.float32) / 255.0)
                    .permute(2, 0, 1)
                    .unsqueeze(0)
                    .to(self.device)
                )
                d_out = self.depth_model(inp)[0].detach().cpu().numpy().astype(np.float16)
                if binary_out:
                    inv_depth_f16 = np.ascontiguousarray(d_out)
                else:
                    inv_depth_b64 = base64.b64encode(np.ascontiguousarray(d_out).tobytes()).decode("ascii")

            detections: dict[str, dict[str, list[dict[str, Any]]]] = {}
            query_meta: dict[str, dict[str, Any]] = {}
            if queries:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
                    cam_states: dict[str, tuple[Any, int, int]] = {}
                    for cam in DOJO_CAMERAS:
                        if cam in images_rgb:
                            arr = np.asarray(images_rgb[cam], dtype=np.uint8)
                            oh, ow = int(arr.shape[0]), int(arr.shape[1])
                            cam_states[cam] = (self.sam3_proc.set_image(Image.fromarray(arr)), ow, oh)

                    for q in queries:
                        clean_q = " ".join(str(q).replace("_", " ").strip().split())[:80]
                        per_cam: dict[str, list[dict[str, Any]]] = {}
                        used_phrase = clean_q
                        used_thresh = float(min_score)
                        used_fallback = False

                        for cam, (st, ow, oh) in cam_states.items():
                            out = self.sam3_proc.set_text_prompt(prompt=clean_q, state=st)
                            per_cam[cam] = _extract_top_instances_dojo(
                                out, orig_w=ow, orig_h=oh, min_score=min_score, max_instances=max_instances, binary_out=binary_out
                            )

                        if not any(per_cam.values()):
                            used_fallback = True
                            used_thresh = FALLBACK_MIN_SCORE
                            for cam, (st, ow, oh) in cam_states.items():
                                out = self.sam3_proc.set_text_prompt(prompt=clean_q, state=st)
                                per_cam[cam] = _extract_top_instances_dojo(
                                    out,
                                    orig_w=ow,
                                    orig_h=oh,
                                    min_score=FALLBACK_MIN_SCORE,
                                    max_instances=max_instances,
                                    binary_out=binary_out,
                                )

                        if not any(per_cam.values()):
                            parent = extract_parent_noun_dojo(clean_q)
                            if parent:
                                used_fallback = True
                                used_phrase = parent
                                for cam, (st, ow, oh) in cam_states.items():
                                    out = self.sam3_proc.set_text_prompt(prompt=parent, state=st)
                                    per_cam[cam] = _extract_top_instances_dojo(
                                        out, orig_w=ow, orig_h=oh, min_score=min_score, max_instances=max_instances, binary_out=binary_out
                                    )
                                if not any(per_cam.values()):
                                    used_thresh = FALLBACK_MIN_SCORE
                                    for cam, (st, ow, oh) in cam_states.items():
                                        out = self.sam3_proc.set_text_prompt(prompt=parent, state=st)
                                        per_cam[cam] = _extract_top_instances_dojo(
                                            out,
                                            orig_w=ow,
                                            orig_h=oh,
                                            min_score=FALLBACK_MIN_SCORE,
                                            max_instances=max_instances,
                                            binary_out=binary_out,
                                        )

                        detections[q] = per_cam
                        query_meta[q] = {
                            "requested_phrase": q,
                            "effective_phrase": used_phrase,
                            "effective_min_score": used_thresh,
                            "used_fallback": used_fallback,
                        }

        if binary_out:
            return {
                "detections": detections,
                "query_meta": query_meta,
                "inv_depth_head_f16": inv_depth_f16,
                "elapsed_s": round(time.monotonic() - t0, 4),
            }
        return {
            "detections": detections,
            "query_meta": query_meta,
            "inv_depth_head_f16_b64": inv_depth_b64,
            "elapsed_s": round(time.monotonic() - t0, 4),
        }


def _decode_rgb_b64(b64_str: str) -> np.ndarray:
    raw = base64.b64decode(b64_str)
    with Image.open(io.BytesIO(raw)) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def _encode_rgb_b64(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(np.asarray(arr, dtype=np.uint8)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def serve_perception_dojo_http(
    engine: SharedPerceptionEngineDojo,
    *,
    host: str = "127.0.0.1",
    port: int = 22200,
) -> None:
    class KeepAliveServer(ThreadingHTTPServer):
        allow_reuse_address = True
        daemon_threads = True

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            try:
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError):
                return

        def _send_mp(self, code: int, payload: dict[str, Any]) -> None:
            assert msgpack is not None
            raw = msgpack.packb(payload, use_bin_type=True)
            try:
                self.send_response(code)
                self.send_header("Content-Type", "application/x-msgpack")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError):
                return

        def do_GET(self) -> None:
            if self.path.rstrip("/") == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "server": "PerceptionServerDojo",
                        "device": str(engine.device),
                        "load_seconds": engine.load_seconds,
                        "has_sam3": True,
                        "has_depth_anything_v2": True,
                        "has_msgpack_binary": _HAS_MSGPACK,
                    },
                )
            else:
                self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            route = self.path.rstrip("/")
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(length) if length > 0 else b""
                if route == "/perceive_msgpack" and _HAS_MSGPACK and msgpack is not None:
                    req = msgpack.unpackb(raw_body, raw=False, strict_map_key=False) if raw_body else {}
                    imgs: dict[str, np.ndarray] = {}
                    # Support zero-copy /dev/shm raw uint8 descriptors OR raw msgpack_numpy uint8 arrays (0 PNG/Base64!)
                    for cam, desc in (req.get("images_shm") or {}).items():
                        arr_mm = np.memmap(str(desc["path"]), dtype=np.uint8, mode="r", shape=tuple(int(d) for d in desc["shape"]))
                        imgs[str(cam)] = np.array(arr_mm, copy=True)
                    for cam, arr in (req.get("images_rgb") or {}).items():
                        if arr is not None:
                            imgs[str(cam)] = np.asarray(arr, dtype=np.uint8)
                    queries = [str(q) for q in (req.get("queries") or [])]
                    resp = engine.perceive(
                        imgs,
                        queries,
                        need_depth=bool(req.get("need_depth", True)),
                        min_score=float(req.get("min_score", MIN_SCORE)),
                        max_instances=int(req.get("max_instances", MAX_INSTANCES)),
                        binary_out=True,
                    )
                    self._send_mp(200, resp)
                    return

                req = json.loads(raw_body.decode("utf-8"))
                if route == "/perceive_dojo":
                    imgs = {cam: _decode_rgb_b64(b64) for cam, b64 in (req.get("images_b64") or {}).items()}
                    queries = [str(q) for q in (req.get("queries") or [])]
                    resp = engine.perceive(
                        imgs,
                        queries,
                        need_depth=bool(req.get("need_depth", True)),
                        min_score=float(req.get("min_score", MIN_SCORE)),
                        max_instances=int(req.get("max_instances", MAX_INSTANCES)),
                    )
                    self._send_json(200, resp)
                elif route == "/detect_2d":
                    rgb = _decode_rgb_b64(req["image_png_b64"])
                    q = str(req["query"])
                    resp = engine.perceive(
                        {"cam_head": rgb},
                        [q],
                        need_depth=False,
                        min_score=float(req.get("score_threshold", MIN_SCORE)),
                        max_instances=int(req.get("max_instances", MAX_INSTANCES)),
                    )
                    dets = (resp["detections"].get(q) or {}).get("cam_head") or []
                    self._send_json(200, {"status": "ok", "detections": dets, "meta": resp["query_meta"].get(q, {})})
                else:
                    self._send_json(404, {"error": f"not_found:{route}"})
            except Exception as exc:
                if route == "/perceive_msgpack" and _HAS_MSGPACK:
                    self._send_mp(500, {"status": "error", "error": f"{type(exc).__name__}: {exc}"})
                else:
                    self._send_json(500, {"status": "error", "error": f"{type(exc).__name__}: {exc}"})

    srv = KeepAliveServer((host, int(port)), Handler)
    print(f"PERCEPTION_DOJO_READY http://{host}:{port} device={engine.device} load={engine.load_seconds}s", flush=True)
    srv.serve_forever()


class PerceptionClientDojo:
    """Zero-PNG/Zero-Base64 HTTP/1.1 Keep-Alive MsgPack client talking to SharedPerceptionServerDojo."""

    def __init__(self, port: int, *, host: str = "127.0.0.1", timeout: float = 60.0) -> None:
        self.host = str(host)
        self.port = int(port)
        self.base_url = f"http://{self.host}:{self.port}"
        self.timeout = float(timeout)
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self._conn: http.client.HTTPConnection | None = None
        self._lock = threading.Lock()

    def _get_conn(self) -> http.client.HTTPConnection:
        if self._conn is None:
            self._conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
        return self._conn

    def _reset_conn(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def health(self) -> dict[str, Any]:
        with self._opener.open(f"{self.base_url}/health", timeout=10.0) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def perceive(
        self,
        queries: list[str],
        images_rgb: dict[str, np.ndarray],
        *,
        need_depth: bool = True,
        min_score: float = MIN_SCORE,
        max_instances: int = MAX_INSTANCES,
    ) -> dict[str, Any]:
        # Fast zero-PNG/zero-Base64 binary MessagePack path over HTTP/1.1 keep-alive
        if _HAS_MSGPACK and msgpack is not None:
            payload_mp = {
                "images_rgb": {
                    cam: np.ascontiguousarray(images_rgb[cam], dtype=np.uint8)
                    for cam in DOJO_CAMERAS
                    if cam in images_rgb and images_rgb[cam] is not None
                },
                "queries": list(queries),
                "need_depth": bool(need_depth),
                "min_score": float(min_score),
                "max_instances": int(max_instances),
            }
            body = msgpack.packb(payload_mp, use_bin_type=True)
            with self._lock:
                for attempt in range(2):
                    try:
                        conn = self._get_conn()
                        conn.request(
                            "POST",
                            "/perceive_msgpack",
                            body=body,
                            headers={"Content-Type": "application/x-msgpack", "Connection": "keep-alive"},
                        )
                        r = conn.getresponse()
                        raw_resp = r.read()
                        if r.status == 200:
                            data = msgpack.unpackb(raw_resp, raw=False, strict_map_key=False)
                            d_f16 = data.get("inv_depth_head_f16")
                            inv_depth_head = (
                                np.asarray(d_f16, dtype=np.float32).reshape(MASK_SIZE, MASK_SIZE)
                                if d_f16 is not None
                                else None
                            )
                            return {
                                "detections": data.get("detections") or {},
                                "query_meta": data.get("query_meta") or {},
                                "inv_depth_head": inv_depth_head,
                                "elapsed_s": float(data.get("elapsed_s", 0.0)),
                            }
                        self._reset_conn()
                        if r.status == 404:
                            break
                        raise RuntimeError(f"Perception /perceive_msgpack HTTP {r.status}")
                    except (http.client.HTTPException, OSError):
                        self._reset_conn()
                        if attempt == 1:
                            break

        # Legacy JSON fallback
        payload = {
            "images_b64": {cam: _encode_rgb_b64(images_rgb[cam]) for cam in DOJO_CAMERAS if cam in images_rgb and images_rgb[cam] is not None},
            "queries": list(queries),
            "need_depth": bool(need_depth),
            "min_score": float(min_score),
            "max_instances": int(max_instances),
        }
        req = urllib.request.Request(
            f"{self.base_url}/perceive_dojo",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self._opener.open(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        det_out: dict[str, dict[str, list[dict[str, Any]]]] = {}
        for q, per_cam in (data.get("detections") or {}).items():
            det_out[q] = {}
            for cam, insts in per_cam.items():
                conv = []
                for inst in insts:
                    item = dict(inst)
                    b64_m = item.pop("mask_packed_b64", None)
                    if b64_m is not None:
                        item["mask_packed"] = base64.b64decode(b64_m)
                    conv.append(item)
                det_out[q][cam] = conv

        inv_depth_head = None
        if data.get("inv_depth_head_f16_b64"):
            raw = base64.b64decode(data["inv_depth_head_f16_b64"])
            inv_depth_head = np.frombuffer(raw, dtype=np.float16).reshape(MASK_SIZE, MASK_SIZE).astype(np.float32)

        return {
            "detections": det_out,
            "query_meta": data.get("query_meta") or {},
            "inv_depth_head": inv_depth_head,
            "elapsed_s": float(data.get("elapsed_s", 0.0)),
        }

    def close(self) -> None:
        self._reset_conn()


class PerceptionDojoPool:
    """Manage 1+ SharedPerceptionServerDojo processes on host GPUs."""

    def __init__(
        self,
        gpus: list[int],
        *,
        log_dir: Path,
        base_port: int = 22200,
        sam_python: Path = SAM_PYTHON,
        sam3_weights: Path = SAM3_WEIGHTS,
        depth_traced: Path = DEPTH_TRACED_PATH,
    ) -> None:
        self.gpus = [int(g) for g in gpus]
        self.log_dir = Path(log_dir)
        self.base_port = int(base_port)
        self.sam_python = Path(sam_python)
        self.sam3_weights = Path(sam3_weights)
        self.depth_traced = Path(depth_traced)
        self.procs: dict[int, tuple[int, subprocess.Popen[Any] | None, Any]] = {}

    @staticmethod
    def _is_healthy(port: int) -> bool:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with socket.create_connection(("127.0.0.1", int(port)), timeout=0.5):
                with opener.open(f"http://127.0.0.1:{int(port)}/health", timeout=2.0) as resp:
                    if resp.status == 200:
                        body = json.loads(resp.read().decode("utf-8"))
                        return bool(body.get("has_depth_anything_v2", False))
        except Exception:
            pass
        return False

    def start(self, ready_timeout_s: float = 180.0) -> dict[int, int]:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        script = str(Path(__file__).resolve())
        port_map: dict[int, int] = {}
        pending: dict[int, tuple[int, subprocess.Popen[Any]]] = {}
        for idx, g in enumerate(self.gpus):
            port = self.base_port + idx
            port_map[g] = port
            if self._is_healthy(port):
                self.procs[g] = (port, None, None)
                continue
            lf = (self.log_dir / f"percep_dojo_gpu{g}_p{port}.log").open("wb")
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = str(g)
            env["OMP_NUM_THREADS"] = "2"
            env["MKL_NUM_THREADS"] = "2"
            env["OPENBLAS_NUM_THREADS"] = "2"
            env["NUMEXPR_NUM_THREADS"] = "2"
            env["TORCH_NUM_THREADS"] = "2"
            env["no_proxy"] = "127.0.0.1,localhost,::1"
            extra_pp = os.environ.get("FERMATA_PERCEPTION_PYTHONPATH", "")
            if extra_pp:
                env["PYTHONPATH"] = f"{extra_pp}:{env.get('PYTHONPATH', '')}".rstrip(":")
            cmd = [
                str(self.sam_python),
                "-u",
                script,
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--sam3-weights",
                str(self.sam3_weights),
                "--depth-traced",
                str(self.depth_traced),
            ]
            p = subprocess.Popen(
                cmd,
                env=env,
                stdout=lf,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            self.procs[g] = (port, p, lf)
            pending[g] = (port, p)

        deadline = time.monotonic() + ready_timeout_s
        while pending:
            for g in list(pending.keys()):
                port, p = pending[g]
                if p.poll() is not None:
                    self.stop()
                    raise RuntimeError(f"PerceptionServerDojo GPU {g} port {port} exited rc={p.returncode}")
                if self._is_healthy(port):
                    pending.pop(g, None)
            if pending:
                if time.monotonic() > deadline:
                    self.stop()
                    raise TimeoutError(f"PerceptionServerDojo timed out on GPUs {sorted(pending.keys())}")
                time.sleep(0.5)
        return port_map

    def stop(self) -> None:
        for _, (_, p, lf) in self.procs.items():
            if p is not None and p.poll() is None:
                try:
                    os.killpg(os.getpgid(p.pid), signal.SIGTERM)
                except Exception:
                    p.terminate()
        for _, (_, p, lf) in self.procs.items():
            if p is not None:
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(os.getpgid(p.pid), signal.SIGKILL)
                    except Exception:
                        p.kill()
                    p.wait()
            if lf is not None:
                try:
                    lf.close()
                except Exception:
                    pass
        self.procs.clear()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=22200)
    p.add_argument("--sam3-weights", type=Path, default=SAM3_WEIGHTS)
    p.add_argument("--depth-traced", type=Path, default=DEPTH_TRACED_PATH)
    args = p.parse_args()
    engine = SharedPerceptionEngineDojo(
        sam3_weights=args.sam3_weights,
        depth_traced=args.depth_traced,
        device="cuda:0",
    )
    serve_perception_dojo_http(engine, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
