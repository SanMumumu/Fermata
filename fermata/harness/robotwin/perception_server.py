"""Shared Per-GPU Perception Server (Fermata harness): hosts SAM3 + traced Depth-Anything-V2-Small.

Runs in the SAM3 Python environment (zero transformers dependency) so multiple concurrent
simulator workers per GPU share a single loaded SAM3 + Depth-Anything-V2-Small instance,
cutting per-episode grounding cold-start from ~6 s to < 0.15 s and saving ~3.7 GiB VRAM/worker.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
import urllib.request

import cv2
import numpy as np
from PIL import Image

from fermata.paths import depth_anything_traced, env, sam3_checkpoint

CAMERAS = ("head_camera", "left_camera", "right_camera")
SAM3_WEIGHTS = sam3_checkpoint()
DEPTH_TRACED_PATH = depth_anything_traced()
# Interpreter of the SAM3 environment that hosts the perception server (defaults to the current one).
SAM3_PYTHON = env("SAM3_PYTHON", sys.executable)

MASK_SIZE = 224
MIN_SCORE = 0.30
FALLBACK_MIN_SCORE = 0.12
SAM3_INTERNAL_THRESH = 0.10
MAX_INSTANCES = 3
NMS_IOU_THRESH = 0.65
MIN_MASK_PIXELS = 8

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


def extract_parent_noun(phrase: str) -> str | None:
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


def _extract_top_instances_torch(
    output: dict[str, Any],
    *,
    min_score: float = MIN_SCORE,
    max_instances: int = MAX_INSTANCES,
) -> list[dict[str, Any]]:
    scores = output["scores"].float().cpu().numpy()
    if len(scores) == 0:
        return []
    order = np.argsort(scores)[::-1]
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
        kept_masks.append(m224)
        kept.append(
            {
                "score": round(sc, 4),
                "bbox_2d": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
                "centroid_2d": [round(float(xs.mean()), 1), round(float(ys.mean()), 1)],
                "mask_pixels": pix,
                "mask_packed_b64": base64.b64encode(pack_mask_224(m224)).decode("ascii"),
            }
        )
        if len(kept) >= max_instances:
            break

    kept.sort(key=lambda item: (item["centroid_2d"][0], -item["score"]))
    for inst_id, item in enumerate(kept):
        item["instance_id"] = inst_id
    return kept


class SharedPerceptionEngine:
    """In-GPU engine combining SAM3 (bf16) + traced Depth-Anything-V2-Small."""

    def __init__(
        self,
        *,
        sam3_weights: Path = SAM3_WEIGHTS,
        depth_traced: Path = DEPTH_TRACED_PATH,
        device: str = "cuda:0",
    ) -> None:
        import torch
        from sam3 import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor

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
        # Warmup BOTH depth and SAM3 once so any dtype/device issue fails fast at startup
        dummy_rgb = {c: np.zeros((224, 224, 3), dtype=np.uint8) for c in CAMERAS}
        _ = self.perceive(dummy_rgb, ["object"], need_depth=True)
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
    ) -> dict[str, Any]:
        import torch

        t0 = time.monotonic()
        with self._lock, torch.inference_mode():
            inv_depth_b64: str | None = None
            if need_depth and "head_camera" in images_rgb:
                head_rgb = np.asarray(images_rgb["head_camera"], dtype=np.float32) / 255.0
                inp = torch.from_numpy(head_rgb).permute(2, 0, 1).unsqueeze(0).to(self.device)
                d_out = self.depth_model(inp)[0].detach().cpu().numpy().astype(np.float16)
                inv_depth_b64 = base64.b64encode(np.ascontiguousarray(d_out).tobytes()).decode("ascii")

            detections: dict[str, dict[str, list[dict[str, Any]]]] = {}
            query_meta: dict[str, dict[str, Any]] = {}
            if queries:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
                    cam_states = {}
                    for cam in CAMERAS:
                        if cam in images_rgb:
                            cam_states[cam] = self.sam3_proc.set_image(
                                Image.fromarray(np.asarray(images_rgb[cam], dtype=np.uint8))
                            )
                    for q in queries:
                        per_cam: dict[str, list[dict[str, Any]]] = {}
                        used_phrase = q
                        used_thresh = float(min_score)
                        used_fallback = False

                        for cam, st in cam_states.items():
                            out = self.sam3_proc.set_text_prompt(prompt=q, state=st)
                            per_cam[cam] = _extract_top_instances_torch(out, min_score=min_score)

                        if not any(per_cam.values()):
                            used_fallback = True
                            used_thresh = FALLBACK_MIN_SCORE
                            for cam, st in cam_states.items():
                                out = self.sam3_proc.set_text_prompt(prompt=q, state=st)
                                per_cam[cam] = _extract_top_instances_torch(out, min_score=FALLBACK_MIN_SCORE)

                        if not any(per_cam.values()):
                            parent = extract_parent_noun(q)
                            if parent:
                                used_fallback = True
                                used_phrase = parent
                                for cam, st in cam_states.items():
                                    out = self.sam3_proc.set_text_prompt(prompt=parent, state=st)
                                    per_cam[cam] = _extract_top_instances_torch(out, min_score=min_score)
                                if not any(per_cam.values()):
                                    used_thresh = FALLBACK_MIN_SCORE
                                    for cam, st in cam_states.items():
                                        out = self.sam3_proc.set_text_prompt(prompt=parent, state=st)
                                        per_cam[cam] = _extract_top_instances_torch(out, min_score=FALLBACK_MIN_SCORE)

                        detections[q] = per_cam
                        query_meta[q] = {
                            "requested_phrase": q,
                            "effective_phrase": used_phrase,
                            "effective_min_score": used_thresh,
                            "used_fallback": used_fallback,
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


def serve_perception_http(engine: SharedPerceptionEngine, *, host: str = "127.0.0.1", port: int = 20250) -> None:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "device": str(engine.device),
                        "load_seconds": engine.load_seconds,
                        "has_sam3": True,
                        "has_depth_anything_v2": True,
                    },
                )
            else:
                self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            if self.path != "/perceive":
                self._send_json(404, {"error": "not_found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                imgs = {cam: _decode_rgb_b64(b64) for cam, b64 in (req.get("images_b64") or {}).items()}
                queries = [str(q) for q in (req.get("queries") or [])]
                need_depth = bool(req.get("need_depth", True))
                min_score = float(req.get("min_score", MIN_SCORE))
                resp = engine.perceive(imgs, queries, need_depth=need_depth, min_score=min_score)
                self._send_json(200, resp)
            except Exception as exc:
                self._send_json(500, {"error": f"{type(exc).__name__}: {exc}"})

    server = ThreadingHTTPServer((host, int(port)), Handler)
    print(f"[SharedPerceptionServer] READY http://{host}:{port} device={engine.device} load={engine.load_seconds}s", flush=True)
    server.serve_forever()


class SharedPerceptionClient:
    """Drop-in perception client calling per-GPU SharedPerceptionServer over localhost HTTP."""

    def __init__(self, port: int, *, host: str = "127.0.0.1", timeout: float = 60.0) -> None:
        self.url = f"http://{host}:{int(port)}/perceive"
        self.health_url = f"http://{host}:{int(port)}/health"
        self.timeout = float(timeout)
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def health(self) -> dict[str, Any]:
        with self._opener.open(self.health_url, timeout=10.0) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def perceive(
        self,
        queries: list[str],
        images: dict[str, np.ndarray],
        *,
        need_depth: bool = True,
        min_score: float = MIN_SCORE,
    ) -> dict[str, Any]:
        payload = {
            "images_b64": {cam: _encode_rgb_b64(images[cam]) for cam in CAMERAS if cam in images},
            "queries": list(queries),
            "need_depth": bool(need_depth),
            "min_score": float(min_score),
        }
        req = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self._opener.open(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        # Decode base64 packed masks back to bytes so downstream decoders match OpenVocabGrounderCore format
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

        inv_depth_head: np.ndarray | None = None
        if data.get("inv_depth_head_f16_b64"):
            raw = base64.b64decode(data["inv_depth_head_f16_b64"])
            inv_depth_head = np.frombuffer(raw, dtype=np.float16).reshape(MASK_SIZE, MASK_SIZE).astype(np.float32)

        return {
            "detections": det_out,
            "query_meta": data.get("query_meta") or {},
            "inv_depth_head": inv_depth_head,
            "elapsed_s": float(data.get("elapsed_s", 0.0)),
        }

    def query(self, queries: list[str], images: dict[str, np.ndarray]) -> dict[str, Any]:
        return self.perceive(queries, images, need_depth=True)

    def close(self) -> None:
        return


class PerceptionServerPool:
    """Manage 1 SharedPerceptionServer per GPU across GPUs 0..7."""

    def __init__(
        self,
        *,
        gpus: list[int],
        log_dir: Path,
        percep_base: int = 20250,
    ) -> None:
        self.gpus = [int(g) for g in gpus]
        self.log_dir = Path(log_dir)
        self.percep_base = int(percep_base)
        self.procs: dict[int, subprocess.Popen] = {}
        self.log_files: dict[int, Any] = {}

    def port_for_gpu(self, gpu: int) -> int:
        return self.percep_base + int(gpu)

    def start(self, ready_timeout_s: float = 180.0) -> None:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        script_path = str(Path(__file__).resolve())
        for g in self.gpus:
            port = self.port_for_gpu(g)
            lf = (self.log_dir / f"percep_gpu{g}.log").open("w", encoding="utf-8")
            self.log_files[g] = lf
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = str(g)
            env["PYTHONUNBUFFERED"] = "1"
            p = subprocess.Popen(
                [str(SAM3_PYTHON), "-u", script_path, "--port", str(port)],
                env=env,
                stdout=lf,
                stderr=subprocess.STDOUT,
            )
            self.procs[g] = p

        t0 = time.monotonic()
        pending = set(self.gpus)
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        while pending and (time.monotonic() - t0) < ready_timeout_s:
            for g in list(pending):
                p = self.procs[g]
                if p.poll() is not None:
                    raise RuntimeError(f"SharedPerceptionServer on GPU {g} exited early with rc={p.returncode}")
                try:
                    with opener.open(f"http://127.0.0.1:{self.port_for_gpu(g)}/health", timeout=2.0) as resp:
                        if resp.status == 200:
                            pending.discard(g)
                except Exception:
                    pass
            if pending:
                time.sleep(0.5)
        if pending:
            self.stop()
            raise TimeoutError(f"SharedPerceptionServer not ready on GPUs {sorted(pending)} within {ready_timeout_s}s")
        print(f"[PerceptionServerPool] All {len(self.gpus)} servers ready in {time.monotonic() - t0:.1f}s", flush=True)

    def stop(self) -> None:
        for g, p in list(self.procs.items()):
            if p.poll() is None:
                p.terminate()
        t0 = time.monotonic()
        for g, p in list(self.procs.items()):
            rem = max(0.2, 5.0 - (time.monotonic() - t0))
            try:
                p.wait(timeout=rem)
            except subprocess.TimeoutExpired:
                p.kill()
        for lf in self.log_files.values():
            try:
                lf.close()
            except Exception:
                pass
        self.procs.clear()
        self.log_files.clear()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=20250)
    ap.add_argument("--device", type=str, default="cuda:0")
    args = ap.parse_args()
    engine = SharedPerceptionEngine(device=args.device)
    serve_perception_http(engine, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
