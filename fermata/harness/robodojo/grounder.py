"""SAM3 multi-instance open-vocabulary grounding + multi-view stereo / plane 3D localization + 2x zoom crops for RoboDojo."""

from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
from typing import Any
import urllib.request

import numpy as np
from PIL import Image

from fermata.paths import sam3_checkpoint

from fermata.harness.robodojo.arx_kinematics import (
    CAMERAS,
    DualARXKinematics,
    make_zoom_crop,
)

SAM3_MODEL_DIR = sam3_checkpoint().parent


class RoboDojoGrounder:
    """Open-vocab SAM3 + multi-view triangulation / tabletop plane grounding on public RGB views."""

    def __init__(
        self,
        kinematics: DualARXKinematics,
        *,
        gpu_id: int | None = None,
        score_threshold: float = 0.25,
        sam3_dir: Path = SAM3_MODEL_DIR,
        sam3_http_url: str | None = None,
    ) -> None:
        self.kin = kinematics
        self.gpu_id = gpu_id
        self.score_threshold = float(score_threshold)
        self.sam3_dir = Path(sam3_dir)
        self.sam3_http_url = (sam3_http_url or os.environ.get("ROBODOJO_SAM3_URL") or "").strip().rstrip("/") or None
        self._http_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self._backend: Any = None
        self._processor: Any = None

    def _ensure_loaded(self) -> bool:
        if self._backend is not None:
            return True
        if os.environ.get("CUDA_VISIBLE_DEVICES", None) == "" or self.gpu_id is None:
            return False
        try:
            import torch
            from transformers import Sam3Model, Sam3Processor  # type: ignore

            device = f"cuda:{self.gpu_id}" if torch.cuda.is_available() else "cpu"
            self._processor = Sam3Processor.from_pretrained(str(self.sam3_dir))
            self._backend = Sam3Model.from_pretrained(str(self.sam3_dir), torch_dtype=torch.bfloat16).to(device).eval()
            return True
        except Exception:
            # Fallback to the lite-harness OpenVocabGrounderLite SAM3 worker if installed
            try:
                from fermata.harness.lite.ground import OpenVocabGrounderLite  # type: ignore

                self._backend = OpenVocabGrounderLite(Path("/dev/shm/fermata_sam3") / f"g{self.gpu_id}", gpu_id=int(self.gpu_id))
                return True
            except Exception:
                return False

    def _detect_2d_http(self, rgb: np.ndarray, query: str) -> list[dict[str, Any]]:
        assert self.sam3_http_url is not None
        buf = io.BytesIO()
        Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(buf, format="PNG")
        payload = json.dumps(
            {
                "image_png_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
                "query": str(query),
                "score_threshold": self.score_threshold,
                "max_instances": 4,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.sam3_http_url}/detect_2d",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with self._http_opener.open(req, timeout=30.0) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            return list(body.get("detections") or [])[:4]
        except Exception:
            return []

    def detect_2d_single(self, rgb: np.ndarray, query: str) -> list[dict[str, Any]]:
        """Run SAM3 2D detection on one RGB frame; returns list of {bbox_xyxy, center_uv, score}."""
        if self.sam3_http_url:
            return self._detect_2d_http(rgb, query)
        if not self._ensure_loaded():
            return []
        if self._processor is not None:
            import torch
            from PIL import Image

            pil_img = Image.fromarray(np.asarray(rgb, dtype=np.uint8))
            inputs = self._processor(images=pil_img, text=query, return_tensors="pt").to(self._backend.device)
            with torch.no_grad():
                outputs = self._backend(**inputs)
            res = self._processor.post_process_instance_segmentation(
                outputs,
                threshold=self.score_threshold,
                mask_threshold=0.5,
                target_sizes=[pil_img.size[::-1]],
            )[0]
            dets = []
            boxes = res.get("boxes", [])
            scores = res.get("scores", [])
            for box, sc in zip(boxes, scores):
                b = [float(x) for x in box.detach().cpu().tolist()]
                dets.append(
                    {
                        "bbox_xyxy": [round(v, 1) for v in b],
                        "center_uv": [round((b[0] + b[2]) / 2.0, 1), round((b[1] + b[3]) / 2.0, 1)],
                        "top_uv": [round((b[0] + b[2]) / 2.0, 1), round(b[1] + 0.15 * (b[3] - b[1]), 1)],
                        "score": round(float(sc.detach().cpu().item()), 3),
                    }
                )
            dets.sort(key=lambda d: d["score"], reverse=True)
            return dets[:4]
        # Fallback OpenVocabGrounderLite client API
        if hasattr(self._backend, "detect_2d"):
            return list(self._backend.detect_2d(rgb, query))[:4]
        return []

    def localize_from_detections(
        self,
        cam_images: dict[str, np.ndarray],
        detections_by_cam: dict[str, list[dict[str, Any]]],
        *,
        qpos14: np.ndarray,
        ee_pose: dict[str, np.ndarray] | None = None,
        plane_z_mm: float | None = None,
        label_prefix: str = "obj",
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Pure-geometry 3D localization (multi-view triangulation with plane-intersection fallback) + 2x crops."""
        plane_z_m = (self.kin.table_top_z + 0.025) if plane_z_mm is None else float(plane_z_mm) / 1000.0
        T_cams = {
            cn: self.kin.camera_T_world_opt(cn, qpos14=qpos14, ee_pose=ee_pose)
            for cn in CAMERAS
            if cn in cam_images and cam_images[cn] is not None
        }
        head_dets = detections_by_cam.get("cam_head") or []
        instances: list[dict[str, Any]] = []
        crops: list[dict[str, Any]] = []

        # Match each head instance against wrist detections via ray proximity; fallback to tabletop plane intersection
        if head_dets:
            for idx, hdet in enumerate(head_dets[:3]):
                u_h, v_h = hdet["center_uv"]
                ray_h = self.kin.pixel_ray_world("cam_head", u_h, v_h, T_cams["cam_head"])
                matched_rays = [ray_h]
                matched_cams = ["cam_head"]
                for wcam in ("cam_left_wrist", "cam_right_wrist"):
                    if wcam not in T_cams:
                        continue
                    best_ray = None
                    best_rms = 0.045  # 45 mm max epipolar ray residual
                    for wdet in detections_by_cam.get(wcam) or []:
                        rw = self.kin.pixel_ray_world(wcam, wdet["center_uv"][0], wdet["center_uv"][1], T_cams[wcam])
                        p3, rms = self.kin.triangulate_rays([ray_h, rw])
                        if rms < best_rms and (self.kin.table_top_z - 0.08) <= float(p3[2]) <= (self.kin.table_top_z + 0.55):
                            best_rms = rms
                            best_ray = rw
                    if best_ray is not None:
                        matched_rays.append(best_ray)
                        matched_cams.append(wcam)

                if len(matched_rays) >= 2:
                    p_m, rms_m = self.kin.triangulate_rays(matched_rays)
                    method = "stereo_triangulation"
                else:
                    p_plane = self.kin.intersect_pixel_with_plane_z("cam_head", u_h, v_h, T_cams["cam_head"], plane_z_m=plane_z_m)
                    if p_plane is None:
                        continue
                    p_m, rms_m = p_plane, 0.0
                    method = "table_plane_ray"

                top_uv = hdet.get("top_uv") or hdet["center_uv"]
                p_top = self.kin.intersect_pixel_with_plane_z("cam_head", top_uv[0], top_uv[1], T_cams["cam_head"], plane_z_m=float(p_m[2]) + 0.02)
                top_xyz = p_top if p_top is not None else (p_m + np.array([0.0, 0.0, 0.02]))
                instances.append(
                    {
                        "instance_id": idx,
                        "status": "ok",
                        "method": method,
                        "views": matched_cams,
                        "score": hdet["score"],
                        "ray_rms_mm": round(rms_m * 1000.0, 2),
                        "world_xyz_mm": [round(float(v) * 1000.0, 1) for v in p_m],
                        "top_center_xyz_mm": [round(float(v) * 1000.0, 1) for v in top_xyz],
                        "head_bbox_xyxy": hdet["bbox_xyxy"],
                    }
                )
                if idx == 0:
                    crops.append(
                        {
                            "label": f"{label_prefix}_0",
                            "camera": "cam_head",
                            "image": make_zoom_crop(cam_images["cam_head"], (u_h, v_h), zoom=2.0),
                        }
                    )
        else:
            # Wrist-only fallback if occluded from head camera
            for wcam in ("cam_left_wrist", "cam_right_wrist"):
                if wcam not in T_cams:
                    continue
                for idx, wdet in enumerate((detections_by_cam.get(wcam) or [])[:2]):
                    p_m = self.kin.intersect_pixel_with_plane_z(
                        wcam, wdet["center_uv"][0], wdet["center_uv"][1], T_cams[wcam], plane_z_m=plane_z_m
                    )
                    if p_m is None:
                        continue
                    instances.append(
                        {
                            "instance_id": len(instances),
                            "status": "ok",
                            "method": f"{wcam}_plane_ray",
                            "views": [wcam],
                            "score": wdet["score"],
                            "world_xyz_mm": [round(float(v) * 1000.0, 1) for v in p_m],
                            "top_center_xyz_mm": [round(float(v) * 1000.0, 1) for v in (p_m + np.array([0.0, 0.0, 0.02]))],
                        }
                    )
                    if not crops:
                        crops.append(
                            {
                                "label": f"{label_prefix}_{wcam}",
                                "camera": wcam,
                                "image": make_zoom_crop(cam_images[wcam], tuple(wdet["center_uv"]), zoom=2.0),
                            }
                        )

        return instances, crops

    def ground(
        self,
        cam_images: dict[str, np.ndarray],
        queries: list[str],
        *,
        qpos14: np.ndarray,
        ee_pose: dict[str, np.ndarray] | None = None,
        plane_z_mm: float | None = None,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        targets: dict[str, Any] = {}
        all_crops: list[dict[str, Any]] = []
        for q in queries:
            dets_by_cam = {
                cn: self.detect_2d_single(cam_images[cn], q)
                for cn in CAMERAS
                if cn in cam_images and cam_images[cn] is not None
            }
            insts, crops = self.localize_from_detections(
                cam_images,
                dets_by_cam,
                qpos14=qpos14,
                ee_pose=ee_pose,
                plane_z_mm=plane_z_mm,
                label_prefix=q.replace(" ", "_")[:20],
            )
            targets[q] = {"count": len(insts), "instances": insts}
            all_crops.extend(crops)
        return targets, all_crops[:2]

    def close(self) -> None:
        if self._backend is not None and hasattr(self._backend, "close"):
            try:
                self._backend.close()
            except Exception:
                pass
        self._backend = None
