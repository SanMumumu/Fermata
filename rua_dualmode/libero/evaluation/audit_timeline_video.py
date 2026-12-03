"""Verify each rendered camera pair, timeline color, clock, handoff and tool receipt against its sources."""

import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np

from rua_dualmode.libero.evaluation.build_mode_events import build, read, save
from rua_dualmode.libero.evaluation.render_dual_mode_timeline import BAR, CAMS, CAM, FPS, NEUTRAL, SIZE, decode_frames, frame_plan, mode_segments
from rua_dualmode.libero.evaluation.weights import file_sha256


def bgr(color):
    return np.array([int(color[i : i + 2], 16) for i in (5, 3, 1)])


def audit(video):
    video = Path(video).resolve()
    info = read(video.with_suffix(".video.json"))
    event_path = Path(info["events"])
    map_path = Path(info["frame_map"])
    if any(
        file_sha256(path) != info[key]
        for path, key in ((video, "video_sha256"), (event_path, "events_sha256"), (map_path, "frame_map_sha256"))
    ):
        raise ValueError("Video, event file or frame map differs from the render receipt")
    doc = read(event_path)
    if build(doc["branch"], legacy=doc["clock"] == "legacy-unavailable") != doc:
        raise ValueError("Event bundle differs from freshly audited raw execution logs")
    with map_path.open() as f:
        frames = [json.loads(l) for l in f]
    if frames != frame_plan(doc) or mode_segments(doc["events"]) != info["segments"]:
        raise ValueError("Frame map or mode intervals changed")
    lookup = {e["event_id"]: e for e in doc["events"]}
    real_ticks = [r["tick"] for r in frames if r["state"] == "motion"]
    if real_ticks != list(range(1, doc["final_tick"] + 1)):
        raise ValueError("Omitted or duplicate physical motion")
    displayed = {r["event_id"] for r in frames if r["state"] == "receipt"}
    executed = {e["event_id"] for e in doc["events"] if e["event_type"] == "tool_execution"}
    if displayed != executed:
        raise ValueError("Omitted tool receipt")
    emitted = {e["event_id"]: e for e in doc["events"] if e["event_type"] == "code_generation"}
    displayed_programs = {r["event_id"] for r in frames if r["state"] == "code_ready"}
    if displayed_programs != set(emitted):
        raise ValueError("Omitted recovery function or revision")
    for event in emitted.values():
        path = event_path.with_suffix(".sources") / f"v{event['version']}-{event['code_sha256']}.py"
        if file_sha256(path) != event["code_sha256"] or path.read_text() != event["model_program"]:
            raise ValueError("Original function missing from video sidecars")
    if doc["clock"] == "stitched-monotonic":
        times = [r["wall_s"] for r in frames]
        if times != sorted(times):
            raise ValueError("Wall clock runs backwards")
        for r in frames:
            e = lookup.get(r["event_id"])
            if r["state"] in ("receipt", "program", "proposal", "score", "code_ready") and r["wall_s"] < e["wall_end_s"]:
                raise ValueError("Result visible before completion")
    split = doc["handoff_tick"]
    n = doc["final_tick"]
    raw = {
        name: decode_frames(rec["path"], split + 1 if name == "prefix" else n - split + 1)
        for name, rec in doc["videos"].items()
    }
    cap = cv2.VideoCapture(str(video))
    source = None
    worst_camera = 0.0
    worst_bar = 0.0
    try:
        if (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))) != SIZE or cap.get(
            cv2.CAP_PROP_FPS
        ) != FPS:
            raise ValueError("Wrong display dimensions or playback fps")
        for i, r in enumerate(frames):
            ok, im = cap.read()
            if not ok:
                raise ValueError(f"Missing video frame {i}")
            current = r["source_video"], r["source_frame"]
            if current != source:
                source = current
                source_im = raw[source[0]][source[1]]
                targets = [
                    cv2.resize(source_im[:, x : x + 256], (CAM, CAM), interpolation=cv2.INTER_LINEAR)[
                        3:-3:4, 3:-3:4
                    ].astype(float)
                    for x in (0, 256)
                ]
            for (x, y), target in zip(CAMS, targets):
                diff = np.abs(im[y + 3 : y + CAM - 3 : 4, x + 3 : x + CAM - 3 : 4].astype(float) - target)
                mae = float(diff.mean())
                worst_camera = max(worst_camera, mae)
                if mae > 7.5:
                    raise ValueError(f"Camera deviates from recorded frame {i} by {mae:.2f} channel levels")
            l, top, right, bottom = BAR
            den = max(1, n if r["state"] == "score" else doc.get("physical_horizon", n))
            colors = doc["mode_colors"]
            y = (top + bottom) // 2
            runs = info["segments"]
            spans = [(a, min(b, r["tick"]), colors[m]) for a, b, m in runs if a < r["tick"]]
            if r["tick"] < den:
                spans.append((r["tick"], den, NEUTRAL))
            for a, b, color in spans:
                px0 = round(l + (right - l) * a / den)
                px1 = round(l + (right - l) * b / den)
                if px1 - px0 < 9:
                    continue
                markers = [
                    round(l + (right - l) * t / den)
                    for t, flag in (
                        (doc["handoff_tick"], r["handoff_visible"]),
                        (doc["return_tick"], r["return_visible"]),
                    )
                    if flag
                ]
                xs = [x for x in range(px0 + 3, px1 - 2, 3) if all(abs(x - m) > 4 for m in markers)]
                if not xs:
                    continue
                observed = np.median(im[y - 1 : y + 2, xs, :].reshape(-1, 3), axis=0)
                err = float(np.max(np.abs(observed - bgr(color))))
                worst_bar = max(worst_bar, err)
                if err > 16:
                    raise ValueError(f"Timeline contradicts physical source at frame {i}: {color}, {err}")
        if cap.read()[0]:
            raise ValueError("Unmapped trailing frame")
    finally:
        cap.release()
    return {
        "passed": True,
        "video": str(video),
        "video_sha256": file_sha256(video),
        "events_sha256": file_sha256(event_path),
        "official_success": doc["official_success"],
        "clock": doc["clock"],
        "frames_checked": len(frames),
        **({"program_versions_checked": len(emitted)} if emitted else {}),
        "physical_ticks": n,
        "option_tool_calls": len(executed),
        "handoffs": len({r["event_id"] for r in frames if r["state"] == "handoff"}),
        "returns": len({r["event_id"] for r in frames if r["state"] == "return_to_act"}),
        "source_tick_counts": dict(
            Counter(e["mode"] for e in doc["events"] if e["event_type"] == "physical_tick")
        ),
        "max_camera_mean_abs_8bit": worst_camera,
        "max_timeline_color_diff_8bit": worst_bar,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    result = audit(a.video)
    save(a.out or a.video.with_suffix(".audit.json"), result)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
