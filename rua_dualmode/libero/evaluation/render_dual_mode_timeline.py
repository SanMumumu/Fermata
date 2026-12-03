"""Render the originating two-camera frames with a causal physical-tick and measured-clock overlay."""

import argparse
import bisect
from functools import lru_cache
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from rua_dualmode.libero.evaluation.build_mode_events import read, save
from rua_dualmode.libero.evaluation.weights import file_sha256

SIZE = (1280, 720)
FPS = 20
CAM = 340
CAMS = ((28, 135), (386, 135))
BAR = (30, 647, 1250, 671)
NEUTRAL = "#253343"
MODE_NAMES = {
    "ACT": "OFT / ACT",
    "AGENT": "Lite LoRA / AGENT",
    "HOLD": "Hold",
    "REPLAN": "Reobserve / replan",
    "GEOMETRY": "Geometry teacher",
    "TEACHER": "Agent teacher",
    "FULL": "Full CaPtain",
}
INK = "#F3F5F9"
MUTED = "#A7B4C6"
BG = "#0F1826"
PANEL = "#162332"
FONTS = Path("/usr/share/fonts/truetype/dejavu")
cv2.setNumThreads(1)


@lru_cache(maxsize=20)
def font(size, bold=False, mono=False):
    stem = "DejaVuSans" + ("Mono" if mono else "") + ("-Bold" if bold else "")
    return ImageFont.truetype(str(FONTS / (stem + ".ttf")), size)


def lines(draw, xy, text, width, *, size=18, color=INK, limit=2, mono=False, bold=False):
    x, y = xy
    face = font(size, bold, mono)
    source = " ".join(str(text).split())
    output = []
    while source and len(output) < limit:
        if draw.textlength(source, font=face) <= width:
            output.append(source)
            source = ""
            break
        lo, hi = 1, len(source)
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if draw.textlength(source[:mid], font=face) <= width:
                lo = mid
            else:
                hi = mid
        pos = source.rfind(" ", 0, lo + 1)
        if pos < lo // 2:
            pos = lo
        output.append(source[:pos])
        source = source[pos:].lstrip()
    if source and output:
        last = output[-1].rstrip()
        while last and draw.textlength(last + "…", font=face) > width:
            last = last[:-1]
        output[-1] = last + "…"
    for j, s in enumerate(output):
        draw.text((x, y + j * (size + 5)), s, font=face, fill=color)
    return y + len(output) * (size + 5)


def frame_plan(doc):
    """Physical frames are displayed exactly in tick order. Holds use the latest arrived image."""
    events = doc["events"]
    split = doc["handoff_tick"]
    physical = sorted(
        (e for e in events if e["event_type"] == "physical_tick"), key=lambda e: e["control_tick_end"]
    )
    if [e["control_tick_end"] for e in physical] != list(range(1, doc["final_tick"] + 1)):
        raise ValueError("Non-contiguous measured control ticks")
    out = []

    def show(tick, state, e=None, wall=None, hold=1, mode=None):
        segment = "prefix" if tick < split or tick == split and e and e["segment"] == "prefix" else "fork"
        if tick == 0 and split > 0:
            segment = "prefix"
        source_frame = tick if segment == "prefix" else tick - split
        row = {
            "tick": tick,
            "source_video": segment,
            "source_frame": source_frame,
            "state": state,
            "event_id": e["event_id"] if e else None,
            "wall_s": wall,
            "mode": mode or (e["mode"] if e else "ACT"),
        }
        for _ in range(hold):
            out.append({**row, "frame": len(out)})

    if doc["clock"] == "stitched-monotonic":
        arrivals = [e["wall_end_s"] for e in physical]
        if arrivals != sorted(arrivals):
            raise ValueError("Non-monotonic physical clock")
        marks = []
        for e in events:
            start, end = e["wall_start_s"], e["wall_end_s"]
            kind = e["event_type"]
            if kind == "physical_tick":
                marks.append((end, 0, "motion", e, 1))
            elif kind == "code_generation":
                marks.append((start, 2, "code_pending", e, 5))
                marks.append((end, 1, "code_ready", e, 20))
            elif kind == "model_request" and e["rpc_mode"] == "CODE":
                # Its original RPC remains indexed; the function event includes its complete wall interval.
                continue
            elif kind in {"model_request", "teacher_decision"}:
                if kind == "model_request" and e["rpc_mode"] == "ACT" and e["mode"] == "ACT":
                    hold = 1
                else:
                    hold = 3
                marks.append((start, 2, "reasoning", e, hold))
                # Public result and model text become available only after the request returns.
                if e.get("model_program"):
                    marks.append((end, 1, "program", e, 7))
                elif e.get("rpc_mode") == "ACT":
                    marks.append((end, 1, "proposal", e, 1))
            elif kind == "tool_execution":
                marks.append((start, 2, "tool_pending", e, 4))
                marks.append((end, 1, "receipt", e, 12))
            elif kind in {"handoff", "return_to_act"}:
                marks.append((end, 1, kind, e, 7))
            elif kind == "official_score":
                marks.append((end, 5, "score", e, 22))
        show(0, "start", wall=0.0, hold=5)
        for at, _, state, e, hold in sorted(marks, key=lambda v: (v[0], v[1], v[3]["event_id"])):
            tick = bisect.bisect_right(arrivals, at)
            if state == "motion" and tick != e["control_tick_end"]:
                raise ValueError("Two control actions share an indistinguishable arrival")
            if e["event_type"] not in {"physical_tick", "tool_execution"} and tick != e["control_tick_start"]:
                raise ValueError("Causal event does not match the last available public image")
            if (
                state == "tool_pending"
                and tick != e["control_tick_start"]
                or state == "receipt"
                and tick != e["control_tick_end"]
            ):
                raise ValueError("Call/receipt has inconsistent tick timestamps")
            show(tick, state, e, at, hold)
    else:
        # Historical clips display only known control order. No synthetic elapsed wall time.
        opts = [e for e in events if e["event_type"] == "tool_execution"]
        switches = [e for e in events if e["event_type"] in {"handoff", "return_to_act"}]
        show(0, "start", hold=5)
        for t in range(doc["final_tick"] + 1):
            if t:
                show(t, "motion", physical[t - 1])
            for e in switches:
                if e["event_type"] == "handoff" and e["control_tick_start"] == t:
                    show(t, "handoff", e, hold=6)
            for e in events:
                if e["event_type"] == "code_generation" and e["control_tick_start"] == t:
                    show(t, "code_ready", e, hold=20)
            for e in opts:
                if e["control_tick_start"] == t:
                    show(t, "tool_pending", e, hold=6)
                if e["control_tick_end"] == t:
                    show(t, "receipt", e, hold=12)
            for e in switches:
                if e["event_type"] == "return_to_act" and e["control_tick_start"] == t:
                    show(t, "return_to_act", e, hold=6)
        scorer = next(e for e in events if e["event_type"] == "official_score")
        show(doc["final_tick"], "score", scorer, hold=22)
    seen_in = seen_out = False
    for item in out:
        seen_in |= item["state"] == "handoff"
        seen_out |= item["state"] == "return_to_act"
        item.update(handoff_visible=seen_in, return_visible=seen_out)
    return out


def decode_frames(path, count):
    cap = cv2.VideoCapture(str(path))
    cache = []
    try:
        for _ in range(count):
            ok, im = cap.read()
            if not ok or im.shape != (256, 512, 3):
                raise ValueError(f"Missing complete double camera frame {len(cache)}: {path}")
            cache.append(im)
    finally:
        cap.release()
    return cache


def cam_image(raw):
    rgb = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
    return [
        Image.fromarray(cv2.resize(rgb[:, left : left + 256], (CAM, CAM), interpolation=cv2.INTER_LINEAR))
        for left in (0, 256)
    ]


def fields(receipt):
    body = receipt.get("value", {})
    msg = receipt.get("error") or body.get("stop")
    state = (
        ("Executed" if receipt.get("executed") else "Read complete")
        if receipt.get("ok")
        else ("Stopped" if receipt.get("steps") else "Rejected")
    )
    parts = [f"{state}   /   {receipt.get('steps',0)} control steps"]
    if msg:
        parts.append(str(msg))
    return parts


def details(effect):
    parts = []
    for key, lab in (("eef_delta_m", "EEF Δ"), ("target_delta_m", "Object Δ")):
        v = effect.get(key)
        if isinstance(v, list):
            parts.append(lab + "  [" + ", ".join(f"{x*1000:+.1f}" for x in v) + "] mm")
    if effect.get("correspondence"):
        parts.append("Object correspondence  " + str(effect["correspondence"]))
    if effect.get("gripper_open_delta") is not None:
        parts.append(f"Jaw aperture Δ  {effect['gripper_open_delta']:+.3f}")
    if effect.get("wrist_force_n") is not None:
        parts.append(f"Wrist  {effect['wrist_force_n']:.2f} N")
    return parts


def frame_image(doc, row, cameras, lookup, ticks, option_turns):
    canvas = Image.new("RGB", SIZE, BG)
    d = ImageDraw.Draw(canvas)
    tick, mode, state = row["tick"], row["mode"], row["state"]
    e = lookup.get(row["event_id"], {})
    terminal = state == "score"
    col = doc["mode_colors"][mode]
    d.rectangle((0, 0, 1279, 90), fill="#132032")
    lines(d, (28, 11), doc["instruction"], 1030, size=24, bold=True, limit=2)
    lines(
        d,
        (30, 65),
        f"{doc['instance']}   ·   {doc['perturbation']}   ·   Level {doc['difficulty']}   ·   {doc['arm']}",
        1040,
        size=14,
        color=MUTED,
        limit=1,
    )
    if terminal:
        s = "SUCCESS" if doc["official_success"] else "FAILURE"
        d.text((1115, 25), s, font=font(21, True), fill="#6DE0B2" if doc["official_success"] else "#F59E9E")
    for i, ((x, y), im) in enumerate(zip(CAMS, cameras)):
        d.text((x, 101), ("Agentview camera", "Wrist camera")[i], font=font(17, True), fill=MUTED)
        canvas.paste(im, (x, y))
    x = 750
    d.rounded_rectangle((x, 101, 1251, 568), radius=14, fill=PANEL)
    d.rectangle((x + 18, 121, x + 24, 156), fill=col)
    code_variant = doc.get("code_variant")
    mode_name = code_variant if code_variant and mode == doc["option_mode"] else MODE_NAMES[mode]
    student_skills=doc.get("student_skill_sources",{})
    if student_skills and mode==doc["option_mode"]:
        mode_name="Deterministic skill selector"
    d.text((x + 36, 117), mode_name, font=font(25, True), fill=INK)
    description = {
        "start": "Initial observation",
        "motion": "Control applied",
        "reasoning": "Waiting for policy",
        "program": "Policy response",
        "proposal": "Native proposal ready",
        "tool_pending": "Tool pending",
        "receipt": "Tool receipt",
        "code_pending": "Program generation in progress",
        "code_ready": "Program source received",
        "handoff": "Recovery option starts",
        "return_to_act": "Control returned to OFT",
        "score": "Official terminal score",
    }[state]
    if state == "reasoning" and e.get("rpc_mode") == "ACT":
        description = "OFT action chunk inference"
    if state == "reasoning" and mode in {"GEOMETRY", "TEACHER"}:
        description = "Teacher decision pending"
    if state == "receipt" and not e.get("receipt", {}).get("ok", True):
        description = "Stopped" if e["receipt"].get("steps") else "Rejected"
    origin = e.get("program_origin") or (e.get("code") or {}).get("program_origin")
    replay = origin == "recorded_Code-C1_response_replay"
    teacher_repair = origin == "deterministic_live_named_open_guard_repair_v1"
    c2_repair = origin == "fresh_Code-C2_response_to_live_guard"
    if code_variant:
        if state in {"code_pending", "code_ready"}:
            if replay:
                description = "REPLAY ARCHIVED C1 RESPONSE"
            elif teacher_repair:
                description = "DETERMINISTIC TEACHER REPAIR"
            elif c2_repair:
                description = "LIVE FROZEN C2 REPAIR"
            else:
                description = "REPAIR SKILL" if e["version"] > 1 else "GENERATE SKILL"
        elif state == "return_to_act":
            description = "RETURN OFT"
        elif state in {"tool_pending", "receipt"}:
            if e["tool_name"] == "verify":
                description = "VERIFY RESULT"
            elif e["tool_name"] == "return_act":
                description = "RETURN OFT"
            else:
                description = "EXECUTE SKILL"
            if replay and state == "receipt" and not e["receipt"]["ok"]:
                description = "REPLAYED CALL REJECTED"
    d.text(
        (x + 20, 162),
        description,
        font=font(19, True),
        fill=("#FBB957" if mode == "AGENT" else "#91BBFF" if mode == "ACT" else "#C5D2DF"),
    )
    tool = (
        e
        if state in {"tool_pending", "receipt"}
        else (
            option_turns.get(e.get("turn"))
            if state == "motion" and mode not in {"ACT", "HOLD", "REPLAN"}
            else None
        )
    )
    y = 204
    program = (tool or {}).get("model_program") or (e.get("model_program") if state == "program" else None)
    code = (tool or {}).get("code")
    if code:
        name = code.get("skill") or code.get("function") or "function"
        provider=code.get("checkpoint_name") or code["source_model"][:30]
        y = lines(d, (x+20, y), f"{name}  /  v{code['version']}  /  {provider}", 455,
                  size=14, color=MUTED, limit=1) + 5
        if code.get("skill") in student_skills:
            callee=student_skills[code["skill"]]
            y=lines(d,(x+20,y),"Frozen function from "+callee["source_checkpoint"],455,size=16,color=INK,limit=1)+4
    if state == "code_pending":
        action = "Loading recorded response" if replay else "Revising from live rejection" if teacher_repair else "Generating version " + str(e["version"])
        y = lines(d, (x+20, y), f"{action} at control tick {tick}", 455, size=18) + 5
    if state == "code_ready":
        y = lines(d, (x+20, y), f"{e.get('function') or 'Invalid function'}    v{e['version']}", 455,
                  size=20, bold=True, limit=1) + 4
        label = ("Archived C1 response · exact public-input match" if replay else
                 "Deterministic teacher · current guard receipt" if teacher_repair else
                 "Fresh RPC · "+e["checkpoint_name"] if c2_repair else e["source_model"])
        if student_skills:
            label="Deterministic public selector"
        y = lines(d, (x+20, y), f"Source   {label}", 455, size=15, limit=2) + 4
        for alias,callee in student_skills.items():
            if alias+"(" in e["model_program"]:
                y=lines(d,(x+20,y),"Calls function from "+callee["source_checkpoint"],455,size=15,limit=1)+3
        y = lines(d, (x+20, y), f"Target   {e['target']}", 455, size=16, limit=1) + 5
        if e["wall_end_s"] is not None:
            duration = e["wall_end_s"] - e["wall_start_s"]
            clock_label = "Replay lookup" if replay else "Teacher revision" if teacher_repair else "Generation wall"
            y = lines(d, (x+20, y), f"{clock_label}   {duration:.5f} s  /  0 control steps", 455,
                      size=15, color=MUTED, limit=1) + 5
        if c2_repair:
            y = lines(d,(x+20,y),f"Model inference {e['inference_s']:.3f} s · {e['tokens']} tokens",455,size=14,limit=1)+3
        changes = [line for line in e["changes"] if line.startswith(("+","-")) and not line.startswith(("+++","---"))]
        excerpt = changes[:3] if changes else e["model_program"].splitlines()[:3]
        for line in excerpt:
            y = lines(d, (x+20, y), line, 455, size=14, mono=True, limit=1) + 1
        status = "AST accepted" if e["validation"]["ok"] else e["validation"].get("error") or "AST rejected"
        y = lines(d, (x+20, y+4), status, 455, size=14, limit=2, color=MUTED)
        d.text((x+20, 478), "SHA-256  " + e["code_sha256"][:16], font=font(14, mono=True), fill=MUTED)
    if program:
        y = lines(d, (x + 20, y), "Program", 460, size=14, color=MUTED, limit=1) + 3
        y = lines(d, (x + 20, y), program, 455, size=17, mono=True, limit=5) + 12
    if state == "receipt":
        receipt = e.get("receipt", {})
        for message in fields(receipt):
            y = lines(d, (x + 20, y), message, 455, size=17, limit=2) + 4
        value = receipt.get("value") or {}
        target = value.get("target") or {}
        if target and tool.get("tool_name") == "inspect":
            flag = "depth available" if target.get("valid") else "unlocalized"
            camera = target.get("camera")
            y = (
                lines(
                    d,
                    (x + 20, y),
                    str(target.get("name", "Target"))
                    + "   /   "
                    + flag
                    + ((" · " + str(camera)) if camera else ""),
                    455,
                    size=15,
                    limit=2,
                )
                + 2
            )
            point = target.get("position_m")
            if isinstance(point, list):
                y = (
                    lines(
                        d,
                        (x + 20, y),
                        "Surface  [" + ", ".join(f"{c:.3f}" for c in point) + "] m",
                        455,
                        size=15,
                        limit=2,
                    )
                    + 2
                )
            flags = target.get("quality_flags") or []
            if flags:
                y = lines(d, (x + 20, y), ", ".join(flags), 455, size=14, limit=1) + 2
        for message in details(e["physical_effect"]):
            y = lines(d, (x + 20, y), message, 455, size=14, color=MUTED, limit=1) + 2
    elif state == "motion" and e.get("action"):
        y = lines(d, (x + 20, y), "Executed OSC control", 455, size=14, color=MUTED, limit=1) + 5
        y = lines(
            d,
            (x + 20, y),
            "[" + ", ".join(f"{v:+.2f}" for v in e["action"]) + "]",
            450,
            size=16,
            mono=True,
            limit=3,
        )
    elif state == "proposal":
        y = lines(d, (x + 20, y), "Native 8 × 7 action chunk returned", 455, size=17, limit=2) + 8
    elif state == "reasoning":
        y = lines(d, (x + 20, y), "Holding the last observed frame", 455, size=17, limit=2) + 8
    elif terminal:
        y = lines(
            d,
            (x + 20, y),
            "Official task " + ("completed" if doc["official_success"] else "failed"),
            455,
            size=19,
            limit=2,
        )
        if doc.get("replayed_c1_response") or student_skills:
            y = lines(d,(x+20,y+5),f"Recovery: {doc['return_tick']-doc['handoff_tick']} physical steps",455,size=17)
            lines(d,(x+20,y+4),f"Native OFT suffix: {doc['final_tick']-doc['return_tick']} physical steps",455,size=17)
    elif state == "return_to_act":
        y = lines(d, (x + 20, y), "Native OFT reobserves the current state.", 455, size=18, limit=2)
        if doc.get("replayed_c1_response") or student_skills:
            lines(d,(x+20,y+4),f"Recovery used {tick-doc['handoff_tick']} physical steps.",455,size=17)
    if (
        state in {"proposal", "program"}
        and e["event_type"] == "model_request"
        and e.get("inference_s") is not None
    ):
        d.text(
            (x + 20, 472), f"Model {e['inference_s']:.3f} s    RPC {e['rpc_s']:.3f} s", font=font(16), fill=MUTED
        )
    if state == "receipt" and e.get("wall_end_s") is not None:
        d.text((x + 20, 486), f"Tool wall  {e['wall_end_s']-e['wall_start_s']:.3f} s", font=font(15), fill=MUTED)
    rid = (tool or e).get("request_id")
    if rid:
        d.text((x + 20, 513), "RPC  " + rid[:16], font=font(14, mono=True), fill=MUTED)
    if e:
        d.text((x + 20, 538), "Event  " + e["event_id"], font=font(14, mono=True), fill=MUTED)
    d.text((30, 498), f"Control tick   {tick}", font=font(23, True), fill=INK)
    wall = "unavailable in archive" if row["wall_s"] is None else f"{row['wall_s']:.2f} s"
    d.text((30, 535), "Wall clock   " + wall, font=font(19), fill=MUTED)
    at = "Native prefix" if row["source_video"] == "prefix" else "Verified fork"
    d.text((432, 502), at, font=font(18, True), fill=MUTED)
    d.text(
        (432, 535), "Model   " + str(doc["policy"].get("adapter_variant") or "OFT-50K"), font=font(16), fill=MUTED
    )
    d.text((30, 601), "Control timeline", font=font(20, True), fill=INK)
    d.text((425, 605), "OFT / ACT", font=font(15, True), fill="#6EA0FB")
    d.text(
        (568, 605),
        code_variant or MODE_NAMES[doc["option_mode"]],
        font=font(15, True),
        fill="#FBB957" if doc["option_mode"] == "AGENT" else "#CAD4E0",
    )
    l, top, r, bottom = BAR
    total = max(1, doc["final_tick"] if terminal else doc.get("physical_horizon", doc["final_tick"]))
    d.rectangle(BAR, fill=NEUTRAL)
    # Unexecuted future stays dark. The terminal image contains the complete timeline.
    for t0, t1, m in ticks:
        if t0 >= tick:
            break
        d.rectangle(
            (l + (r - l) * t0 / total, top, l + (r - l) * min(tick, t1) / total, bottom),
            fill=doc["mode_colors"][m],
        )
    for tag, t in (("Handoff", doc["handoff_tick"]), ("OFT resumes", doc["return_tick"])):
        if doc["arm"] != "A0" and row["handoff_visible" if tag == "Handoff" else "return_visible"]:
            xx = round(l + (r - l) * t / total)
            d.line((xx, top - 5, xx, bottom + 5), fill=INK, width=2)
            tx = min(max(l, xx + 3), r - 131)
            d.text(
                (tx, bottom + 8 if tag == "Handoff" else top - 22), f"{tag} · {t}", font=font(13, True), fill=INK
            )
    xx = round(l + (r - l) * tick / total)
    d.ellipse((xx - 4, top - 7, xx + 4, top + 1), fill=INK)
    d.text(
        (30, 695),
        f"{doc['code_revision'][:9]}   ·   {doc['state_hash'][:12]}   ·   "
        + ("archived control ordering" if row["wall_s"] is None else "measured native prefix + fork clock"),
        font=font(12, mono=True),
        fill=MUTED,
    )
    return canvas


def mode_segments(events):
    rr = sorted((e for e in events if e["event_type"] == "physical_tick"), key=lambda e: e["control_tick_end"])
    runs = []
    for r in rr:
        if runs and runs[-1][2] == r["mode"]:
            runs[-1][1] = r["control_tick_end"]
        else:
            runs.append([r["control_tick_start"], r["control_tick_end"], r["mode"]])
    return runs


def render(events_path, out):
    doc = read(events_path)
    frames = frame_plan(doc)
    out = Path(out).resolve()
    out.parent.mkdir(exist_ok=True, parents=True)
    maps = out.with_suffix(".frames.jsonl")
    if out.exists() or maps.exists():
        raise FileExistsError(out)
    meta = {
        k: decode_frames(
            Path(rec["path"]),
            doc["handoff_tick"] + 1 if k == "prefix" else doc["final_tick"] - doc["handoff_tick"] + 1,
        )
        for k, rec in doc["videos"].items()
    }
    lookup = {e["event_id"]: e for e in doc["events"]}
    opts = {e["turn"]: e for e in doc["events"] if e["event_type"] == "tool_execution"}
    segs = mode_segments(doc["events"])
    proc = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-n",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            "1280x720",
            "-framerate",
            str(FPS),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-threads",
            "3",
            "-preset",
            "veryfast",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out),
        ],
        stdin=subprocess.PIPE,
    )
    last = im = None
    try:
        with maps.open("x") as stream:
            for row in frames:
                src = (row["source_video"], row["source_frame"])
                if src != last:
                    im = cam_image(meta[src[0]][src[1]])
                    last = src
                canvas = frame_image(doc, row, im, lookup, segs, opts)
                proc.stdin.write(canvas.tobytes())
                stream.write(json.dumps(row, allow_nan=False) + "\n")
    finally:
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("MP4 encoder failed")
    save(
        out.with_suffix(".video.json"),
        {
            "video": str(out),
            "video_sha256": file_sha256(out),
            "frames": len(frames),
            "fps": FPS,
            "width": SIZE[0],
            "height": SIZE[1],
            "frame_map": str(maps),
            "frame_map_sha256": file_sha256(maps),
            "events": str(Path(events_path).resolve()),
            "events_sha256": file_sha256(events_path),
            "camera_rects": [[x, y, CAM, CAM] for x, y in CAMS],
            "timeline_rect": BAR,
            "segments": segs,
        },
    )
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--events", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    print(render(a.events, a.out))


if __name__ == "__main__":
    main()
