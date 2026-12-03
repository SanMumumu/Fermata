"""Static, index-checked join of official Plus classification, programmatic suite and BDDL."""

from __future__ import annotations

import ast
from collections import Counter
from dataclasses import asdict, dataclass
from functools import lru_cache
import json
from pathlib import Path
import re

from .config import CONFIG, MATRIX, REV, fingerprint

CATEGORIES = {
    "Camera Viewpoints": "Camera",
    "Robot Initial States": "Robot",
    "Language Instructions": "Language",
    "Light Conditions": "Lighting",
    "Background Textures": "Background",
    "Sensor Noise": "Sensor Noise",
    "Objects Layout": "Layout",
}
COUNTS = {
    "Camera": 1599,
    "Robot": 1550,
    "Language": 1537,
    "Lighting": 1142,
    "Background": 1076,
    "Sensor Noise": 1601,
    "Layout": 1525,
}
SUITES = {"libero_spatial": 2402, "libero_object": 2518, "libero_goal": 2591, "libero_10": 2519}
ORIGINALS = json.loads((CONFIG / "original_tasks.json").read_text())
VIEW = re.compile(r"_view_(-?\d+)_(-?\d+)_(\d+)_(-?\d+)_(-?\d+)_initstate_(\d+)(?:_noise_(\d+))?$")
VARIANT = re.compile(r"_(language|light|tb|table|add)_(\d+)$|_(moved_)?level(\d+)_sample(\d+)$")
NOISE = ("motion_blur", "gaussian_blur", "zoom_blur", "fog", "glass_blur")


@dataclass(frozen=True)
class PlusTaskSpec:
    suite: str
    original_task: str
    original_index: int
    instance_id: int
    task_index: int
    name: str
    category: str
    subtype: str
    difficulty: int | None
    parameters: dict
    official_metadata: dict
    instruction: str
    registry_instruction: str
    camera: dict
    robot_initial_state: int
    bddl_request: str
    bddl_file: str
    init_file: str
    scene: str
    assets: str
    max_ticks: int
    seed: int = MATRIX["seed"]
    trials: int = 1
    init_index: int = 0
    revision: str = REV

    @property
    def key(self):
        return f"{self.suite}/{self.instance_id}"

    @property
    def identity(self):
        return fingerprint(asdict(self))


@lru_cache(maxsize=8192)
def bddl_info(file):
    source = re.sub(r";[^\n]*", "", file.read_text()).lower()

    def field(name):
        matches = re.findall(r"\(\s*" + name + r"\s+([^()]*)\)", source)
        if len(matches) != 1 or not matches[0].strip():
            raise ValueError(f"{file}: missing or ambiguous {name}")
        return " ".join(matches[0].split())

    return field(":language"), field("problem")


def task_spec(package, suite, row, index):
    name, category = row["name"], CATEGORIES[row["category"]]
    level = row["difficulty_level"]
    if not re.fullmatch(r"[\w-]+", name) or (
        level is not None and (type(level) is not int or not 1 <= level <= 5)
    ):
        raise ValueError(f"Invalid classification {suite}/{name}")
    original = [n for n in ORIGINALS[suite] if name.startswith(n + "_")]
    if len(original) != 1:
        raise ValueError(f"Unmapped original task {name}")
    base = original[0]
    tag = name[len(base) :]
    view = VIEW.search(tag)
    camera_keys = ("horizon_view", "vertical_view", "scale_factor", "end_point_rot", "end_point_vertical")
    camera = dict(zip(camera_keys, (0, 0, 1.0, 0, 0)))
    robot = noise = 0
    stem = name
    params = {}
    if view:
        h, v, scale, rot, end, robot = map(int, view.group(*range(1, 7)))
        camera = dict(zip(camera_keys, (h, v, scale / 100, rot, end)))
        noise = int(view[7] or 0)
        tag = tag[: view.start()]
        stem = base + tag
    variant = VARIANT.fullmatch(tag)
    if tag and not variant:
        raise ValueError(f"Unknown Plus variant: {name}")
    if variant and variant[1]:
        subtype = variant[1]
        params["variant"] = int(variant[2])
    elif variant:
        subtype = "moved_level" if variant[3] else "level"
        params.update(level=int(variant[4]), sample=int(variant[5]))
    elif noise:
        if not 1 <= noise <= 50:
            raise ValueError("Unknown noise family")
        family, severity = divmod(noise - 1, 10)
        subtype = NOISE[family]
        params.update(noise=noise, noise_severity=severity + 1)
    else:
        subtype = "initstate" if robot else "view"
    expected = {
        "Language": {"language"},
        "Lighting": {"light"},
        "Background": {"table", "tb"},
        "Layout": {"moved_level", "level", "add"},
        "Sensor Noise": set(NOISE),
        "Camera": {"view"},
        "Robot": {"initstate"},
    }
    if subtype not in expected[category]:
        raise ValueError(f"Classification/parameter mismatch: {name}")
    bddl = f"bddl_files/{suite}/{stem}.bddl"
    instruction, scene = bddl_info(package / bddl)
    # Benchmark.grab_language_from_filename uses BDDL only for language variants.
    words = name if not name[0].isupper() else re.split(r"SCENE\d+_", name, maxsplit=1)[1]
    registry_instruction = instruction if subtype == "language" else words.replace("_", " ")
    init = (
        f"init_files/libero_newobj/{suite}/{name}.pruned_init"
        if category == "Layout"
        else f"init_files/{suite}/{base}.pruned_init"
    )
    return PlusTaskSpec(
        suite,
        base,
        ORIGINALS[suite].index(base),
        row["id"],
        index,
        name,
        category,
        subtype,
        row["difficulty_level"],
        params,
        dict(row),
        instruction,
        registry_instruction,
        camera,
        robot,
        f"bddl_files/{suite}/{name}.bddl",
        bddl,
        init,
        scene,
        "assets",
        MATRIX["max_ticks"][suite],
    )


class Registry:
    def __init__(self, checkout, *, full=True):
        self.package = Path(checkout) / "libero/libero"
        folder = self.package / "benchmark"
        rows = json.loads((folder / "task_classification.json").read_text())
        tree = ast.parse((folder / "libero_suite_task_map.py").read_text())
        (assignment,) = [
            n
            for n in tree.body
            if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "libero_task_map" for t in n.targets)
        ]
        suite_map = ast.literal_eval(assignment.value)
        self.rows = {}
        counts, sizes = Counter(), Counter()
        for suite, items in rows.items():
            names = suite_map[suite]
            if suite not in SUITES or len(names) != len(items) or len(set(names)) != len(names):
                raise ValueError(f"Invalid or incomplete suite {suite}")
            for row in items:
                number = row["id"]
                if (
                    type(number) is not int
                    or not 1 <= number <= len(names)
                    or names[number - 1] != row["name"]
                ):
                    raise ValueError(f"Index/name mismatch {suite}/{number}")
                key = f"{suite}/{number}"
                if key in self.rows:
                    raise ValueError(f"Duplicate instance {key}")
                counts[CATEGORIES[row["category"]]] += 1
                sizes[suite] += 1
                self.rows[key] = (suite, row, number - 1)
        if full and (counts != COUNTS or sizes != SUITES):
            raise ValueError(f"Incomplete official registry: {sizes}, {counts}")
        self.counts = dict(counts)

    def select(self, keys=None, categories=()):
        chosen = list(self.rows if keys is None else keys)
        if len(chosen) != len(set(chosen)) or set(categories) - set(COUNTS):
            raise ValueError("Duplicate instances or unknown categories")
        for key in chosen:
            suite, row, index = self.rows[key]
            if not categories or CATEGORIES[row["category"]] in categories:
                yield task_spec(self.package, suite, row, index)


def check_assets(checkout, specs, archive=None):
    """Offline integrity check after data preparation. No imports, unpacking or downloads."""
    from .config import CFG
    from rua_dualmode.libero.evaluation.weights import file_sha256

    package = Path(checkout) / "libero/libero"
    assets = package / "assets"
    for directory in (
        "articulated_objects",
        "new_objects",
        "scenes",
        "stable_hope_objects",
        "stable_scanned_objects",
        "textures",
        "turbosquid_objects",
    ):
        if not any((assets / directory).iterdir()):
            raise ValueError(f"Empty asset directory {directory}")
    files = {assets / name for name in ("serving_region.xml", "wall_frames.stl", "wall.xml")}
    for spec in specs:
        files.update([package / spec.bddl_file, package / spec.init_file])
    for file in files:
        if not file.is_file() or not file.stat().st_size:
            raise FileNotFoundError(file)
    if archive is not None and (
        archive.stat().st_size != CFG["assets_zip_bytes"] or file_sha256(archive) != CFG["assets_zip_sha256"]
    ):
        raise ValueError("Asset archive integrity mismatch")
    members = 0
    if archive is not None:
        import zipfile
        import zlib
        from concurrent.futures import ThreadPoolExecutor

        # The pinned release ZIP retains the publisher's relative build directory.
        release_root = Path(
            "inspire/hdd/project/embodied-multimodality/public/syfei/libero_new/release/dataset/LIBERO-plus-0/assets"
        )
        asset_root = assets.resolve()

        def verify_batch(entries):
            count = 0
            for entry in entries:
                rel = Path(entry.filename)
                if entry.is_dir() or "__MACOSX" in rel.parts or rel.name == ".DS_Store":
                    continue
                if rel.is_absolute() or ".." in rel.parts:
                    raise ValueError(f"Unexpected asset archive path: {rel}")
                if rel.is_relative_to(release_root):
                    rel = Path("assets") / rel.relative_to(release_root)
                if rel.parts[0] != "assets":
                    raise ValueError(f"Unexpected asset archive path: {rel}")
                extracted = (package / rel).resolve()
                if not extracted.is_relative_to(asset_root) or extracted.stat().st_size != entry.file_size:
                    raise ValueError(f"Missing or truncated extracted asset: {rel}")
                crc = 0
                with extracted.open("rb") as f:
                    for block in iter(lambda: f.read(1 << 20), b""):
                        crc = zlib.crc32(block, crc)
                if crc != entry.CRC:
                    raise ValueError(f"Extracted asset checksum mismatch: {rel}")
                count += 1
            return count

        # Hundreds of thousands of small files reside on the data-volume filesystem.
        # Batching bounds the number of pending futures while retaining every size/CRC check.
        with zipfile.ZipFile(archive) as zipped:
            entries = zipped.infolist()
            batches = (entries[i : i + 128] for i in range(0, len(entries), 128))
            pool = ThreadPoolExecutor(max_workers=8)
            try:
                members = sum(pool.map(verify_batch, batches))
            finally:
                pool.shutdown(wait=True, cancel_futures=True)
        if not members:
            raise ValueError("Asset archive has no files")
    return {
        "referenced_files": len(files),
        "archive_verified": archive is not None,
        "verified_zip_members": members,
    }
