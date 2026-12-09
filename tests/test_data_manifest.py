"""CPU tests for scripts/build_data_manifest.py (sync-ready manifests for collected data)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location("build_data_manifest", REPO / "scripts" / "build_data_manifest.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_manifest_build_verify_and_append_only(tmp_path) -> None:
    m = _load()
    root = tmp_path / "libero_pro" / "main"
    br = root / "branches" / "ep0001__cut0120__fermata_complete"
    (br / "round_000").mkdir(parents=True)
    (br / "result.json").write_text(json.dumps({"official_success": True}))
    (br / "rounds.json").write_text("[]")
    (br / "round_000" / "agentview_image.png").write_bytes(b"\x89PNG fake")
    (root / "s1_cache" / "train").mkdir(parents=True)
    (root / "s1_cache" / "train" / "episodes.jsonl").write_text('{"ok": 1}\n')
    (root / "branches" / "partial.tmp").write_text("ignored")

    assert m.main(["build", str(root)]) == 0
    man = json.loads((root / "MANIFEST.json").read_text())
    assert man["num_files"] == 4 and "branches/partial.tmp" not in man["files"]
    assert m.main(["verify", str(root)]) == 0

    # appended data is reported as unlisted but does not fail verification
    (root / "s1_cache" / "train" / "more.jsonl").write_text("{}\n")
    assert m.main(["verify", str(root)]) == 0
    assert m.main(["build", str(root)]) == 0

    # in-place modification fails verification
    (br / "rounds.json").write_text("[1]")
    assert m.main(["verify", str(root)]) == 1
    assert m.main(["build", str(root)]) == 0

    # deleting recorded data is refused unless explicitly allowed
    (root / "s1_cache" / "train" / "more.jsonl").unlink()
    assert m.main(["build", str(root)]) == 2
    assert m.main(["build", str(root), "--allow-removed"]) == 0
