#!/usr/bin/env python3
"""Build or verify a sync-ready ``MANIFEST.json`` for a collected-data directory (stdlib only, CPU only).

Collected data (S1 golden cache, branch bundles, training sets, router features) is append-only and
synced to cloud storage later. Every top-level data directory carries a manifest so that a sync can
be verified byte-for-byte on both ends:

    python scripts/build_data_manifest.py build  "$FERMATA_DATA_ROOT/libero_pro/main"
    python scripts/build_data_manifest.py verify "$FERMATA_DATA_ROOT/libero_pro/main"

``build`` refuses to silently drop files: if a previous manifest lists a file that no longer exists it
exits non-zero (collected data must never be deleted or rewritten in place). ``verify`` recomputes
every sha256 and reports missing / changed / unlisted files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

MANIFEST = "MANIFEST.json"
SKIP_NAMES = {MANIFEST, ".DS_Store"}
SKIP_SUFFIXES = (".tmp", ".partial", ".lock")


def sha256_file(path: Path, chunk: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def iter_files(root: Path):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        for name in sorted(filenames):
            if name in SKIP_NAMES or name.endswith(SKIP_SUFFIXES) or name.startswith("."):
                continue
            p = Path(dirpath) / name
            if p.is_file():
                yield p


def scan(root: Path) -> dict[str, dict[str, object]]:
    return {
        p.relative_to(root).as_posix(): {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
        for p in iter_files(root)
    }


def load_manifest(root: Path) -> dict[str, object] | None:
    m = root / MANIFEST
    return json.loads(m.read_text(encoding="utf-8")) if m.is_file() else None


def build(root: Path, *, allow_removed: bool = False) -> int:
    old = load_manifest(root)
    files = scan(root)
    if old is not None:
        removed = sorted(set(old.get("files", {})) - set(files))
        if removed and not allow_removed:
            print(f"[manifest] ERROR: {len(removed)} previously recorded file(s) are gone, e.g. {removed[:5]}", file=sys.stderr)
            print("[manifest] collected data is append-only; restore them or pass --allow-removed deliberately", file=sys.stderr)
            return 2
        changed = sorted(k for k, v in files.items() if k in old.get("files", {}) and old["files"][k]["sha256"] != v["sha256"])
        if changed:
            print(f"[manifest] WARNING: {len(changed)} file(s) changed in place, e.g. {changed[:5]}", file=sys.stderr)
    payload = {
        "root_name": root.name,
        "created_utc": (old or {}).get("created_utc") or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "num_files": len(files),
        "total_bytes": int(sum(int(v["bytes"]) for v in files.values())),
        "files": files,
    }
    tmp = root / f".{MANIFEST}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, root / MANIFEST)
    print(f"[manifest] {root / MANIFEST}: {payload['num_files']} files, {payload['total_bytes'] / 1e9:.3f} GB")
    return 0


def verify(root: Path) -> int:
    old = load_manifest(root)
    if old is None:
        print(f"[manifest] ERROR: no {MANIFEST} under {root}", file=sys.stderr)
        return 2
    recorded: dict[str, dict[str, object]] = old.get("files", {})
    current = scan(root)
    missing = sorted(set(recorded) - set(current))
    unlisted = sorted(set(current) - set(recorded))
    changed = sorted(k for k in set(recorded) & set(current) if recorded[k]["sha256"] != current[k]["sha256"])
    for label, items in (("missing", missing), ("changed", changed), ("unlisted", unlisted)):
        if items:
            print(f"[manifest] {label}: {len(items)} e.g. {items[:5]}")
    ok = not missing and not changed
    print(f"[manifest] verify {'OK' if ok else 'FAILED'}: {len(recorded)} recorded, {len(unlisted)} new unlisted")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("build", "verify"))
    ap.add_argument("root", type=Path)
    ap.add_argument("--allow-removed", action="store_true", help="accept files missing since the last manifest")
    args = ap.parse_args(argv)
    root = args.root.expanduser().resolve()
    if not root.is_dir():
        print(f"[manifest] ERROR: {root} is not a directory", file=sys.stderr)
        return 2
    return build(root, allow_removed=args.allow_removed) if args.action == "build" else verify(root)


if __name__ == "__main__":
    sys.exit(main())
