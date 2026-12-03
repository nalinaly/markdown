#!/usr/bin/env python3
"""Verify that extracted upstream files remain byte-for-byte unchanged."""
import hashlib
import json
from pathlib import Path


def main():
    vendor = Path(__file__).resolve().parents[1] / "vendor"
    manifest = json.loads((vendor / "upstream.json").read_text())
    root = vendor / "ops-transformer"
    expected = manifest["files"]
    actual = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()}
    if actual != set(expected):
        raise SystemExit(f"Vendor file set differs: missing={set(expected) - actual}, extra={actual - set(expected)}")
    for name, digest in expected.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise SystemExit(f"Upstream file modified: {name}")
    generated = json.loads((vendor / "cann-generated.json").read_text())
    helper = vendor.parent / generated["generated_file"]
    if hashlib.sha256(helper.read_bytes()).hexdigest() != generated["generated_sha256"]:
        raise SystemExit("SDK-generated tiling loading helper modified")
    print(f"Verified {len(expected)} unmodified upstream files at {manifest['commit']}")


if __name__ == "__main__":
    main()
