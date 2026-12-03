#!/usr/bin/env python3
"""Generate quantized inputs and an independent float64 dense-attention reference."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, default=Path("build/tiling/tiling.json"))
    parser.add_argument("--output", type=Path, default=Path("build/input"))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--uniform-q", action="store_true", help="Q=0: every attention row must equal mean(V)")
    args = parser.parse_args()
    config = json.loads(args.metadata.read_text())
    rng = np.random.default_rng(args.seed)
    q = (rng.standard_normal(config["query_shape"]) * 0.5).astype("<f2")
    k = (rng.standard_normal(config["kv_shape"]) * 0.5).astype("<f2")
    v = (rng.standard_normal(config["kv_shape"]) * 0.5).astype("<f2")
    if args.uniform_q:
        q.fill(0)
    scores = (q.astype(np.float64) @ k.astype(np.float64).swapaxes(-1, -2)) * config["scale"]
    maximum = scores.max(axis=-1, keepdims=True)
    exponentials = np.exp(scores - maximum)
    denominator = exponentials.sum(axis=-1, keepdims=True)
    result = (exponentials / denominator) @ v.astype(np.float64)
    if args.uniform_q:
        np.testing.assert_allclose(result, np.broadcast_to(v.astype(np.float64).mean(axis=-2, keepdims=True), result.shape),
                                   rtol=1e-12, atol=1e-12)
    args.output.mkdir(parents=True, exist_ok=True)
    arrays = {"query.bin": q, "key.bin": k, "value.bin": v, "reference.bin": result.astype("<f4"),
              "reference_max.bin": np.repeat(maximum, 8, axis=-1).astype("<f4"),
              "reference_sum.bin": np.repeat(denominator, 8, axis=-1).astype("<f4")}
    hashes = {}
    for name, array in arrays.items():
        data = array.tobytes(order="C")
        (args.output / name).write_bytes(data)
        hashes[name] = hashlib.sha256(data).hexdigest()
    provenance = {"seed": args.seed, "uniform_query": args.uniform_q, "configuration": config,
                  "numpy_version": np.__version__, "reference_precision": "float64 from stored FP16 inputs",
                  "files_sha256": hashes}
    (args.output / "inputs.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"Prepared {args.output}: Q={q.shape}, K/V={k.shape}, uniform_q={args.uniform_q}")


if __name__ == "__main__":
    main()
