#!/usr/bin/env python3
"""Build each stage's example from the course text and check the program's output.

Usage:
    python3 scripts/check.py            # run every case
    python3 scripts/check.py embed attn # run only the cases whose name starts with these

Fixtures are written under target/check/<case>/ (ignored by git).
Add a new stage by writing a function that returns (files, args, expected)
and registering it in CASES.
"""

import json
import math
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROGRAM = ROOT / "your_program.sh"
OUT_DIR = ROOT / "target" / "check"
TOLERANCE = 1e-4


def safetensors(tensors):
    """tensors: {name: (shape, values)} -> bytes of an F32 safetensors file."""
    header, data = {}, b""
    for name, (shape, values) in tensors.items():
        assert math.prod(shape) == len(values), f"{name}: shape {shape} vs {len(values)} values"
        raw = struct.pack(f"<{len(values)}f", *values)
        header[name] = {
            "dtype": "F32",
            "shape": shape,
            "data_offsets": [len(data), len(data) + len(raw)],
        }
        data += raw
    header_bytes = json.dumps(header).encode()
    return struct.pack("<Q", len(header_bytes)) + header_bytes + data


def config(n_embd, n_head=1, n_layer=1, n_positions=4, vocab_size=2):
    return json.dumps(
        {
            "n_embd": n_embd,
            "n_head": n_head,
            "n_layer": n_layer,
            "n_positions": n_positions,
            "vocab_size": vocab_size,
        }
    )


# ---------------------------------------------------------------- cases


def embed_pq6():
    files = {
        "model.safetensors": safetensors(
            {
                "wte.weight": ([2, 2], [1, 2, 3, 4]),
                "wpe.weight": ([2, 2], [10, 20, 30, 40]),
            }
        ),
        "ids.json": "[1, 0]",
    }
    args = ["embed", "model.safetensors", "ids.json"]
    expected = [[13.0, 24.0], [31.0, 42.0]]
    return files, args, expected


def attn_mo0():
    files = {
        "model.safetensors": safetensors(
            {
                "h.0.attn.c_attn.weight": ([1, 3], [1, 1, 1]),
                "h.0.attn.c_attn.bias": ([3], [0, 0, 0]),
                "h.0.attn.c_proj.weight": ([1, 1], [1]),
                "h.0.attn.c_proj.bias": ([1], [0]),
            }
        ),
        "config.json": config(n_embd=1),
        "input.json": "[[1], [2]]",
    }
    args = ["attn", "model.safetensors", "config.json", "0", "input.json"]
    expected = [[1.0], [1.8807970779778822]]
    return files, args, expected


def attn_bx7():
    # The weights copy each row into its query, key, and value.
    copy = [1, 0, 1, 0, 1, 0,
            0, 1, 0, 1, 0, 1]
    files = {
        "model.safetensors": safetensors(
            {
                "h.0.attn.c_attn.weight": ([2, 6], copy),
                "h.0.attn.c_attn.bias": ([6], [0] * 6),
                "h.0.attn.c_proj.weight": ([2, 2], [1, 0, 0, 1]),
                "h.0.attn.c_proj.bias": ([2], [0, 0]),
            }
        ),
        "config.json": config(n_embd=2, n_head=2),
        "input.json": "[[1, 0], [0, 1]]",
    }
    args = ["attn", "model.safetensors", "config.json", "0", "input.json"]
    expected = [[1.0, 0.0], [0.5, 0.7310585786300049]]
    return files, args, expected


def block_vb8():
    # ln_1 has weight [1, 1] and bias [0, 0], and the attention weights copy each
    # row into its query, key, and value. The file also holds ln_2 and the MLP,
    # all zeros, as the course's tester writes them; this stage ignores them.
    copy = [1, 0, 1, 0, 1, 0,
            0, 1, 0, 1, 0, 1]
    tensors = {}
    for layer in range(2):  # config says n_layer 2; the command runs layer 0
        h = f"h.{layer}"
        tensors |= {
            f"{h}.ln_1.weight": ([2], [1, 1]),
            f"{h}.ln_1.bias": ([2], [0, 0]),
            f"{h}.attn.c_attn.weight": ([2, 6], copy),
            f"{h}.attn.c_attn.bias": ([6], [0] * 6),
            f"{h}.attn.c_proj.weight": ([2, 2], [1, 0, 0, 1]),
            f"{h}.attn.c_proj.bias": ([2], [0, 0]),
            f"{h}.ln_2.weight": ([2], [0, 0]),
            f"{h}.ln_2.bias": ([2], [0, 0]),
            f"{h}.mlp.c_fc.weight": ([2, 8], [0] * 16),
            f"{h}.mlp.c_fc.bias": ([8], [0] * 8),
            f"{h}.mlp.c_proj.weight": ([8, 2], [0] * 16),
            f"{h}.mlp.c_proj.bias": ([2], [0, 0]),
        }
    files = {
        "model.safetensors": safetensors(tensors),
        "config.json": config(n_embd=2, n_head=1, n_layer=2),
        "input.json": "[[1, 2]]",
    }
    args = ["block", "model.safetensors", "config.json", "0", "input.json"]
    # layer norm gives [-0.5, 0.5] / sqrt(0.25 + 1e-5), about [-1, 1];
    # the row attends only to itself, so [1, 2] + [-1, 1]
    expected = [[0.0, 3.0]]
    return files, args, expected


CASES = {
    "embed-pq6": embed_pq6,
    "attn-mo0": attn_mo0,
    "attn-bx7": attn_bx7,
    "block-vb8": block_vb8,
}

# ---------------------------------------------------------------- runner


def close(actual, expected):
    if isinstance(expected, list):
        return (
            isinstance(actual, list)
            and len(actual) == len(expected)
            and all(close(a, e) for a, e in zip(actual, expected))
        )
    return isinstance(actual, (int, float)) and abs(actual - expected) <= TOLERANCE


def run_case(name, build):
    files, args, expected = build()
    case_dir = OUT_DIR / name
    case_dir.mkdir(parents=True, exist_ok=True)
    for filename, content in files.items():
        mode = "wb" if isinstance(content, bytes) else "w"
        with open(case_dir / filename, mode) as f:
            f.write(content)

    result = subprocess.run(
        [str(PROGRAM), *args], cwd=case_dir, capture_output=True, text=True
    )
    if result.returncode != 0:
        # stderr starts with cargo's build output; the program's own errors are at the end
        tail = "\n".join(result.stderr.strip().splitlines()[-5:])
        return False, f"exit code {result.returncode}\n{tail}"
    try:
        actual = json.loads(result.stdout)
    except json.JSONDecodeError:
        return False, f"stdout is not JSON:\n{result.stdout.strip()}"
    if not close(actual, expected):
        return False, f"expected {expected}\n     got {actual}"
    return True, ""


def main():
    prefixes = sys.argv[1:]
    selected = {
        name: build
        for name, build in CASES.items()
        if not prefixes or any(name.startswith(p) for p in prefixes)
    }
    if not selected:
        sys.exit(f"no case matches {prefixes}; cases: {', '.join(CASES)}")

    failed = 0
    for name, build in selected.items():
        ok, message = run_case(name, build)
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
        if not ok:
            failed += 1
            print("      " + message.replace("\n", "\n      "))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
