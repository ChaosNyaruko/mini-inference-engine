#!/usr/bin/env python3
"""Build each stage's example from the course text and check the program's output.

Usage:
    python3 scripts/check.py            # run every case
    python3 scripts/check.py embed attn # run only the cases whose name starts with these

Fixtures are written under target/check/<case>/ (ignored by git).
Add a new stage by writing a function that returns (files, args, expected),
or (files, args, expected, stdin), and registering it in CASES.
Numbers are compared within TOLERANCE; token IDs (ints) must match exactly.
"""

import json
import math
import random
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


def random_model(seed, n_embd=4, n_head=2, n_layer=2, n_positions=16, vocab_size=6):
    """Every weight uniform in [-1, 1], like the tester's random models.

    Python's random.Random is deterministic for a given seed, so the files (and
    the expected IDs computed from them) are the same on every run.
    """
    rng = random.Random(seed)
    u = lambda n: [rng.uniform(-1, 1) for _ in range(n)]
    e, w = n_embd, 4 * n_embd
    tensors = {
        "wte.weight": ([vocab_size, e], u(vocab_size * e)),
        "wpe.weight": ([n_positions, e], u(n_positions * e)),
        "ln_f.weight": ([e], u(e)),
        "ln_f.bias": ([e], u(e)),
    }
    for layer in range(n_layer):
        h = f"h.{layer}"
        tensors |= {
            f"{h}.ln_1.weight": ([e], u(e)),
            f"{h}.ln_1.bias": ([e], u(e)),
            f"{h}.attn.c_attn.weight": ([e, 3 * e], u(e * 3 * e)),
            f"{h}.attn.c_attn.bias": ([3 * e], u(3 * e)),
            f"{h}.attn.c_proj.weight": ([e, e], u(e * e)),
            f"{h}.attn.c_proj.bias": ([e], u(e)),
            f"{h}.ln_2.weight": ([e], u(e)),
            f"{h}.ln_2.bias": ([e], u(e)),
            f"{h}.mlp.c_fc.weight": ([e, w], u(e * w)),
            f"{h}.mlp.c_fc.bias": ([w], u(w)),
            f"{h}.mlp.c_proj.weight": ([w, e], u(w * e)),
            f"{h}.mlp.c_proj.bias": ([e], u(e)),
        }
    cfg = config(n_embd, n_head, n_layer, n_positions, vocab_size)
    return safetensors(tensors), cfg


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


def block_tensors(n_layer, with_mlp):
    """The 2-wide block from the vb8/hu4 examples, repeated for n_layer layers.

    ln_1 has weight [1, 1] and bias [0, 0], and the attention weights copy each
    row into its query, key, and value. With with_mlp, ln_2 matches ln_1 and the
    MLP keeps the first two numbers of the wide row and puts them back (hu4);
    without it, ln_2 and the MLP are all zeros, so the MLP adds nothing (vb8).
    """
    copy = [1, 0, 1, 0, 1, 0,
            0, 1, 0, 1, 0, 1]
    if with_mlp:
        ln_2_weight = [1, 1]
        c_fc = [1, 0, 0, 0, 0, 0, 0, 0,
                0, 1, 0, 0, 0, 0, 0, 0]
        mlp_c_proj = [1, 0,
                      0, 1] + [0] * 12
    else:
        ln_2_weight = [0, 0]
        c_fc = [0] * 16
        mlp_c_proj = [0] * 16
    tensors = {}
    for layer in range(n_layer):
        h = f"h.{layer}"
        tensors |= {
            f"{h}.ln_1.weight": ([2], [1, 1]),
            f"{h}.ln_1.bias": ([2], [0, 0]),
            f"{h}.attn.c_attn.weight": ([2, 6], copy),
            f"{h}.attn.c_attn.bias": ([6], [0] * 6),
            f"{h}.attn.c_proj.weight": ([2, 2], [1, 0, 0, 1]),
            f"{h}.attn.c_proj.bias": ([2], [0, 0]),
            f"{h}.ln_2.weight": ([2], ln_2_weight),
            f"{h}.ln_2.bias": ([2], [0, 0]),
            f"{h}.mlp.c_fc.weight": ([2, 8], c_fc),
            f"{h}.mlp.c_fc.bias": ([8], [0] * 8),
            f"{h}.mlp.c_proj.weight": ([8, 2], mlp_c_proj),
            f"{h}.mlp.c_proj.bias": ([2], [0, 0]),
        }
    return tensors


def block_vb8():
    # config says n_layer 2; the command runs layer 0
    tensors = block_tensors(n_layer=2, with_mlp=False)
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


def block_hu4():
    files = {
        "model.safetensors": safetensors(block_tensors(n_layer=2, with_mlp=True)),
        "config.json": config(n_embd=2, n_head=1, n_layer=2),
        "input.json": "[[1, 2]]",
    }
    args = ["block", "model.safetensors", "config.json", "0", "input.json"]
    # after attention: about [0, 3]; ln_2 gives about [-1, 1]; GELU gives
    # [-0.1588, 0.8412], added back onto [0, 3]
    expected = [[-0.15878819, 3.84116958]]
    return files, args, expected


def logits_wi3():
    # ln_f has weight [0, 0] and bias [1, -1], so the final layer norm returns
    # [1, -1] whatever the blocks produced. The token rows are [1, 1] and [1, -1].
    tensors = block_tensors(n_layer=1, with_mlp=True) | {
        "wte.weight": ([2, 2], [1, 1, 1, -1]),
        "wpe.weight": ([4, 2], [0] * 8),
        "ln_f.weight": ([2], [0, 0]),
        "ln_f.bias": ([2], [1, -1]),
    }
    files = {
        "model.safetensors": safetensors(tensors),
        "config.json": config(n_embd=2, n_head=1, n_layer=1),
        "ids.json": "[0]",
    }
    args = ["logits", "model.safetensors", "config.json", "ids.json"]
    # [1, -1]·[1, 1] = 0 and [1, -1]·[1, -1] = 2
    expected = [0.0, 2.0]
    return files, args, expected


def tiny_generate_files(ln_f_bias, tokens):
    """2-wide, 2-token model whose last row after ln_f is always ln_f_bias."""
    tensors = block_tensors(n_layer=1, with_mlp=True) | {
        "wte.weight": ([2, 2], [1, 0, 0, 1]),
        "wpe.weight": ([4, 2], [0] * 8),
        "ln_f.weight": ([2], [0, 0]),
        "ln_f.bias": ([2], ln_f_bias),
    }
    return {
        "model.safetensors": safetensors(tensors),
        "config.json": config(n_embd=2, n_head=1, n_layer=1),
        "ids.json": "[0]",
        "tokens.json": json.dumps(tokens),
    }


GENERATE_ARGS = ["generate", "model.safetensors", "config.json", "ids.json", "tokens.json"]


def generate_hh8():
    # last row is [0, 1]: token 0 scores 0, token 1 scores 1
    return tiny_generate_files([0, 1], {"count": 2}), GENERATE_ARGS, [1, 1]


def generate_hh8_tie():
    # last row is [0, 0]: every token scores 0, so the lower ID wins each time
    return tiny_generate_files([0, 0], {"count": 2}), GENERATE_ARGS, [0, 0]


def generate_df2():
    # equal scores give p = [0.5, 0.5]; running totals 0.5, 1; r = 0.6 picks token 1
    tokens = {"count": 1, "temperature": 1, "top_p": 1}
    return tiny_generate_files([0, 0], tokens), GENERATE_ARGS, [1], "0.6\n"


# The random cases below use expected IDs from a separate reference run. The
# seeds were picked so the top two choices at each step are at least 0.03
# apart, so 32-bit and 64-bit floats agree.


def random_generate_files(seed, tokens):
    model, cfg = random_model(seed)
    return {
        "model.safetensors": model,
        "config.json": cfg,
        "ids.json": "[3, 1]",
        "tokens.json": json.dumps(tokens),
    }


def generate_random_greedy():
    # 2 layers, 2 heads. Embedding new tokens at position 0 instead of their
    # index in the whole sequence (an easy KV-cache bug) gives [4, 4, 4, 4].
    return random_generate_files(5, {"count": 4}), GENERATE_ARGS, [4, 5, 4, 4]


SEED_19_RANDOM = "0.08\n0.242\n0.749\n0.451\n"


def generate_random_temperature():
    # with temperature 1 and top_p 1 the same numbers give [3, 3, 3, 0]
    tokens = {"count": 4, "temperature": 0.7, "top_p": 1}
    return random_generate_files(19, tokens), GENERATE_ARGS, [3, 3, 1, 0], SEED_19_RANDOM


def generate_random_top_p():
    # with temperature 1 and top_p 1 the same numbers give [3, 3, 3, 0]
    tokens = {"count": 4, "temperature": 1, "top_p": 0.8}
    return random_generate_files(19, tokens), GENERATE_ARGS, [3, 3, 1, 0], SEED_19_RANDOM


CASES = {
    "embed-pq6": embed_pq6,
    "attn-mo0": attn_mo0,
    "attn-bx7": attn_bx7,
    "block-vb8": block_vb8,
    "block-hu4": block_hu4,
    "logits-wi3": logits_wi3,
    "generate-hh8": generate_hh8,
    "generate-hh8-tie": generate_hh8_tie,
    "generate-df2": generate_df2,
    "generate-random-greedy": generate_random_greedy,
    "generate-random-temperature": generate_random_temperature,
    "generate-random-top_p": generate_random_top_p,
}

# ---------------------------------------------------------------- runner


def close(actual, expected):
    if isinstance(expected, list):
        return (
            isinstance(actual, list)
            and len(actual) == len(expected)
            and all(close(a, e) for a, e in zip(actual, expected))
        )
    if isinstance(expected, int):  # a token ID
        return actual == expected
    return isinstance(actual, (int, float)) and abs(actual - expected) <= TOLERANCE


def run_case(name, build):
    files, args, expected, *rest = build()
    stdin = rest[0] if rest else ""
    case_dir = OUT_DIR / name
    case_dir.mkdir(parents=True, exist_ok=True)
    for filename, content in files.items():
        mode = "wb" if isinstance(content, bytes) else "w"
        with open(case_dir / filename, mode) as f:
            f.write(content)

    result = subprocess.run(
        [str(PROGRAM), *args], cwd=case_dir, input=stdin, capture_output=True, text=True
    )
    # sys.exit(result.returncode)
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
