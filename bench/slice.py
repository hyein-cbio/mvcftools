"""Synthetic substitution sweep on a small real BF16 matrix slice (Linux/macOS)."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("reference", type=Path)
parser.add_argument("--bin", default="target/release/mvcftools")
args = parser.parse_args()
name = "model.language_model.layers.0.mlp.down_proj.weight"
index = json.loads((args.reference / "model.safetensors.index.json").read_bytes())
shard = index["weight_map"][name]
if Path(shard).name != shard:
    raise ValueError("expected a flat index")
with (args.reference / shard).open("rb") as f:
    hdr = json.loads(f.read(int.from_bytes(f.read(8), "little")))[name]
    if hdr["dtype"] != "BF16" or hdr["shape"] != [2560, 9216]:
        raise ValueError("expected Qwen3.5-4B down projection")
    f.seek(hdr["data_offsets"][0], os.SEEK_CUR)
    a = np.frombuffer(f.read(256 * 9216 * 2), "<u2").reshape(256, 9216)[:, :1024].copy()


def pack(*tensors):
    header, data = {}, bytearray()
    for key, dtype, array in tensors:
        start = len(data)
        data.extend(array.tobytes())
        header[key] = dict(dtype=dtype, shape=array.shape, data_offsets=[start, len(data)])
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    return len(encoded).to_bytes(8, "little") + encoded + data


def timed(*cmd):
    start = time.perf_counter()
    with open(os.devnull, "wb") as null:
        pid = os.posix_spawnp(args.bin, [args.bin, *map(str, cmd)], os.environ,
                              file_actions=[(os.POSIX_SPAWN_DUP2, null.fileno(), 1)])
        _, status, stats = os.wait4(pid, 0)
    if status:
        raise RuntimeError(f"{cmd} failed: {status}")
    rss = stats.ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024)
    return round(1000 * (time.perf_counter() - start), 2), round(rss, 2)


def measure(root, case, target):
    ref, alt, plain, patch, output = (root / x for x in ("ref", "alt", "raw", "p.gz", "out"))
    ref.write_bytes(pack((name, "BF16", a)))
    alt.write_bytes(pack((name, "BF16", target)))
    positions = np.flatnonzero(a != target).astype("<u4")
    coo = pack(("pos", "U32", positions), ("alt", "BF16", target.flat[positions]))
    xor = subprocess.check_output(["zstd", "-q", "-3", "-c"], input=(a ^ target).tobytes())
    delta = subprocess.check_output(["xdelta3", "-S", "none", "-e", "-c", "-s", ref, alt])
    timed("diff", ref, alt, "-o", plain)
    enc, enc_rss = timed("diff", ref, alt, "-z", "-o", patch)
    idx, _ = timed("index", patch)
    query, _ = timed("query", patch, "-r", f"{name}:1-100", "-f", "%POS")
    dec, dec_rss = timed("apply", ref, patch, "-o", output)
    if output.read_bytes() != alt.read_bytes():
        raise RuntimeError("reconstruction mismatch")
    return [case, len(positions), alt.stat().st_size, len(coo), len(xor), len(delta),
            plain.stat().st_size, patch.stat().st_size, (root / "p.gz.csi").stat().st_size,
            enc, idx, dec, query, enc_rss, dec_rss]


rng = np.random.default_rng(42)
csv_out = csv.writer(sys.stdout, lineterminator="\n")
csv_out.writerow("case calls full coo xor_zstd vcdiff mvcf bgzf csi diff_ms index_ms apply_ms query_ms diff_MiB apply_MiB".split())
for case, count in [("single", 1), ("random_1k", 1000), ("zero_column", 0),
                    ("replace_all", 0), ("random_0.01pct", 26),
                    ("random_1pct", 2621), ("dense_low_bit", 0)]:
    b = a.copy()
    if count:
        b.flat[rng.choice(a.size, count, replace=False)] ^= 1
    elif case == "zero_column":
        b[:, 0] = 0
    elif case == "replace_all":
        b[:] = rng.integers(0, 65536, a.shape, dtype="<u2")
    else:
        b ^= 1
    with tempfile.TemporaryDirectory() as temp:
        csv_out.writerow(measure(Path(temp), case, b))
