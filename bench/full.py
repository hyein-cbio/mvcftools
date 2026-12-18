"""Full sharded checkpoint round trip, using only the Python standard library."""
import argparse
import filecmp
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

parser = argparse.ArgumentParser()
parser.add_argument("reference", type=Path)
parser.add_argument("--bin", default="target/release/mvcftools")
args = parser.parse_args()
base = args.reference
index = "model.safetensors.index.json"
files = sorted(set(json.loads((base / index).read_bytes())["weight_map"].values()))


def run(*cmd):
    start = time.monotonic()
    pid = os.posix_spawnp(args.bin, [args.bin, *map(str, cmd)], os.environ)
    _, status, usage = os.wait4(pid, 0)
    if status:
        raise RuntimeError(f"{cmd[0]} failed: {status}")
    rss = usage.ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024)
    print(cmd[0], round(time.monotonic() - start, 3), "s", round(rss, 2), "MiB peak RSS", flush=True)


with tempfile.TemporaryDirectory() as temp:
    root = Path(temp)
    alt, restored = root / "variant", root / "restored"
    alt.mkdir()
    shutil.copyfile(base / index, alt / index)
    total = 0
    for name in files:
        if not name.endswith(".safetensors") or Path(name).name != name:
            raise ValueError("expected flat shard filenames")
        total += (base / name).stat().st_size
        shutil.copyfile(base / name, alt / name)
        with (alt / name).open("r+b") as f:
            start = 8 + int.from_bytes(f.read(8), "little")
            # Synthetic storage test only: toggle one low bit at each end.
            for offset in (start, os.fstat(f.fileno()).st_size - 1):
                f.seek(offset)
                value = f.read(1)[0]
                f.seek(offset)
                f.write(bytes([value ^ 1]))
    print("shards", len(files), "bytes", total, flush=True)
    patch = root / "full.mvcf.gz"
    run("diff", base, alt, "-z", "-o", patch)
    run("index", patch)
    run("stats", patch)
    print("patch", patch.stat().st_size, "CSI", Path(str(patch) + ".csi").stat().st_size)
    run("validate", patch, "--reference", base)
    run("apply", base, patch, "-o", restored)
    for name in [index, *files]:
        if not filecmp.cmp(alt / name, restored / name, shallow=False):
            raise RuntimeError(f"not bit-exact: {name}")
    print("All shard and index bytes match.")
