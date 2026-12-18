"""Profile and benchmark streaming diff. See bench/README.md."""

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import platform
import random
import statistics
import subprocess as sp
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

try:
    from compression import zstd
except ImportError:  # Python < 3.14
    import zstandard as zstd


def xor_compressor():
    compressor = zstd.ZstdCompressor(level=3)
    return (
        compressor.compressobj() if hasattr(compressor, "compressobj") else compressor
    )


BLOCK = 65536
LIMIT = 8 << 20
N = 1 << 19  # BF16 elements per tensor
INDEX = "model.safetensors.index.json"
NAMES = [f"layer.{i}.weight" for i in range(4)]


def header(items):
    info = {}
    offset = 0
    for name, dtype, count, width in items:
        end = offset + width * count
        info[name] = dict(dtype=dtype, shape=[count], data_offsets=[offset, end])
        offset = end
    raw = json.dumps(info, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    return len(raw).to_bytes(8, "little") + raw


def fixture(root, values):
    root.mkdir()
    mapping = {}
    for i in (0, 2):
        file = f"part-{i // 2}.safetensors"
        keys = NAMES[i : i + 2]
        mapping.update(dict.fromkeys(keys, file))
        with (root / file).open("wb") as f:
            f.write(header((k, "BF16", N, 2) for k in keys))
            f.write(values[i * N : (i + 2) * N].tobytes())
    (root / INDEX).write_text(
        json.dumps(dict(metadata=dict(total_size=values.nbytes), weight_map=mapping))
    )


def cases(seed):
    total = N * 4
    yield "unchanged", []
    for label, mid in [("block", BLOCK // 2), ("tensor", N), ("shard", 2 * N)]:
        yield label + "_edge", [mid - 1, mid]
    yield "four_edges", [0, 2 * N - 1, 2 * N, total - 1]
    rng = np.random.default_rng(seed)
    for bp in (1, 10, 100, 500, 1000, 2000, 5000):
        k = round(total * bp / 10000)
        yield f"cluster_{bp}bp", slice(0, k)
        yield f"scatter_{bp}bp", rng.choice(total, k, replace=False)
    used = 0
    for i in range(N):
        if used + len(NAMES[0]) + 48 > LIMIT:
            yield "last_cached", slice(0, i)
            yield "first_replay", slice(0, i + 1)
            break
        used += len(f"{NAMES[0]}\t{i + 1}\t.\t0000\t0001\t.\tPASS\t.\n")
    yield "dense", slice(None)


def read_model(path):
    path = path / INDEX if path.is_dir() else path
    mapping = None
    if path.suffix == ".json":
        mapping = json.loads(path.read_bytes())["weight_map"]
        files = sorted(set(mapping.values()))
        if any(Path(f).name != f or not f.endswith(".safetensors") for f in files):
            raise ValueError("expected flat shard paths")
        files = [path.parent / f for f in files]
    else:
        files = [path]
    tensors = {}
    for file in files:
        with file.open("rb") as f:
            size = int.from_bytes(f.read(8), "little")
            if not 0 < size <= 100_000_000:
                raise ValueError("invalid header")
            meta = json.loads(f.read(size))
        meta.pop("__metadata__", None)
        cursor = 0
        for key, t in sorted(meta.items(), key=lambda x: x[1]["data_offsets"]):
            a, b = t["data_offsets"]
            count = math.prod(t["shape"])
            width = (b - a) // count if count else 1
            if (
                key in tensors
                or a != cursor
                or b - a != count * width
                or width not in (1, 2, 4, 8)
                or (mapping is not None and mapping.get(key) != file.name)
            ):
                raise ValueError(f"invalid or unsupported tensor {key}")
            tensors[key] = (t["dtype"], t["shape"], width, file, 8 + size + a)
            cursor = b
        if cursor + size + 8 != file.stat().st_size:
            raise ValueError("payload length")
    if mapping is not None and tensors.keys() != mapping.keys():
        raise ValueError("index mismatch")
    return tensors, sum(f.stat().st_size for f in set(files + [path]))


def chunks(left, right):
    if left.keys() != right.keys():
        raise ValueError("tensor set mismatch")
    for key in sorted(left):
        dt, shape, w, p, off = left[key]
        if right[key][:3] != (dt, shape, w):
            raise ValueError(f"schema mismatch {key}")
        q, dest = right[key][3:]
        with p.open("rb") as a, q.open("rb") as b:
            a.seek(off)
            b.seek(dest)
            length = w * math.prod(shape)
            for start in range(0, length, BLOCK):
                size = min(BLOCK, length - start)
                x, y = a.read(size), b.read(size)
                if len(x) != size or len(y) != size:
                    raise ValueError("short read")
                yield key, start // w, w, x, y


def profile(ref, alt):
    left, _ = read_model(ref)
    right, full = read_model(alt)
    counts = dict.fromkeys(left, 0)
    changed = blocks = touched = second = rows = xor_bytes = 0
    first = None
    compressor = xor_compressor()
    for key, offset, w, x, y in chunks(left, right):
        blocks += 1
        delta = np.frombuffer(x, "u1") ^ np.frombuffer(y, "u1")
        xor_bytes += len(compressor.compress(delta.tobytes()))
        if x == y:
            continue
        touched += 1
        second += 2 * len(x)
        pos = np.flatnonzero(delta.reshape(-1, w).any(axis=1)) + offset + 1
        # Exact ASCII lengths, including tabs and newline. Guard BEFORE append.
        name_size = len(key.encode())
        lengths = (
            15
            + name_size
            + 4 * w
            + np.searchsorted([10**i for i in range(1, 19)], pos, side="right")
            + 1
        )
        ends = rows + np.cumsum(lengths)
        if first is None:
            overflow = np.flatnonzero(ends - lengths + name_size + 40 + 4 * w > LIMIT)
            if overflow.size:
                first = changed + int(overflow[0]) + 1
        rows = int(ends[-1])
        changed += len(pos)
        counts[key] += len(pos)
    xor_bytes += len(compressor.flush())
    schema = []
    coo = total = 0
    for k, n in sorted(counts.items()):
        dt, shape, w = left[k][:3]
        count = math.prod(shape)
        total += count
        if n:
            iw = 4 if count <= 2**32 else 8
            schema.extend([(k + ".pos", f"U{iw * 8}", n, iw), (k + ".alt", dt, n, w)])
            coo += n * (iw + w)
    return dict(
        loci=total,
        changed=changed,
        density=changed / max(total, 1),
        blocks=blocks,
        touched=touched,
        block_fraction=touched / max(blocks, 1),
        record_bytes=rows,
        predicted_first_replay=first,
        predicted_extra_read=second if first else 0,
        full=full,
        coo_calculated=coo + len(header(schema)),
        xor_zstd=xor_bytes,
    )


def timed(cmd):
    start = time.perf_counter_ns()
    pid = os.posix_spawn(cmd[0], cmd, os.environ)
    _, status, usage = os.wait4(pid, 0)
    elapsed = (time.perf_counter_ns() - start) / 1e6
    if status:
        raise RuntimeError((cmd, status))
    return elapsed, usage.ru_maxrss / (1048576 if sys.platform == "darwin" else 1024)


def verify(binary, ref, alt, patch, work, data):
    plain = rows = count = 0
    with gzip.open(patch, "rb") as f:
        for line in f:
            plain += len(line)
            if not line.startswith(b"#"):
                rows += len(line)
                count += 1
    if (count, rows) != (data["changed"], data["record_bytes"]):
        raise ValueError(("record mismatch", count, rows, data))
    sp.run([binary, "index", patch], check=True)
    sp.run(
        [binary, "validate", patch, "--reference", ref], check=True, stdout=sp.DEVNULL
    )
    restored = work / "restored.safetensors"
    sp.run([binary, "apply", ref, patch, "-o", restored], check=True)
    if any(
        x != y for _, _, _, x, y in chunks(read_model(alt)[0], read_model(restored)[0])
    ):
        raise ValueError("reconstructed tensor mismatch")
    csi = Path(str(patch) + ".csi").stat().st_size
    return dict(
        plain=plain,
        bgzf=patch.stat().st_size,
        csi=csi,
        indexed=patch.stat().st_size + csi,
        verified=True,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pair", nargs=2, type=Path, metavar=("BASE", "TUNED"))
    p.add_argument("--bin", default="target/release/mvcftools")
    p.add_argument("--profile-only", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--repeat", type=int, default=5)
    args = p.parse_args()
    if sys.platform not in ("linux", "darwin") and not args.profile_only:
        p.error("RSS measurement requires Linux or macOS")
    if args.repeat < 2:
        p.error("need at least two repetitions")
    meta = dict(
        platform=platform.platform(),
        python=sys.version,
        numpy=np.__version__,
        zstd_backend=zstd.__name__,
        zstd_version=list(
            zstd.ZSTD_VERSION
            if hasattr(zstd, "ZSTD_VERSION")
            else zstd.zstd_version_info
        ),
        seed=args.seed,
        profile_only=args.profile_only,
        repeat=0 if args.profile_only else args.repeat,
        source="local_pair" if args.pair else "synthetic",
    )
    if not args.profile_only:
        binary = str(Path(args.bin).resolve())
        version = sp.check_output([binary, "--version"], text=True).strip()
        if not version.startswith("mvcftools "):
            p.error(f"unexpected version {version}")
        meta.update(
            binary_sha256=hashlib.sha256(Path(binary).read_bytes()).hexdigest(),
            version=version,
        )
    args.out.mkdir(parents=True)
    (args.out / "environment.json").write_text(json.dumps(meta, indent=2))
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        pairs = {}
        if args.pair:
            pairs["local_pair"] = tuple(path.resolve(strict=True) for path in args.pair)
        else:
            base = np.random.default_rng(args.seed).integers(
                0, 65536, 4 * N, dtype="<u2"
            )
            fixture(root / "base", base)
            for label, edits in cases(args.seed + 1):
                alt = base.copy()
                alt[edits] ^= 1
                fixture(root / label, alt)
                pairs[label] = root / "base", root / label
        data = {
            k: dict(source=meta["source"], case=k, **profile(*v))
            for k, v in pairs.items()
        }
        if not args.pair:
            a, b = data["last_cached"], data["first_replay"]
            if (
                a["predicted_first_replay"]
                or b["predicted_first_replay"] != a["changed"] + 1
            ):
                raise RuntimeError(a, b)
        if not args.profile_only:
            rng = random.Random(args.seed)
            samples = {k: [] for k in pairs}
            with (args.out / "runs.csv").open("w", newline="") as f:
                writer = csv.writer(f, lineterminator="\n")
                writer.writerow(
                    ["source", "case", "round", "order", "wall_ms", "peak_MiB", "bgzf"]
                )
                for rep in range(args.repeat + 1):
                    order = list(pairs)
                    rng.shuffle(order)
                    for i, k in enumerate(order):
                        ref, alt = pairs[k]
                        with tempfile.TemporaryDirectory(dir=root) as run:
                            patch = Path(run) / "delta.mvcf.gz"
                            ms, rss = timed(
                                [
                                    binary,
                                    "diff",
                                    str(ref),
                                    str(alt),
                                    "-z",
                                    "-o",
                                    str(patch),
                                ]
                            )
                            if rep == 0:
                                data[k].update(
                                    verify(binary, ref, alt, patch, Path(run), data[k])
                                )
                            elif patch.stat().st_size != data[k]["bgzf"]:
                                raise RuntimeError("inconsistent patch size")
                            else:
                                samples[k].append((ms, rss))
                            writer.writerow(
                                [
                                    meta["source"],
                                    k,
                                    rep,
                                    i,
                                    ms,
                                    rss,
                                    patch.stat().st_size,
                                ]
                            )
                            f.flush()
            for k, runs in samples.items():
                for name, vals in zip(["wall_ms", "peak_MiB"], zip(*runs)):
                    for fn in (min, statistics.median, max):
                        data[k][name + "_" + fn.__name__] = fn(vals)
        with (args.out / "summary.csv").open("w", newline="") as f:
            writer = csv.DictWriter(
                f, lineterminator="\n", fieldnames=next(iter(data.values())).keys()
            )
            writer.writeheader()
            writer.writerows(data.values())


if __name__ == "__main__":
    main()
