use crate::{COLUMNS, VERSION, allele, ensure_absent, patch::Patch, rows::Rows, width};
use anyhow::{Context, Result, ensure};
use safetensors::{Dtype, tensor::Metadata};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File},
    io::{BufWriter, Read, Seek, SeekFrom, Write},
    path::Path,
};

const INDEX: &str = "model.safetensors.index.json";
const MAX_HEADER_SIZE: u64 = 100_000_000;

#[derive(Deserialize)]
struct Manifest {
    weight_map: BTreeMap<String, String>,
}

struct Shard {
    filename: String,
    file: File,
    header: Vec<u8>,
    file_len: u64,
}
struct Entry {
    shard: usize,
    offset: u64,
    len: usize,
    shape: Vec<usize>,
    dtype: Dtype,
    size: usize,
}

pub struct Element<'a> {
    pub dtype: Dtype,
    pub shape: &'a [usize],
    pub bytes: &'a [u8],
}

pub struct Checkpoint {
    manifest: Option<Vec<u8>>,
    shards: Vec<Shard>,
    entries: BTreeMap<String, Entry>,
}

// Sorted report rows usually hit the same tensor block. Keep one block per
// report, not per tensor or shard, and never read past the tensor's end.
pub struct ElementReader<'a> {
    model: &'a Checkpoint,
    key: Option<(usize, u64)>,
    buffer: Vec<u8>,
}

impl ElementReader<'_> {
    pub fn element(&mut self, name: &str, pos: usize) -> Result<Element<'_>> {
        let e = self
            .model
            .entries
            .get(name)
            .with_context(|| format!("unknown tensor {name}"))?;
        ensure!(
            (1..=e.len / e.size).contains(&pos),
            "{name}:{pos}: POS out of bounds"
        );
        let offset = (pos - 1) * e.size;
        // BLOCK is divisible by every supported element width.
        let start = offset / BLOCK * BLOCK;
        let key = (e.shard, e.offset + start as u64);
        if self.key != Some(key) {
            let len = BLOCK.min(e.len - start);
            self.key = None;
            read_at(
                &self.model.shards[e.shard].file,
                key.1,
                &mut self.buffer[..len],
            )?;
            self.key = Some(key);
        }
        let i = offset - start;
        Ok(Element {
            dtype: e.dtype,
            shape: &e.shape,
            bytes: &self.buffer[i..i + e.size],
        })
    }
}

fn read_at(file: &File, offset: u64, buf: &mut [u8]) -> Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(buf, offset)?;
    }
    #[cfg(not(unix))]
    {
        let mut f = file;
        f.seek(SeekFrom::Start(offset))?;
        f.read_exact(buf)?;
    }
    Ok(())
}

impl Checkpoint {
    pub fn open(path: &Path) -> Result<Self> {
        let path = if path.is_dir() {
            path.join(INDEX)
        } else {
            path.to_owned()
        };
        let root = path.parent().context("invalid checkpoint path")?;
        let manifest = if path.extension().is_some_and(|x| x == "json") {
            Some(fs::read(&path).with_context(|| path.display().to_string())?)
        } else {
            None
        };
        let index: Option<Manifest> = manifest
            .as_deref()
            .map(serde_json::from_slice)
            .transpose()?;
        let files: BTreeSet<String> = if let Some(m) = &index {
            ensure!(!m.weight_map.is_empty(), "empty weight_map");
            m.weight_map.values().cloned().collect()
        } else {
            BTreeSet::from(["single".into()])
        };
        let mut shards = Vec::new();
        let mut entries = BTreeMap::new();
        for filename in files {
            let file = if index.is_some() {
                ensure!(
                    filename.ends_with(".safetensors") && !filename.contains(['/', '\\', ':']),
                    "unsafe shard name {filename}"
                );
                root.join(&filename)
            } else {
                path.clone()
            };
            let mut file_handle = File::open(&file).with_context(|| file.display().to_string())?;
            let file_len = file_handle.metadata()?.len();
            ensure!(
                file_len >= 8,
                "{}: safetensors header too small",
                file.display()
            );
            let mut prefix = [0u8; 8];
            file_handle.read_exact(&mut prefix)?;
            let header_json_len = u64::from_le_bytes(prefix);
            ensure!(
                header_json_len <= MAX_HEADER_SIZE,
                "{}: safetensors header too large",
                file.display()
            );
            let header_len = 8u64
                .checked_add(header_json_len)
                .filter(|&n| n <= file_len)
                .with_context(|| {
                    format!("{}: invalid safetensors header length", file.display())
                })?;
            let mut header = vec![0u8; header_len as usize];
            header[..8].copy_from_slice(&prefix);
            file_handle.read_exact(&mut header[8..])?;
            let header_str =
                std::str::from_utf8(&header[8..]).with_context(|| file.display().to_string())?;
            let metadata: Metadata =
                serde_json::from_str(header_str).with_context(|| file.display().to_string())?;
            ensure!(
                header_len.checked_add(metadata.data_len() as u64) == Some(file_len),
                "{}: safetensors metadata does not match file length",
                file.display()
            );
            for (name, info) in metadata.tensors() {
                if let Some(m) = &index {
                    ensure!(
                        m.weight_map.get(&name) == Some(&filename),
                        "wrong shard or unlisted tensor {name}"
                    );
                }
                let size = width(&name, info.dtype)?;
                let (start, end) = info.data_offsets;
                let entry = Entry {
                    shard: shards.len(),
                    offset: header_len + start as u64,
                    len: end - start,
                    shape: info.shape.clone(),
                    dtype: info.dtype,
                    size,
                };
                ensure!(
                    entries.insert(name, entry).is_none(),
                    "duplicate tensor across shards"
                );
            }
            shards.push(Shard {
                filename,
                file: file_handle,
                header,
                file_len,
            });
        }
        if let Some(m) = index {
            ensure!(
                entries.len() == m.weight_map.len(),
                "weight_map references absent tensors"
            );
        }
        Ok(Self {
            manifest,
            shards,
            entries,
        })
    }

    pub fn elements(&self) -> ElementReader<'_> {
        ElementReader {
            model: self,
            key: None,
            buffer: vec![0; BLOCK],
        }
    }

    fn digest(&self) -> Result<String> {
        let mut h = hasher();
        let mut buffer = vec![0u8; WINDOW];
        for (name, e) in &self.entries {
            hash_header(&mut h, name, e);
            let file = &self.shards[e.shard].file;
            for offset in (0..e.len).step_by(buffer.len()) {
                let len = (e.len - offset).min(buffer.len());
                let data = &mut buffer[..len];
                read_at(file, e.offset + offset as u64, data)?;
                h.update(&*data);
            }
        }
        Ok(hex(h))
    }

    pub fn check_reference(&self, rows: &Rows) -> Result<()> {
        let digest = if rows.legacy {
            ensure!(
                self.manifest.is_none(),
                "v0.1 requires the original single file"
            );
            let mut h = Sha256::new();
            let mut buffer = vec![0u8; WINDOW];
            let shard = &self.shards[0];
            let mut offset = 0u64;
            while offset < shard.file_len {
                let len = (shard.file_len - offset).min(buffer.len() as u64) as usize;
                let data = &mut buffer[..len];
                read_at(&shard.file, offset, data)?;
                h.update(&*data);
                offset += len as u64;
            }
            hex(h)
        } else {
            self.digest()?
        };
        ensure!(
            rows.digest == format!("##reference_sha256={digest}"),
            "mismatched reference SHA-256"
        );
        Ok(())
    }

    // Visit loci in canonical order. Validation runs the same algorithm without
    // materializing the result.
    pub fn restore(&self, patch: &mut Patch, output: Option<&Path>) -> Result<u64> {
        if patch.rows.legacy {
            self.check_reference(&patch.rows)?;
        }
        let mut writers = Vec::new();
        let mut stage = None;
        let mut single = None;
        if let Some(out) = output {
            ensure_absent(out)?;
            let parent = out.parent().context("invalid output")?;
            if let Some(json) = &self.manifest {
                let mut builder = tempfile::Builder::new();
                let mut options = File::options();
                options.write(true).create_new(true);
                #[cfg(unix)]
                {
                    use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
                    builder.permissions(fs::Permissions::from_mode(0o700));
                    options.mode(0o600);
                }
                let dir = builder.tempdir_in(parent)?;
                for shard in &self.shards {
                    writers.push(BufWriter::new(
                        options.open(dir.path().join(&shard.filename))?,
                    ));
                }
                options.open(dir.path().join(INDEX))?.write_all(json)?;
                stage = Some(dir);
            } else {
                let (file, path) = tempfile::NamedTempFile::new_in(parent)?.into_parts();
                single = Some((path, out));
                writers.push(BufWriter::new(file));
            }
            for (writer, shard) in writers.iter_mut().zip(&self.shards) {
                writer.write_all(&shard.header)?;
            }
        }
        let mut source_hash = (!patch.rows.legacy).then(hasher);
        let mut target_hash = patch.rows.target.is_some().then(hasher);
        let mut buffer = vec![0u8; WINDOW];
        let mut next = patch.next()?;
        let mut count = 0;
        for (name, e) in &self.entries {
            if let Some(h) = source_hash.as_mut() {
                hash_header(h, name, e);
            }
            if let Some(h) = target_hash.as_mut() {
                hash_header(h, name, e);
            }
            let src = &self.shards[e.shard].file;
            let mut writer = writers.get_mut(e.shard);
            if let Some(w) = writer.as_mut() {
                w.seek(SeekFrom::Start(e.offset))?;
            }
            for offset in (0..e.len).step_by(buffer.len()) {
                let len = (e.len - offset).min(buffer.len());
                let data = &mut buffer[..len];
                read_at(src, e.offset + offset as u64, data)?;
                if let Some(h) = source_hash.as_mut() {
                    h.update(&*data);
                }
                while let Some(r) = &next {
                    let (tensor, pos) = r.key();
                    ensure!(tensor >= name.as_str(), "unknown tensor {tensor}");
                    if tensor != name {
                        break;
                    }
                    ensure!(pos <= e.len / e.size, "{tensor}:{pos}: POS out of bounds");
                    let start = (pos - 1) * e.size - offset;
                    if start >= len {
                        break;
                    }
                    let slot = &mut data[start..start + e.size];
                    ensure!(
                        slot == allele(&r.fields[3], e.size)?,
                        "{tensor}:{pos}: REF mismatch"
                    );
                    slot.copy_from_slice(&allele(&r.fields[4], e.size)?);
                    count += 1;
                    next = patch.next()?;
                }
                if let Some(h) = target_hash.as_mut() {
                    h.update(&*data);
                }
                if let Some(w) = writer.as_mut() {
                    w.write_all(data)?;
                }
            }
            if let Some(r) = &next {
                let (tensor, pos) = r.key();
                ensure!(tensor >= name.as_str(), "unknown tensor {tensor}");
                ensure!(tensor != name, "{tensor}:{pos}: POS out of bounds");
            }
        }
        if let Some(h) = source_hash {
            ensure!(
                patch.rows.digest == format!("##reference_sha256={}", hex(h)),
                "mismatched reference SHA-256"
            );
        }
        ensure!(next.is_none(), "unknown tensor in patch");
        if let (Some(target), Some(h)) = (&patch.rows.target, target_hash) {
            ensure!(hex(h) == *target, "target SHA-256 mismatch");
        }
        for w in &mut writers {
            w.flush()?;
        }
        drop(writers);
        if let Some((path, out)) = single {
            path.persist_noclobber(out)?;
        }
        if let (Some(dir), Some(out)) = (stage, output) {
            #[cfg(any(target_os = "linux", target_vendor = "apple"))]
            {
                use rustix::fs::{CWD, RenameFlags, renameat_with};
                renameat_with(CWD, dir.path(), CWD, out, RenameFlags::NOREPLACE)
                    .with_context(|| format!("failed to publish {}", out.display()))?;
            }
            #[cfg(not(any(target_os = "linux", target_vendor = "apple")))]
            {
                ensure_absent(out)?;
                fs::rename(dir.path(), out)
                    .with_context(|| format!("failed to publish {}", out.display()))?;
            }
            let _ = dir.keep();
        }
        Ok(count)
    }
}

fn hasher() -> Sha256 {
    let mut h = Sha256::new();
    h.update(b"MVCF-TENSORS-1\0");
    h
}

fn hash_header(h: &mut Sha256, name: &str, e: &Entry) {
    let dtype = e.dtype.to_string();
    for field in [name, dtype.as_str()] {
        h.update((field.len() as u64).to_le_bytes());
        h.update(field.as_bytes());
    }
    h.update((e.shape.len() as u64).to_le_bytes());
    for &dim in &e.shape {
        h.update((dim as u64).to_le_bytes());
    }
    h.update((e.len as u64).to_le_bytes());
}

fn hex(h: Sha256) -> String {
    use std::fmt::Write;
    let mut s = String::with_capacity(64);
    for b in h.finalize() {
        write!(s, "{b:02x}").unwrap();
    }
    s
}

const BLOCK: usize = 64 * 1024;
// One bit per block in a 1 MiB read. Each tensor starts a fresh window.
const WINDOW: usize = BLOCK * u16::BITS as usize;
const CACHE_LIMIT: usize = 8 * 1024 * 1024;
const HEX: &[u8; 16] = b"0123456789abcdef";

fn changes<'a>(
    a: &'a [u8],
    b: &'a [u8],
    size: usize,
) -> impl Iterator<Item = (usize, &'a [u8], &'a [u8])> {
    a.chunks_exact(size)
        .zip(b.chunks_exact(size))
        .enumerate()
        .filter(|(_, (old, new))| old != new)
        .map(|(i, (old, new))| (i, old, new))
}

fn push_hex(dst: &mut Vec<u8>, value: &[u8]) {
    for &byte in value.iter().rev() {
        dst.push(HEX[(byte >> 4) as usize]);
        dst.push(HEX[(byte & 0x0f) as usize]);
    }
}

fn emit_into(dst: &mut Vec<u8>, name: &str, pos: usize, old: &[u8], new: &[u8]) {
    dst.extend_from_slice(name.as_bytes());
    dst.push(b'\t');
    let _ = write!(dst, "{pos}");
    dst.extend_from_slice(b"\t.\t");
    push_hex(dst, old);
    dst.push(b'\t');
    push_hex(dst, new);
    dst.extend_from_slice(b"\t.\tPASS\t.\n");
}

pub fn diff(base: &Checkpoint, target: &Checkpoint, out: &mut dyn Write) -> Result<()> {
    ensure!(
        base.entries.len() == target.entries.len(),
        "tensor count mismatch"
    );
    for (name, e) in &base.entries {
        let t = target
            .entries
            .get(name)
            .with_context(|| format!("missing tensor {name}"))?;
        ensure!(
            e.dtype == t.dtype && e.shape == t.shape,
            "{name}: shape or dtype mismatch"
        );
        ensure!(
            BLOCK.is_multiple_of(e.size),
            "{name}: unaligned element width"
        );
    }
    let mut a = vec![0; WINDOW];
    let mut b = vec![0; WINDOW];
    let mut source_hash = hasher();
    let mut target_hash = hasher();
    let mut count = 0u64;
    let mut masks = Vec::new();
    let mut cache = Some(Vec::new());
    for (name, e) in &base.entries {
        let t = &target.entries[name];
        hash_header(&mut source_hash, name, e);
        hash_header(&mut target_hash, name, t);
        let left = &base.shards[e.shard].file;
        let right = &target.shards[t.shard].file;
        for start in (0..e.len).step_by(WINDOW) {
            let len = WINDOW.min(e.len - start);
            read_at(left, e.offset + start as u64, &mut a[..len])?;
            read_at(right, t.offset + start as u64, &mut b[..len])?;
            source_hash.update(&a[..len]);
            target_hash.update(&b[..len]);
            let mut mask = 0u16;
            for (block, (x, y)) in a[..len]
                .chunks(BLOCK)
                .zip(b[..len].chunks(BLOCK))
                .enumerate()
            {
                if x == y {
                    continue;
                }
                mask |= 1 << block;
                let first = (start + block * BLOCK) / e.size + 1;
                for (i, old, new) in changes(x, y, e.size) {
                    count += 1;
                    if let Some(rows) = &mut cache {
                        // Bound the row before formatting, including a 20-digit POS.
                        if rows.len() + name.len() + 40 + 4 * e.size > CACHE_LIMIT {
                            cache = None;
                        } else {
                            emit_into(rows, name, first + i, old, new);
                        }
                    }
                }
            }
            masks.push(mask);
        }
    }
    writeln!(
        out,
        "{VERSION}\n##reference_sha256={}\n##target_tensor_sha256={}\n##variant_count={count}\n{COLUMNS}",
        hex(source_hash),
        hex(target_hash)
    )?;
    if let Some(rows) = cache {
        out.write_all(&rows)?;
        return Ok(());
    }

    // Replay only changed runs, coalescing adjacent blocks within each window.
    let mut emitted = 0u64;
    let mut line = Vec::new();
    let mut windows = masks.into_iter();
    for (name, e) in &base.entries {
        let t = &target.entries[name];
        let left = &base.shards[e.shard].file;
        let right = &target.shards[t.shard].file;
        for start in (0..e.len).step_by(WINDOW) {
            let mut mask = windows.next().unwrap();
            while mask != 0 {
                let first = mask.trailing_zeros();
                let end = first + (mask >> first).trailing_ones();
                mask &= u16::MAX.checked_shl(end).unwrap_or(0);
                let offset = start + first as usize * BLOCK;
                let len = (start + end as usize * BLOCK).min(e.len) - offset;
                read_at(left, e.offset + offset as u64, &mut a[..len])?;
                read_at(right, t.offset + offset as u64, &mut b[..len])?;
                for (i, old, new) in changes(&a[..len], &b[..len], e.size) {
                    emitted += 1;
                    line.clear();
                    emit_into(&mut line, name, offset / e.size + i + 1, old, new);
                    out.write_all(&line)?;
                }
            }
        }
    }
    debug_assert!(windows.next().is_none());
    ensure!(emitted == count, "checkpoint changed during diff");
    Ok(())
}
