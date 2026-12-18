use crate::{COLUMNS, VERSION, allele, patch::Patch, rows::Rows, width};
use anyhow::{Context, Result, ensure};
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors, tensor::TensorView};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File},
    io::{BufWriter, Read, Seek, SeekFrom, Write},
    path::Path,
};

const INDEX: &str = "model.safetensors.index.json";

#[derive(Deserialize)]
struct Manifest {
    weight_map: BTreeMap<String, String>,
}

struct Shard {
    filename: String,
    file: File,
    bytes: Mmap,
    header_len: usize,
}
struct Entry {
    shard: usize,
    offset: usize,
    len: usize,
    shape: Vec<usize>,
    dtype: Dtype,
    size: usize,
}

pub struct Checkpoint {
    manifest: Option<Vec<u8>>,
    shards: Vec<Shard>,
    entries: BTreeMap<String, Entry>,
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
            let file_handle = File::open(&file).with_context(|| file.display().to_string())?;
            // SAFETY: all checkpoint inputs must remain immutable while mapped.
            let bytes = unsafe { Mmap::map(&file_handle)? };
            let tensors =
                SafeTensors::deserialize(&bytes).with_context(|| file.display().to_string())?;
            for (name, t) in tensors.tensors() {
                if let Some(m) = &index {
                    ensure!(
                        m.weight_map.get(&name) == Some(&filename),
                        "wrong shard or unlisted tensor {name}"
                    );
                }
                let size = width(&name, &t)?;
                let offset = t.data().as_ptr() as usize - bytes.as_ptr() as usize;
                let entry = Entry {
                    shard: shards.len(),
                    offset,
                    len: t.data().len(),
                    shape: t.shape().to_vec(),
                    dtype: t.dtype(),
                    size,
                };
                ensure!(
                    entries.insert(name, entry).is_none(),
                    "duplicate tensor across shards"
                );
            }
            let header_len = 8 + u64::from_le_bytes(bytes[..8].try_into()?) as usize;
            shards.push(Shard {
                filename,
                file: file_handle,
                bytes,
                header_len,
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

    fn data(&self, e: &Entry) -> &[u8] {
        &self.shards[e.shard].bytes[e.offset..e.offset + e.len]
    }

    pub fn tensor(&self, name: &str) -> Result<TensorView<'_>> {
        let e = self
            .entries
            .get(name)
            .with_context(|| format!("unknown tensor {name}"))?;
        Ok(TensorView::new(e.dtype, e.shape.clone(), self.data(e))?)
    }

    fn digest(&self) -> String {
        let mut h = hasher();
        for (name, e) in &self.entries {
            hash_header(&mut h, name, e);
            h.update(self.data(e));
        }
        hex(h)
    }

    pub fn check_reference(&self, rows: &Rows) -> Result<()> {
        let digest = if rows.legacy {
            ensure!(
                self.manifest.is_none(),
                "v0.1 requires the original single file"
            );
            let mut h = Sha256::new();
            h.update(&self.shards[0].bytes[..]);
            hex(h)
        } else {
            self.digest()
        };
        ensure!(
            rows.digest == format!("##reference_sha256={digest}"),
            "mismatched reference SHA-256"
        );
        Ok(())
    }

    // Visit loci in canonical order. Seek only once per tensor in its original
    // shard. Validation runs the same algorithm without materializing the result.
    pub fn restore(&self, patch: &mut Patch, output: Option<&Path>) -> Result<u64> {
        if patch.rows.legacy {
            self.check_reference(&patch.rows)?;
        }
        let mut writers = Vec::new();
        let mut stage = None;
        if let Some(out) = output {
            ensure!(!out.try_exists()?, "output already exists");
            let dir = tempfile::tempdir_in(out.parent().context("invalid output")?)?;
            for shard in &self.shards {
                let mut writer =
                    BufWriter::new(File::create_new(dir.path().join(&shard.filename))?);
                writer.write_all(&shard.bytes[..shard.header_len])?;
                writers.push(writer);
            }
            if let Some(json) = &self.manifest {
                fs::write(dir.path().join(INDEX), json)?;
            }
            stage = Some(dir);
        }
        let mut source_hash = hasher();
        let mut target_hash = hasher();
        let mut buffer = vec![0u8; 1024 * 1024];
        let mut next = patch.next()?;
        let mut count = 0;
        for (name, e) in &self.entries {
            hash_header(&mut source_hash, name, e);
            hash_header(&mut target_hash, name, e);
            // Do not fault a whole mapped checkpoint into RSS for apply/validate.
            let mut src = &self.shards[e.shard].file;
            src.seek(SeekFrom::Start(e.offset as u64))?;
            let mut writer = writers.get_mut(e.shard);
            if let Some(w) = writer.as_mut() {
                w.seek(SeekFrom::Start(e.offset as u64))?;
            }
            for offset in (0..e.len).step_by(buffer.len()) {
                let len = (e.len - offset).min(buffer.len());
                let data = &mut buffer[..len];
                src.read_exact(data)?;
                source_hash.update(&*data);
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
                target_hash.update(&*data);
                if let Some(w) = writer.as_mut() {
                    w.write_all(data)?;
                }
            }
        }
        if !patch.rows.legacy {
            ensure!(
                patch.rows.digest == format!("##reference_sha256={}", hex(source_hash)),
                "mismatched reference SHA-256"
            );
        }
        ensure!(next.is_none(), "unknown tensor in patch");
        if let Some(target) = &patch.rows.target {
            ensure!(hex(target_hash) == *target, "target SHA-256 mismatch");
        }
        for w in &mut writers {
            w.flush()?;
        }
        drop(writers);
        if let (Some(dir), Some(out)) = (stage, output) {
            if self.manifest.is_some() {
                #[cfg(any(target_os = "linux", target_vendor = "apple"))]
                {
                    use rustix::fs::{CWD, RenameFlags, renameat_with};
                    renameat_with(CWD, dir.path(), CWD, out, RenameFlags::NOREPLACE)?;
                }
                #[cfg(not(any(target_os = "linux", target_vendor = "apple")))]
                {
                    ensure!(!out.try_exists()?, "output already exists");
                    fs::rename(dir.path(), out)?;
                }
                let _ = dir.keep();
            } else {
                fs::hard_link(dir.path().join("single"), out)?;
            }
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
    for field in [name, &format!("{:?}", e.dtype)] {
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

// Skip equal pages before inspecting individual elements, even in a changed tensor.
fn differences<'a>(
    a: &'a [u8],
    b: &'a [u8],
    size: usize,
) -> impl Iterator<Item = (usize, &'a [u8], &'a [u8])> {
    const BLOCK: usize = 65536;
    a.chunks(BLOCK)
        .zip(b.chunks(BLOCK))
        .enumerate()
        .filter(|(_, (x, y))| x != y)
        .flat_map(move |(block, (x, y))| {
            x.chunks_exact(size)
                .zip(y.chunks_exact(size))
                .enumerate()
                .filter(|(_, (old, new))| old != new)
                .map(move |(i, (old, new))| (block * (BLOCK / size) + i + 1, old, new))
        })
}

pub fn diff(base: &Checkpoint, target: &Checkpoint, out: &mut dyn Write) -> Result<()> {
    ensure!(
        base.entries.len() == target.entries.len(),
        "tensor count mismatch"
    );
    let mut count = 0u64;
    for (name, e) in &base.entries {
        let t = target
            .entries
            .get(name)
            .with_context(|| format!("missing tensor {name}"))?;
        ensure!(
            e.dtype == t.dtype && e.shape == t.shape,
            "{name}: shape or dtype mismatch"
        );
        count += differences(base.data(e), target.data(t), e.size).count() as u64;
    }
    writeln!(
        out,
        "{VERSION}\n##reference_sha256={}\n##target_tensor_sha256={}\n##variant_count={count}\n{COLUMNS}",
        base.digest(),
        target.digest()
    )?;
    for (name, e) in &base.entries {
        for (pos, old, new) in differences(base.data(e), target.data(&target.entries[name]), e.size)
        {
            write!(out, "{name}\t{pos}\t.")?;
            for value in [old, new] {
                write!(out, "\t")?;
                for byte in value.iter().rev() {
                    write!(out, "{byte:02x}")?;
                }
            }
            writeln!(out, "\t.\tPASS\t.")?;
        }
    }
    Ok(())
}
