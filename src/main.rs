use anyhow::{Context, Result, ensure};
use clap::{Parser, Subcommand};
use memmap2::Mmap;
use safetensors::{SafeTensors, tensor::TensorView};
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{self, BufRead, Write},
    path::{Path, PathBuf},
};
use tempfile::NamedTempFile;

mod combine;
mod index;
mod patch;
mod report;
use patch::{Input, Output};
mod rows;
use rows::Rows;

const VERSION: &str = "##fileformat=MVCFv0.1";
const COLUMNS: &str = "#TENSOR\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO";

#[derive(Parser)]
#[command(version, about)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Write sorted MVCF to stdout. Inputs must remain unchanged while mapped.
    Diff {
        reference: PathBuf,
        variant: PathBuf,
        #[command(flatten)]
        out: Output,
    },
    /// Inspect variants or emit a filtered, reusable MVCF patch.
    View {
        #[command(flatten)]
        input: Input,
        #[arg(long, value_enum, default_value = "table")]
        format: report::Format,
        /// Display binary instead of hexadecimal alleles.
        #[arg(long)]
        bits: bool,
        #[command(flatten)]
        out: Output,
    },
    /// Extract fields using %TENSOR, %POS, %REF, %ALT, %INFO/KEY, etc.
    Query {
        #[command(flatten)]
        input: Input,
        #[arg(short, long)]
        format: String,
        #[command(flatten)]
        out: Output,
    },
    /// Summarize variants and bit changes by tensor.
    Stats {
        #[command(flatten)]
        input: Input,
        #[command(flatten)]
        out: Output,
    },
    /// Validate a whole patch, optionally against its exact reference.
    Validate {
        patch: PathBuf,
        #[arg(long)]
        reference: Option<PathBuf>,
    },
    /// Add INFO fields from matching alleles of another MVCF.
    Annotate {
        patch: PathBuf,
        #[arg(short = 'a', long)]
        annotations: PathBuf,
        #[command(flatten)]
        out: Output,
    },
    /// Intersect exact variants. Preserve records from the first patch.
    Isec {
        #[arg(required=true,num_args=2..)]
        patches: Vec<PathBuf>,
        #[command(flatten)]
        out: Output,
    },
    /// Union patches against the same reference, rejecting conflicting calls.
    Merge {
        #[arg(required=true,num_args=2..)]
        patches: Vec<PathBuf>,
        #[command(flatten)]
        out: Output,
    },
    /// Create a Tabix-compatible .csi next to a BGZF MVCF.
    Index { patch: PathBuf },
    /// Apply plain or BGZF MVCF to a reference, creating a new Safetensors file.
    Apply {
        reference: PathBuf,
        patch: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
    },
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Index { patch } => index::build(&patch)?,
        Command::View {
            input,
            format,
            bits,
            out,
        } => out.write(|w| report::run(input, report::Report::View(format, bits), w))?,
        Command::Query { input, format, out } => {
            out.write(|w| report::run(input, report::Report::Query(format), w))?
        }
        Command::Stats { input, out } => {
            out.write(|w| report::run(input, report::Report::Stats, w))?
        }
        Command::Validate { patch, reference } => report::run(
            Input {
                patch,
                reference,
                region: None,
            },
            report::Report::Validate,
            &mut io::stdout().lock(),
        )?,
        Command::Annotate {
            patch,
            annotations,
            out,
        } => out.write(|w| combine::run(&[patch, annotations], combine::Mode::Annotate, w))?,
        Command::Isec { patches, out } => {
            out.write(|w| combine::run(&patches, combine::Mode::Intersect, w))?
        }
        Command::Merge { patches, out } => {
            out.write(|w| combine::run(&patches, combine::Mode::Merge, w))?
        }
        Command::Diff {
            reference,
            variant,
            out,
        } => {
            let (reference, variant) = (map_file(&reference)?, map_file(&variant)?);
            out.write(|w| diff(&reference, &variant, w))?;
        }
        Command::Apply {
            reference,
            patch,
            output,
        } => {
            let mut bytes = std::fs::read(reference)?;
            apply(&mut bytes, patch::reader(&patch)?)?;
            let mut tmp = NamedTempFile::new_in(output.parent().unwrap_or(Path::new(".")))?;
            tmp.write_all(&bytes)?;
            tmp.persist_noclobber(output)?;
        }
    }
    Ok(())
}

fn map_file(path: &Path) -> Result<Mmap> {
    let file = File::open(path).with_context(|| path.display().to_string())?;
    // SAFETY: checkpoint inputs must remain immutable for the lifetime of the map.
    Ok(unsafe { Mmap::map(&file)? })
}

fn reference_header(bytes: &[u8]) -> String {
    use std::fmt::Write;
    let mut header = String::from("##reference_sha256=");
    for byte in Sha256::digest(bytes) {
        write!(header, "{byte:02x}").unwrap();
    }
    header
}

fn valid_name(name: &str) -> Result<()> {
    ensure!(
        !name.is_empty()
            && name
                .bytes()
                .all(|b| b.is_ascii_graphic() && !matches!(b, b'#' | b':')),
        "unsupported tensor name: {name:?}"
    );
    Ok(())
}

fn width(name: &str, tensor: &TensorView<'_>) -> Result<usize> {
    valid_name(name)?;
    let bits = tensor.dtype().bitsize();
    ensure!(
        bits.is_multiple_of(8) && bits > 0,
        "{name}: packed dtype unsupported"
    );
    Ok(bits / 8)
}

fn diff(reference: &[u8], variant: &[u8], out: &mut dyn Write) -> Result<()> {
    let base = SafeTensors::deserialize(reference)?;
    let target = SafeTensors::deserialize(variant)?;
    let mut names = base.names();
    names.sort_unstable();
    ensure!(names.len() == target.len(), "tensor count mismatch");
    for name in &names {
        let (a, b) = (base.tensor(name)?, target.tensor(name)?);
        width(name, &a)?;
        ensure!(
            a.shape() == b.shape() && a.dtype() == b.dtype(),
            "{name}: shape or dtype mismatch"
        );
    }
    writeln!(out, "{VERSION}\n{}\n{COLUMNS}", reference_header(reference))?;
    for name in names {
        let (a, b) = (base.tensor(name)?, target.tensor(name)?);
        let size = width(name, &a)?;
        if a.data() == b.data() {
            continue;
        }
        for (i, (old, new)) in a
            .data()
            .chunks_exact(size)
            .zip(b.data().chunks_exact(size))
            .enumerate()
        {
            if old == new {
                continue;
            }
            write!(out, "{name}\t{}\t.", i + 1)?;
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

fn allele(s: &str, size: usize) -> Result<Vec<u8>> {
    ensure!(s.len() == 2 * size && s.is_ascii(), "wrong allele width");
    (0..size)
        .rev()
        .map(|i| {
            let pair = &s[i * 2..i * 2 + 2];
            ensure!(
                pair.bytes().all(|b| b.is_ascii_hexdigit()),
                "invalid hex allele"
            );
            Ok(u8::from_str_radix(pair, 16)?)
        })
        .collect()
}

fn apply(bytes: &mut [u8], reader: impl BufRead) -> Result<()> {
    // Keep only offsets so the immutable Safetensors borrow ends before editing.
    let model = SafeTensors::deserialize(bytes)?;
    let mut layout = std::collections::HashMap::new();
    for name in model.names() {
        let t = model.tensor(name)?;
        let offset = t.data().as_ptr() as usize - bytes.as_ptr() as usize;
        layout.insert(name.to_owned(), (offset, t.data().len(), width(name, &t)?));
    }
    let mut rows = Rows::default();
    for line in reader.lines() {
        let line = line?;
        let Some((name, pos, old, new)) = rows.parse(&line)? else {
            if line == COLUMNS {
                ensure!(
                    rows.digest == reference_header(bytes),
                    "mismatched reference SHA-256"
                );
            }
            continue;
        };
        let n = rows.n;
        let &(offset, len, size) = layout
            .get(name)
            .with_context(|| format!("line {n}: unknown tensor {name}"))?;
        ensure!(pos > 0 && pos <= len / size, "line {n}: POS out of bounds");
        let start = offset + (pos - 1) * size;
        let slot = &mut bytes[start..start + size];
        ensure!(slot == allele(old, size)?, "line {n}: REF mismatch");
        let alt = allele(new, size)?;
        ensure!(slot != alt, "line {n}: unchanged allele");
        slot.copy_from_slice(&alt);
    }
    rows.finish()?;
    Ok(())
}
