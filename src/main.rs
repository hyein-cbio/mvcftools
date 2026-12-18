use anyhow::{Result, ensure};
use clap::{Parser, Subcommand};
use safetensors::Dtype;
use std::{
    io,
    path::{Path, PathBuf},
};
mod checkpoint;

mod combine;
mod index;
mod info;
mod patch;
mod report;
use patch::{Input, Output};
mod rows;
use rows::Rows;

const VERSION: &str = "##fileformat=MVCFv0.2";
const LEGACY: &str = "##fileformat=MVCFv0.1";
const COLUMNS: &str = "#TENSOR\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO";

#[derive(Parser)]
#[command(version, about)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Write sorted MVCF to stdout. Keep checkpoint inputs immutable.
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
            let base = checkpoint::Checkpoint::open(&reference)?;
            let target = checkpoint::Checkpoint::open(&variant)?;
            out.write(|w| checkpoint::diff(&base, &target, w))?;
        }
        Command::Apply {
            reference,
            patch,
            output,
        } => {
            let base = checkpoint::Checkpoint::open(&reference)?;
            let mut patch = patch::Patch::open(&patch)?;
            base.restore(&mut patch, Some(&output))?;
        }
    }
    Ok(())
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

fn width(name: &str, dtype: Dtype) -> Result<usize> {
    valid_name(name)?;
    let bits = dtype.bitsize();
    ensure!(
        matches!(bits, 8 | 16 | 32 | 64),
        "{name}: unsupported dtype width"
    );
    Ok(bits / 8)
}

fn ensure_absent(path: &Path) -> Result<()> {
    match std::fs::symlink_metadata(path) {
        Ok(_) => anyhow::bail!("output already exists: {}", path.display()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e.into()),
    }
}

fn trim_line_ending(line: &str) -> &str {
    let line = line.strip_suffix('\n').unwrap_or(line);
    line.strip_suffix('\r').unwrap_or(line)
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
