use crate::{COLUMNS, Rows, ensure_absent, trim_line_ending, valid_name};
use anyhow::{Context, Result, ensure};
use clap::Args;
use flate2::read::MultiGzDecoder;
use noodles_core::Position;
use noodles_csi::{self as csi, BinningIndex};
use std::{
    fs::File,
    io::{self, BufRead, BufReader, BufWriter, Write},
    path::{Path, PathBuf},
};
use tempfile::NamedTempFile;

#[derive(Args)]
pub struct Output {
    /// Write BGZF instead of plain text.
    #[arg(short = 'z', long)]
    bgzip: bool,
    /// Create a new file instead of writing to stdout.
    #[arg(short, long)]
    output: Option<PathBuf>,
}

impl Output {
    pub fn write(self, emit: impl FnOnce(&mut dyn Write) -> Result<()>) -> Result<()> {
        let write = |sink: &mut dyn Write| -> Result<()> {
            let mut out = BufWriter::new(sink);
            if self.bgzip {
                let mut writer = noodles_bgzf::io::Writer::new(&mut out);
                emit(&mut writer)?;
                writer.try_finish()?;
            } else {
                emit(&mut out)?;
            }
            out.flush()?;
            Ok(())
        };
        if let Some(path) = self.output {
            ensure_absent(&path)?;
            let mut tmp = NamedTempFile::new_in(path.parent().context("invalid output path")?)?;
            write(&mut tmp)?;
            tmp.persist_noclobber(path)?;
        } else {
            write(&mut io::stdout().lock())?;
        }
        Ok(())
    }
}

#[derive(Args)]
pub struct Input {
    /// Plain or compressed MVCF, or - for stdin.
    pub patch: PathBuf,
    /// Tensor, tensor:POS or tensor:START-END (1-based inclusive).
    #[arg(short, long)]
    pub region: Option<String>,
    /// Check the digest and REF, and expose dtype and zero-based coordinates.
    #[arg(long)]
    pub reference: Option<PathBuf>,
}

pub fn reader(path: &Path) -> Result<Box<dyn BufRead>> {
    let mut raw: Box<dyn BufRead> = if path == Path::new("-") {
        Box::new(io::stdin().lock())
    } else {
        Box::new(BufReader::new(
            File::open(path).with_context(|| path.display().to_string())?,
        ))
    };
    if raw.fill_buf()?.starts_with(&[0x1f, 0x8b]) {
        Ok(Box::new(BufReader::new(MultiGzDecoder::new(raw))))
    } else {
        Ok(raw)
    }
}

pub struct Region {
    name: String,
    first: usize,
    last: usize,
}
impl Region {
    pub fn parse(s: &str) -> Result<Self> {
        let (name, first, last) = if let Some((name, span)) = s.split_once(':') {
            let (a, b) = span.split_once('-').unwrap_or((span, span));
            (name, a.parse()?, b.parse()?)
        } else {
            (s, 1, usize::MAX)
        };
        valid_name(name)?;
        ensure!(first > 0 && last >= first, "invalid region {s}");
        Ok(Self {
            name: name.to_owned(),
            first,
            last,
        })
    }
    pub fn matches(&self, r: &Record) -> bool {
        r.fields[0] == self.name && (self.first..=self.last).contains(&r.pos)
    }
}

pub struct Record {
    pub fields: [String; 8],
    pub pos: usize,
}
impl Record {
    pub fn key(&self) -> (&str, usize) {
        (&self.fields[0], self.pos)
    }
    pub fn emit(&self, w: &mut dyn Write) -> Result<()> {
        writeln!(w, "{}", self.fields.join("\t"))?;
        Ok(())
    }
}

pub struct Patch<'a> {
    pub header: Vec<String>,
    pub rows: Rows,
    pub schema: Option<crate::info::Schema>,
    input: Box<dyn BufRead + 'a>,
}

impl<'a> Patch<'a> {
    pub fn open(path: &Path) -> Result<Self> {
        let mut input = reader(path)?;
        let mut rows = Rows::default();
        let mut header = Vec::new();
        for line in (&mut input).lines() {
            let line = line?;
            rows.parse(&line)?;
            if line == COLUMNS {
                return Ok(Self {
                    rows,
                    header,
                    schema: None,
                    input,
                });
            }
            header.push(line);
        }
        anyhow::bail!("missing MVCF column header")
    }

    // CSI chunks are candidate byte ranges; callers still filter exact coordinates.
    pub fn seek(
        &mut self,
        reader: &'a mut noodles_bgzf::io::Reader<File>,
        path: &Path,
        region: &Region,
    ) -> Result<()> {
        let mut file = path.as_os_str().to_owned();
        file.push(".csi");
        self.rows.indexed_subset();
        let index = csi::fs::read(file)?;
        let header = index.header().context("CSI has no tabix header")?;
        let names = header.reference_sequence_names();
        let Some(id) = names.get_index_of(region.name.as_bytes()) else {
            self.input = Box::new(io::empty());
            return Ok(());
        };
        let max_pos = 1usize
            .checked_shl(u32::from(index.min_shift()) + 3 * u32::from(index.depth()))
            .unwrap_or(usize::MAX);
        if region.first > max_pos {
            self.input = Box::new(io::empty());
            return Ok(());
        }
        let start = Position::try_from(region.first)?;
        let interval = if region.last >= max_pos {
            (start..).into()
        } else {
            (start..=Position::try_from(region.last)?).into()
        };
        let chunks = index.query(id, interval)?;
        self.input = Box::new(csi::io::Query::new(reader, chunks));
        Ok(())
    }

    pub fn next(&mut self) -> Result<Option<Record>> {
        let mut line = String::new();
        if self.input.read_line(&mut line)? == 0 {
            self.rows.finish()?;
            return Ok(None);
        }
        let line = trim_line_ending(&line);
        let (_, pos, _, _) = self.rows.parse(line)?.context("unexpected header")?;
        let mut fields = line.split('\t');
        let fields = std::array::from_fn(|_| fields.next().unwrap().to_owned());
        if let Some(schema) = &self.schema {
            schema
                .check(&fields[7])
                .with_context(|| format!("line {}", self.rows.n))?;
        }
        Ok(Some(Record { fields, pos }))
    }
}

pub fn make_partial(header: &mut Vec<String>) {
    if header[0] == crate::VERSION {
        header.retain(|s| {
            !s.starts_with("##target_tensor_sha256=")
                && !s.starts_with("##variant_count=")
                && !s.starts_with("##partial=")
        });
        header.push("##partial=true".into());
    }
}

pub fn write_header(header: &[String], w: &mut dyn Write) -> Result<()> {
    for line in header {
        writeln!(w, "{line}")?;
    }
    writeln!(w, "{COLUMNS}")?;
    Ok(())
}
