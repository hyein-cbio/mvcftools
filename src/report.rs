use crate::{
    allele,
    checkpoint::Checkpoint,
    patch::{Input, Patch, Record, Region, write_header},
    width,
};
use anyhow::{Context, Result, bail, ensure};
use safetensors::Dtype;
use std::{collections::BTreeMap, fs::File, io::Write, path::Path};

#[derive(Clone, Copy, clap::ValueEnum)]
pub enum Format {
    Table,
    Mvcf,
}
pub enum Report {
    View(Format, bool),
    Query(String),
    Stats,
    Validate,
}

fn number(bits: u64, dtype: Dtype) -> Option<f64> {
    Some(match dtype {
        Dtype::BF16 => half::bf16::from_bits(bits as u16).to_f64(),
        Dtype::F16 => half::f16::from_bits(bits as u16).to_f64(),
        Dtype::F32 => f32::from_bits(bits as u32) as f64,
        Dtype::F64 => f64::from_bits(bits),
        Dtype::I8 => bits as i8 as f64,
        Dtype::I16 => bits as i16 as f64,
        Dtype::I32 => bits as i32 as f64,
        Dtype::U8 | Dtype::U16 | Dtype::U32 => bits as f64,
        _ => return None,
    })
}

struct Values {
    coord: String,
    dtype: String,
    old: String,
    new: String,
    delta: String,
    class: &'static str,
    distance: u32,
}

impl Values {
    fn from(r: &Record, model: Option<&Checkpoint>, bits: bool) -> Result<Self> {
        let (name, pos) = r.key();
        let [_, _, _, old, new, _, _, _] = &r.fields;
        let a = u64::from_str_radix(old, 16)?;
        let b = u64::from_str_radix(new, 16)?;
        let mut v = Self {
            coord: ".".into(),
            dtype: ".".into(),
            delta: ".".into(),
            class: "SUB",
            old: old.clone(),
            new: new.clone(),
            distance: (a ^ b).count_ones(),
        };
        let nbits = old.len() * 4;
        if let Some(model) = model {
            let t = model.tensor(name)?;
            let size = width(name, &t)?;
            ensure!(
                pos <= t.data().len() / size,
                "{name}:{pos}: POS out of bounds"
            );
            ensure!(
                t.data()[(pos - 1) * size..pos * size] == allele(old, size)?,
                "{name}:{pos}: REF mismatch"
            );
            let mut i = pos - 1;
            let mut coord = Vec::new();
            for dim in t.shape().iter().rev() {
                coord.push(i % dim);
                i /= dim;
            }
            coord.reverse();
            v.coord = format!("{coord:?}").replace(' ', "");
            v.dtype = format!("{:?}", t.dtype());
            if let (Some(x), Some(y)) = (number(a, t.dtype()), number(b, t.dtype())) {
                v.old = x.to_string();
                v.new = y.to_string();
                v.delta = (y - x).to_string();
                if matches!(
                    t.dtype(),
                    Dtype::BF16 | Dtype::F16 | Dtype::F32 | Dtype::F64
                ) && (a ^ b) == 1 << (nbits - 1)
                {
                    v.class = "SIGN";
                } else if y == 0.0 {
                    v.class = "ZERO";
                }
            }
        }
        if bits {
            v.old = format!("{a:0nbits$b}");
            v.new = format!("{b:0nbits$b}");
        }
        Ok(v)
    }
}

enum Part {
    Literal(String),
    Field(String),
}

fn parse_format(mut s: &str) -> Result<Vec<Part>> {
    let mut parts = Vec::new();
    while !s.is_empty() {
        let len = s.find(['%', '\\']).unwrap_or(s.len());
        if len > 0 {
            parts.push(Part::Literal(s[..len].to_owned()));
            s = &s[len..];
            continue;
        }
        if let Some(rest) = s.strip_prefix("%%") {
            parts.push(Part::Literal("%".into()));
            s = rest;
            continue;
        }
        if let Some(rest) = s.strip_prefix('\\') {
            let c = match rest.as_bytes().first() {
                Some(b't') => "\t",
                Some(b'n') => "\n",
                Some(b'\\') => "\\",
                _ => bail!("unknown format escape"),
            };
            parts.push(Part::Literal(c.into()));
            s = &rest[1..];
            continue;
        }
        s = &s[1..];
        let info = s.starts_with("INFO/");
        let len = s
            .bytes()
            .take_while(|b| b.is_ascii_alphanumeric() || *b == b'_' || (info && b"/.-".contains(b)))
            .count();
        let key = &s[..len];
        ensure!(
            matches!(
                key,
                "TENSOR"
                    | "POS"
                    | "ID"
                    | "REF"
                    | "ALT"
                    | "QUAL"
                    | "FILTER"
                    | "INFO"
                    | "COORD"
                    | "DTYPE"
                    | "REF_VALUE"
                    | "ALT_VALUE"
                    | "DELTA"
                    | "TYPE"
                    | "HAMMING"
            ) || (info && len > 5),
            "unknown field %{key}"
        );
        parts.push(Part::Field(key.to_string()));
        s = &s[len..];
    }
    Ok(parts)
}

fn query(parts: &[Part], r: &Record, v: &Values, w: &mut dyn Write) -> Result<()> {
    let [name, pos, id, old, new, qual, filter, info] = &r.fields;
    for part in parts {
        let s: &str = match part {
            Part::Literal(s) => s,
            Part::Field(k) => match k.as_str() {
                "TENSOR" => name,
                "POS" => pos,
                "ID" => id,
                "REF" => old,
                "ALT" => new,
                "QUAL" => qual,
                "FILTER" => filter,
                "INFO" => info,
                "COORD" => &v.coord,
                "DTYPE" => &v.dtype,
                "REF_VALUE" => &v.old,
                "ALT_VALUE" => &v.new,
                "DELTA" => &v.delta,
                "TYPE" => v.class,
                "HAMMING" => {
                    write!(w, "{}", v.distance)?;
                    continue;
                }
                _ => info
                    .split(';')
                    .find_map(|entry| {
                        let (key, val) = entry.split_once('=').unwrap_or((entry, "1"));
                        (key == &k[5..]).then_some(val)
                    })
                    .unwrap_or("."),
            },
        };
        w.write_all(s.as_bytes())?;
    }
    Ok(())
}

pub fn run(input: Input, report: Report, w: &mut dyn Write) -> Result<()> {
    let region = input.region.as_deref().map(Region::parse).transpose()?;
    let mut indexed;
    let mut patch = Patch::open(&input.patch)?;
    if matches!(report, Report::Validate) {
        patch.schema = Some(crate::info::Schema::parse(&patch.header)?);
    }
    if let Some(reg) = &region
        && input.patch != Path::new("-")
    {
        let mut path = input.patch.as_os_str().to_owned();
        path.push(".csi");
        if Path::new(&path).try_exists()? {
            indexed = noodles_bgzf::io::Reader::new(File::open(&input.patch)?);
            patch.seek(&mut indexed, &input.patch, reg)?;
        }
    }
    let model = input
        .reference
        .as_deref()
        .map(Checkpoint::open)
        .transpose()?;
    if let Some(m) = &model {
        if matches!(report, Report::Validate) {
            let n = m.restore(&mut patch, None)?;
            let status = if patch.rows.target.is_some() {
                "reference and target verified"
            } else {
                "reference verified; no target commitment"
            };
            writeln!(w, "OK\t{n} variants\t{status}")?;
            return Ok(());
        }
        m.check_reference(&patch.rows)?;
    }
    let mut parts = Vec::new();
    match &report {
        Report::Query(template) => parts = parse_format(template)?,
        Report::View(Format::Mvcf, bits) => {
            ensure!(!bits, "--bits requires table output");
            if region.is_some() {
                crate::patch::make_partial(&mut patch.header);
            }
            write_header(&patch.header, w)?;
        }
        Report::View(Format::Table, _) => writeln!(
            w,
            "TENSOR\tPOS\tCOORD\tDTYPE\tREF\tALT\tDELTA\tTYPE\tHAMMING\tINFO"
        )?,
        _ => {}
    }
    let mut counts = BTreeMap::new();
    let (mut count, mut changes, mut sign, mut zero) = (0u64, 0u64, 0u64, 0u64);
    while let Some(r) = patch.next()? {
        if region.as_ref().is_some_and(|reg| !reg.matches(&r)) {
            continue;
        }
        let v = Values::from(&r, model.as_ref(), matches!(report, Report::View(_, true)))
            .with_context(|| format!("{}:{}", r.fields[0], r.pos))?;
        count += 1;
        match report {
            Report::View(Format::Mvcf, _) => r.emit(w)?,
            Report::View(Format::Table, _) => writeln!(
                w,
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                r.fields[0],
                r.pos,
                v.coord,
                v.dtype,
                v.old,
                v.new,
                v.delta,
                v.class,
                v.distance,
                r.fields[7]
            )?,
            Report::Query(_) => query(&parts, &r, &v, w)?,
            Report::Stats => {
                *counts.entry(r.fields[0].clone()).or_insert(0u64) += 1;
                changes += u64::from(v.distance);
                sign += u64::from(v.class == "SIGN");
                zero += u64::from(v.class == "ZERO");
            }
            Report::Validate => {}
        }
    }
    if matches!(report, Report::Stats) {
        writeln!(
            w,
            "variants\t{count}\ntensors\t{}\nchanged_bits\t{changes}",
            counts.len()
        )?;
        if model.is_some() {
            writeln!(w, "sign_flips\t{sign}\nzeroed\t{zero}")?;
        }
        for (name, n) in counts {
            writeln!(w, "tensor\t{name}\t{n}")?;
        }
    }
    if matches!(report, Report::Validate) {
        writeln!(w, "OK\t{count} variants\tstructure only")?;
    }
    Ok(())
}
