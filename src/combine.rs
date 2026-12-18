use crate::info::{Schema, declaration};
use crate::patch::{Patch, Record, write_header};
use anyhow::{Result, ensure};
use std::{
    collections::{HashMap, HashSet},
    io::Write,
    path::{Path, PathBuf},
};

#[derive(Clone, Copy, PartialEq)]
pub enum Mode {
    Annotate,
    Intersect,
    Merge,
}

type Structured<'a> = (&'a str, &'a str, HashMap<&'a str, &'a str>);

fn structured(line: &str) -> Result<Option<Structured<'_>>> {
    // Unknown metadata is opaque, even when its value looks like a declaration.
    let Some((kind @ ("##INFO" | "##FILTER"), raw)) = line.split_once('=') else {
        return Ok(None);
    };
    let (id, attrs) = declaration(raw)?;
    Ok(Some((kind, id, attrs)))
}

fn headers(inputs: &[Patch], mode: Mode) -> Result<Vec<String>> {
    let mut seen = HashSet::new();
    let mut definitions = HashMap::new();
    let mut result = Vec::new();
    for (i, p) in inputs.iter().enumerate() {
        let mut local = HashSet::new();
        for line in &p.header {
            let parsed = structured(line)?;
            if let Some((kind, id, _)) = &parsed {
                ensure!(
                    local.insert((*kind, *id)),
                    "duplicate declaration: {kind} {id}"
                );
            }
            if i > 0
                && (mode == Mode::Intersect
                    || (mode == Mode::Annotate && !line.starts_with("##INFO=")))
            {
                continue;
            }
            if !seen.insert(line) {
                continue;
            }
            if let Some((kind, id, attrs)) = parsed {
                if let Some(prev) = definitions.get(&(kind, id)) {
                    ensure!(prev == &attrs, "conflicting declaration: {kind} {id}");
                    continue;
                }
                definitions.insert((kind, id), attrs);
            }
            result.push(line.clone());
        }
    }
    if mode != Mode::Annotate {
        crate::patch::make_partial(&mut result);
    }
    Ok(result)
}

fn add_info(dest: &mut String, src: &str) -> Result<()> {
    if src == "." {
        return Ok(());
    }
    for field in src.split(';') {
        let key = field.split('=').next().unwrap();
        if dest == "." {
            dest.clear();
        }
        if let Some(prev) = dest.split(';').find(|s| s.split('=').next() == Some(key)) {
            ensure!(prev == field, "conflicting INFO/{key}");
        } else {
            if !dest.is_empty() {
                dest.push(';');
            }
            dest.push_str(field);
        }
    }
    Ok(())
}

fn combine(
    group: &[(usize, Record)],
    n: usize,
    mode: Mode,
    schema: &Schema,
    w: &mut dyn Write,
) -> Result<()> {
    let (first, r) = &group[0];
    let (name, pos) = r.key();
    let mut fields = r.fields.clone();
    let mut exact = group.len() == n;
    for (_, other) in group.iter().skip(1) {
        ensure!(
            fields[3].eq_ignore_ascii_case(&other.fields[3]),
            "conflicting REF at {name}:{pos}"
        );
        if !fields[4].eq_ignore_ascii_case(&other.fields[4]) {
            ensure!(mode != Mode::Merge, "conflicting ALT at {name}:{pos}");
            exact = false;
            continue;
        }
        if mode == Mode::Merge {
            for i in [2, 5, 6] {
                let value = &other.fields[i];
                if fields[i] == "." {
                    fields[i].clone_from(value);
                } else {
                    ensure!(
                        value == "." || value == &fields[i],
                        "conflicting metadata at {name}:{pos}"
                    );
                }
            }
        }
        if mode != Mode::Intersect {
            add_info(&mut fields[7], &other.fields[7])?;
        }
    }
    if mode == Mode::Merge
        || (mode == Mode::Intersect && exact)
        || (mode == Mode::Annotate && *first == 0)
    {
        schema.check(&fields[7])?;
        Record { fields, pos }.emit(w)?;
    }
    Ok(())
}

pub fn run(paths: &[PathBuf], mode: Mode, w: &mut dyn Write) -> Result<()> {
    ensure!(
        paths
            .iter()
            .filter(|p| p.as_path() == Path::new("-"))
            .count()
            <= 1,
        "only one stdin allowed"
    );
    let mut inputs = paths
        .iter()
        .map(|p| Patch::open(p))
        .collect::<Result<Vec<_>>>()?;
    ensure!(
        inputs
            .iter()
            .all(|p| p.rows.legacy == inputs[0].rows.legacy
                && p.rows.digest == inputs[0].rows.digest),
        "patches have different references"
    );
    for p in &mut inputs {
        p.schema = Some(Schema::parse(&p.header)?);
    }
    let header = headers(&inputs, mode)?;
    let schema = Schema::parse(&header)?;
    write_header(&header, w)?;
    // One lookahead per sorted stream. A group contains all records at one locus.
    let mut heads = inputs
        .iter_mut()
        .map(Patch::next)
        .collect::<Result<Vec<_>>>()?;
    let mut group = Vec::new();
    let mut previous = (String::new(), 0);
    while let Some((name, pos)) = heads.iter().flatten().map(Record::key).min() {
        let name = name.to_owned();
        group.clear();
        for (i, head) in heads.iter_mut().enumerate() {
            if head.as_ref().is_some_and(|r| r.key() == (&name, pos)) {
                group.push((i, head.take().unwrap()));
                *head = inputs[i].next()?;
            }
        }
        let width = group[0].1.fields[3].len();
        ensure!(
            previous.0 != name || previous.1 == width,
            "inconsistent allele widths for {name}"
        );
        previous = (name, width);
        combine(&group, inputs.len(), mode, &schema, w)?;
    }
    Ok(())
}
