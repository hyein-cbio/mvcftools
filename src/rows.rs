use crate::{COLUMNS, VERSION, valid_name};
use anyhow::{Context, Result, ensure};

/// Shared streaming grammar; reference-aware commands also check the checkpoint.
#[derive(Default)]
pub struct Rows {
    pub n: usize,
    pub digest: String,
    pub legacy: bool,
    pub target: Option<String>,
    expected: Option<u64>,
    seen: u64,
    partial: bool,
    columns: bool,
    previous: (String, usize),
    allele_width: usize,
}

type Row<'a> = (&'a str, usize, &'a str, &'a str);

impl Rows {
    pub fn parse<'a>(&mut self, line: &'a str) -> Result<Option<Row<'a>>> {
        self.n += 1;
        let n = self.n;
        if n == 1 {
            self.legacy = line == crate::LEGACY;
            ensure!(self.legacy || line == VERSION, "expected {VERSION}");
            return Ok(None);
        }
        if !self.columns {
            if line == COLUMNS {
                ensure!(!self.digest.is_empty(), "missing reference SHA-256");
                ensure!(
                    self.legacy
                        || (self.partial && self.target.is_none() && self.expected.is_none())
                        || (!self.partial && self.target.is_some() && self.expected.is_some()),
                    "missing or conflicting target metadata"
                );
                self.columns = true;
            } else if let Some(target) = line.strip_prefix("##target_tensor_sha256=") {
                ensure!(
                    !self.legacy
                        && self.target.is_none()
                        && target.len() == 64
                        && target
                            .bytes()
                            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()),
                    "invalid or duplicate target digest"
                );
                self.target = Some(target.into());
            } else if let Some(count) = line.strip_prefix("##variant_count=") {
                ensure!(
                    !self.legacy
                        && self.expected.is_none()
                        && !count.is_empty()
                        && count.bytes().all(|b| b.is_ascii_digit()),
                    "invalid or duplicate variant count"
                );
                self.expected = Some(count.parse()?);
            } else if line.starts_with("##partial=") {
                ensure!(
                    !self.legacy && !self.partial && line == "##partial=true",
                    "invalid or duplicate partial marker"
                );
                self.partial = true;
            } else if let Some(hash) = line.strip_prefix("##reference_sha256=") {
                ensure!(
                    self.digest.is_empty()
                        && hash.len() == 64
                        && hash
                            .bytes()
                            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()),
                    "invalid or duplicate reference SHA-256"
                );
                self.digest.push_str(line);
            } else {
                ensure!(
                    line.starts_with("##")
                        && !line.starts_with("##fileformat=")
                        && !line.bytes().any(|b| b.is_ascii_control()),
                    "line {n}: invalid header"
                );
            }
            return Ok(None);
        }

        let mut fields = line.split('\t');
        let [
            Some(name),
            Some(raw),
            Some(id),
            Some(old),
            Some(new),
            Some(qual),
            Some(filter),
            Some(info),
            None,
        ] = std::array::from_fn(|_| fields.next())
        else {
            anyhow::bail!("line {n}: expected eight columns");
        };
        valid_name(name)?;
        ensure!(
            ![id, qual, filter, info]
                .iter()
                .any(|col| col.is_empty() || col.bytes().any(|b| b.is_ascii_control())),
            "line {n}: empty or control-character column"
        );
        ensure!(
            matches!(old.len(), 2 | 4 | 8 | 16)
                && old.len() == new.len()
                && old
                    .bytes()
                    .chain(new.bytes())
                    .all(|b| b.is_ascii_hexdigit()),
            "line {n}: invalid hex allele or width"
        );
        ensure!(!old.eq_ignore_ascii_case(new), "line {n}: unchanged allele");
        ensure!(
            !raw.starts_with('0') && raw.bytes().all(|b| b.is_ascii_digit()),
            "line {n}: invalid POS"
        );
        let pos: usize = raw
            .parse()
            .with_context(|| format!("line {n}: invalid POS"))?;
        ensure!(
            (name, pos) > (self.previous.0.as_str(), self.previous.1),
            "line {n}: duplicate or unsorted coordinate"
        );
        if info != "." {
            let mut keys = std::collections::HashSet::new();
            for entry in info.split(';') {
                let key = entry.split_once('=').map_or(entry, |(key, _)| key);
                ensure!(
                    !key.is_empty() && key != "." && keys.insert(key),
                    "line {n}: empty or duplicate INFO key {key}"
                );
            }
        }
        if self.previous.0 == name {
            ensure!(
                self.allele_width == old.len(),
                "line {n}: inconsistent allele width for {name}"
            );
        } else {
            self.allele_width = old.len();
            self.previous.0.clear();
            self.previous.0.push_str(name);
        }
        self.previous.1 = pos;
        self.seen += 1;
        Ok(Some((name, pos, old, new)))
    }

    pub fn indexed_subset(&mut self) {
        self.expected = None;
    }

    pub fn finish(&self) -> Result<()> {
        if let Some(n) = self.expected {
            ensure!(self.seen == n, "expected {n} variants, read {}", self.seen);
        }
        ensure!(self.columns, "missing column header");
        Ok(())
    }
}
