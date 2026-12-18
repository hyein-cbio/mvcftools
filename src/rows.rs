use crate::{COLUMNS, VERSION, valid_name};
use anyhow::{Context, Result, ensure};

/// Shared streaming grammar; reference-aware commands also check the checkpoint.
#[derive(Default)]
pub struct Rows {
    pub n: usize,
    pub digest: String,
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
            ensure!(line == VERSION, "expected {VERSION}");
            return Ok(None);
        }
        if !self.columns {
            if line == COLUMNS {
                ensure!(!self.digest.is_empty(), "missing reference SHA-256");
                self.columns = true;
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
                ensure!(line.starts_with("##"), "line {n}: invalid header");
            }
            return Ok(None);
        }

        let mut fields = line.split('\t');
        let [
            Some(name),
            Some(raw),
            Some(_),
            Some(old),
            Some(new),
            Some(_),
            Some(_),
            Some(info),
            None,
        ] = std::array::from_fn(|_| fields.next())
        else {
            anyhow::bail!("line {n}: expected eight columns");
        };
        valid_name(name)?;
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
        Ok(Some((name, pos, old, new)))
    }

    pub fn finish(self) -> Result<()> {
        ensure!(self.columns, "missing column header");
        Ok(())
    }
}
