//! Type-check declared INFO fields during validation and combination. Undeclared keys stay extensible.
use anyhow::{Context, Result, bail, ensure};
use std::collections::HashMap;

#[derive(Default)]
pub struct Schema(HashMap<String, Field>);
struct Field {
    kind: String,
    number: Option<usize>,
}

pub fn declaration(raw: &str) -> Result<(&str, HashMap<&str, &str>)> {
    let body = raw
        .strip_prefix('<')
        .and_then(|x| x.strip_suffix('>'))
        .context("malformed declaration")?;
    ensure!(!body.is_empty(), "empty declaration");
    let mut attrs = HashMap::new();
    let mut rest = body;
    loop {
        rest = rest.trim_start_matches(' ');
        let (k, after_eq) = rest.split_once('=').context("invalid attribute")?;
        ensure!(
            !k.is_empty()
                && k.bytes()
                    .all(|b| b.is_ascii_graphic() && !matches!(b, b',' | b'"' | b'<' | b'>')),
            "invalid attribute key {k:?}"
        );
        let (v, next) = if let Some(quoted) = after_eq.strip_prefix('"') {
            let mut escaped = false;
            let mut end = None;
            for (i, ch) in quoted.char_indices() {
                if escaped {
                    escaped = false;
                } else if ch == '\\' {
                    escaped = true;
                } else if ch == '"' {
                    end = Some(i);
                    break;
                }
            }
            let end = end.context("unclosed quote")?;
            let v = &after_eq[..end + 2];
            let tail = after_eq[end + 2..].trim_start_matches(' ');
            if tail.is_empty() {
                (v, None)
            } else if let Some(after_comma) = tail.strip_prefix(',') {
                (v, Some(after_comma))
            } else {
                bail!("unexpected characters after quoted attribute {k}");
            }
        } else {
            let (raw_v, next) = match after_eq.split_once(',') {
                Some((v, after_comma)) => (v, Some(after_comma)),
                None => (after_eq, None),
            };
            let v = raw_v.trim_end_matches(' ');
            ensure!(
                !v.is_empty()
                    && !v
                        .bytes()
                        .any(|b| matches!(b, b'"' | b'<' | b'>') || b.is_ascii_control()),
                "invalid unquoted attribute value for {k}"
            );
            (v, next)
        };
        ensure!(
            !v.bytes().any(|b| b.is_ascii_control()),
            "control character in attribute {k}"
        );
        ensure!(attrs.insert(k, v).is_none(), "duplicate attribute {k}");
        match next {
            Some(tail) => rest = tail,
            None => break,
        }
    }
    let id = *attrs.get("ID").context("missing ID")?;
    ensure!(
        !id.is_empty()
            && id != "."
            && id.bytes().all(|b| {
                b.is_ascii_graphic() && !matches!(b, b';' | b'=' | b',' | b'"' | b'<' | b'>')
            }),
        "invalid ID"
    );
    Ok((id, attrs))
}

impl Schema {
    pub fn parse(header: &[String]) -> Result<Self> {
        let mut schema = Self::default();
        for line in header {
            let Some(raw) = line.strip_prefix("##INFO=") else {
                continue;
            };
            let (id, attrs) = declaration(raw)?;
            let kind = *attrs.get("Type").context("missing INFO Type")?;
            ensure!(
                matches!(kind, "Float" | "Integer" | "String" | "Flag" | "Character"),
                "unsupported INFO type {kind}"
            );
            let number = match *attrs.get("Number").context("missing INFO Number")? {
                "." => None,
                "A" => Some(1),
                "R" => Some(2),
                "0" => Some(0),
                n => {
                    ensure!(
                        !n.is_empty()
                            && !n.starts_with('0')
                            && n.bytes().all(|b| b.is_ascii_digit()),
                        "invalid INFO Number"
                    );
                    Some(n.parse().context("invalid INFO Number")?)
                }
            };
            ensure!(
                (kind == "Flag") == (number == Some(0)),
                "only Flag may have Number=0 and must do so"
            );
            ensure!(
                schema
                    .0
                    .insert(
                        id.into(),
                        Field {
                            kind: kind.into(),
                            number
                        }
                    )
                    .is_none(),
                "duplicate INFO declaration: {id}"
            );
        }
        Ok(schema)
    }

    pub fn check(&self, info: &str) -> Result<()> {
        if info == "." {
            return Ok(());
        }
        for kv in info.split(';') {
            let (key, value) = kv.split_once('=').map_or((kv, None), |(k, v)| (k, Some(v)));
            let Some(field) = self.0.get(key) else {
                continue;
            };
            if field.kind == "Flag" {
                ensure!(value.is_none(), "INFO/{key} is a flag");
                continue;
            }
            let value = value.with_context(|| format!("missing INFO/{key} value"))?;
            if value == "." {
                continue;
            }
            let mut count = 0;
            for v in value.split(',') {
                count += 1;
                if v == "." {
                    continue;
                }
                let valid = match field.kind.as_str() {
                    "Integer" => v.parse::<i64>().is_ok(),
                    "Float" => v.parse::<f64>().is_ok(),
                    "Character" => v.chars().count() == 1,
                    "String" => !v.is_empty(),
                    _ => bail!("invalid INFO type"),
                };
                ensure!(valid, "invalid INFO/{key} {} value: {v}", field.kind);
            }
            ensure!(
                field.number.is_none_or(|n| n == count),
                "wrong INFO/{key} value count"
            );
        }
        Ok(())
    }
}
