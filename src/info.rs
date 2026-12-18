//! Type-check declared INFO fields during validate. Undeclared keys stay extensible.
use anyhow::{Context, Result, bail, ensure};
use std::collections::HashMap;

#[derive(Default)]
pub struct Schema(HashMap<String, Field>);
struct Field {
    kind: String,
    number: Option<usize>,
}

impl Schema {
    pub fn parse(header: &[String]) -> Result<Self> {
        let mut schema = Self::default();
        for line in header {
            let Some(raw) = line.strip_prefix("##INFO=") else {
                continue;
            };
            let body = raw
                .strip_prefix('<')
                .and_then(|x| x.strip_suffix('>'))
                .context("malformed ##INFO")?;
            let mut attrs = HashMap::new();
            let (mut quoted, mut escaped) = (false, false);
            for pair in body.split(|ch| {
                if escaped {
                    escaped = false;
                    return false;
                }
                if quoted && ch == '\\' {
                    escaped = true;
                    return false;
                }
                if ch == '"' {
                    quoted = !quoted;
                }
                !quoted && ch == ','
            }) {
                let (k, v) = pair
                    .trim()
                    .split_once('=')
                    .context("invalid INFO attribute")?;
                ensure!(attrs.insert(k, v).is_none(), "duplicate INFO attribute {k}");
            }
            ensure!(!quoted, "unclosed INFO quote");
            let id = *attrs.get("ID").context("missing INFO ID")?;
            ensure!(!id.is_empty() && id != ".", "invalid INFO ID");
            let kind = *attrs.get("Type").context("missing INFO Type")?;
            ensure!(
                matches!(kind, "Float" | "Integer" | "String" | "Flag" | "Character"),
                "unsupported INFO type {kind}"
            );
            let number = match *attrs.get("Number").context("missing INFO Number")? {
                "." => None,
                "A" => Some(1),
                "R" => Some(2),
                n => Some(n.parse().context("invalid INFO Number")?),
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
