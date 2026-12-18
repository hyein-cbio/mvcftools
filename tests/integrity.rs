use proptest::prelude::*;
use serde_json::json;
use std::{fs, path::Path, process::Command};
use tempfile::tempdir;

fn file(tensors: &[(&str, &str, Vec<usize>, &[u8])]) -> Vec<u8> {
    let mut meta = json!({});
    let mut body = Vec::new();
    for (name, dtype, shape, bytes) in tensors {
        let start = body.len();
        body.extend_from_slice(bytes);
        meta[*name] = json!({"dtype":dtype,"shape":shape,"data_offsets":[start,body.len()]});
    }
    let mut header = meta.to_string();
    while !header.len().is_multiple_of(8) {
        header.push(' ');
    }
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header.as_bytes());
    bytes.extend(body);
    bytes
}

fn cli(dir: &Path, args: &[&str], success: bool) -> String {
    let out = Command::new(env!("CARGO_BIN_EXE_mvcftools"))
        .current_dir(dir)
        .args(args)
        .output()
        .unwrap();
    assert_eq!(
        out.status.success(),
        success,
        "{args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

fn single(data: &[u8]) -> Vec<u8> {
    file(&[("x", "U8", vec![data.len()], data)])
}

#[test]
fn specification_vector_and_stream_boundary() {
    let dir = tempdir().unwrap();
    let d = dir.path();
    let spec = include_str!("../docs/mvcf-v0.2.md");
    let example = spec
        .split("tsv\n")
        .nth(1)
        .unwrap()
        .split("\n\x60\x60\x60")
        .next()
        .unwrap();
    fs::write(d.join("example"), example).unwrap();
    fs::write(d.join("a"), single(&[0])).unwrap();
    cli(d, &["apply", "a", "example", "-o", "restored"], true);
    assert_eq!(fs::read(d.join("restored")).unwrap(), single(&[1]));
    let mut data = vec![0; 2 * 1024 * 1024 + 1];
    fs::write(d.join("large"), single(&data)).unwrap();
    for i in [0, 1048575, 1048576, 2097152] {
        data[i] = 42;
    }
    fs::write(d.join("target"), single(&data)).unwrap();
    cli(d, &["diff", "large", "target", "-o", "p"], true);
    cli(d, &["apply", "large", "p", "-o", "out"], true);
    assert_eq!(fs::read(d.join("out")).unwrap(), single(&data));
}

#[test]
fn diff_replays_changed_runs_after_cache_overflow() {
    let dir = tempdir().unwrap();
    let d = dir.path();
    const WINDOW: usize = 1024 * 1024;
    // Long names overflow the text cache without needing hundreds of thousands of rows.
    let name = "w".repeat(1024);
    let mut data = vec![0; 3 * WINDOW + 2];
    let checkpoint = |bytes: &[u8], tail| {
        file(&[
            ("z", "U8", vec![1], &[tail]),
            (&name, "BF16", vec![bytes.len() / 2], bytes),
        ])
    };
    fs::write(d.join("base"), checkpoint(&data, 0)).unwrap();
    // A full mask, an unchanged window, disjoint runs, and a short final window.
    for i in (0..WINDOW).step_by(65536) {
        data[i] = 1;
    }
    data[2 * WINDOW..2 * WINDOW + 16384].fill(42);
    for i in [2 * WINDOW + 65536, 3 * WINDOW - 1, 3 * WINDOW] {
        data[i] = 1;
    }
    let target = checkpoint(&data, 1);
    fs::write(d.join("target"), &target).unwrap();
    cli(d, &["diff", "base", "target", "-o", "p"], true);
    assert!(fs::metadata(d.join("p")).unwrap().len() > 8 * 1024 * 1024);
    cli(d, &["apply", "base", "p", "-o", "out"], true);
    assert_eq!(fs::read(d.join("out")).unwrap(), target);
}

#[test]
fn altered_or_missing_calls_cannot_publish() {
    let dir = tempdir().unwrap();
    let d = dir.path();
    fs::write(d.join("base"), single(&[0, 0])).unwrap();
    fs::write(d.join("alt"), single(&[1, 2])).unwrap();
    let p = cli(d, &["diff", "base", "alt"], true);
    let truncated = p
        .lines()
        .take(p.lines().count() - 1)
        .collect::<Vec<_>>()
        .join("\n");
    for bad in [
        truncated.clone(),
        truncated.replace("variant_count=2", "variant_count=1"),
        p.replace("\t02\t", "\t03\t"),
        p.replace("##target_tensor_sha256=", "##junk="),
        p.replace("##variant_count=2", "##variant_count=2\n##variant_count=2"),
    ] {
        fs::write(d.join("bad"), bad).unwrap();
        cli(d, &["validate", "bad", "--reference", "base"], false);
        cli(d, &["apply", "base", "bad", "-o", "out"], false);
        assert!(!d.join("out").exists());
    }
}

#[test]
fn sharding_and_order_do_not_change_identity() {
    let dir = tempdir().unwrap();
    let d = dir.path();
    let shard = d.join("shards");
    fs::create_dir(&shard).unwrap();
    let manifest = json!({"weight_map":{"a":"1.safetensors","b":"2.safetensors"}});
    let index = shard.join("model.safetensors.index.json");
    fs::write(&index, manifest.to_string()).unwrap();
    let a = ("a", "U8", vec![2], &[0u8, 1][..]);
    let b = ("b", "BF16", vec![], &[0u8, 128][..]);
    let changed = ("b", "BF16", vec![], &[0u8, 0][..]);
    fs::write(shard.join("1.safetensors"), file(std::slice::from_ref(&a))).unwrap();
    fs::write(shard.join("2.safetensors"), file(std::slice::from_ref(&b))).unwrap();
    fs::write(d.join("one"), file(&[b, a.clone()])).unwrap();
    fs::write(d.join("two"), file(&[a, changed])).unwrap();
    let p = cli(d, &["diff", "one", "two"], true);
    assert_eq!(p, cli(d, &["diff", "shards", "two"], true));
    fs::write(d.join("p"), p).unwrap();
    cli(
        d,
        &[
            "apply",
            "shards/model.safetensors.index.json",
            "p",
            "-o",
            "out",
        ],
        true,
    );
    assert!(cli(d, &["diff", "two", "out"], true).contains("##variant_count=0\n"));
    cli(d, &["apply", "shards", "p", "-o", "out"], false);
    for bad in ["../1.safetensors", "2.safetensors", "/tmp/1.safetensors"] {
        fs::write(&index, manifest.to_string().replace("1.safetensors", bad)).unwrap();
        cli(d, &["diff", "shards", "one"], false);
    }
}

#[test]
fn typed_info_has_extensible_keys() {
    let dir = tempdir().unwrap();
    let d = dir.path();
    fs::write(d.join("a"), single(&[0])).unwrap();
    fs::write(d.join("b"), single(&[1])).unwrap();
    let p=cli(d,&["diff","a","b"],true).replace("#TENSOR","##INFO=<ID=EPS,Number=1,Type=Float,Description=\"Test, with comma\">\n##INFO=<ID=KO,Number=0,Type=Flag>\n#TENSOR");
    for (info, ok) in [
        ("EPS=0.82;KO;NEW=free", true),
        ("EPS=.", true),
        ("EPS=x", false),
        ("EPS=1,2", false),
        ("KO=1", false),
    ] {
        fs::write(d.join("p"), p.replace("PASS\t.", &format!("PASS\t{info}"))).unwrap();
        cli(d, &["validate", "p", "--reference", "a"], ok);
    }
}

#[test]
fn legacy_v01_and_block_boundary() {
    use sha2::{Digest, Sha256};
    let dir = tempdir().unwrap();
    let d = dir.path();
    let data = vec![0; 65537];
    let base = single(&data);
    let hash = Sha256::digest(&base)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>();
    fs::write(d.join("a"), base).unwrap();
    let mut target = data;
    target[65536] = 1;
    fs::write(d.join("b"), single(&target)).unwrap();
    let text = cli(d, &["diff", "a", "b"], true);
    assert!(text.contains("x\t65537\t"));
    let body = text.split_once("#TENSOR").unwrap().1;
    fs::write(
        d.join("p"),
        format!("##fileformat=MVCFv0.1\n##reference_sha256={hash}\n#TENSOR{body}"),
    )
    .unwrap();
    cli(d, &["apply", "a", "p", "-o", "out"], true);
    assert_eq!(fs::read(d.join("out")).unwrap(), single(&target));
    assert!(
        cli(d, &["view", "p", "--reference", "a"], true).contains("x\t65537\t[65536]\tU8\t0\t1")
    );
    assert!(cli(d, &["stats", "p", "--reference", "a"], true).contains("variants\t1"));
}

#[cfg(unix)]
#[test]
fn restore_private_and_no_clobber() {
    use std::os::unix::fs::{PermissionsExt, symlink};
    let dir = tempdir().unwrap();
    let d = dir.path();
    fs::write(d.join("x.safetensors"), single(&[0])).unwrap();
    fs::write(
        d.join("index.json"),
        json!({"weight_map":{"x":"x.safetensors"}}).to_string(),
    )
    .unwrap();
    cli(
        d,
        &["diff", "x.safetensors", "x.safetensors", "-o", "p"],
        true,
    );
    for (base, out) in [("x.safetensors", "one"), ("index.json", "many")] {
        assert!(
            Command::new("sh")
                .current_dir(d)
                .args([
                    "-c",
                    r#"umask 000; exec "$@""#,
                    "sh",
                    env!("CARGO_BIN_EXE_mvcftools"),
                    "apply",
                    base,
                    "p",
                    "-o",
                    out
                ])
                .status()
                .unwrap()
                .success()
        );
    }
    for path in [
        "one",
        "many",
        "many/x.safetensors",
        "many/model.safetensors.index.json",
    ] {
        assert_eq!(
            fs::metadata(d.join(path)).unwrap().permissions().mode() & 0o077,
            0,
            "{path}"
        );
    }
    fs::write(d.join("existing"), "keep").unwrap();
    fs::create_dir(d.join("existing_dir")).unwrap();
    symlink("missing", d.join("link")).unwrap();
    for base in ["x.safetensors", "index.json"] {
        for out in ["existing", "existing_dir", "link"] {
            cli(d, &["apply", base, "p", "-o", out], false);
        }
    }
    for out in ["existing", "link"] {
        cli(
            d,
            &["diff", "x.safetensors", "x.safetensors", "-o", out],
            false,
        );
    }
    assert_eq!(fs::read(d.join("existing")).unwrap(), b"keep");
    assert!(d.join("existing_dir").is_dir());
    assert_eq!(fs::read_link(d.join("link")).unwrap(), Path::new("missing"));
    assert!(!d.join("missing").exists());
}

fn combine_cases(left: &str, right: &str, ok: bool) {
    let dir = tempdir().unwrap();
    let d = dir.path();
    fs::write(d.join("a"), single(&[0, 0])).unwrap();
    for (name, data, attrs) in [("l", [1, 0], left), ("r", [0, 1], right)] {
        fs::write(d.join("b"), single(&data)).unwrap();
        let p = cli(d, &["diff", "a", "b"], true);
        let p = if attrs.is_empty() {
            p.replace("PASS\t.", "PASS\tSCORE=pending")
        } else {
            p.replace("#TENSOR", &format!("##INFO=<{attrs}>\n#TENSOR"))
        };
        fs::write(d.join(name), p).unwrap();
        cli(d, &["validate", name], true);
    }
    for args in [
        &["merge", "l", "r", "-o", "out"][..],
        &["annotate", "-a", "r", "l", "-o", "out"],
    ] {
        cli(d, args, ok);
        if ok {
            cli(d, &["validate", "out"], true);
            assert_eq!(
                fs::read_to_string(d.join("out"))
                    .unwrap()
                    .matches("##INFO=")
                    .count(),
                1
            );
            fs::remove_file(d.join("out")).unwrap();
        } else {
            assert!(!d.join("out").exists());
        }
    }
}

const SCORE: &str = r#"ID=SCORE,Number=1,Type=Integer,Description="a, b""#;

#[test]
fn imported_schema_checks_unmatched_rows() {
    combine_cases("", SCORE, false);
}

#[test]
fn reordered_conflict_rejected() {
    combine_cases(
        SCORE,
        r#"Type=String,Description="a, b",ID=SCORE,Number=1"#,
        false,
    );
}

#[test]
fn reordered_equivalent_deduplicated() {
    combine_cases(
        SCORE,
        r#"Type=Integer,Description="a, b",ID=SCORE,Number=1"#,
        true,
    );
}

#[test]
fn diff_replays_sharded_f64_and_extra_dtypes() {
    let dir = tempdir().unwrap();
    let d = dir.path();
    const WINDOW: usize = 1024 * 1024;
    let name = "k".repeat(1024);
    let mut f64_data = vec![0u8; 2 * WINDOW + 8];
    let make_sharded = |sub: &str, f64_bytes: &[u8], f8: u8, c64_lo: u8, flag: u8| {
        let root = d.join(sub);
        fs::create_dir(&root).unwrap();
        let manifest = json!({
            "weight_map": {
                &name: "s1.safetensors",
                "z_bool": "s2.safetensors",
                "z_c64": "s2.safetensors",
                "z_f8": "s2.safetensors",
                "z_u64": "s2.safetensors",
            }
        });
        fs::write(
            root.join("model.safetensors.index.json"),
            manifest.to_string(),
        )
        .unwrap();
        fs::write(
            root.join("s1.safetensors"),
            file(&[(&name, "F64", vec![f64_bytes.len() / 8], f64_bytes)]),
        )
        .unwrap();
        let c64 = [c64_lo, 0, 0, 0, 0, 0, 0x80, 0x3f];
        let u64_val = [c64_lo, 1, 2, 3, 4, 5, 6, 7];
        fs::write(
            root.join("s2.safetensors"),
            file(&[
                ("z_bool", "BOOL", vec![1], &[flag]),
                ("z_c64", "C64", vec![1], &c64),
                ("z_f8", "F8_E5M2FNUZ", vec![1], &[f8]),
                ("z_u64", "U64", vec![1], &u64_val),
            ]),
        )
        .unwrap();
    };
    make_sharded("base", &f64_data, 0x00, 0x00, 0);
    // Overflow the 8 MiB cache with 8-byte elements across windows + final tail.
    for i in (0..WINDOW).step_by(65536) {
        f64_data[i..i + 8].copy_from_slice(&1.5f64.to_le_bytes());
    }
    for i in (0..65536).step_by(8) {
        f64_data[WINDOW + i] = 7;
    }
    f64_data[2 * WINDOW + 7] = 0x3f;
    make_sharded("target", &f64_data, 0x42, 0x99, 1);

    cli(d, &["diff", "base", "target", "-o", "p"], true);
    assert!(fs::metadata(d.join("p")).unwrap().len() > 8 * 1024 * 1024);
    cli(d, &["validate", "p", "--reference", "base"], true);
    let view = cli(d, &["view", "p", "--reference", "base", "-r", "z_f8"], true);
    assert!(view.contains("z_f8\t1\t[0]\tF8_E5M2FNUZ\t00\t42\t.\tSUB\t2\t."));
    cli(d, &["apply", "base", "p", "-o", "restored"], true);
    for f in [
        "model.safetensors.index.json",
        "s1.safetensors",
        "s2.safetensors",
    ] {
        assert_eq!(
            fs::read(d.join("restored").join(f)).unwrap(),
            fs::read(d.join("target").join(f)).unwrap(),
            "{f}"
        );
    }
}

#[test]
fn report_cache_distinguishes_shards_blocks_and_short_tails() {
    let dir = tempdir().unwrap();
    let d = dir.path();
    for (root, change) in [("base", 0), ("target", 1)] {
        let root = d.join(root);
        fs::create_dir(&root).unwrap();
        let index = json!({"weight_map":{"a":"1.safetensors","b":"2.safetensors"}});
        fs::write(root.join("model.safetensors.index.json"), index.to_string()).unwrap();
        // Identical header lengths give the tensors identical file offsets.
        for (name, shard, value) in [("a", "1.safetensors", 3), ("b", "2.safetensors", 7)] {
            let mut data = vec![value; 65540];
            data[65536..].fill(value + 1);
            // Switch shards while both lookups are still in block zero.
            for i in [0, 2, 65534] {
                data[i] ^= change;
            }
            if name == "b" {
                data[65536] ^= change;
                data[65538] ^= change;
            }
            fs::write(
                root.join(shard),
                file(&[(name, "U16", vec![data.len() / 2], &data)]),
            )
            .unwrap();
        }
    }
    cli(d, &["diff", "base", "target", "-o", "p"], true);
    let stats = cli(d, &["stats", "p", "--reference", "base"], true);
    assert!(stats.contains("variants\t8\n"));
    // A cold read at a nonzero index in the last, partial block.
    cli(
        d,
        &["view", "p", "--reference", "base", "-r", "b:32770"],
        true,
    );
}

#[test]
fn zero_sized_tensor_roundtrip_and_bounds_error() {
    let dir = tempdir().unwrap();
    let d = dir.path();
    fs::write(
        d.join("base"),
        file(&[("a", "U8", vec![0], &[]), ("b", "U8", vec![1], &[0])]),
    )
    .unwrap();
    let target = file(&[("a", "U8", vec![0], &[]), ("b", "U8", vec![1], &[1])]);
    fs::write(d.join("target"), &target).unwrap();
    let p = cli(d, &["diff", "base", "target"], true);
    fs::write(d.join("p"), &p).unwrap();
    cli(d, &["validate", "p", "--reference", "base"], true);
    cli(d, &["apply", "base", "p", "-o", "out"], true);
    assert_eq!(fs::read(d.join("out")).unwrap(), target);

    fs::write(d.join("bad"), p.replace("b\t1", "a\t1")).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_mvcftools"))
        .current_dir(d)
        .args(["validate", "bad", "--reference", "base"])
        .output()
        .unwrap();
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("POS out of bounds"), "{stderr}");
}

#[test]
fn combine_rejects_local_duplicates_filter_conflicts_and_bad_secondary_inputs() {
    let dir = tempdir().unwrap();
    let d = dir.path();
    fs::write(d.join("a"), single(&[0, 0])).unwrap();
    fs::write(d.join("b1"), single(&[1, 0])).unwrap();
    fs::write(d.join("b2"), single(&[0, 1])).unwrap();
    let p1 = cli(d, &["diff", "a", "b1"], true);
    let p2 = cli(d, &["diff", "a", "b2"], true);
    fs::write(d.join("p1"), &p1).unwrap();
    fs::write(d.join("p2"), &p2).unwrap();

    // Duplicate ##INFO within a single input (identical or reordered) must fail everywhere.
    let info_line = format!("##INFO=<{SCORE}>");
    let info_reord = r#"##INFO=<Type=Integer,Description="a, b",ID=SCORE,Number=1>"#;
    for bad_hdr in [
        format!("{info_line}\n{info_line}\n#TENSOR"),
        format!("{info_line}\n{info_reord}\n#TENSOR"),
        "##FILTER=<ID=LOW,Description=\"a\">\n##FILTER=<Description=\"a\",ID=LOW>\n#TENSOR".into(),
    ] {
        fs::write(d.join("dup"), p1.replace("#TENSOR", &bad_hdr)).unwrap();
        cli(d, &["merge", "dup", "p2"], false);
        cli(d, &["annotate", "-a", "p2", "dup"], false);
        cli(d, &["isec", "dup", "p2"], false);
    }

    // Reordered ##FILTER conflict rejected; reordered equivalent deduplicated.
    fs::write(
        d.join("f1"),
        p1.replace("#TENSOR", "##FILTER=<ID=LOW,Description=\"a\">\n#TENSOR"),
    )
    .unwrap();
    fs::write(
        d.join("f_bad"),
        p2.replace("#TENSOR", "##FILTER=<Description=\"b\",ID=LOW>\n#TENSOR"),
    )
    .unwrap();
    fs::write(
        d.join("f_ok"),
        p2.replace("#TENSOR", "##FILTER=<Description=\"a\",ID=LOW>\n#TENSOR"),
    )
    .unwrap();
    cli(d, &["merge", "f1", "f_bad"], false);
    let merged = cli(d, &["merge", "f1", "f_ok"], true);
    assert_eq!(merged.matches("##FILTER=").count(), 1);

    // Secondary input malformed ##INFO or invalid unmatched INFO rows must fail annotate/isec.
    fs::write(
        d.join("bad_ann"),
        p2.replace("#TENSOR", &format!("{info_line}\n#TENSOR"))
            .replace("PASS\t.", "PASS\tSCORE=notint"),
    )
    .unwrap();
    cli(d, &["annotate", "-a", "bad_ann", "p1"], false);
    cli(d, &["isec", "p1", "bad_ann"], false);
    fs::write(
        d.join("bad_hdr"),
        p2.replace("#TENSOR", "##INFO=<GARBAGE>\n#TENSOR"),
    )
    .unwrap();
    cli(d, &["isec", "p1", "bad_hdr"], false);

    // isec still succeeds when two valid inputs declare different types for the same INFO ID.
    fs::write(
        d.join("i1"),
        p1.replace("#TENSOR", &format!("{info_line}\n#TENSOR"))
            .replace("PASS\t.", "PASS\tSCORE=7"),
    )
    .unwrap();
    fs::write(
        d.join("i2"),
        p1.replace(
            "#TENSOR",
            "##INFO=<ID=SCORE,Number=1,Type=String,Description=\"s\">\n#TENSOR",
        )
        .replace("PASS\t.", "PASS\tSCORE=high"),
    )
    .unwrap();
    let shared = cli(d, &["isec", "i1", "i2"], true);
    assert!(shared.contains("Type=Integer") && shared.contains("SCORE=7"));
}

#[test]
fn opaque_metadata_and_zero_padded_counts_survive_combination() {
    let dir = tempdir().unwrap();
    let d = dir.path();
    fs::write(d.join("a"), single(&[0])).unwrap();
    fs::write(d.join("b"), single(&[1])).unwrap();
    let metadata = "##provenance=<tool=trainer,seed=42>";
    for target in ["a", "b"] {
        let p = cli(d, &["diff", "a", target], true);
        fs::write(d.join("plain"), &p).unwrap();
        fs::write(
            d.join("custom"),
            p.replace(
                "##variant_count=",
                &format!("{metadata}\n##variant_count=00"),
            ),
        )
        .unwrap();
        cli(d, &["validate", "custom", "--reference", "a"], true);
        for args in [
            &["merge", "plain", "custom"][..],
            &["isec", "custom", "plain"],
            &["annotate", "-a", "plain", "custom"],
        ] {
            let result = cli(d, args, true);
            assert!(result.lines().any(|s| s == metadata));
            fs::write(d.join("result"), result).unwrap();
            cli(d, &["validate", "result", "--reference", "a"], true);
        }
    }
}

#[test]
fn strict_grammar_and_info_declaration_validation() {
    let dir = tempdir().unwrap();
    let d = dir.path();
    fs::write(d.join("a"), single(&[0])).unwrap();
    fs::write(d.join("b"), single(&[1])).unwrap();
    let p = cli(d, &["diff", "a", "b"], true);

    // Valid CRLF and valid escaped quotes/backslashes in Description pass.
    let valid_esc = p
        .replace(
            "#TENSOR",
            concat!(
                r#"##INFO=<ID=S,Number=1,Type=String,Description="a \"q\" \\">"#,
                "\n#TENSOR"
            ),
        )
        .replace('\n', "\r\n");
    fs::write(d.join("ok"), &valid_esc).unwrap();
    cli(d, &["validate", "ok", "--reference", "a"], true);

    for bad in [
        // Empty ID, QUAL, FILTER
        p.replace("x\t1\t.\t00\t01\t.\tPASS\t.", "x\t1\t\t00\t01\t.\tPASS\t."),
        p.replace("x\t1\t.\t00\t01\t.\tPASS\t.", "x\t1\t.\t00\t01\t\tPASS\t."),
        p.replace("x\t1\t.\t00\t01\t.\tPASS\t.", "x\t1\t.\t00\t01\t.\t\t."),
        // Embedded CR in columns and headers, and CR-CR-LF
        p.replace("PASS\t.", "PASS\tLAB=a\rb"),
        p.replace(".\tPASS", ".\tPA\rSS"),
        p.replace("#TENSOR", "##note=a\rb\n#TENSOR"),
        p.replace('\n', "\r\r\n"),
        p.replace("##variant_count=1", "##variant_count=+1"),
        p.replace("##variant_count=1", "##variant_count="),
        // Malformed ##INFO declarations
        p.replace(
            "#TENSOR",
            "##INFO=<ID=S,Number=1,Type=Integer,Description=\"ok\">junk>\n#TENSOR",
        ),
        p.replace("#TENSOR", "##INFO=<ID=S,Number=+1,Type=Integer>\n#TENSOR"),
        p.replace("#TENSOR", "##INFO=<ID=S,Number=01,Type=Integer>\n#TENSOR"),
        p.replace(
            "#TENSOR",
            "##INFO=<ID=S,Number=1,Type=Integer,Description=a\"b,c\"d>\n#TENSOR",
        ),
        p.replace(
            "#TENSOR",
            "##INFO=<ID=S,Number=1,Type=Integer,Description=>\n#TENSOR",
        ),
        p.replace("#TENSOR", "##INFO=<ID=A;B,Number=1,Type=Integer>\n#TENSOR"),
    ] {
        fs::write(d.join("bad"), bad.as_bytes()).unwrap();
        cli(d, &["validate", "bad"], false);
    }
}

#[test]
fn reject_corrupt_or_packed_safetensors_inputs() {
    let dir = tempdir().unwrap();
    let d = dir.path();
    let valid = single(&[0]);
    fs::write(d.join("ok"), &valid).unwrap();

    let mut trailing = valid.clone();
    trailing.push(0);
    let truncated_payload = valid[..valid.len() - 1].to_vec();
    let bad_hdr_len = [0xff, 0xff, 0xff, 0xff, 0, 0, 0, 0, b'{', b'}'].to_vec();
    let bad_utf8 = {
        let mut b = 2u64.to_le_bytes().to_vec();
        b.extend([0xff, 0xfe]);
        b
    };
    let packed_f4 = file(&[("x", "F4", vec![2], &[0])]);

    for (name, bytes) in [
        ("short", vec![1, 2, 3]),
        ("trailing", trailing),
        ("trunc", truncated_payload),
        ("huge_hdr", bad_hdr_len),
        ("bad_utf8", bad_utf8),
        ("packed_f4", packed_f4),
    ] {
        fs::write(d.join(name), bytes).unwrap();
        cli(d, &["diff", name, "ok"], false);
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]
    #[test]
    fn arbitrary_bits_preserved(kind in 0..6usize, m in 0..12usize, n in 1..10usize, data in prop::collection::vec(any::<u64>(),120), mask in any::<u64>(), compressed in any::<bool>()){
        let (dtype,width)=[("U8",1),("BF16",2),("F16",2),("F32",4),("I32",4),("F64",8)][kind];
        let make=|xor:u64| {
            let raw=data.iter().take(m*n).enumerate().flat_map(|(i,b)|{
                let v=if i%3==0{*b}else{*b^xor};
                v.to_le_bytes().into_iter().take(width)
            }).collect::<Vec<_>>();
            file(&[("foo",dtype,vec![m,n],&raw)])
        };
        let dir=tempdir().unwrap();
        let d=dir.path();
        let target=make(mask);
        fs::write(d.join("a"),make(0)).unwrap();
        fs::write(d.join("b"),&target).unwrap();
        let mut args=vec!["diff","a","b","-o","p"];
        if compressed{args.push("-z");}
        cli(d,&args,true);
        cli(d,&["apply","a","p","-o","out"],true);
        prop_assert_eq!(fs::read(d.join("out")).unwrap(),target);
    }
}
