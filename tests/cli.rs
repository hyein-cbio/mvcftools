use std::{
    fs,
    process::{Command, Output},
};
use tempfile::{TempDir, tempdir};

fn fixture() -> TempDir {
    let dir = tempdir().unwrap();
    let header = r#"{"z":{"dtype":"F32","shape":[],"data_offsets":[0,4]},"a":{"dtype":"BF16","shape":[2,2],"data_offsets":[4,12]}}"#;
    let header = format!("{header:<width$}", width = header.len().next_multiple_of(8));
    for (file, nan, zero) in [("ref", 0x7fc00001u32, 0u16), ("alt", 0x7fc00002, 0x8000)] {
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header.as_bytes());
        bytes.extend(nan.to_le_bytes());
        bytes.extend([0; 6]);
        bytes.extend(zero.to_le_bytes());
        fs::write(dir.path().join(file), bytes).unwrap();
    }
    dir
}
fn run(dir: &TempDir, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mvcftools"))
        .current_dir(dir.path())
        .args(args)
        .output()
        .unwrap()
}
fn patch(dir: &TempDir) -> String {
    let out = run(dir, &["diff", "ref", "alt"]);
    assert!(out.status.success(), "{:?}", out);
    String::from_utf8(out.stdout).unwrap()
}
fn check_apply(dir: &TempDir, input: &str) {
    let args = ["apply", "ref", input, "-o", "result"];
    let out = run(dir, &args);
    assert!(out.status.success(), "{:?}", out);
    assert!(!run(dir, &args).status.success());
    assert_eq!(
        fs::read(dir.path().join("result")).unwrap(),
        fs::read(dir.path().join("alt")).unwrap()
    );
}
fn ok(dir: &TempDir, args: &[&str]) -> String {
    let out = run(dir, args);
    assert!(
        out.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

#[test]
fn validate_structure_and_reference_separately() {
    let d = fixture();
    let p = patch(&d);
    for invalid in [
        p.replace("8000", "800x"),
        p.replace("8000", "0000"),
        p.replace("PASS\t.", "PASS\tLAB=a;LAB=b"),
        format!("{p}z\t2\t.\t01\t02\t.\tPASS\t.\n"),
    ] {
        fs::write(d.path().join("bad"), invalid).unwrap();
        assert!(!run(&d, &["validate", "bad"]).status.success());
    }
    for bad_ref in [
        p.replace("a\t4", "a\t5"),
        p.replace("0000\t8000", "0001\t8000"),
    ] {
        fs::write(d.path().join("bad"), bad_ref).unwrap();
        assert!(ok(&d, &["validate", "bad"]).contains("structure only"));
        assert!(
            !run(&d, &["validate", "bad", "--reference", "ref"])
                .status
                .success()
        );
    }
}
#[test]
fn reports_and_validation() {
    let d = fixture();
    ok(&d, &["diff", "ref", "alt", "-z", "-o", "p.gz"]);
    ok(&d, &["index", "p.gz"]);
    assert_eq!(
        ok(&d, &["validate", "p.gz", "--reference", "ref"]),
        "OK\t2 variants\treference and target verified\n"
    );
    assert!(
        !run(&d, &["validate", "p.gz", "--reference", "alt"])
            .status
            .success()
    );
    assert!(
        ok(&d, &["view", "p.gz", "--reference", "ref", "-r", "a"])
            .contains("a\t4\t[1,1]\tBF16\t0\t-0\t-0\tSIGN\t1")
    );
    assert!(ok(&d, &["view", "p.gz", "--bits", "-r", "a"]).contains("1000000000000000"));
    assert_eq!(
        ok(
            &d,
            &[
                "query",
                "p.gz",
                "--reference",
                "ref",
                "-r",
                "z",
                "-f",
                r"%COORD\t%DTYPE\t%ALT\t%HAMMING\n"
            ]
        ),
        "[]\tF32\t7fc00002\t2\n"
    );
    assert_eq!(ok(&d, &["query", "p.gz", "-r", "a:1-3", "-f", "%POS"]), "");
    assert_eq!(
        ok(&d, &["query", "p.gz", "-r", "unknown", "-f", "%POS"]),
        ""
    );
    assert!(
        ok(&d, &["stats", "p.gz", "--reference", "ref"])
            .contains("variants\t2\ntensors\t2\nchanged_bits\t3\nsign_flips\t1")
    );
    assert!(!run(&d, &["query", "p.gz", "-f", "%FOO"]).status.success());
    assert!(
        !run(&d, &["query", "p.gz", "-f", "%INFO/."])
            .status
            .success()
    );
    assert!(!run(&d, &["view", "p.gz", "-r", "a:4-3"]).status.success());
    // Indexed queries beyond CSI's 2^35 geometry match unindexed semantics.
    for (region, expected) in [
        ("a:1-34359738368", "4"),
        ("a:1-34359738369", "4"),
        ("a:1-99999999999999", "4"),
        ("a:34359738369", ""),
        ("a:34359738369-99999999999999", ""),
    ] {
        assert_eq!(
            ok(&d, &["query", "p.gz", "-r", region, "-f", "%POS"]),
            expected,
            "{region}"
        );
    }
}
#[test]
fn split_intersect_merge_and_apply() {
    let d = fixture();
    let p = patch(&d);
    fs::write(d.path().join("all"), &p).unwrap();
    for t in ["a", "z"] {
        ok(&d, &["view", "all", "--format", "mvcf", "-r", t, "-o", t]);
    }
    let a = fs::read_to_string(d.path().join("a")).unwrap();
    assert_eq!(ok(&d, &["isec", "all", "a"]), a);
    let union = ok(&d, &["merge", "z", "a", "all"]);
    assert!(union.contains("##partial=true") && !union.contains("##target_tensor_sha256"));
    assert_eq!(
        union.split_once("#TENSOR").unwrap().1,
        p.split_once("#TENSOR").unwrap().1
    );
    ok(&d, &["merge", "z", "a", "-z", "-o", "restored.gz"]);
    check_apply(&d, "restored.gz");
    fs::write(d.path().join("other"), a.replace("8000", "7abc")).unwrap();
    assert!(
        !run(&d, &["merge", "a", "other", "-o", "bad"])
            .status
            .success()
    );
    assert!(!d.path().join("bad").exists());
    assert!(
        ok(&d, &["isec", "a", "other"])
            .lines()
            .all(|l| l.starts_with('#'))
    );
    ok(&d, &["diff", "alt", "ref", "-o", "reverse"]);
    assert!(!run(&d, &["merge", "all", "reverse"]).status.success());
}
#[test]
fn annotate_and_query() {
    let d = fixture();
    let p = patch(&d);
    fs::write(d.path().join("all"), &p).unwrap();
    let ann = p
        .replace(
            "#TENSOR",
            "##INFO=<ID=LAB,Number=1,Type=String,Description=\"Lab\">\n#TENSOR",
        )
        .replace("PASS\t.", "PASS\tLAB=me;FLAG")
        .replace("8000", "7abc");
    fs::write(d.path().join("ann"), &ann).unwrap();
    ok(&d, &["annotate", "-a", "ann", "all", "-o", "out"]);
    assert!(
        fs::read_to_string(d.path().join("out"))
            .unwrap()
            .contains("##INFO=<ID=LAB")
    );
    assert_eq!(
        ok(
            &d,
            &[
                "query",
                "-f",
                r"%TENSOR:%POS\t%INFO/LAB\t%INFO/FLAG\n",
                "out"
            ]
        ),
        "a:4\t.\t.\nz:1\tme\t1\n"
    );
    fs::write(d.path().join("conflict"), ann.replace("LAB=me", "LAB=you")).unwrap();
    assert!(
        !run(&d, &["annotate", "-a", "conflict", "out"])
            .status
            .success()
    );
    check_apply(&d, "out");
}
#[test]
fn mixed_precision_annotations_and_exact_bits() {
    let dir = fixture();
    let text = patch(&dir);
    assert!(
        text.ends_with(
            "a\t4\t.\t0000\t8000\t.\tPASS\t.\nz\t1\t.\t7fc00001\t7fc00002\t.\tPASS\t.\n"
        )
    );
    fs::write(
        dir.path().join("patch"),
        text.replace(
            "#TENSOR",
            "##INFO=<ID=LAB,Number=1,Type=String,Description=\"Lab\">\n#TENSOR",
        )
        .replace("PASS\t.", "PASS\tLAB=test"),
    )
    .unwrap();
    check_apply(&dir, "patch");
}
#[test]
fn reject_invalid_without_output() {
    let dir = fixture();
    let p = patch(&dir);
    for bad in [
        p.replace("7fc00001", "7fc00000"),
        p.replace("a\t4", "a\t5"),
        p.replace("a\t4", "a\t0"),
        p.replace("8000", "80"),
        p.replace("reference_sha256=", "reference_sha256=f"),
        format!("{p}{}\n", p.lines().last().unwrap()),
    ] {
        fs::write(dir.path().join("patch"), bad).unwrap();
        assert!(
            !run(&dir, &["apply", "ref", "patch", "-o", "result"])
                .status
                .success()
        );
        assert!(!dir.path().join("result").exists());
    }
}
#[test]
#[ignore = "requires bgzip and tabix on PATH"]
fn large_coordinates_across_blocks() {
    use std::io::Write;
    let dir = fixture();
    let mut content = patch(&dir).replace("##variant_count=2", "##variant_count=6001");
    let last = "z\t2147483649\t.\t00000000\t00000001\t.\tPASS\t.\n";
    for i in 2..6000 {
        content.push_str(&format!("z\t{i}\t.\t00000000\t00000001\t.\tPASS\t.\n"));
    }
    content.push_str(last);
    let mut writer = noodles_bgzf::io::Writer::new(Vec::new());
    writer.write_all(content.as_bytes()).unwrap();
    fs::write(dir.path().join("large.gz"), writer.finish().unwrap()).unwrap();
    let result = run(&dir, &["index", "large.gz"]);
    assert!(result.status.success(), "{result:?}");
    let out = Command::new("tabix")
        .current_dir(dir.path())
        .args(["large.gz", "z:2147483649-2147483649"])
        .output()
        .unwrap();
    assert!(out.status.success(), "{out:?}");
    assert_eq!(out.stdout, last.as_bytes());
    assert_eq!(
        ok(
            &dir,
            &["query", "large.gz", "-r", "z:2147483649", "-f", "%POS"]
        ),
        "2147483649"
    );
    assert_eq!(
        ok(
            &dir,
            &["query", "large.gz", "-r", "z:3100-3102", "-f", "%POS "]
        ),
        "3100 3101 3102 "
    );
}

#[path = "../proofs/anneal/lib.rs"]
mod bit_model;

#[test]
fn exercise_anneal_model() {
    for r in [false, true] {
        for v in [false, true] {
            for other in [false, true] {
                assert_eq!(bit_model::roundtrip(r, v, other), v);
            }
        }
    }
}

#[test]
fn native_bgzf_and_index() {
    let dir = fixture();
    for target in ["ref", "alt"] {
        let file = format!("{target}.gz");
        assert!(
            run(&dir, &["diff", "ref", target, "-z", "-o", &file])
                .status
                .success()
        );
        assert!(run(&dir, &["index", &file]).status.success());
        let csi = noodles_csi::fs::read(dir.path().join(format!("{file}.csi"))).unwrap();
        assert_eq!(
            csi.reference_sequences().len(),
            if target == "ref" { 0 } else { 2 }
        );
    }
    check_apply(&dir, "alt.gz");
}

#[test]
fn reject_invalid_index_inputs() {
    use std::io::Write;
    let dir = fixture();
    let text = patch(&dir);
    let file = dir.path().join("bad.gz");
    fs::write(&file, &text).unwrap();
    assert!(!run(&dir, &["index", "bad.gz"]).status.success());
    for bad in [
        text.replace("a\t4", "a\t0"),
        text.replace("a\t4", "z\t1"),
        text.replace("a\t4", "z\t2"),
        text.replace('\n', "\r\r\n"),
    ] {
        let mut writer = noodles_bgzf::io::Writer::new(Vec::new());
        writer.write_all(bad.as_bytes()).unwrap();
        fs::write(&file, writer.finish().unwrap()).unwrap();
        assert!(!run(&dir, &["index", "bad.gz"]).status.success());
        assert!(!dir.path().join("bad.gz.csi").exists());
    }
    // Valid CRLF BGZF indexes cleanly; invalid UTF-8 inside valid BGZF fails.
    let mut writer = noodles_bgzf::io::Writer::new(Vec::new());
    writer
        .write_all(text.replace('\n', "\r\n").as_bytes())
        .unwrap();
    fs::write(dir.path().join("crlf.gz"), writer.finish().unwrap()).unwrap();
    assert!(run(&dir, &["index", "crlf.gz"]).status.success());
    assert!(!run(&dir, &["index", "crlf.gz"]).status.success());
    let mut writer = noodles_bgzf::io::Writer::new(Vec::new());
    writer.write_all(&[0xff, 0xfe, b'\n']).unwrap();
    fs::write(dir.path().join("utf8.gz"), writer.finish().unwrap()).unwrap();
    let utf8_err = run(&dir, &["index", "utf8.gz"]);
    assert!(!utf8_err.status.success());
    assert!(
        String::from_utf8_lossy(&utf8_err.stderr).contains("UTF-8"),
        "{:?}",
        utf8_err
    );
}

#[test]
#[ignore = "requires bgzip and tabix on PATH"]
fn bgzf_csi_roundtrip() {
    let dir = fixture();
    fs::write(dir.path().join("p.mvcf"), patch(&dir)).unwrap();
    let external = |tool: &str, args: &[&str]| {
        let out = Command::new(tool)
            .current_dir(dir.path())
            .args(args)
            .output()
            .unwrap();
        assert!(out.status.success(), "{:?}", out);
        out.stdout
    };
    external("bgzip", &["p.mvcf"]);
    external(
        "tabix",
        &["-C", "-s", "1", "-b", "2", "-e", "2", "p.mvcf.gz"],
    );
    assert_eq!(
        external("tabix", &["p.mvcf.gz", "a:4-4"]),
        b"a\t4\t.\t0000\t8000\t.\tPASS\t.\n"
    );
    assert_eq!(
        ok(
            &dir,
            &["query", "p.mvcf.gz", "-r", "z:1", "-f", "%TENSOR:%POS"]
        ),
        "z:1"
    );
    check_apply(&dir, "p.mvcf.gz");
    let out = run(&dir, &["diff", "ref", "alt", "-z", "-o", "rust.mvcf.gz"]);
    assert!(out.status.success(), "{out:?}");
    assert_eq!(
        external("bgzip", &["-dc", "rust.mvcf.gz"]),
        patch(&dir).as_bytes()
    );
    for file in ["p.mvcf.gz", "rust.mvcf.gz"] {
        if file == "p.mvcf.gz" {
            fs::remove_file(dir.path().join("p.mvcf.gz.csi")).unwrap();
        }
        let out = run(&dir, &["index", file]);
        assert!(out.status.success(), "{out:?}");
        assert!(!run(&dir, &["index", file]).status.success());
        assert_eq!(
            external("tabix", &[file, "a:4-4"]),
            b"a\t4\t.\t0000\t8000\t.\tPASS\t.\n"
        );
        assert_eq!(
            external("tabix", &[file, "z:1-1"]),
            b"z\t1\t.\t7fc00001\t7fc00002\t.\tPASS\t.\n"
        );
        assert!(external("tabix", &[file, "a:1-3"]).is_empty());
    }
    fs::remove_file(dir.path().join("rust.mvcf.gz.csi")).unwrap();
    external(
        "tabix",
        &["-C", "-s", "1", "-b", "2", "-e", "2", "rust.mvcf.gz"],
    );
    assert_eq!(
        external("tabix", &["rust.mvcf.gz", "a:4-4"]),
        b"a\t4\t.\t0000\t8000\t.\tPASS\t.\n"
    );
}
