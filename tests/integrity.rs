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
