# Verification

The workflows run independently on pull requests, pushes to main and manual
dispatch. They use GitHub-hosted x86-64 Ubuntu runners, read-only repository
permissions and no project secrets. Run these commands only on trusted sources.

## Lean 4 — abstract MVCF semantics

Install [elan](https://github.com/leanprover/elan), then from the repository root:

```sh
cd proofs/lean
lean --version
lean -DwarningAsError=true Lossless.lean
```

The local lean-toolchain file selects Lean 4.19.0. For matching schemas,
each locus has a fixed bit width and at most one REF/ALT pair. The proof
checks sparsity, pointwise reconstruction with REF checking, and the natural
number position conversion. The log prints the axioms of MVCF.lossless.
This is not a proof of the Rust implementation or of machine integer bounds.

## Google Anneal — experimental scalar model

Use native x86-64 Linux with glibc and working elaborator containment.
Docker with Rosetta on Apple Silicon fails Anneal's executable identity check
before proof elaboration. Do not relax the capture or sandbox checks.

```sh
rustup toolchain install 1.95.0 --profile minimal
cargo +1.95.0 install --locked --version '=0.2.0-alpha.19' cargo-anneal
cargo anneal setup
cd proofs/anneal
cargo anneal verify --request request.json --receipt-out "$(mktemp -d)/receipt.json"
```

Anneal uses its own pinned Rust and Lean tools, not the standalone Lean
toolchain above. The request selects roundtrip in lib.rs: one Boolean bit
and a flag indicating whether any other bit differs. Its specification
requires the target bit to be returned for every input. This is a separate
model, **not** the production diff/apply implementation.

On success, download the JSON receipt from the Google Anneal workflow run
(artifact anneal-receipt-<commit SHA>, retained 30 days). Inspect its scope,
assumptions and tool versions. A failed verifier or setup step fails this
workflow; it is not treated as a pass. The [initial native run](https://github.com/hyein-cbio/mvcftools/actions/runs/50373938630)
reported `selected_unit_verified` for `roundtrip` with no taint reasons.
The scope does not include the v0.2 digest, shard handling or INFO validation.

## Production code

The Rust and HTSlib workflow exercises real file round trips and Tabix
interoperability, including the tests marked ignored for local machines
without HTSlib. Running all eight Boolean inputs in Rust is not a substitute
for Anneal verification. Neither proof covers parsing, serialization, file
integrity, compression or indexing.
