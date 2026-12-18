# MVCF v0.2 — experimental single-target interchange

This document defines a reference-relative set of substitutions. A checkpoint
is a finite map from tensor key to (dtype, ordered dimensions, element bits).
Reference and target MUST have identical keys, shapes and dtypes. A missing
record inherits the reference allele. No missing genotypes, alternate samples,
structural changes, runtime interventions or tokenizer/config edits are encoded.

## File grammar

Write UTF-8, LF-terminated lines. Readers may accept CRLF. The first line is
`##fileformat=MVCFv0.2`. Then come zero or more metadata lines beginning with
`##`, followed by the literal column header and zero or more rows. Use tabs for
column separators. There are exactly eight fields. Example (a complete patch):

```tsv
##fileformat=MVCFv0.2
##reference_sha256=3477652d24dc16b92f4c244e7769427563ca4504bf9336f4b4105959d6cef1f9
##target_tensor_sha256=e8cead03430f6ec523d4243e4cbe9b843a13014d79cf846adad4b1af6cc61053
##variant_count=1
##INFO=<ID=LAB,Number=1,Type=String,Description="Example">
#TENSOR	POS	ID	REF	ALT	QUAL	FILTER	INFO
x	1	.	00	01	.	PASS	LAB=demo
```

The example is also a hash test vector: one U8 tensor named x of shape [1],
changing from one zero byte to one byte of value 1.

- Every file MUST specify exactly one reference digest. Digests are 64
  lowercase hexadecimal digits. Metadata order after the version is immaterial.
- Complete files MUST have one target digest and one unsigned decimal u64
  variant_count, including zero. Readers accept leading zeros in the count;
  writers should omit them. Count data rows, not headers.
- Derived files lacking a target commitment MUST instead declare
  `##partial=true` and omit both target fields. A partial patch can be
  applied but cannot establish completeness. Do not silently downgrade a
  malformed complete patch. Use explicit subsetting to create partial patches.
- Unknown metadata does not change application semantics. Preserve it when
  filtering. A version or reserved integrity key cannot be repeated.

## Records

1. TENSOR is the exact serialized key, nonempty printable ASCII bytes 33–126
   excluding # and colon. Sort by unsigned key bytes, then numeric POS.
2. POS is a strictly positive decimal integer without leading zeros. It is
   one plus the logical row-major offset, not a byte offset. A scalar has
   position 1; a zero-sized tensor has no loci. Reject repeated positions,
   positions outside the tensor, and out-of-order records.
3. ID is an optional opaque identifier. A dot means missing.
4. REF is the original element bit string.
5. ALT is a single different element bit string. REF and ALT are fixed-width
   hex (case-insensitive, no prefix), most significant byte first. Reverse
   the little-endian Safetensors bytes, not the bits within each byte. No
   numeric casts or NaN normalization. Width is 2, 4, 8 or 16 hex characters,
   matching the reference element width. All elements in one tensor agree.
6. QUAL is opaque, or a dot.
7. FILTER is opaque, conventionally PASS or a dot. Apply **all** rows.
8. INFO is a dot or semicolon-separated unique nonempty keys: bare flags
   or KEY=value. Split on the first equals. No literal tabs or line breaks.
   Lists use commas. INFO is not part of the allele identity.

Optional declarations use `##INFO=<ID=...,Number=...,Type=...,Description="...">`.
The validator checks declared fields; undeclared keys remain extensible.
Quoted descriptions can contain commas. Number is a fixed nonnegative count,
a dot for variable length, A for one ALT, or R for REF and ALT (two).
Flag requires Number=0 and no equals; only Flag has count zero.
Other types require a value. Integer is signed 64-bit decimal, Float uses
binary64 text, Character is one Unicode scalar, String is nonempty.
A dot can replace a missing value or a whole list. Duplicate declarations
are invalid. These annotations do not affect the reconstructed weights.

## Canonical tensor SHA-256

Use one SHA-256 stream. All integers below are unsigned 64-bit little-endian.
`blob(x)` means append byte length, then raw bytes of x. There is no alignment
padding, shard identifier, number of tensors or final terminator.

1. Append the ASCII bytes of `MVCF-TENSORS-1`, then one NUL byte.
2. Iterate over **all** tensor keys in ascending unsigned ASCII order.
3. For each tensor append blob(key), blob(dtype), rank, each dimension in
   order, then blob(raw contiguous little-endian tensor data). The dtype is
   its exact ASCII Safetensors label. The implementation supports byte-aligned
   labels BOOL, U8, I8, F8_E5M2, F8_E4M3, F8_E8M0, F8_E4M3FNUZ, F8_E5M2FNUZ,
   I16, U16, F16, BF16, I32, U32, F32, C64, F64, I64 and U64. Packed types are
   excluded.
4. Finalize and hex encode. Ignore shard order, layout, JSON formatting,
   Safetensors metadata and all non-tensor files. Hash the target identically.

## Reconstruction and transport

Reject wrong reference identity, bad keys, coordinates, widths, or REF bits.
Copy all unchanged data and replace changed elements with the decoded ALT
bytes. Before publishing a complete reconstruction, verify the row count and
recompute the canonical target digest. The guarantee is tensor bit identity,
not identical container bytes. Digests detect corruption, not authorship;
an attacker could rewrite the digest too. Use authenticated distribution.

Filtering, intersection and union without full target recomputation MUST
remove old commitments and mark the result partial. Annotation-only joins
preserve the primary commitment. Union rejects different ALT at the same
locus. Compare only patches with the same version and reference digest.

Plain text is the logical format. For random access use BGZF and Tabix
generic point intervals (1-based columns 1, 2, 2; comment prefix #), not the
genomic VCF preset. CSI is external and MUST be regenerated after rewriting.
A region read does not verify the entire target. Native CSI uses min_shift 14,
depth 7; coordinates beyond the index geometry require sequential reading.

Legacy MVCFv0.1 binds reference_sha256 to the entire original single file,
including header bytes. It has no completeness fields. It is readable but
cannot be merged with v0.2 or reinterpreted as a tensor-hash commitment.
