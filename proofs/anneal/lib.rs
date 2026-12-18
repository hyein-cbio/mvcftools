// Profile v1 model: one bit of a locus. If some other bit differs,
// the locus is present even when this bit is unchanged.
pub fn roundtrip(reference: bool, variant: bool, other_bits_changed: bool) -> bool {
    let present = other_bits_changed || reference != variant;
    if present { variant } else { reference }
}
