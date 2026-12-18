use crate::Rows;
use anyhow::{Context, Result};
use noodles_core::Position;
use noodles_csi::{
    self as csi,
    binning_index::{
        Indexer,
        index::{Header, reference_sequence::bin::Chunk},
    },
};
use std::{fs::File, io::BufRead, path::Path};
use tempfile::NamedTempFile;

pub fn build(path: &Path) -> Result<()> {
    let mut dest = path.as_os_str().to_owned();
    dest.push(".csi");
    let mut reader = noodles_bgzf::io::Reader::new(File::open(path)?);
    // Tabix generic, 1-based point intervals: -s 1 -b 2 -e 2.
    let mut header = Header::builder()
        .set_start_position_index(1)
        .set_end_position_index(Some(1))
        .build();
    let mut indexer = Indexer::new(14, 7).context("invalid CSI geometry")?;
    let mut rows = Rows::default();
    let mut line = String::new();
    let mut current = String::new();
    loop {
        let start = reader.virtual_position();
        line.clear();
        if reader
            .read_line(&mut line)
            .context("expected BGZF MVCF (use diff -z or bgzip)")?
            == 0
        {
            break;
        }
        let Some((name, pos, _, _)) = rows.parse(line.trim_end_matches(['\n', '\r']))? else {
            continue;
        };
        let pos = Position::try_from(pos)?;
        if current != name {
            header.reference_sequence_names_mut().insert(name.into());
            current.clear();
            current.push_str(name);
        }
        let id = header.reference_sequence_names().len() - 1;
        let chunk = Chunk::new(start, reader.virtual_position());
        indexer.add_record(Some((id, pos, pos, true)), chunk)?;
    }
    rows.finish()?;
    let count = header.reference_sequence_names().len();
    let index: csi::Index = indexer.set_header(header).build(count);
    let mut tmp = NamedTempFile::new_in(path.parent().context("invalid patch path")?)?;
    let mut writer = csi::io::Writer::new(&mut tmp);
    writer.write_index(&index)?;
    writer.into_inner().finish()?;
    tmp.persist_noclobber(dest)?;
    Ok(())
}
