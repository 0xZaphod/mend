//! Carries a photo's metadata (capture date, camera, lens, exposure, GPS…) over to exports.
//! Exif is a little TIFF file, so one reader serves Exif blocks and TIFF images alike.
//!
//! Left out on purpose: what describes the old file rather than the photo (dimensions,
//! orientation, which is already applied, thumbnail), maker notes (they contain absolute
//! file offsets, so moving them breaks them), and XMP (raw editors store their edit history
//! there and could apply it a second time).

use std::io::{Read, Seek, SeekFrom};

const EXIF_IFD: u16 = 0x8769;
const GPS_IFD: u16 = 0x8825;
/// Description, make, model, resolution (3), software, date, artist, ratings (2), copyright.
const MAIN_TAGS: [u16; 12] = [270, 271, 272, 282, 283, 296, 305, 306, 315, 18246, 18249, 33432];
/// Maker note, pixel dimensions (2), interoperability pointer.
const EXIF_SKIP: [u16; 4] = [37500, 40962, 40963, 40965];
/// Longest value kept: far above any real one, and keeps the total small.
const MAX_VALUE: u64 = 8192;
/// A JPEG segment holds 64 KB.
const MAX_BLOCK: usize = 65_000;

#[derive(Clone, Debug, PartialEq)]
pub struct Entry {
    pub tag: u16,
    /// TIFF field type.
    pub ty: u16,
    /// Little-endian values.
    pub data: Vec<u8>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Exif {
    pub main: Vec<Entry>,
    pub exif: Vec<Entry>,
    pub gps: Vec<Entry>,
}

/// Bytes per value, and per number inside it (a rational is two).
fn type_size(ty: u16) -> Option<(u64, usize)> {
    Some(match ty {
        1 | 2 | 6 | 7 => (1, 1),
        3 | 8 => (2, 2),
        4 | 9 | 11 | 13 => (4, 4),
        5 | 10 => (8, 4),
        12 => (8, 8),
        _ => return None,
    })
}

struct Reader<R> {
    r: R,
    big_endian: bool,
}

impl<R: Read + Seek> Reader<R> {
    fn u16(&self, b: &[u8]) -> u16 {
        let b = [b[0], b[1]];
        if self.big_endian { u16::from_be_bytes(b) } else { u16::from_le_bytes(b) }
    }

    fn u32(&self, b: &[u8]) -> u32 {
        let b = [b[0], b[1], b[2], b[3]];
        if self.big_endian { u32::from_be_bytes(b) } else { u32::from_le_bytes(b) }
    }

    fn bytes(&mut self, at: u64, len: usize) -> Option<Vec<u8>> {
        self.r.seek(SeekFrom::Start(at)).ok()?;
        let mut v = vec![0; len];
        self.r.read_exact(&mut v).ok()?;
        Some(v)
    }

    /// Entries of the directory at `at` that `keep` wants; damaged ones are skipped.
    fn directory(&mut self, at: u32, keep: impl Fn(u16) -> bool) -> Vec<Entry> {
        let Some(n) = self.bytes(at as u64, 2).map(|b| self.u16(&b)) else { return Vec::new() };
        let Some(raw) = self.bytes(at as u64 + 2, n as usize * 12) else { return Vec::new() };
        let mut out: Vec<Entry> = raw.as_chunks::<12>().0.iter().filter_map(|e| self.entry(e, &keep)).collect();
        out.sort_by_key(|e| e.tag);
        out.dedup_by_key(|e| e.tag);
        out
    }

    fn entry(&mut self, e: &[u8], keep: &impl Fn(u16) -> bool) -> Option<Entry> {
        let (tag, ty) = (self.u16(e), self.u16(&e[2..]));
        let (size, unit) = type_size(ty)?;
        let len = size * self.u32(&e[4..]) as u64;
        if !keep(tag) || len == 0 || len > MAX_VALUE {
            return None;
        }
        let mut data = if len <= 4 { e[8..8 + len as usize].to_vec() } else { self.bytes(self.u32(&e[8..]) as u64, len as usize)? };
        if self.big_endian {
            data.chunks_exact_mut(unit).for_each(|c| c.reverse());
        }
        Some(Entry { tag, ty, data })
    }
}

impl Exif {
    /// Reads an Exif block or a TIFF file. `None` if there's nothing worth keeping.
    pub fn read(r: impl Read + Seek) -> Option<Self> {
        let mut r = Reader { r, big_endian: false };
        let head = r.bytes(0, 8)?;
        r.big_endian = match &head[..2] {
            b"II" => false,
            b"MM" => true,
            _ => return None,
        };
        if r.u16(&head[2..]) != 42 {
            return None;
        }
        let ifd0 = r.u32(&head[4..]);
        let mut main = r.directory(ifd0, |t| MAIN_TAGS.contains(&t) || t == EXIF_IFD || t == GPS_IFD);
        let mut sub = |tag: u16| {
            let i = main.iter().position(|e| e.tag == tag)?;
            main.remove(i).data.get(..4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        };
        let (exif_at, gps_at) = (sub(EXIF_IFD), sub(GPS_IFD));
        let exif = exif_at.map(|at| r.directory(at, |t| !EXIF_SKIP.contains(&t))).unwrap_or_default();
        let gps = gps_at.map(|at| r.directory(at, |_| true)).unwrap_or_default();
        let e = Self { main, exif, gps };
        (e != Self::default()).then_some(e)
    }

    /// As a block for JPEG, PNG and WebP; `None` in the unlikely case it's too big.
    pub fn to_block(&self) -> Option<Vec<u8>> {
        let mut out = b"II\x2a\0\x08\0\0\0".to_vec();
        let subs: Vec<(u16, &[Entry])> =
            [(EXIF_IFD, &self.exif[..]), (GPS_IFD, &self.gps[..])].into_iter().filter(|(_, d)| !d.is_empty()).collect();
        // Pointers to the sub-directories are filled in once their positions are known.
        let mut main = self.main.clone();
        main.extend(subs.iter().map(|(tag, _)| Entry { tag: *tag, ty: 4, data: vec![0; 4] }));
        main.sort_by_key(|e| e.tag);
        write_directory(&mut out, &main);
        for (tag, dir) in subs {
            let at = (out.len() as u32).to_le_bytes();
            let i = main.iter().position(|e| e.tag == tag).expect("just added");
            let field = 8 + 2 + i * 12 + 8;
            out[field..field + 4].copy_from_slice(&at);
            write_directory(&mut out, dir);
        }
        (out.len() <= MAX_BLOCK).then_some(out)
    }
}

/// Appends a directory followed by the values that don't fit into it.
fn write_directory(out: &mut Vec<u8>, entries: &[Entry]) {
    let mut values_at = out.len() + 2 + entries.len() * 12 + 4;
    let mut values = Vec::new();
    out.extend((entries.len() as u16).to_le_bytes());
    for e in entries {
        let size = type_size(e.ty).map_or(1, |s| s.0) as usize;
        out.extend(e.tag.to_le_bytes());
        out.extend(e.ty.to_le_bytes());
        out.extend(((e.data.len() / size) as u32).to_le_bytes());
        if e.data.len() <= 4 {
            let mut v = e.data.clone();
            v.resize(4, 0);
            out.extend(v);
        } else {
            out.extend((values_at as u32).to_le_bytes());
            values.extend(&e.data);
            // Values start at even offsets.
            values.resize(values.len().next_multiple_of(2), 0);
            values_at += e.data.len().next_multiple_of(2);
        }
    }
    out.extend([0; 4]);
    out.extend(values);
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use std::io::Cursor;

    pub fn sample() -> Exif {
        let e = |tag, ty, data: &[u8]| Entry { tag, ty, data: data.to_vec() };
        Exif {
            main: vec![e(271, 2, b"SONY\0"), e(306, 2, b"2026:12:19 13:12:31\0")],
            exif: vec![e(33434, 5, &[1, 0, 0, 0, 0xF4, 1, 0, 0]), e(34855, 3, &[0xE2, 4]), e(36864, 7, b"0230")],
            gps: vec![e(1, 2, b"N\0"), e(2, 5, &[47, 0, 0, 0, 1, 0, 0, 0, 28, 0, 0, 0, 1, 0, 0, 0, 5, 0, 0, 0, 1, 0, 0, 0])],
        }
    }

    #[test]
    fn block_round_trips() {
        assert_eq!(Exif::read(Cursor::new(sample().to_block().unwrap())), Some(sample()));
    }

    #[test]
    fn big_endian_values_are_converted_and_file_specific_tags_dropped() {
        // IFD0: orientation (dropped) and a rational resolution of 300/1.
        let mut b = b"MM\0\x2a\0\0\0\x08\0\x02".to_vec();
        b.extend([0x01, 0x12, 0, 3, 0, 0, 0, 1, 0, 6, 0, 0]);
        b.extend([0x01, 0x1A, 0, 5, 0, 0, 0, 1, 0, 0, 0, 38]);
        b.extend([0, 0, 0, 0, 0, 0, 1, 0x2C, 0, 0, 0, 1]);
        let e = Exif::read(Cursor::new(b)).unwrap();
        assert_eq!(e.main, [Entry { tag: 282, ty: 5, data: vec![0x2C, 1, 0, 0, 1, 0, 0, 0] }]);
    }

    #[test]
    fn damaged_blocks_dont_panic() {
        let good = sample().to_block().unwrap();
        for cut in 0..good.len() {
            Exif::read(Cursor::new(&good[..cut]));
        }
        for i in 0..good.len() {
            for v in [0, 0x7F, 0xFF] {
                let mut bad = good.clone();
                bad[i] = v;
                if let Some(e) = Exif::read(Cursor::new(bad)) {
                    e.to_block();
                }
            }
        }
    }
}
