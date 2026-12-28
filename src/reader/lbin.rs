//! `.lbin`: a zero-copy binary form of a loaded export (see `DESIGN.md`).
//!
//! The converter runs the ordinary NDJSON loader with declaration recording
//! on: every declaration the loader registers (constant, quotient, simple
//! or grouped inductive, definition height) is encoded to a side stream in
//! registration order. It then writes the interned tables and the arena's
//! packed 8-byte node words in fixed sections. The reader mmaps the file,
//! installs the tables under their recorded IDs, points the base arena's
//! node chunks straight at the node section (no heap copy of the node
//! table), and replays the declaration stream through the same kernel
//! registration entry points the NDJSON loader used, so the environment,
//! recursor/structure metadata and deferred tasks are rebuilt exactly.
//!
//! The node section is page-aligned and the mapping is `MAP_PRIVATE`
//! read/write: reads fault file pages in (evictable with `MADV_DONTNEED`,
//! like the loader's file-backed slabs), while the few temporary nodes
//! interned during replay copy-on-write only the tail pages they touch.
//!
//! Version 2 partitions the node table by the same liveness
//! classification arena compaction uses: persistent nodes (types,
//! unfoldable values, inductives, recursors) first, then proof-only
//! nodes in original order, with every child/declaration reference
//! remapped at conversion time. Checking therefore keeps only the
//! persistent region resident and streams proof windows past
//! `MADV_DONTNEED` eviction, instead of re-faulting persistent pages
//! scattered through the whole table. Version 1 files (unpartitioned)
//! still read, with the whole table evictable.

use crate::{
    arena::{
        expr::{ExprId, Node},
        interner::{Arena, CompactRemap},
        level::{LevelNode, Levels, Univ},
        lit::{ByteArrayLit, NatLit, StrLit},
        name::{Name, Params},
        packed::{WideStore, is_wide, pack, wide_word},
    },
    error::{Error, Result},
    kernel::{
        Kernel,
        inductive::{InductiveFlags, SimpleInductive, SimpleRecursor},
    },
};
use std::{
    fs::File,
    io::{BufWriter, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};

pub(crate) const MAGIC: &[u8; 8] = b"LBIN\r\n\x1a\n";
const VERSION: u32 = 2;
const HEADER_LEN: usize = 512;
/// Section indices in the header table.
const SEC_NAMES: usize = 0;
const SEC_STR_LITS: usize = 1;
const SEC_BYTE_ARRAYS: usize = 2;
const SEC_BIG_NATS: usize = 3;
const SEC_LEVEL_NODES: usize = 4;
const SEC_LEVEL_LISTS: usize = 5;
const SEC_WIDE: usize = 6;
const SEC_NODES: usize = 7;
const SEC_DECLS: usize = 8;
const SECTIONS: usize = 9;

// Declaration record kinds.
pub(crate) const DECL_CONST: u8 = 0;
pub(crate) const DECL_UNTRUSTED: u8 = 1;
pub(crate) const DECL_THM: u8 = 2;
pub(crate) const DECL_DEF: u8 = 3;
pub(crate) const DECL_HEIGHT: u8 = 4;
pub(crate) const DECL_QUOT: u8 = 5;
pub(crate) const DECL_INDUCTIVE: u8 = 6;
pub(crate) const DECL_BLOCK: u8 = 7;

fn invalid(message: impl Into<String>) -> Error {
    Error::new(message.into())
}

fn io_err(err: std::io::Error) -> Error {
    Error::new(err.to_string())
}

// ---------------------------------------------------------------------------
// Recording (converter side)

/// Declaration stream being recorded during a converting load. Records are
/// encoded into `pending` when a registration starts and only flushed to
/// the side file when it succeeds, so a failed registration leaves no
/// record behind.
pub(crate) struct Recorder {
    writer: BufWriter<File>,
    pending: Vec<u8>,
    count: u64,
    bytes: u64,
    path: PathBuf,
    err: Option<String>,
}

impl Recorder {
    pub(crate) fn new(path: PathBuf) -> Result<Self> {
        let file = File::create(&path).map_err(io_err)?;
        Ok(Self {
            writer: BufWriter::with_capacity(1 << 20, file),
            pending: Vec::new(),
            count: 0,
            bytes: 0,
            path,
            err: None,
        })
    }

    fn put(&mut self, bytes: &[u8]) {
        self.pending.extend_from_slice(bytes);
    }
    fn u8(&mut self, v: u8) {
        self.pending.push(v);
    }
    fn u16(&mut self, v: u16) {
        self.put(&v.to_le_bytes());
    }
    fn u32(&mut self, v: u32) {
        self.put(&v.to_le_bytes());
    }
    fn i32(&mut self, v: i32) {
        self.put(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.put(&v.to_le_bytes());
    }

    fn params(&mut self, params: &[Name]) {
        self.u16(u16::try_from(params.len()).unwrap_or(u16::MAX));
        for name in params {
            self.u32(name.raw());
        }
    }

    /// Encode one constant-like record into `pending`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn begin_const(
        &mut self,
        kind: u8,
        flags: u8,
        name: Name,
        params: &[Name],
        ty: ExprId,
        value: Option<ExprId>,
        line: usize,
        aux: u64,
    ) {
        self.pending.clear();
        self.u8(kind);
        self.u8(flags);
        self.u16(u16::try_from(params.len()).unwrap_or(u16::MAX));
        self.u32(name.raw());
        self.u32(ty.raw());
        self.u32(value.map_or(0, ExprId::raw));
        self.u32(u32::try_from(line).unwrap_or(u32::MAX));
        self.u64(aux);
        for name in params {
            self.u32(name.raw());
        }
    }

    pub(crate) fn begin_height(&mut self, name: Name, height: u64, line: usize) {
        self.pending.clear();
        self.u8(DECL_HEIGHT);
        self.u8(0);
        self.u16(0);
        self.u32(name.raw());
        self.u32(0);
        self.u32(0);
        self.u32(u32::try_from(line).unwrap_or(u32::MAX));
        self.u64(height);
    }

    fn recursor(&mut self, rec: &SimpleRecursor) {
        self.u32(rec.name.raw());
        self.u32(rec.ty.raw());
        self.u8(u8::from(rec.k));
        self.i32(rec.num_minors.map_or(-1, |n| n as i32));
        self.params(&rec.params);
        self.u32(rec.rules.len() as u32);
        for &(ctor, rhs, nfields) in &rec.rules {
            self.u32(ctor.raw());
            self.u32(rhs.raw());
            self.u32(nfields as u32);
        }
    }

    fn inductive(&mut self, decl: &SimpleInductive) {
        self.u32(decl.name.raw());
        self.u32(decl.ty.raw());
        self.u32(decl.num_params as u32);
        self.u32(decl.num_indices as u32);
        match decl.flags {
            Some(flags) => {
                self.u8(1);
                self.u8(
                    u8::from(flags.is_impredicative)
                        | u8::from(flags.is_k) << 1
                        | u8::from(flags.has_projections) << 2
                        | u8::from(flags.has_eta) << 3
                        | u8::from(flags.has_large_elim) << 4,
                );
            }
            None => {
                self.u8(0);
                self.u8(0);
            }
        }
        self.u8(u8::from(decl.is_unsafe));
        self.u8(0);
        self.params(&decl.params);
        self.u32(decl.constructors.len() as u32);
        for &(ctor, ty, fields) in &decl.constructors {
            self.u32(ctor.raw());
            self.u32(ty.raw());
            self.u32(fields as u32);
        }
        self.u32(decl.recursors.len() as u32);
        for rec in &decl.recursors {
            self.recursor(rec);
        }
    }

    pub(crate) fn begin_inductive(&mut self, decl: &SimpleInductive, line: usize) {
        self.begin_const(
            DECL_INDUCTIVE,
            0,
            decl.name,
            &[],
            decl.ty,
            None,
            line,
            0,
        );
        self.inductive(decl);
    }

    pub(crate) fn begin_block(
        &mut self,
        types: &[(SimpleInductive, usize)],
        recs: &[SimpleRecursor],
        line: usize,
    ) {
        let (name, ty) = types
            .first()
            .map_or((Name::from_raw(0), ExprId::from_raw(1).unwrap()), |(d, _)| {
                (d.name, d.ty)
            });
        self.begin_const(DECL_BLOCK, 0, name, &[], ty, None, line, 0);
        self.u32(types.len() as u32);
        for (decl, nested) in types {
            self.inductive(decl);
            self.u32(*nested as u32);
        }
        self.u32(recs.len() as u32);
        for rec in recs {
            self.recursor(rec);
        }
    }

    /// Flush (`ok`) or drop the pending record.
    pub(crate) fn finish(&mut self, ok: bool) {
        if ok {
            if self.err.is_none()
                && let Err(err) = self.writer.write_all(&self.pending)
            {
                self.err = Some(err.to_string());
            }
            self.count += 1;
            self.bytes += self.pending.len() as u64;
        }
        self.pending.clear();
    }

    fn flush(&mut self) -> Result<()> {
        if let Some(err) = &self.err {
            return Err(invalid(format!("recording declarations: {err}")));
        }
        self.writer.flush().map_err(io_err)
    }
}

impl Drop for Recorder {
    fn drop(&mut self) {
        // The side file is consumed (and removed) by `write`; if conversion
        // failed before that, do not leave it behind.
        let _ = std::fs::remove_file(&self.path);
    }
}

// ---------------------------------------------------------------------------
// Writing

struct Header {
    format_v32: bool,
    decl_count: u64,
    orig_size: u64,
    counts: [u64; SECTIONS],
    sections: [(u64, u64); SECTIONS],
    /// First proof-only node index (0 = unpartitioned, version 1).
    persistent: u64,
}

impl Header {
    fn encode(&self) -> [u8; HEADER_LEN] {
        let mut out = [0u8; HEADER_LEN];
        out[..8].copy_from_slice(MAGIC);
        out[8..12].copy_from_slice(&VERSION.to_le_bytes());
        out[12] = u8::from(self.format_v32);
        out[13] = 1; // little-endian
        out[16..24].copy_from_slice(&self.decl_count.to_le_bytes());
        out[24..32].copy_from_slice(&self.orig_size.to_le_bytes());
        let mut at = 32;
        for count in self.counts {
            out[at..at + 8].copy_from_slice(&count.to_le_bytes());
            at += 8;
        }
        for (off, len) in self.sections {
            out[at..at + 8].copy_from_slice(&off.to_le_bytes());
            out[at + 8..at + 16].copy_from_slice(&len.to_le_bytes());
            at += 16;
        }
        out[at..at + 8].copy_from_slice(&self.persistent.to_le_bytes());
        out
    }

    fn decode(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < HEADER_LEN || &bytes[..8] != MAGIC {
            return Err(invalid("not an .lbin file"));
        }
        let u32_at = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
        let u64_at = |at: usize| u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());
        let version = u32_at(8);
        if version != 1 && version != VERSION {
            return Err(invalid("unsupported .lbin version"));
        }
        if bytes[13] != 1 || cfg!(target_endian = "big") {
            return Err(invalid("unsupported .lbin endianness"));
        }
        let mut counts = [0u64; SECTIONS];
        let mut at = 32;
        for count in &mut counts {
            *count = u64_at(at);
            at += 8;
        }
        let mut sections = [(0u64, 0u64); SECTIONS];
        for section in &mut sections {
            *section = (u64_at(at), u64_at(at + 8));
            at += 16;
        }
        Ok(Self {
            format_v32: bytes[12] != 0,
            decl_count: u64_at(16),
            orig_size: u64_at(24),
            counts,
            sections,
            persistent: if version >= 2 { u64_at(at) } else { 0 },
        })
    }
}

fn align_up(value: u64, align: u64) -> u64 {
    value.div_ceil(align) * align
}

/// A node's children under the partition remap.
fn remap_node(node: Node, remap: &CompactRemap) -> Node {
    let m = |id: ExprId| remap.map_id(id);
    match node {
        Node::App(a, b) => Node::App(m(a), m(b)),
        Node::Lam(a, b) => Node::Lam(m(a), m(b)),
        Node::Pi(a, b) => Node::Pi(m(a), m(b)),
        Node::Let(a, b, c) => Node::Let(m(a), m(b), m(c)),
        Node::Proj(name, idx, e) => Node::Proj(name, idx, m(e)),
        other => other,
    }
}

/// The partitioned word of old node `index`, plus its wide record when
/// the remapped node still does not pack. Wide payloads are assigned in
/// old-index order (`wide_next`), so the wide-collecting scan and the
/// node-writing scan agree without storing every word.
fn partitioned_word(
    arena: &Arena,
    index: usize,
    remap: &CompactRemap,
    wide_next: &mut usize,
) -> (u64, Option<(Node, u32)>) {
    const ID_MASK: u64 = (1 << 31) - 1;
    let id = ExprId::from_raw(index as u32 + 1).unwrap();
    let word = arena.word(id);
    if word >> 62 < 3 {
        let a = remap.map_raw(((word >> 31) & ID_MASK) as usize - 1);
        let b = remap.map_raw((word & ID_MASK) as usize - 1);
        return ((word & (3 << 62)) | (u64::from(a) << 31) | u64::from(b), None);
    }
    if is_wide(word) {
        let node = remap_node(arena.get(id), remap);
        return match pack(node) {
            Some(packed) => (packed, None),
            None => {
                let owner = remap.map_raw(index) - 1;
                let word = wide_word(*wide_next);
                *wide_next += 1;
                (word, Some((node, owner)))
            }
        };
    }
    (word, None)
}

/// Write `kernel`'s loaded tables, arena nodes and recorded declarations
/// to `out` as an `.lbin` file, partitioning the node table into
/// persistent/proof-only regions when the liveness classification
/// applies. Sections are written sequentially after a placeholder
/// header, which is patched once the declaration section (the recorded
/// side stream, copied or remapped last) has its final length.
pub(crate) fn write(
    kernel: &mut Kernel,
    mut recorder: Recorder,
    decl_count: usize,
    orig_size: u64,
    out: &Path,
) -> Result<()> {
    recorder.flush()?;
    let remap = kernel.lbin_partition();
    let names = crate::arena::name::snapshot_names();
    let str_lits = crate::arena::lit::snapshot_str_lits();
    let byte_arrays = crate::arena::lit::snapshot_byte_arrays();
    let big_nats = crate::arena::lit::snapshot_big_nats();
    let (level_nodes, level_lists) = crate::arena::level::snapshot_levels();
    let arena = kernel.arena();
    let old_count = arena.checkpoint();
    let node_count = remap
        .as_ref()
        .map_or(old_count, |remap| remap.p_aligned() + remap.q());

    // Wide (unpacked) nodes, by their payload index in the packed words.
    // Unpartitioned, payloads left behind by truncated temporaries become
    // dummy records so every referenced payload keeps its index;
    // partitioned, payloads are reassigned in old-index order to the
    // nodes that still do not pack after remapping.
    let mut wide: Vec<(Node, u32)> = Vec::new();
    if let Some(remap) = &remap {
        let mut wide_next = 0usize;
        for index in 0..old_count {
            if let (_, Some(record)) = partitioned_word(arena, index, remap, &mut wide_next) {
                wide.push(record);
            }
        }
        debug_assert_eq!(wide_next, wide.len());
    } else {
        let mut slots: Vec<Option<(Node, u32)>> = Vec::new();
        for index in 0..old_count {
            let id = ExprId::from_raw(index as u32 + 1).unwrap();
            let word = arena.word(id);
            if is_wide(word) {
                let payload = (word & ((1u64 << 58) - 1)) as usize;
                if payload >= slots.len() {
                    slots.resize_with(payload + 1, || None);
                }
                slots[payload] = Some((arena.get(id), index as u32));
            }
        }
        wide = slots
            .into_iter()
            .map(|entry| entry.unwrap_or((Node::ErasedProof, 0)))
            .collect();
    }

    let pool_len = |lens: &mut dyn Iterator<Item = usize>| -> u64 {
        lens.map(|len| len as u64).sum()
    };
    let string_section = |count: usize, pool: u64| (count as u64 + 1) * 4 + pool;
    let level_list_pool: u64 = level_lists.iter().map(|list| list.len() as u64).sum();
    let sizes: [u64; SECTIONS] = [
        string_section(names.len(), pool_len(&mut names.iter().map(|s| s.len()))),
        string_section(
            str_lits.len(),
            pool_len(&mut str_lits.iter().map(|s| s.len())),
        ),
        string_section(
            byte_arrays.len(),
            pool_len(&mut byte_arrays.iter().map(|b| b.len())),
        ),
        string_section(big_nats.len(), pool_len(&mut big_nats.iter().map(Vec::len))),
        level_nodes.len() as u64 * 12,
        (level_lists.len() as u64 + 1) * 4 + level_list_pool * 4,
        wide.len() as u64 * 32,
        // Pad to a whole arena chunk: temporaries interned during replay
        // append into the padding instead of overwriting later sections.
        node_count.div_ceil(crate::arena::interner::CHUNK_NODES) as u64
            * crate::arena::interner::CHUNK_NODES as u64
            * 8,
        recorder.bytes,
    ];
    let mut sections = [(0u64, 0u64); SECTIONS];
    let mut at = HEADER_LEN as u64;
    for (index, size) in sizes.iter().enumerate() {
        let align = if index == SEC_NODES { 4096 } else { 8 };
        at = align_up(at, align);
        sections[index] = (at, *size);
        at += size;
    }
    let header = Header {
        format_v32: kernel.is_format_v32(),
        decl_count: decl_count as u64,
        orig_size,
        counts: [
            names.len() as u64,
            str_lits.len() as u64,
            byte_arrays.len() as u64,
            big_nats.len() as u64,
            level_nodes.len() as u64,
            level_lists.len() as u64,
            wide.len() as u64,
            node_count as u64,
            recorder.count,
        ],
        sections,
        persistent: remap.as_ref().map_or(0, |remap| remap.p_aligned() as u64),
    };

    let file = File::create(out).map_err(io_err)?;
    let mut writer = BufWriter::with_capacity(1 << 20, file);
    let mut written = 0u64;
    let pad_to = |writer: &mut BufWriter<File>, written: &mut u64, target: u64| -> Result<()> {
        if *written < target {
            writer
                .write_all(&vec![0u8; (target - *written) as usize])
                .map_err(io_err)?;
            *written = target;
        }
        Ok(())
    };
    writer.write_all(&header.encode()).map_err(io_err)?;
    written += HEADER_LEN as u64;

    // String/byte pool sections: u32 offsets, then the pool.
    let write_pool = |writer: &mut BufWriter<File>,
                          written: &mut u64,
                          section: usize,
                          items: &mut dyn Iterator<Item = &[u8]>|
     -> Result<()> {
        pad_to(writer, written, sections[section].0)?;
        let items: Vec<&[u8]> = items.collect();
        let mut offset = 0u32;
        let mut offsets = Vec::with_capacity((items.len() + 1) * 4);
        for item in &items {
            offsets.extend_from_slice(&offset.to_le_bytes());
            offset += item.len() as u32;
        }
        offsets.extend_from_slice(&offset.to_le_bytes());
        writer.write_all(&offsets).map_err(io_err)?;
        *written += offsets.len() as u64;
        for item in items {
            writer.write_all(item).map_err(io_err)?;
            *written += item.len() as u64;
        }
        Ok(())
    };
    write_pool(
        &mut writer,
        &mut written,
        SEC_NAMES,
        &mut names.iter().map(|s| s.as_bytes()),
    )?;
    write_pool(
        &mut writer,
        &mut written,
        SEC_STR_LITS,
        &mut str_lits.iter().map(|s| s.as_bytes()),
    )?;
    write_pool(
        &mut writer,
        &mut written,
        SEC_BYTE_ARRAYS,
        &mut byte_arrays.iter().copied(),
    )?;
    write_pool(
        &mut writer,
        &mut written,
        SEC_BIG_NATS,
        &mut big_nats.iter().map(Vec::as_slice),
    )?;

    pad_to(&mut writer, &mut written, sections[SEC_LEVEL_NODES].0)?;
    {
        let mut buf = Vec::with_capacity(level_nodes.len() * 12);
        for node in &level_nodes {
            let (tag, a, b): (u32, u32, u32) = match *node {
                LevelNode::Zero => (0, 0, 0),
                LevelNode::Succ(a) => (1, a.raw(), 0),
                LevelNode::Max(a, b) => (2, a.raw(), b.raw()),
                LevelNode::Imax(a, b) => (3, a.raw(), b.raw()),
                LevelNode::Param(name) => (4, name.raw(), 0),
            };
            buf.extend_from_slice(&tag.to_le_bytes());
            buf.extend_from_slice(&a.to_le_bytes());
            buf.extend_from_slice(&b.to_le_bytes());
        }
        writer.write_all(&buf).map_err(io_err)?;
        written += buf.len() as u64;
    }

    pad_to(&mut writer, &mut written, sections[SEC_LEVEL_LISTS].0)?;
    {
        let mut buf = Vec::with_capacity(sections[SEC_LEVEL_LISTS].1 as usize);
        let mut offset = 0u32;
        for list in &level_lists {
            buf.extend_from_slice(&offset.to_le_bytes());
            offset += list.len() as u32;
        }
        buf.extend_from_slice(&offset.to_le_bytes());
        for list in &level_lists {
            for univ in *list {
                buf.extend_from_slice(&univ.raw().to_le_bytes());
            }
        }
        writer.write_all(&buf).map_err(io_err)?;
        written += buf.len() as u64;
    }

    pad_to(&mut writer, &mut written, sections[SEC_WIDE].0)?;
    {
        let mut buf = Vec::with_capacity(wide.len() * 32);
        for entry in &wide {
            let (node, owner) = *entry;
            let (tag, x, y, z): (u32, u64, u64, u64) = match node {
                Node::Bvar(i) => (0, i as u64, 0, 0),
                Node::Local(i) => (1, i as u64, 0, 0),
                Node::ErasedProof => (2, 0, 0, 0),
                Node::Nat(n) => (3, n.raw(), 0, 0),
                Node::String(s) => (4, u64::from(s.raw()), 0, 0),
                Node::ByteArray(b) => (5, u64::from(b.raw()), 0, 0),
                Node::Sort(u) => (6, u64::from(u.raw()), 0, 0),
                Node::Const(name, levels) => {
                    (7, u64::from(name.raw()), u64::from(levels.raw()), 0)
                }
                Node::App(a, b) => (8, u64::from(a.raw()), u64::from(b.raw()), 0),
                Node::Lam(a, b) => (9, u64::from(a.raw()), u64::from(b.raw()), 0),
                Node::Pi(a, b) => (10, u64::from(a.raw()), u64::from(b.raw()), 0),
                Node::Let(a, b, c) => (
                    11,
                    u64::from(a.raw()),
                    u64::from(b.raw()),
                    u64::from(c.raw()),
                ),
                Node::Proj(name, idx, e) => (
                    12,
                    u64::from(name.raw()),
                    u64::from(idx),
                    u64::from(e.raw()),
                ),
            };
            buf.extend_from_slice(&tag.to_le_bytes());
            buf.extend_from_slice(&owner.to_le_bytes());
            buf.extend_from_slice(&x.to_le_bytes());
            buf.extend_from_slice(&y.to_le_bytes());
            buf.extend_from_slice(&z.to_le_bytes());
        }
        writer.write_all(&buf).map_err(io_err)?;
        written += buf.len() as u64;
    }

    pad_to(&mut writer, &mut written, sections[SEC_NODES].0)?;
    if let Some(remap) = &remap {
        // Partitioned: one scan in old order feeds two buffered streams
        // at their file offsets (persistent, then alignment padding of
        // inert leaves, then proof-only), evicting the source arena
        // behind the scan so conversion does not re-pin it.
        use std::os::unix::fs::FileExt;
        writer.flush().map_err(io_err)?;
        let file = writer.get_ref();
        let node_off = sections[SEC_NODES].0;
        let mut streams = [
            (Vec::with_capacity(1 << 20), node_off),
            (
                Vec::with_capacity(1 << 20),
                node_off + remap.p_aligned() as u64 * 8,
            ),
        ];
        let flush_stream = |stream: &mut (Vec<u8>, u64)| -> Result<()> {
            if !stream.0.is_empty() {
                file.write_all_at(&stream.0, stream.1).map_err(io_err)?;
                stream.1 += stream.0.len() as u64;
                stream.0.clear();
            }
            Ok(())
        };
        let mut wide_next = 0usize;
        let mut evicted_to = 0usize;
        for index in 0..old_count {
            let (word, _) = partitioned_word(arena, index, remap, &mut wide_next);
            let stream = &mut streams[usize::from(!remap.is_persistent(index))];
            stream.0.extend_from_slice(&word.to_le_bytes());
            if stream.0.len() >= 1 << 20 {
                flush_stream(stream)?;
            }
            if index >= evicted_to + (1 << 20) {
                arena.evict_nodes_range(evicted_to, index - (1 << 18));
                evicted_to = index - (1 << 18);
            }
        }
        // Alignment padding between the regions: inert leaves, as
        // compaction pads its RAM region.
        let pad_word = pack(Node::ErasedProof).unwrap().to_le_bytes();
        for _ in remap.p()..remap.p_aligned() {
            streams[0].0.extend_from_slice(&pad_word);
            if streams[0].0.len() >= 1 << 20 {
                flush_stream(&mut streams[0])?;
            }
        }
        flush_stream(&mut streams[0])?;
        flush_stream(&mut streams[1])?;
        debug_assert_eq!(streams[0].1, node_off + remap.p_aligned() as u64 * 8);
        debug_assert_eq!(streams[1].1, node_off + node_count as u64 * 8);
        written = node_off + node_count as u64 * 8;
        writer
            .seek(SeekFrom::Start(written))
            .map_err(io_err)?;
    } else {
        let mut buf = Vec::with_capacity(1 << 20);
        for index in 0..node_count {
            let id = ExprId::from_raw(index as u32 + 1).unwrap();
            buf.extend_from_slice(&arena.word(id).to_le_bytes());
            if buf.len() >= 1 << 20 {
                writer.write_all(&buf).map_err(io_err)?;
                written += buf.len() as u64;
                buf.clear();
            }
        }
        writer.write_all(&buf).map_err(io_err)?;
        written += buf.len() as u64;
    }

    if written < sections[SEC_DECLS].0 {
        // Skip the node-section padding as a sparse hole.
        writer.flush().map_err(io_err)?;
        writer
            .seek(SeekFrom::Start(sections[SEC_DECLS].0))
            .map_err(io_err)?;
        written = sections[SEC_DECLS].0;
    }
    {
        let mut decls = File::open(&recorder.path).map_err(io_err)?;
        if let Some(remap) = &remap {
            // Rewrite every expression reference in the recorded stream
            // under the partition remap (same byte length: fixed widths).
            let mut bytes = Vec::with_capacity(recorder.bytes as usize);
            std::io::Read::read_to_end(&mut decls, &mut bytes).map_err(io_err)?;
            if bytes.len() as u64 != recorder.bytes {
                return Err(invalid("declaration stream changed while converting"));
            }
            let remapped = remap_decl_stream(&bytes, recorder.count, remap)?;
            debug_assert_eq!(remapped.len(), bytes.len());
            writer.write_all(&remapped).map_err(io_err)?;
            written += remapped.len() as u64;
        } else {
            let copied = std::io::copy(&mut decls, &mut writer).map_err(io_err)?;
            if copied != recorder.bytes {
                return Err(invalid("declaration stream changed while converting"));
            }
            written += copied;
        }
    }
    debug_assert_eq!(written, at);
    writer.flush().map_err(io_err)?;
    // Patch the header in place (it was already final, but keep the write
    // order honest if section sizes ever become data-dependent).
    let mut file = writer.into_inner().map_err(|err| io_err(err.into_error()))?;
    file.seek(SeekFrom::Start(0)).map_err(io_err)?;
    file.write_all(&header.encode()).map_err(io_err)?;
    file.flush().map_err(io_err)?;
    Ok(())
}

/// Rewrite the recorded declaration stream under the partition remap.
/// Mirrors the `Recorder` encoding field by field: only expression
/// references change, so the output has the same length. Keep in sync
/// with `Recorder::begin_const`/`inductive`/`recursor` and the reader's
/// `Limits::inductive`/`recursor`.
fn remap_decl_stream(bytes: &[u8], records: u64, remap: &CompactRemap) -> Result<Vec<u8>> {
    struct Rewrite<'a> {
        cursor: Cursor<'a>,
        out: Vec<u8>,
        remap: &'a CompactRemap,
    }
    impl Rewrite<'_> {
        fn copy(&mut self, len: usize) -> Result<()> {
            let slice = self.cursor.take(len)?;
            self.out.extend_from_slice(slice);
            Ok(())
        }
        fn u8(&mut self) -> Result<u8> {
            let value = self.cursor.u8()?;
            self.out.push(value);
            Ok(value)
        }
        fn u16(&mut self) -> Result<u16> {
            let value = self.cursor.u16()?;
            self.out.extend_from_slice(&value.to_le_bytes());
            Ok(value)
        }
        fn u32(&mut self) -> Result<u32> {
            let value = self.cursor.u32()?;
            self.out.extend_from_slice(&value.to_le_bytes());
            Ok(value)
        }
        /// An expression reference: 0 stays 0 (absent), else remapped.
        fn expr(&mut self) -> Result<()> {
            let raw = self.cursor.u32()?;
            let mapped = if raw == 0 {
                0
            } else if (raw as usize) <= self.remap.n() {
                self.remap.map_raw(raw as usize - 1)
            } else {
                return Err(invalid("recorded declaration expression out of range"));
            };
            self.out.extend_from_slice(&mapped.to_le_bytes());
            Ok(())
        }
        fn params(&mut self) -> Result<()> {
            let len = self.u16()?;
            self.copy(len as usize * 4)
        }
        fn recursor(&mut self) -> Result<()> {
            self.u32()?; // name
            self.expr()?; // type
            self.u8()?; // k
            self.copy(4)?; // num_minors
            self.params()?;
            for _ in 0..self.u32()? {
                self.u32()?; // constructor
                self.expr()?; // rule right-hand side
                self.u32()?; // fields
            }
            Ok(())
        }
        fn inductive(&mut self) -> Result<()> {
            self.u32()?; // name
            self.expr()?; // type
            self.copy(8)?; // num_params, num_indices
            self.copy(4)?; // flags, is_unsafe, padding
            self.params()?;
            for _ in 0..self.u32()? {
                self.u32()?; // constructor
                self.expr()?; // constructor type
                self.u32()?; // fields
            }
            for _ in 0..self.u32()? {
                self.recursor()?;
            }
            Ok(())
        }
        fn record(&mut self) -> Result<()> {
            let kind = self.u8()?;
            self.u8()?; // flags
            let params_len = self.u16()?;
            self.u32()?; // name
            self.expr()?; // type
            self.expr()?; // value
            self.copy(4)?; // line
            self.copy(8)?; // aux
            self.copy(params_len as usize * 4)?;
            match kind {
                DECL_INDUCTIVE => self.inductive(),
                DECL_BLOCK => {
                    for _ in 0..self.u32()? {
                        self.inductive()?;
                        self.u32()?; // nested count
                    }
                    for _ in 0..self.u32()? {
                        self.recursor()?;
                    }
                    Ok(())
                }
                DECL_CONST | DECL_UNTRUSTED | DECL_THM | DECL_DEF | DECL_HEIGHT | DECL_QUOT => {
                    Ok(())
                }
                _ => Err(invalid("recorded declaration kind out of range")),
            }
        }
    }
    let mut rewrite = Rewrite {
        cursor: Cursor { bytes, at: 0 },
        out: Vec::with_capacity(bytes.len()),
        remap,
    };
    for _ in 0..records {
        rewrite.record()?;
    }
    if rewrite.cursor.at != bytes.len() {
        return Err(invalid("recorded declaration stream has trailing bytes"));
    }
    Ok(rewrite.out)
}

// ---------------------------------------------------------------------------
// Reading

struct Cursor<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, len: usize) -> Result<&'a [u8]> {
        let end = self
            .at
            .checked_add(len)
            .filter(|&end| end <= self.bytes.len())
            .ok_or_else(|| invalid("truncated .lbin declaration stream"))?;
        let slice = &self.bytes[self.at..end];
        self.at = end;
        Ok(slice)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn i32(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
}

/// Bounds the reader validates declaration/table references against.
#[derive(Clone, Copy)]
struct Limits {
    names: u64,
    level_nodes: u64,
    level_lists: u64,
    big_nats: u64,
    str_lits: u64,
    byte_arrays: u64,
    nodes: u64,
    wide: u64,
}

impl Limits {
    fn name(&self, raw: u32) -> Result<Name> {
        if u64::from(raw) < self.names {
            Ok(Name::from_raw(raw))
        } else {
            Err(invalid(".lbin name index out of range"))
        }
    }
    fn expr(&self, raw: u32) -> Result<ExprId> {
        if raw >= 1 && u64::from(raw) <= self.nodes {
            Ok(ExprId::from_raw(raw).unwrap())
        } else {
            Err(invalid(".lbin expression index out of range"))
        }
    }
    fn params(&self, cursor: &mut Cursor) -> Result<Vec<Name>> {
        let len = cursor.u16()? as usize;
        let mut params = Vec::with_capacity(len);
        for _ in 0..len {
            params.push(self.name(cursor.u32()?)?);
        }
        Ok(params)
    }
    fn recursor(&self, cursor: &mut Cursor) -> Result<SimpleRecursor> {
        let name = self.name(cursor.u32()?)?;
        let ty = self.expr(cursor.u32()?)?;
        let k = cursor.u8()? != 0;
        let num_minors = match cursor.i32()? {
            -1 => None,
            n if n >= 0 => Some(n as usize),
            _ => return Err(invalid(".lbin recursor minor count out of range")),
        };
        let params = self.params(cursor)?;
        let rules_len = cursor.u32()? as usize;
        let mut rules = Vec::with_capacity(rules_len.min(1 << 20));
        for _ in 0..rules_len {
            rules.push((
                self.name(cursor.u32()?)?,
                self.expr(cursor.u32()?)?,
                cursor.u32()? as usize,
            ));
        }
        Ok(SimpleRecursor {
            name,
            params,
            ty,
            k,
            num_minors,
            rules,
        })
    }
    fn inductive(&self, cursor: &mut Cursor) -> Result<SimpleInductive> {
        let name = self.name(cursor.u32()?)?;
        let ty = self.expr(cursor.u32()?)?;
        let num_params = cursor.u32()? as usize;
        let num_indices = cursor.u32()? as usize;
        let has_flags = cursor.u8()?;
        let flag_bits = cursor.u8()?;
        let flags = match has_flags {
            0 => None,
            1 => Some(InductiveFlags {
                is_impredicative: flag_bits & 1 != 0,
                is_k: flag_bits & 2 != 0,
                has_projections: flag_bits & 4 != 0,
                has_eta: flag_bits & 8 != 0,
                has_large_elim: flag_bits & 16 != 0,
            }),
            _ => return Err(invalid(".lbin inductive flags out of range")),
        };
        let is_unsafe = cursor.u8()? != 0;
        let _ = cursor.u8()?;
        let params = self.params(cursor)?;
        let ctors_len = cursor.u32()? as usize;
        let mut constructors = Vec::with_capacity(ctors_len.min(1 << 20));
        for _ in 0..ctors_len {
            constructors.push((
                self.name(cursor.u32()?)?,
                self.expr(cursor.u32()?)?,
                cursor.u32()? as usize,
            ));
        }
        let recs_len = cursor.u32()? as usize;
        let mut recursors = Vec::with_capacity(recs_len.min(1 << 20));
        for _ in 0..recs_len {
            recursors.push(self.recursor(cursor)?);
        }
        Ok(SimpleInductive {
            name,
            params,
            ty,
            num_params,
            num_indices,
            constructors,
            recursors,
            flags,
            is_unsafe,
        })
    }
}

fn section<'a>(bytes: &'a [u8], header: &Header, index: usize) -> Result<&'a [u8]> {
    let (off, len) = header.sections[index];
    let end = off
        .checked_add(len)
        .filter(|&end| end <= bytes.len() as u64)
        .ok_or_else(|| invalid(".lbin section out of range"))?;
    Ok(&bytes[off as usize..end as usize])
}

/// A pool section's items, validating offsets (and UTF-8 when `text`).
fn pool_items<'a>(bytes: &'a [u8], count: u64, text: bool) -> Result<Vec<&'a [u8]>> {
    let count = usize::try_from(count).map_err(|_| invalid(".lbin table too large"))?;
    let offsets_len = (count + 1)
        .checked_mul(4)
        .filter(|&len| len <= bytes.len())
        .ok_or_else(|| invalid(".lbin pool section too small"))?;
    let offset = |i: usize| {
        u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap()) as usize
    };
    let pool = &bytes[offsets_len..];
    let mut items = Vec::with_capacity(count);
    let mut prev = 0usize;
    for i in 0..count {
        let (start, end) = (offset(i), offset(i + 1));
        if start != prev || end < start || end > pool.len() {
            return Err(invalid(".lbin pool offsets out of order"));
        }
        let item = &pool[start..end];
        if text && std::str::from_utf8(item).is_err() {
            return Err(invalid(".lbin pool item is not UTF-8"));
        }
        items.push(item);
        prev = end;
    }
    if prev != pool.len() {
        return Err(invalid(".lbin pool has trailing bytes"));
    }
    Ok(items)
}

/// Validate every packed node word's references, evicting each chunk of
/// the proof-only region behind the scan so validation does not pin the
/// whole table in RSS. Persistent pages stay resident: checking reads
/// them throughout, and the scan just faulted them in sequentially.
#[cfg(target_os = "linux")]
fn validate_nodes(
    base: *mut u8,
    node_off: usize,
    words: &[u8],
    persistent: usize,
    limits: &Limits,
) -> Result<()> {
    const CHUNK_WORDS: usize = 1 << 21; // 16 MiB
    let total = words.len() / 8;
    let mut start = 0usize;
    while start < total {
        let end = (start + CHUNK_WORDS).min(total);
        for i in start..end {
            let word = u64::from_le_bytes(words[i * 8..i * 8 + 8].try_into().unwrap());
            validate_word(word, limits)?;
        }
        let evict_from = start.max(persistent);
        if end > evict_from {
            // SAFETY: the range lies inside the node section of the
            // mapping, whose bytes are unchanged (replay temporaries
            // copy-on-write after validation), so dropped pages
            // re-fault from the file.
            unsafe {
                libc::madvise(
                    base.add(node_off + evict_from * 8).cast(),
                    (end - evict_from) * 8,
                    libc::MADV_DONTNEED,
                );
            }
        }
        start = end;
    }
    Ok(())
}

fn validate_word(word: u64, limits: &Limits) -> Result<()> {
    const ID_MASK: u64 = (1 << 31) - 1;
    const PAYLOAD: u64 = (1 << 58) - 1;
    match word >> 62 {
        0..=2 => {
            let a = (word >> 31) & ID_MASK;
            let b = word & ID_MASK;
            if a == 0 || b == 0 || a > limits.nodes || b > limits.nodes {
                return Err(invalid(".lbin node child out of range"));
            }
        }
        _ => {
            let payload = word & PAYLOAD;
            match (word >> 58) & 15 {
                0 | 1 | 2 => {} // bvar / local / erased
                3 => {} // nat: packed payloads are inline values
                4 if payload >= limits.str_lits => {
                    return Err(invalid(".lbin string literal out of range"));
                }
                8 if payload >= limits.byte_arrays => {
                    return Err(invalid(".lbin byte array literal out of range"));
                }
                5 if payload & !(1u64 << 31) >= limits.level_nodes => {
                    return Err(invalid(".lbin sort level out of range"));
                }
                6 => {
                    let name = payload >> 32;
                    let levels = (payload as u32) & ((1 << 28) - 1);
                    if name >= limits.names || u64::from(levels) >= limits.level_lists {
                        return Err(invalid(".lbin constant out of range"));
                    }
                }
                7 if payload >= limits.wide => {
                    return Err(invalid(".lbin wide node out of range"));
                }
                4 | 5 | 7 | 8 => {}
                _ => return Err(invalid(".lbin node kind out of range")),
            }
        }
    }
    Ok(())
}

fn decode_wide(bytes: &[u8], limits: &Limits) -> Result<Box<WideStore>> {
    let wide = Box::new(WideStore::default());
    for (index, record) in bytes.chunks_exact(32).enumerate() {
        let u32_at = |at: usize| u32::from_le_bytes(record[at..at + 4].try_into().unwrap());
        let u64_at = |at: usize| u64::from_le_bytes(record[at..at + 8].try_into().unwrap());
        let (tag, owner) = (u32_at(0), u32_at(4));
        let (x, y, z) = (u64_at(8), u64_at(16), u64_at(24));
        if u64::from(owner) > limits.nodes {
            return Err(invalid(".lbin wide owner out of range"));
        }
        let expr = |raw: u64| -> Result<ExprId> {
            limits.expr(u32::try_from(raw).map_err(|_| invalid(".lbin wide child out of range"))?)
        };
        let node = match tag {
            0 => Node::Bvar(x as usize),
            1 => Node::Local(x as usize),
            2 => Node::ErasedProof,
            3 => {
                if x & (1u64 << 63) != 0 && (x & !(1u64 << 63)) >= limits.big_nats {
                    return Err(invalid(".lbin wide nat literal out of range"));
                }
                Node::Nat(NatLit::from_raw(x))
            }
            4 => {
                if x >= limits.str_lits {
                    return Err(invalid(".lbin wide string literal out of range"));
                }
                Node::String(StrLit::from_raw(x as u32))
            }
            5 => {
                if x >= limits.byte_arrays {
                    return Err(invalid(".lbin wide byte array literal out of range"));
                }
                Node::ByteArray(ByteArrayLit::from_raw(x as u32))
            }
            6 => {
                if x & !(1u64 << 31) >= limits.level_nodes {
                    return Err(invalid(".lbin wide sort level out of range"));
                }
                Node::Sort(Univ::from_raw(x as u32))
            }
            7 => {
                if x >= limits.names || u64::from((y as u32) & ((1 << 28) - 1)) >= limits.level_lists
                {
                    return Err(invalid(".lbin wide constant out of range"));
                }
                Node::Const(Name::from_raw(x as u32), Levels::from_raw(y as u32))
            }
            8 => Node::App(expr(x)?, expr(y)?),
            9 => Node::Lam(expr(x)?, expr(y)?),
            10 => Node::Pi(expr(x)?, expr(y)?),
            11 => Node::Let(expr(x)?, expr(y)?, expr(z)?),
            12 => Node::Proj(
                limits.name(
                    u32::try_from(x).map_err(|_| invalid(".lbin wide name out of range"))?,
                )?,
                u32::try_from(y).map_err(|_| invalid(".lbin wide projection out of range"))?,
                expr(z)?,
            ),
            _ => return Err(invalid(".lbin wide node kind out of range")),
        };
        let word = wide.push(node, owner as usize);
        debug_assert_eq!(word & ((1u64 << 58) - 1), index as u64);
    }
    Ok(wide)
}

/// What a loaded `.lbin` reports back to the scheduler.
pub(crate) struct Loaded {
    pub count: usize,
    pub orig_size: u64,
}

/// Mmap `file`, install its tables and node arena into `kernel`, and
/// replay its declarations (deferred, as the NDJSON loader registers
/// them). The caller checks the kernel's tasks.
#[cfg(target_os = "linux")]
pub(crate) fn load(file: &File, file_len: u64, kernel: &mut Kernel) -> Result<Loaded> {
    use std::os::fd::AsRawFd;
    let len = usize::try_from(file_len).map_err(|_| invalid(".lbin file too large"))?;
    if len < HEADER_LEN {
        return Err(invalid("not an .lbin file"));
    }
    // SAFETY: a private read/write mapping of the whole file; writes
    // copy-on-write and never reach the file. Ownership passes to the
    // arena slab on success; every error path before that unmaps.
    let base = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            len,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE,
            file.as_raw_fd(),
            0,
        )
    };
    if base.is_null() || base == libc::MAP_FAILED {
        return Err(io_err(std::io::Error::last_os_error()));
    }
    let base = base.cast::<u8>();
    let result = load_mapped(base, len, kernel);
    if result.is_err() && !kernel.arena_is_external() {
        // SAFETY: the arena did not take ownership of the mapping.
        unsafe {
            libc::munmap(base.cast(), len);
        }
    }
    result
}

#[cfg(target_os = "linux")]
fn load_mapped(base: *mut u8, len: usize, kernel: &mut Kernel) -> Result<Loaded> {
    // SAFETY: `base..base+len` is the mapping made by `load`.
    let bytes = unsafe { std::slice::from_raw_parts(base, len) };
    let header = Header::decode(bytes)?;
    let limits = Limits {
        names: header.counts[SEC_NAMES],
        str_lits: header.counts[SEC_STR_LITS],
        byte_arrays: header.counts[SEC_BYTE_ARRAYS],
        big_nats: header.counts[SEC_BIG_NATS],
        level_nodes: header.counts[SEC_LEVEL_NODES],
        level_lists: header.counts[SEC_LEVEL_LISTS],
        wide: header.counts[SEC_WIDE],
        nodes: header.counts[SEC_NODES],
    };
    // Fixed-size sections must match their counts.
    for (index, record) in [(SEC_LEVEL_NODES, 12u64), (SEC_WIDE, 32)] {
        if header.sections[index].1 != header.counts[index] * record {
            return Err(invalid(".lbin section size does not match its count"));
        }
    }
    let node_section_len = (limits.nodes as usize)
        .div_ceil(crate::arena::interner::CHUNK_NODES) as u64
        * crate::arena::interner::CHUNK_NODES as u64
        * 8;
    if header.sections[SEC_NODES].1 != node_section_len {
        return Err(invalid(".lbin node section size does not match its count"));
    }
    let (node_off, _) = header.sections[SEC_NODES];
    if node_off % 4096 != 0 {
        return Err(invalid(".lbin node section is not page aligned"));
    }
    // The persistent/proof boundary is a metadata page (1024 nodes), so
    // node and metadata eviction ranges both start on page boundaries.
    if header.persistent % 1024 != 0 || header.persistent >= limits.nodes.max(1) {
        return Err(invalid(".lbin persistent boundary out of range"));
    }
    let persistent = header.persistent as usize;

    let names = pool_items(section(bytes, &header, SEC_NAMES)?, limits.names, true)?;
    let str_lits = pool_items(
        section(bytes, &header, SEC_STR_LITS)?,
        limits.str_lits,
        true,
    )?;
    let byte_arrays = pool_items(
        section(bytes, &header, SEC_BYTE_ARRAYS)?,
        limits.byte_arrays,
        false,
    )?;
    let big_nats = pool_items(
        section(bytes, &header, SEC_BIG_NATS)?,
        limits.big_nats,
        false,
    )?;

    let level_node_bytes = section(bytes, &header, SEC_LEVEL_NODES)?;
    let mut level_nodes = Vec::with_capacity(limits.level_nodes as usize);
    for record in level_node_bytes.chunks_exact(12) {
        let u32_at = |at: usize| u32::from_le_bytes(record[at..at + 4].try_into().unwrap());
        let (tag, a, b) = (u32_at(0), u32_at(4), u32_at(8));
        let univ = |raw: u32| -> Result<Univ> {
            if u64::from(raw & !(1u32 << 31)) < limits.level_nodes {
                Ok(Univ::from_raw(raw))
            } else {
                Err(invalid(".lbin level operand out of range"))
            }
        };
        level_nodes.push(match tag {
            0 => LevelNode::Zero,
            1 => LevelNode::Succ(univ(a)?),
            2 => LevelNode::Max(univ(a)?, univ(b)?),
            3 => LevelNode::Imax(univ(a)?, univ(b)?),
            4 => LevelNode::Param(limits.name(a)?),
            _ => return Err(invalid(".lbin level kind out of range")),
        });
    }
    if level_nodes.first() != Some(&LevelNode::Zero)
        || (limits.level_nodes > 1
            && level_nodes.get(1) != Some(&LevelNode::Succ(Univ::ZERO)))
    {
        return Err(invalid(".lbin level table does not start with zero/one"));
    }
    let level_lists =
        decode_level_lists(section(bytes, &header, SEC_LEVEL_LISTS)?, &limits)?;

    let wide = decode_wide(section(bytes, &header, SEC_WIDE)?, &limits)?;
    validate_nodes(
        base,
        node_off as usize,
        &section(bytes, &header, SEC_NODES)?[..limits.nodes as usize * 8],
        persistent,
        &limits,
    )?;
    // Checking reads proof nodes sparsely; fault-around would pull in
    // neighbouring proof pages that may never be read (the compacted
    // NDJSON arena advises its proof region the same way). The dense
    // persistent region keeps fault-around: its pages are read
    // throughout checking and stay resident. The advice also splits
    // the VMA at the boundary, so a persistent read cannot fault
    // proof pages in around it.
    // SAFETY: the range is the proof region of the node section.
    unsafe {
        libc::madvise(
            base.add(node_off as usize + persistent * 8).cast(),
            header.sections[SEC_NODES].1 as usize - persistent * 8,
            libc::MADV_RANDOM,
        );
    }

    // Install tables under their recorded IDs.
    let name_strs: Vec<&str> = names
        .iter()
        .map(|item| std::str::from_utf8(item).unwrap())
        .collect();
    crate::arena::name::install_names_exact(&name_strs);
    let str_lit_strs: Vec<&str> = str_lits
        .iter()
        .map(|item| std::str::from_utf8(item).unwrap())
        .collect();
    let big_nat_bytes: Vec<Vec<u8>> = big_nats.iter().map(|item| item.to_vec()).collect();
    crate::arena::lit::install_lits_exact(&big_nat_bytes, &str_lit_strs, &byte_arrays);
    let level_list_slices: Vec<&[Univ]> =
        level_lists.iter().map(Vec::as_slice).collect();
    if !crate::arena::level::install_levels_exact(&level_nodes, &level_list_slices) {
        return Err(invalid(".lbin level tables do not intern in order"));
    }

    // The node table itself: no copy, the arena reads the mapping.
    // SAFETY: the node section was just validated inside the mapping,
    // whose ownership passes to the arena.
    let arena = unsafe {
        Arena::from_external(
            base,
            len,
            node_off as usize,
            limits.nodes as usize,
            persistent,
            wide,
        )
    };
    kernel.set_arena(arena);
    kernel.set_format_v32(header.format_v32);
    kernel.defer_checks();
    kernel.reserve_decls((header.decl_count as usize).min(1 << 21));

    replay(
        section(bytes, &header, SEC_DECLS)?,
        header.counts[SEC_DECLS],
        &limits,
        kernel,
    )?;
    // Everything outside the node section has been copied into heap tables
    // or replayed by now; drop those pages so they do not stay resident
    // through checking. Both ranges are page-aligned: the node section
    // starts on a page boundary and its length is a whole number of
    // arena chunks. (The pages re-fault from the file if ever read again;
    // nothing writes them.)
    // SAFETY: the ranges lie inside the mapping, outside the node section
    // whose tail padding holds registration temporaries. The proof
    // region inside the section is dropped too: replay may have faulted
    // some of it in, and checking streams it back window by window.
    // (Registration temporaries live past the node count, in the chunk
    // padding, and are not touched.)
    unsafe {
        libc::madvise(base.cast(), node_off as usize, libc::MADV_DONTNEED);
        if persistent > 0 {
            // Whole pages only: `madvise` rounds the length up, and the
            // page past the node count holds registration temporaries
            // copy-on-written into the chunk padding, which
            // `MADV_DONTNEED` would revert to the file's zero hole.
            let proof_bytes = (limits.nodes as usize * 8 & !4095) - persistent * 8;
            if proof_bytes > 0 {
                libc::madvise(
                    base.add(node_off as usize + persistent * 8).cast(),
                    proof_bytes,
                    libc::MADV_DONTNEED,
                );
            }
        }
        let after_nodes = node_off as usize + header.sections[SEC_NODES].1 as usize;
        if after_nodes < len {
            libc::madvise(
                base.add(after_nodes).cast(),
                len - after_nodes,
                libc::MADV_DONTNEED,
            );
        }
    }
    Ok(Loaded {
        count: header.decl_count as usize,
        orig_size: header.orig_size,
    })
}

fn decode_level_lists(bytes: &[u8], limits: &Limits) -> Result<Vec<Vec<Univ>>> {
    let count = limits.level_lists as usize;
    let offsets_len = (count + 1) * 4;
    if offsets_len > bytes.len() {
        return Err(invalid(".lbin level list section too small"));
    }
    let offset = |i: usize| {
        u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap()) as usize
    };
    let pool = &bytes[offsets_len..];
    if pool.len() % 4 != 0 || offset(count) * 4 != pool.len() {
        return Err(invalid(".lbin level list pool size mismatch"));
    }
    let mut lists = Vec::with_capacity(count);
    let mut prev = 0usize;
    for i in 0..count {
        let (start, end) = (offset(i), offset(i + 1));
        if start != prev || end < start {
            return Err(invalid(".lbin level list offsets out of order"));
        }
        let mut list = Vec::with_capacity(end - start);
        for j in start..end {
            let raw = u32::from_le_bytes(pool[j * 4..j * 4 + 4].try_into().unwrap());
            if u64::from(raw & !(1u32 << 31)) >= limits.level_nodes {
                return Err(invalid(".lbin level list entry out of range"));
            }
            list.push(Univ::from_raw(raw));
        }
        lists.push(list);
        prev = end;
    }
    if lists.first().is_some_and(|list| !list.is_empty()) {
        return Err(invalid(".lbin level list table does not start empty"));
    }
    Ok(lists)
}

/// Replay the recorded declaration stream through the kernel's
/// registration entry points, in order.
fn replay(bytes: &[u8], records: u64, limits: &Limits, kernel: &mut Kernel) -> Result<()> {
    let mut cursor = Cursor { bytes, at: 0 };
    for record in 0..records {
        let at = cursor.at;
        let parsed = replay_one(&mut cursor, limits, kernel);
        if let Err(err) = parsed {
            return Err(err.with_prefix(&format!(".lbin declaration record {record} at {at}: ")));
        }
    }
    if cursor.at != bytes.len() {
        return Err(invalid(".lbin declaration stream has trailing bytes"));
    }
    Ok(())
}

fn replay_one(cursor: &mut Cursor, limits: &Limits, kernel: &mut Kernel) -> Result<()> {
    {
        let kind = cursor.u8()?;
        let flags = cursor.u8()?;
        let params_len = cursor.u16()? as usize;
        let name = limits.name(cursor.u32()?)?;
        let ty_raw = cursor.u32()?;
        let value_raw = cursor.u32()?;
        let line = cursor.u32()? as usize;
        let aux = cursor.u64()?;
        let mut params = Vec::with_capacity(params_len);
        for _ in 0..params_len {
            params.push(limits.name(cursor.u32()?)?);
        }
        let params = Params::from_names(&params);
        kernel.set_line(line);
        let checkpoint = kernel.checkpoint();
        let result = (|| -> Result<()> {
            match kind {
                DECL_CONST => kernel.add_declaration(
                    name,
                    params,
                    limits.expr(ty_raw)?,
                    if value_raw == 0 {
                        None
                    } else {
                        Some(limits.expr(value_raw)?)
                    },
                    flags & 1 != 0,
                    flags & 2 != 0,
                ),
                DECL_UNTRUSTED => kernel.add_untrusted(
                    name,
                    params,
                    limits.expr(ty_raw)?,
                    if value_raw == 0 {
                        None
                    } else {
                        Some(limits.expr(value_raw)?)
                    },
                    flags & 1 != 0,
                ),
                DECL_THM => kernel.add_deferred_thm(
                    name,
                    params,
                    limits.expr(ty_raw)?,
                    limits.expr(value_raw)?,
                ),
                DECL_DEF => kernel.add_deferred_def(
                    name,
                    params,
                    limits.expr(ty_raw)?,
                    limits.expr(value_raw)?,
                    flags & 3,
                    aux,
                    flags & 4 != 0,
                ),
                DECL_HEIGHT => {
                    kernel.set_height(name, aux);
                    Ok(())
                }
                DECL_QUOT => {
                    let kind = match flags {
                        0 => "type",
                        1 => "ctor",
                        2 => "lift",
                        3 => "ind",
                        _ => return Err(invalid(".lbin quotient kind out of range")),
                    };
                    kernel.add_quotient(kind, name, params, limits.expr(ty_raw)?)
                }
                DECL_INDUCTIVE => {
                    let decl = limits.inductive(cursor)?;
                    kernel.add_simple_inductive(decl)
                }
                DECL_BLOCK => {
                    let types_len = cursor.u32()? as usize;
                    let mut types = Vec::with_capacity(types_len.min(1 << 16));
                    for _ in 0..types_len {
                        let decl = limits.inductive(cursor)?;
                        let nested = cursor.u32()? as usize;
                        types.push((decl, nested));
                    }
                    let recs_len = cursor.u32()? as usize;
                    let mut recs = Vec::with_capacity(recs_len.min(1 << 16));
                    for _ in 0..recs_len {
                        recs.push(limits.recursor(cursor)?);
                    }
                    kernel.check_inductive_block(types, recs)
                }
                _ => Err(invalid(".lbin declaration kind out of range")),
            }
        })();
        result.map_err(|err| err.with_prefix(&format!("line {line}: ")))?;
        if matches!(kind, DECL_QUOT | DECL_INDUCTIVE | DECL_BLOCK) {
            // Registration leaves nodes the environment keeps referencing
            // (recursor rule right-hand sides, quotient types) past the
            // file's node table. The NDJSON path truncates them here and
            // `compact_arena` later copies them into the persistent region
            // under fresh IDs; the `.lbin` arena is never compacted, so
            // they must stay where registration put them — in the node
            // section's chunk padding, or a heap tail past it — inside the
            // seed arena, below the workers' overlay floor. Only the
            // working caches are cleared, as after a truncation.
            let _ = checkpoint;
            kernel.discard_temporary(kernel.checkpoint());
        }
    }
    Ok(())
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use std::io::Write;

    const EXPORT: &str = concat!(
        "{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n",
        "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"P\"}}\n",
        "{\"in\":2,\"str\":{\"pre\":0,\"str\":\"x\"}}\n",
        "{\"in\":3,\"str\":{\"pre\":0,\"str\":\"idP\"}}\n",
        "{\"ie\":0,\"sort\":0}\n",
        "{\"axiom\":{\"isUnsafe\":false,\"levelParams\":[],\"name\":1,\"type\":0}}\n",
        "{\"const\":{\"name\":1,\"us\":[]},\"ie\":1}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":1,\"name\":2,\"type\":1},\"ie\":2}\n",
        "{\"bvar\":0,\"ie\":3}\n",
        "{\"ie\":4,\"lam\":{\"binderInfo\":\"default\",\"body\":3,\"name\":2,\"type\":1}}\n",
        "{\"thm\":{\"all\":[3],\"levelParams\":[],\"name\":3,\"type\":2,\"value\":4}}\n",
    );

    fn temp_path(tag: &str) -> PathBuf {
        std::env::temp_dir().join(format!("aitp-lbin-test-{}-{tag}", std::process::id()))
    }

    fn convert_and_check(tag: &str, text: &str) -> Result<usize> {
        let ndjson = temp_path(&format!("{tag}.ndjson"));
        let lbin = temp_path(&format!("{tag}.lbin"));
        std::fs::write(&ndjson, text).unwrap();
        let file = File::open(&ndjson).unwrap();
        let len = file.metadata().unwrap().len();
        let converted = crate::scheduler::convert_file(file, len, &lbin)?;
        let file = File::open(&lbin).unwrap();
        let len = file.metadata().unwrap().len();
        let checked = crate::scheduler::check_file(file, len);
        let _ = std::fs::remove_file(&ndjson);
        let _ = std::fs::remove_file(&lbin);
        assert_eq!(converted, 2);
        checked
    }

    #[test]
    fn round_trip_accepts_and_rejects_like_ndjson() {
        assert_eq!(convert_and_check("good", EXPORT).unwrap(), 2);
        // The theorem value is the Pi type itself, not a proof of it.
        let bad = EXPORT.replace("\"value\":4", "\"value\":2");
        assert!(convert_and_check("bad", &bad).is_err());
    }

    #[test]
    fn partitioned_round_trip_accepts_and_rejects() {
        // Enough proof-only nodes (each theorem's lambda/bvar) for the
        // converter to partition: persistent types first, proofs after
        // the 1024-node boundary, references remapped.
        let mut text = String::from(concat!(
            "{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n",
            "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"P\"}}\n",
            "{\"in\":2,\"str\":{\"pre\":0,\"str\":\"x\"}}\n",
        ));
        for i in 0..40 {
            text.push_str(&format!(
                "{{\"in\":{},\"str\":{{\"pre\":0,\"str\":\"idP{i}\"}}}}\n",
                i + 3
            ));
        }
        text.push_str(concat!(
            "{\"ie\":0,\"sort\":0}\n",
            "{\"axiom\":{\"isUnsafe\":false,\"levelParams\":[],\"name\":1,\"type\":0}}\n",
            "{\"const\":{\"name\":1,\"us\":[]},\"ie\":1}\n",
            "{\"forallE\":{\"binderInfo\":\"default\",\"body\":1,\"name\":2,\"type\":1},\"ie\":2}\n",
        ));
        for i in 0..40 {
            let bvar = 3 + i * 2;
            let lam = bvar + 1;
            text.push_str(&format!("{{\"bvar\":0,\"ie\":{bvar}}}\n"));
            text.push_str(&format!(
                "{{\"ie\":{lam},\"lam\":{{\"binderInfo\":\"default\",\"body\":{bvar},\"name\":2,\"type\":1}}}}\n"
            ));
            text.push_str(&format!(
                "{{\"thm\":{{\"all\":[{}],\"levelParams\":[],\"name\":{},\"type\":2,\"value\":{lam}}}}}\n",
                i + 3,
                i + 3
            ));
        }
        let ndjson = temp_path("partitioned.ndjson");
        let lbin = temp_path("partitioned.lbin");
        std::fs::write(&ndjson, &text).unwrap();
        let file = File::open(&ndjson).unwrap();
        let len = file.metadata().unwrap().len();
        assert_eq!(
            crate::scheduler::convert_file(file, len, &lbin).unwrap(),
            41
        );
        let bytes = std::fs::read(&lbin).unwrap();
        let persistent = u64::from_le_bytes(bytes[248..256].try_into().unwrap());
        assert_eq!(persistent, 1024, "node table is partitioned");
        let file = File::open(&lbin).unwrap();
        let len = file.metadata().unwrap().len();
        assert_eq!(crate::scheduler::check_file(file, len).unwrap(), 41);
        let _ = std::fs::remove_file(&ndjson);
        let _ = std::fs::remove_file(&lbin);
    }

    #[test]
    fn corrupted_node_word_is_rejected() {
        let ndjson = temp_path("corrupt.ndjson");
        let lbin = temp_path("corrupt.lbin");
        std::fs::write(&ndjson, EXPORT).unwrap();
        let file = File::open(&ndjson).unwrap();
        let len = file.metadata().unwrap().len();
        crate::scheduler::convert_file(file, len, &lbin).unwrap();
        // Point the first node's child far past the table.
        let mut bytes = std::fs::read(&lbin).unwrap();
        let node_off =
            u64::from_le_bytes(bytes[104 + SEC_NODES * 16..112 + SEC_NODES * 16].try_into().unwrap())
                as usize;
        bytes[node_off..node_off + 8].copy_from_slice(&u64::MAX.to_le_bytes());
        let mut file = File::create(&lbin).unwrap();
        file.write_all(&bytes).unwrap();
        drop(file);
        let file = File::open(&lbin).unwrap();
        let len = file.metadata().unwrap().len();
        assert!(crate::scheduler::check_file(file, len).is_err());
        let _ = std::fs::remove_file(&ndjson);
        let _ = std::fs::remove_file(&lbin);
    }
}
