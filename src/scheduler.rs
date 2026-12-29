use crate::{
    diag::{self, Phase},
    error::{Error, Result},
    kernel::{Kernel, Task},
    reader::{export::Export, ndjson},
};
use crate::reader::json;
use crate::reader::export::Scanned;
use std::io::{BufRead, Cursor, Read};

/// Declarations a worker checks before starting over with a fresh kernel.
const RENEWAL: usize = 8_192;
/// Tighter renewal interval on huge inputs (e.g. Mathlib) to bound multi-worker RSS.
const LARGE_RENEWAL: usize = 8_192;

/// Bytes read at a time for scanning on other threads.
const BLOCK: usize = 4 << 20;

/// Lines of a block, with each line's record when it scanned.
struct Block {
    bytes: Vec<u8>,
    lines: Vec<(u32, u32, Option<Scanned>)>,
    u64_pool: Vec<u64>,
}

fn scan_block(mut block: Block) -> Block {
    block.lines.clear();
    block.u64_pool.clear();
    let est_lines = block.bytes.len() / 52;
    if block.lines.capacity() < est_lines {
        block.lines.reserve(est_lines - block.lines.len());
    }
    let est_pool = block.bytes.len() / 64;
    if block.u64_pool.capacity() < est_pool {
        block.u64_pool.reserve(est_pool - block.u64_pool.len());
    }
    let bytes = &block.bytes;
    let mut start = 0usize;
    while start < bytes.len() {
        let end = crate::reader::simd::find_newline(&bytes[start..])
            .map_or(bytes.len(), |offset| start + offset);
        let scanned = crate::reader::export::scan_into(&bytes[start..end], &mut block.u64_pool);
        block.lines.push((start as u32, end as u32, scanned));
        start = end + 1;
    }
    block
}

static SIZE_HINT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[inline(always)]
const fn load_only() -> bool {
    false
}

/// Default worker count for an input of `size` bytes. Each worker carries
/// several MB of private caches, so on small/medium inputs extra workers
/// multiply peak RSS and shared-heap turnover faster than they save wall time.
fn default_threads(size: usize, skip: bool) -> usize {
    let all = std::thread::available_parallelism().map_or(1, |n| n.get().min(24));
    if skip || size == 0 {
        all.min(8)
    } else if size >= (256 << 20) {
        // Init (397 MB) checks in 0.69 s on 8 threads, 0.77 s on 4, for the
        // same instructions (c4-standard-8).
        all.min(8)
    } else if size >= (2 << 20) {
        all.min(4)
    } else {
        1
    }
}

/// Whether to disable the base arena index (hash-consing) by default for a
/// large multi-threaded input. Simple inductives are deferred to indexed
/// worker overlays, and inline grouped/fallback inductives enable a temporary
/// hash-consing window (`Arena::begin_temp_index`) so rebuilt terms are always
/// deduplicated without building a multi-GB base index during loading.
pub(crate) fn unindexed_by_default(threads: usize, large: bool, _skip_checks: bool) -> bool {
    threads > 1 && large
}

/// The input's size in bytes, when known, to size tables before loading.
pub fn set_size_hint(bytes: u64) {
    SIZE_HINT.store(bytes, std::sync::atomic::Ordering::Relaxed);
}

/// Regular files from this size load through the parallel direct-to-arena
/// loader (with at least two workers): even a few MB load several times
/// faster than through the line-by-line reader, which also checks nothing
/// until the whole export is read.
const FAST_SCAN_MIN: u64 = 200 << 10;

/// Bytes of export per expression node, rounded down (mathlib: about 59).
const BYTES_PER_NODE: u64 = 56;

pub fn check(mut input: impl BufRead + Send) -> Result<usize> {
    #[cfg(feature = "attribution")]
    let _monitor = crate::attribution::start();
    crate::sampler::start();
    crate::profiler::start();
    let result = check_inner(&mut input, None);
    crate::profiler::finish();
    crate::sampler::finish();
    result
}

/// Side file holding the recorded declaration stream during conversion.
fn decl_temp_path(out: &std::path::Path) -> std::path::PathBuf {
    let mut path = out.as_os_str().to_owned();
    path.push(".decls.tmp");
    std::path::PathBuf::from(path)
}

fn start_lbin_recording(kernel: &mut Kernel, out: &std::path::Path) -> Result<()> {
    kernel.start_lbin_recording(crate::reader::lbin::Recorder::new(decl_temp_path(out))?);
    Ok(())
}

fn finish_lbin_convert(
    kernel: &mut Kernel,
    count: usize,
    orig_size: u64,
    out: &std::path::Path,
) -> Result<usize> {
    let recorder = kernel
        .take_lbin_recorder()
        .ok_or_else(|| Error::new("declaration recording was not started".into()))?;
    crate::reader::lbin::write(kernel, recorder, count, orig_size, out)?;
    Ok(count)
}

/// Convert an NDJSON export file to `.lbin` at `out`, reusing the
/// parallel loader when it applies and the sequential reader otherwise.
/// Declarations are recorded as the loader registers them; their checks
/// are deferred to whoever reads the `.lbin` (inline inductive/quotient
/// verification still runs during loading, as it does for NDJSON).
#[cfg(unix)]
pub fn convert_file(mut file: std::fs::File, file_len: u64, out: &std::path::Path) -> Result<usize> {
    use std::io::{BufReader, Seek, SeekFrom};
    use std::os::unix::fs::FileExt;

    crate::sampler::start();
    crate::profiler::start();
    let result = (|| -> Result<usize> {
        let mut magic = [0u8; 8];
        if file_len >= 8 && file.read_exact_at(&mut magic, 0).is_ok() {
            if &magic == b"SUSZ\r\n\x1a\n" || &magic == crate::reader::lbin::MAGIC {
                return Err(Error::new(
                    "unsupported: only NDJSON exports convert to .lbin".into(),
                ));
            }
        }
        if file_len >= FAST_SCAN_MIN {
            let threads = std::env::var("AITP_THREADS")
                .ok()
                .and_then(|value| value.parse::<usize>().ok())
                .unwrap_or_else(|| default_threads(file_len as usize, false))
                .max(1);
            let mut kernel = Kernel::default();
            kernel.disable_arena_index();
            kernel.defer_checks();
            start_lbin_recording(&mut kernel, out)?;
            match crate::reader::parallel_ndjson::load_parallel_file(
                &file,
                file_len,
                &mut kernel,
                threads,
            )? {
                Some(count) => return finish_lbin_convert(&mut kernel, count, file_len, out),
                None => {
                    // The parallel loader declined before registering
                    // anything; its recorder side file is removed on drop.
                    drop(kernel);
                    file.seek(SeekFrom::Start(0))
                        .map_err(|err| Error::new(err.to_string()))?;
                }
            }
        }
        let buf_cap = usize::try_from(file_len).unwrap_or(64 * 1024).clamp(4096, 64 * 1024);
        check_inner(
            &mut BufReader::with_capacity(buf_cap, file),
            Some((out, file_len)),
        )
    })();
    crate::profiler::finish();
    crate::sampler::finish();
    result
}

/// Fast path for regular files on Unix:
/// - Susz 1 binary files (`SUSZ\r\n\x1a\n`): zero-copy `mmap` directly into `check_susz`.
/// - NDJSON files of at least `FAST_SCAN_MIN` bytes: single-pass parallel direct-to-Arena loader.
/// Falls back transparently to [`check_inner`] on any non-standard input.
#[cfg(unix)]
pub fn check_file(mut file: std::fs::File, file_len: u64) -> Result<usize> {
    use std::io::{BufReader, Seek, SeekFrom};
    use std::os::unix::fs::FileExt;

    #[cfg(feature = "attribution")]
    let _monitor = crate::attribution::start();
    crate::sampler::start();
    crate::profiler::start();
    let result = (|| -> Result<usize> {
        let mut magic = [0u8; 8];
        if file_len >= 8
            && file.read_exact_at(&mut magic, 0).is_ok()
            && &magic == crate::reader::lbin::MAGIC
        {
            #[cfg(target_os = "linux")]
            {
                let mut kernel = Kernel::default();
                let loaded = crate::reader::lbin::load(&file, file_len, &mut kernel)?;
                let threads_env = std::env::var("AITP_THREADS")
                    .ok()
                    .and_then(|value| value.parse::<usize>().ok());
                let threads = threads_env
                    .unwrap_or_else(|| default_threads(loaded.orig_size as usize, load_only()))
                    .max(1);
                let adaptive_threads =
                    if threads_env.is_none() && threads == 1 && loaded.orig_size >= (512 << 10) {
                        std::thread::available_parallelism().map_or(1, |n| n.get().min(4))
                    } else {
                        1
                    };
                let tasks = kernel.take_tasks();
                if let Some(failure) = check_tasks(&mut kernel, tasks, threads, adaptive_threads)
                {
                    return Err(failure);
                }
                return Ok(loaded.count);
            }
            #[cfg(not(target_os = "linux"))]
            return Err(Error::new("unsupported: .lbin reading needs Linux".into()));
        }
        if file_len >= 8
            && file.read_exact_at(&mut magic, 0).is_ok()
            && &magic == b"SUSZ\r\n\x1a\n"
        {
            let bytes = if let Some(mapped) = crate::reader::loader::MappedFile::map(&file, file_len) {
                std::sync::Arc::new(crate::reader::loader::FileBytes::Mapped(mapped))
            } else {
                let mut buf = Vec::with_capacity(usize::try_from(file_len).unwrap_or(0));
                file.read_to_end(&mut buf)
                    .map_err(|err| Error::new(err.to_string()))?;
                std::sync::Arc::new(crate::reader::loader::FileBytes::Owned(buf))
            };
            let mut kernel = Kernel::default();
            let skip = load_only();
            let threads = std::env::var("AITP_THREADS")
                .ok()
                .and_then(|value| value.parse().ok())
                .unwrap_or_else(|| default_threads(bytes.len(), skip))
                .max(1);
            return crate::reader::susz::check_susz(
                bytes,
                Some(std::sync::Arc::new(file)),
                &mut kernel,
                threads,
                skip,
            );
        }
        if file_len >= FAST_SCAN_MIN {
            let threads_env = std::env::var("AITP_THREADS")
                .ok()
                .and_then(|value| value.parse::<usize>().ok());
            let threads = threads_env
                .unwrap_or_else(|| default_threads(file_len as usize, load_only()))
                .max(1);
            // As the line-by-line reader does for inputs of this size: start
            // on one thread, and add workers if checking turns out slow.
            let adaptive_threads = if threads_env.is_none() && threads == 1 && file_len >= (512 << 10) {
                std::thread::available_parallelism().map_or(1, |n| n.get().min(4))
            } else {
                1
            };
            let mut kernel = Kernel::default();
            kernel.disable_arena_index();
            kernel.defer_checks();
            match crate::reader::parallel_ndjson::load_parallel_file(
                &file,
                file_len,
                &mut kernel,
                threads,
            )? {
                Some(count) => {
                    if load_only() {
                        return Ok(count);
                    }
                    let tasks = kernel.take_tasks();
                    if let Some(failure) = check_tasks(&mut kernel, tasks, threads, adaptive_threads) {
                        return Err(failure);
                    }
                    return Ok(count);
                }
                None => {
                    file.seek(SeekFrom::Start(0))
                        .map_err(|err| Error::new(err.to_string()))?;
                }
            }
        }
        let buf_cap = usize::try_from(file_len).unwrap_or(64 * 1024).clamp(4096, 64 * 1024);
        check_inner(&mut BufReader::with_capacity(buf_cap, file), None)
    })();
    crate::profiler::finish();
    crate::sampler::finish();
    result
}

// Share one copy of the loading and checking pipeline across all reader types;
// I/O happens in buffered blocks, so dynamic dispatch stays off the hot path.
fn check_inner(
    mut input: &mut (dyn BufRead + Send),
    convert: Option<(&std::path::Path, u64)>,
) -> Result<usize> {
    {
        let head = input.fill_buf().map_err(|err| Error::new(err.to_string()))?;
        if head.starts_with(crate::reader::lbin::MAGIC) {
            return Err(Error::new(
                "unsupported: .lbin input must be a regular file".into(),
            ));
        }
        if head.starts_with(b"SUSZ\r\n\x1a\n") {
            if convert.is_some() {
                return Err(Error::new(
                    "unsupported: only NDJSON exports convert to .lbin".into(),
                ));
            }
            let hint = usize::try_from(SIZE_HINT.load(std::sync::atomic::Ordering::Relaxed))
                .unwrap_or(0);
            let mut bytes = Vec::with_capacity(hint);
            input
                .read_to_end(&mut bytes)
                .map_err(|err| Error::new(err.to_string()))?;
            let bytes = std::sync::Arc::new(crate::reader::loader::FileBytes::Owned(bytes));
            let mut kernel = Kernel::default();
            let skip = load_only();
            let threads = std::env::var("AITP_THREADS")
                .ok()
                .and_then(|value| value.parse().ok())
                .unwrap_or_else(|| default_threads(bytes.len(), skip))
                .max(1);
            return crate::reader::susz::check_susz(bytes, None, &mut kernel, threads, skip);
        }
    }
    let mut line = 0;
    let mut first = Vec::new();
    loop {
        first.clear();
        if input
            .read_until(b'\n', &mut first)
            .map_err(|err| Error::new(err.to_string()))?
            == 0
        {
            if let Some((out, orig_size)) = convert {
                let mut kernel = Kernel::default();
                start_lbin_recording(&mut kernel, out)?;
                return finish_lbin_convert(&mut kernel, 0, orig_size, out);
            }
            return Ok(0);
        }
        line += 1;
        if first.iter().all(u8::is_ascii_whitespace) {
            return Err(Error::new(format!(
                "line {line}: unexpected blank line in export"
            )));
        }
        break;
    }

    let mut kernel = Kernel::default();
    let size = SIZE_HINT.load(std::sync::atomic::Ordering::Relaxed);
    let threads_env = std::env::var("AITP_THREADS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok());
    let threads = threads_env
        .unwrap_or_else(|| default_threads(size as usize, load_only()))
        .max(1);
    let adaptive_threads = if threads_env.is_none() && threads == 1 && size >= (512 << 10) {
        std::thread::available_parallelism().map_or(1, |n| n.get().min(4))
    } else {
        1
    };
    let use_unindexed =
        convert.is_some() || unindexed_by_default(threads, size >= (16 << 20), load_only());
    if use_unindexed {
        kernel.disable_arena_index();
    } else if size >= 4096 {
        kernel.reserve_nodes(usize::try_from(size / BYTES_PER_NODE).unwrap_or(usize::MAX));
    }
    if convert.is_some() || threads > 1 || adaptive_threads > 1 || use_unindexed {
        kernel.defer_checks();
    }
    if let Some((out, _)) = convert {
        start_lbin_recording(&mut kernel, out)?;
    }
    let mut count = 0;
    // lean4export 3.1 exports may start with a UTF-8 BOM; the official
    // 4.36 checker accepts it, while the 4.38 checker rejects it. Match the
    // format's checker: accept the BOM only for 3.1.0.
    if first.starts_with(&[0xEF, 0xBB, 0xBF]) {
        let version = json::from_slice(&first[3..])
            .ok()
            .and_then(|v| {
                v.get("meta")
                    .and_then(|m| m.get("format"))
                    .and_then(|f| f.get("version"))
                    .and_then(|v| v.as_str())
                    .map(str::to_owned)
            });
        if version.as_deref() != Some("3.1.0") {
            return Err(Error::new(format!(
                "line {line}: unexpected byte order mark in export"
            )));
        }
        first.drain(..3);
    }
    if let Ok(header) = json::from_slice(&first)
        && let Some(meta) = header.get("meta")
    {
        let load_span = crate::profiler::enter_span("load_export");
        let mut export = Export::new(meta, use_unindexed)
            .map_err(|err| err.with_prefix(&format!("line {line}: ")))?;
        kernel.set_format_v32(export.is_format_v32());
        if size >= 4096 {
            export.reserve(size);
            let est_decls = usize::try_from(size / 8192).unwrap_or(0).min(1 << 21);
            if est_decls >= 64 {
                kernel.reserve_decls(est_decls);
            }
        }
        let mut number = line;
        // One line: `Ok(true)` when it added a declaration.
        let handle = |kernel: &mut Kernel,
                          export: &mut Export,
                          number: usize,
                          bytes: &[u8],
                          scanned: Option<Scanned>,
                          u64_pool: &[u64]|
         -> Result<bool> {
            let at_line = |err: String| Error::new(format!("line {number}: {err}"));
            if let Some(scanned) = scanned {
                let is_decl = matches!(scanned, Scanned::Decl(_));
                let checkpoint = if is_decl { kernel.checkpoint() } else { 0 };
                if is_decl {
                    kernel.set_line(number);
                }
                if let Some(res) = export.apply(kernel, scanned, bytes, u64_pool) {
                    let added = match res {
                        Ok(added) => added,
                        Err(err) => {
                            let tasks = kernel.take_tasks();
                            if let Some(failure) = check_tasks(kernel, tasks, threads, adaptive_threads) {
                                return Err(failure);
                            }
                            return Err(err.with_prefix(&format!("line {number}: ")));
                        }
                    };
                    if added {
                        diag::declaration_end(export.take_declaration(), kernel.checkpoint());
                        kernel.discard_temporary(checkpoint);
                    }
                    return Ok(added);
                }
            }
            if bytes.iter().all(u8::is_ascii_whitespace) {
                return Err(at_line("unexpected blank line in export".into()));
            }
            let decode = diag::enter(Phase::Decode, 0, 0);
            let record = json::from_slice(bytes).map_err(|err| at_line(err.to_string()))?;
            drop(decode);
            let checkpoint = kernel.checkpoint();
            kernel.set_line(number);
            let added = match export.record(kernel, record) {
                Ok(added) => added,
                Err(err) => {
                    // A deferred declaration before this line may fail too,
                    // and its failure comes first.
                    let tasks = kernel.take_tasks();
                    if let Some(failure) = check_tasks(kernel, tasks, threads, adaptive_threads) {
                        return Err(failure);
                    }
                    return Err(err.with_prefix(&format!("line {number}: ")));
                }
            };
            if added {
                diag::declaration_end(export.take_declaration(), kernel.checkpoint());
                kernel.discard_temporary(checkpoint);
            }
            Ok(added)
        };
        let fast_scan = true;
        if fast_scan && threads > 1 && (size == 0 || size >= 6 << 20) {
            // Dedicated I/O thread reads blocks into recycled buffers while
            // scanner threads parse them in parallel and the main thread
            // applies them in order (overlaps I/O, scanning, and apply).
            let max_blocks = if size == 0 { 12 } else { ((size as usize) / BLOCK).max(1) };
            let scanners = (threads - 1).min(12).min(max_blocks);
            let inflight_limit = (scanners * 3).max(4);
            let (jobs, job_queue) = std::sync::mpsc::channel::<(usize, Block)>();
            let job_queue = std::sync::Mutex::new(job_queue);
            let (recycle_tx, recycle_rx) = std::sync::mpsc::channel::<Block>();
            let (io_err_tx, io_err_rx) = std::sync::mpsc::channel::<Error>();
            // Seed bounded buffer pool so I/O never runs unboundedly ahead of apply.
            for _ in 0..inflight_limit {
                let _ = recycle_tx.send(Block {
                    bytes: Vec::with_capacity(BLOCK + 4096),
                    lines: Vec::new(),
                    u64_pool: Vec::new(),
                });
            }
            let result: Result<()> = std::thread::scope(|scope| {
                let (done, results) = std::sync::mpsc::channel::<(usize, Block)>();
                for _ in 0..scanners {
                    let (job_queue, done) = (&job_queue, done.clone());
                    scope.spawn(move || {
                        crate::sampler::register();
                        loop {
                            let job = job_queue
                                .lock()
                                .map_err(|_| ())
                                .and_then(|q| q.recv().map_err(|_| ()));
                            let Ok((index, block)) = job else {
                                break;
                            };
                            let block = {
                                crate::profile_span!("reader_scan");
                                scan_block(block)
                            };
                            if done.send((index, block)).is_err() {
                                break;
                            }
                        }
                        crate::profiler::flush_thread();
                    });
                }
                drop(done);
                // Dedicated I/O reader thread (holds `jobs` so closing it signals EOF).
                scope.spawn(move || {
                    crate::sampler::register();
                    let mut seq = 0usize;
                    while let Ok(mut block) = recycle_rx.recv() {
                        let read_res = (|| -> Result<bool> {
                            crate::profile_span!("reader_io");
                            block.bytes.clear();
                            (&mut input)
                                .take(BLOCK as u64)
                                .read_to_end(&mut block.bytes)
                                .map_err(|err| Error::new(err.to_string()))?;
                            if block.bytes.is_empty() {
                                return Ok(false);
                            }
                            if block.bytes.last() != Some(&b'\n') {
                                input
                                    .read_until(b'\n', &mut block.bytes)
                                    .map_err(|err| Error::new(err.to_string()))?;
                            }
                            Ok(true)
                        })();
                        match read_res {
                            Ok(true) => {
                                if jobs.send((seq, block)).is_err() {
                                    break;
                                }
                                seq += 1;
                            }
                            Ok(false) => break,
                            Err(err) => {
                                let _ = io_err_tx.send(err);
                                break;
                            }
                        }
                    }
                    drop(jobs);
                    crate::profiler::flush_thread();
                });
                let mut applied = 0usize;
                let mut pending = std::collections::BTreeMap::new();
                let result = (|| -> Result<()> {
                    loop {
                        let block = loop {
                            if let Some(block) = pending.remove(&applied) {
                                break block;
                            }
                            match results.recv() {
                                Ok((index, block)) => {
                                    pending.insert(index, block);
                                }
                                Err(_) => {
                                    if let Ok(err) = io_err_rx.try_recv() {
                                        return Err(err);
                                    }
                                    return Ok(());
                                }
                            }
                        };
                        applied += 1;
                        {
                            crate::profile_span!("arena_apply");
                            const PREFETCH_DIST: usize = 16;
                            let lines = &block.lines;
                            if use_unindexed {
                                for &(start, end, scanned) in lines.iter() {
                                    number += 1;
                                    if handle(
                                        &mut kernel,
                                        &mut export,
                                        number,
                                        &block.bytes[start as usize..end as usize],
                                        scanned,
                                        &block.u64_pool,
                                    )? {
                                        count += 1;
                                    }
                                }
                            } else {
                                for (idx, &(start, end, scanned)) in lines.iter().enumerate() {
                                    if let Some(&(_, _, Some(ahead))) =
                                        lines.get(idx + PREFETCH_DIST)
                                    {
                                        export.prefetch_scanned(&kernel, ahead);
                                    }
                                    number += 1;
                                    if handle(
                                        &mut kernel,
                                        &mut export,
                                        number,
                                        &block.bytes[start as usize..end as usize],
                                        scanned,
                                        &block.u64_pool,
                                    )? {
                                        count += 1;
                                    }
                                }
                            }
                            diag::read_bytes(block.bytes.len(), number as u64);
                        }
                        let _ = recycle_tx.send(block);
                    }
                })();
                drop(recycle_tx);
                result
            });
            result?;
        } else {
            let mut scratch = Vec::new();
            let mut process_line = |line_bytes: &[u8],
                                    number: &mut usize,
                                    count: &mut usize|
             -> Result<()> {
                *number += 1;
                if fast_scan {
                    let checkpoint = kernel.checkpoint();
                    kernel.set_line(*number);
                    if let Some(res) = export.scan_and_apply(&mut kernel, line_bytes) {
                        diag::read_bytes(line_bytes.len() + 1, *number as u64);
                        let added = match res {
                            Ok(added) => added,
                            Err(err) => {
                                let tasks = kernel.take_tasks();
                                if let Some(failure) = check_tasks(&mut kernel, tasks, threads, adaptive_threads) {
                                    return Err(failure);
                                }
                                return Err(err.with_prefix(&format!("line {}: ", *number)));
                            }
                        };
                        if added {
                            *count += 1;
                            diag::declaration_end(export.take_declaration(), kernel.checkpoint());
                            kernel.discard_temporary(checkpoint);
                        }
                        return Ok(());
                    }
                }
                if handle(&mut kernel, &mut export, *number, line_bytes, None, &[])? {
                    *count += 1;
                }
                diag::read_bytes(line_bytes.len(), *number as u64);
                Ok(())
            };
            loop {
                let avail = input
                    .fill_buf()
                    .map_err(|err| Error::new(format!("line {}: {err}", number + 1)))?;
                if avail.is_empty() {
                    if !scratch.is_empty() {
                        process_line(&scratch, &mut number, &mut count)?;
                        scratch.clear();
                    }
                    break;
                }
                if scratch.is_empty() {
                    let mut pos = 0;
                    while let Some(rel) = crate::reader::simd::find_newline(&avail[pos..]) {
                        let line_bytes = &avail[pos..pos + rel];
                        process_line(line_bytes, &mut number, &mut count)?;
                        pos += rel + 1;
                    }
                    if pos < avail.len() {
                        scratch.extend_from_slice(&avail[pos..]);
                    }
                    let consumed = avail.len();
                    input.consume(consumed);
                } else if let Some(rel) = crate::reader::simd::find_newline(avail) {
                    scratch.extend_from_slice(&avail[..rel]);
                    input.consume(rel + 1);
                    process_line(&scratch, &mut number, &mut count)?;
                    scratch.clear();
                } else {
                    scratch.extend_from_slice(avail);
                    let consumed = avail.len();
                    input.consume(consumed);
                }
            }
        }
        // The tables from export indices are no longer needed.
        #[cfg(feature = "attribution")]
        crate::attribution::memory(serde_json::json!({"event":"reader", "export":export.profile_memory()}));
        drop(export);
        drop(load_span);
        if let Some((out, orig_size)) = convert {
            return finish_lbin_convert(&mut kernel, count, orig_size, out);
        }
        // For measuring loading alone (only enabled with `--features unsafe-skip-checks`).
        if load_only() {
            return Ok(count);
        }
        let tasks = kernel.take_tasks();
        if let Some(failure) = check_tasks(&mut kernel, tasks, threads, adaptive_threads) {
            return Err(failure);
        }
    } else {
        for entry in ndjson::read(Cursor::new(first).chain(input), line - 1) {
            let (number, decl) = entry?;
            #[cfg(feature = "attribution")]
            kernel.set_line(number);
            kernel
                .add(decl)
                .map_err(|err| err.with_prefix(&format!("line {number}: ")))?;
            count += 1;
        }
        if let Some((out, orig_size)) = convert {
            return finish_lbin_convert(&mut kernel, count, orig_size, out);
        }
    }
    Ok(count)
}

/// Check deferred declarations, staying single-threaded on fast small inputs
/// (zero worker overhead / RSS) and upgrading to `adaptive_threads` workers
/// only if checking runs long with enough independent work remaining.
fn check_tasks(
    kernel: &mut Kernel,
    mut tasks: Vec<Task>,
    threads: usize,
    adaptive_threads: usize,
) -> Option<Error> {
    if tasks.is_empty() {
        return None;
    }
    if threads > 1 || adaptive_threads <= 1 {
        return check_parallel(kernel, tasks, threads);
    }
    let started = std::time::Instant::now();
    let total = tasks.len();
    for idx in 0..total {
        if let Err(err) = kernel.check_task(&tasks[idx]) {
            return Some(err.with_prefix(&format!("line {}: ", tasks[idx].line)));
        }
        if total - (idx + 1) >= 4 && started.elapsed().as_millis() >= 20 {
            let remaining = tasks.split_off(idx + 1);
            return check_parallel_inner(kernel, remaining, adaptive_threads, true);
        }
    }
    None
}

/// Check deferred declarations on `threads` threads; the failure of the
/// earliest failing one, as checking them in order would report.
pub(crate) fn check_parallel(
    kernel: &mut Kernel,
    tasks: Vec<Task>,
    threads: usize,
) -> Option<Error> {
    check_parallel_inner(kernel, tasks, threads, false)
}

fn check_parallel_inner(
    kernel: &mut Kernel,
    mut tasks: Vec<Task>,
    threads: usize,
    force_count: bool,
) -> Option<Error> {
    crate::profile_span!("parallel_check");
    use std::sync::{
        Mutex,
        atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed},
    };
    #[cfg(feature = "attribution")]
    kernel.profile_reader();
    if tasks.is_empty() {
        return None;
    }
    // A declaration identical to an earlier one (kind, universe parameters,
    // type and value) is well typed if that one is, as the environment only
    // grows; if that one fails, it is the earlier failure and decides the
    // verdict. Such repeats (Lean's `_proof_N` and matcher auxiliaries are
    // often generated more than once) are not checked again.
    let find_repeated = |tasks: &[Task]| -> Vec<bool> {
        let mut seen = crate::hash::HashSet::default();
        seen.reserve(tasks.len());
        tasks
            .iter()
            .map(|task| match task.kind {
                crate::kernel::TaskKind::Constant {
                    params,
                    ty,
                    value: Some(value),
                    flags,
                } => !seen.insert((params, ty, value, flags)),
                _ => false,
            })
            .collect()
    };
    let (seed, repeated) = {
        crate::profile_span!("scheduler_seed");
        kernel.compact_arena(&mut tasks);
        if threads > 1 {
            kernel.fill_external_persistent_metas();
        }
        let mut freeze = || {
            let seed = kernel.seed(threads);
            kernel.release_hc();
            seed
        };
        if threads > 1 && tasks.len() >= 10_000 {
            std::thread::scope(|scope| {
                let repeated = scope.spawn(|| find_repeated(&tasks));
                let seed = freeze();
                (seed, repeated.join().expect("finding repeated declarations"))
            })
        } else {
            (freeze(), find_repeated(&tasks))
        }
    };
    // Related-declaration grouping: stable-partition the tasks by the
    // first component of the declaration name, groups in order of first
    // appearance, file order kept within a group. Nearby declarations in
    // file order already share a namespace, but a namespace recurs across
    // the whole export; checking all of it on one worker while its
    // hash-consed heap is warm repeats far less work. The gain grows
    // with input size (mathlib.susz t4 steps -12.0%, 335.6M -> 295.2M)
    // while the arena pages a grouped run touches stay resident longer
    // (mathlib peak RSS +13%); at init/std scale the steps gain is only
    // ~1% for a far larger RSS increase, so grouping is gated to large
    // multi-worker inputs. Within a group the visibility limit only
    // moves forward, so regressions happen only at group boundaries,
    // where the order-sensitive caches are cleared (`hc_begin` for the
    // hash-consed checker, `Kernel::clear_session_caches` for the rest).
    // `orig_of` maps a position back to its file-order index so that
    // dedup, first-failure reporting, and retries stay in file order.
    let grouping = !force_count && threads > 1 && tasks.len() >= 200_000;
    let mut repeated = repeated;
    // Empty when not grouping: positions are file order already, and
    // the hot loop below stays identical to the ungrouped scheduler.
    let mut orig_of: Vec<u32> = Vec::new();
    // Per-task new-expression span in file order, for run partitioning
    // after the permutation (the prefix maximum is meaningless there).
    let mut task_spans: Vec<u32> = Vec::new();
    if grouping {
        // The first name component of the encoded name (`s<len>:<text>`
        // or `n<num>:` per component, concatenated).
        fn first_component(s: &str) -> &str {
            let b = s.as_bytes();
            if b.first() == Some(&b's') {
                let mut j = 1;
                let mut len = 0usize;
                while j < b.len() && b[j].is_ascii_digit() {
                    len = len * 10 + (b[j] - b'0') as usize;
                    j += 1;
                }
                &s[..(j + 1 + len).min(b.len())]
            } else if b.first() == Some(&b'n') {
                let mut j = 1;
                while j < b.len() && b[j].is_ascii_digit() {
                    j += 1;
                }
                &s[..(j + 1).min(b.len())]
            } else {
                s
            }
        }
        let mut first_seen: crate::hash::HashMap<&str, u32> = Default::default();
        let keys: Vec<u32> = tasks
            .iter()
            .enumerate()
            .map(|(i, t)| {
                *first_seen
                    .entry(first_component(t.name.as_str()))
                    .or_insert(i as u32)
            })
            .collect();
        let mut prefix_max = 0usize;
        task_spans = tasks
            .iter()
            .map(|t| {
                let m = t.max_expr_index();
                let span = m.saturating_sub(prefix_max);
                prefix_max = prefix_max.max(m);
                span.min(u32::MAX as usize) as u32
            })
            .collect();
        let mut perm: Vec<u32> = (0..tasks.len() as u32).collect();
        perm.sort_by_key(|&i| keys[i as usize]);
        let old_tasks = std::mem::take(&mut tasks);
        let mut slots: Vec<Option<Task>> = old_tasks.into_iter().map(Some).collect();
        tasks = perm
            .iter()
            .map(|&i| slots[i as usize].take().unwrap())
            .collect();
        repeated = perm.iter().map(|&i| repeated[i as usize]).collect();
        task_spans = perm.iter().map(|&i| task_spans[i as usize]).collect();
        orig_of = perm;
    }
    // SAFETY: tasks are only read from here on.
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    let task_pages = unsafe {
        crate::arena::interner::move_to_file(&[std::ptr::slice_from_raw_parts(
            tasks.as_ptr().cast(),
            size_of_val(&tasks[..]),
        )])
    };
    #[cfg(not(all(target_os = "linux", target_env = "gnu")))]
    let task_pages = crate::arena::interner::FilePages::default();
    // Tasks stay in file order: the hash-consed checker keeps its heap while
    // the visibility limit only moves forward, and nearby declarations share
    // the most.
    let use_sliding = true;
    let eager_metas = (seed.evict_start_ie() == 0 && !seed.arena_is_file_backed())
        || seed.arena_nodes() < 2_000_000;
    let parts: Mutex<Vec<std::ops::Range<usize>>> = Mutex::new(Vec::new());
    let next_pos = AtomicUsize::new(0);
    let worker_ids = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    // Lock-free earliest failing original task index (`usize::MAX` = none).
    let first_fail_idx = AtomicUsize::new(usize::MAX);
    // The earliest failure found: task index and message.
    let failure: Mutex<Option<(usize, Error)>> = Mutex::new(None);
    // Every failing position, for the grouped-failure fallback below.
    let failing: Mutex<Vec<usize>> = Mutex::new(Vec::new());
    // Tasks that hit the lower recursion limit of worker threads.
    let retry: Mutex<Vec<usize>> = Mutex::new(Vec::new());
    // Which original declarations were actually checked (not skipped
    // after a failure, not deduped), for the grouped-failure fallback.
    let checked: Vec<AtomicU64> = if grouping {
        (0..tasks.len().div_ceil(64))
            .map(|_| AtomicU64::new(0))
            .collect()
    } else {
        Vec::new()
    };
    let mark_checked = |orig: usize| {
        if grouping {
            checked[orig >> 6].fetch_or(1u64 << (orig & 63), Relaxed);
        }
    };
    let orig_at = |index: usize| -> usize {
        if grouping {
            orig_of[index] as usize
        } else {
            index
        }
    };
    let first_failure = || {
        let v = first_fail_idx.load(Relaxed);
        (v != usize::MAX).then_some(v)
    };
    let fail = |index: usize, err: Error| {
        failing.lock().unwrap().push(index);
        let orig = orig_at(index);
        first_fail_idx.fetch_min(orig, Relaxed);
        let mut failure = failure.lock().unwrap();
        if failure.as_ref().is_none_or(|(first, _)| orig < *first) {
            let line = tasks[index].line;
            *failure = Some((orig, err.with_prefix(&format!("line {line}: "))));
        }
    };
    let force = force_count;
    let worker_count = if force {
        threads.min(tasks.len().max(1))
    } else {
        threads.min(tasks.len().div_ceil(64).max(1))
    };
    #[cfg(feature = "attribution")]
    crate::attribution::memory(serde_json::json!({
        "event":"scheduler", "workers":worker_count, "tasks":tasks.len(),
        "task_bytes":tasks.capacity() * size_of::<Task>(),
    }));
    let active_lo: Vec<AtomicUsize> = (0..worker_count).map(|_| AtomicUsize::new(usize::MAX)).collect();
    let active_hi: Vec<AtomicUsize> = (0..worker_count).map(|_| AtomicUsize::new(0)).collect();
    // Gap eviction: whenever ~1M expressions have been checked across all
    // workers, evict every range in `[EVICT_PRELUDE_IE .. max_claimed]` that
    // lies outside all workers' active `[lo..hi]` windows. This drops both
    // completed gaps behind fast workers (even if one worker stalls on a slow
    // proof) AND earlier cold pages re-faulted by cross-module unfolds.
    const WAVE_ALIGN: usize = 65_536;
    const EVICT_MARGIN_IE: usize = WAVE_ALIGN;
    const EVICT_STEP_IE: usize = WAVE_ALIGN;
    let arena_total = seed.arena_nodes();
    let evict_start = seed.evict_start_ie().max(WAVE_ALIGN).min(arena_total);
    // Half of the arena's bytes. Less than the 560 MiB makes mathlib read the
    // same pages again and again: with 320 MiB it took 8 % longer.
    let file_budget = (arena_total * 8).min(560 << 20);
    let max_claimed_ie = AtomicUsize::new(evict_start);
    let checked_since_evict = AtomicUsize::new(0);
    let evict_lock = Mutex::new((evict_start, 0u32));
    let metas_filled_to = Mutex::new(evict_start);
    if use_sliding && !eager_metas && seed.evict_start_ie() == 0 {
        // Uncompacted arena: fill prelude metadata once before workers start.
        seed.fill_arena_metas_range(0, evict_start);
    }
    if !use_sliding {
        *parts.lock().unwrap() = (0..worker_count)
            .map(|w| tasks.len() * w / worker_count..tasks.len() * (w + 1) / worker_count)
            .collect();
    }
    // Cost-aware runs: a declaration's new-expression span (how far the
    // prefix maximum of its type/value roots advances) predicts its check
    // cost far better than a declaration count does (std: correlation
    // 0.86; the top 100 declarations are 13% of the work). Partition the
    // file-order tasks into runs of roughly equal total span, so expensive
    // regions form short runs and cheap regions long ones: no run holds a
    // large share of the work, which is what strands the tail, and a
    // worker switches runs less often in cheap regions. Only the boundaries are
    // kept. Lazy theorems carry no value span, so an input whose spans
    // are mostly absent keeps count-based claiming.
    let run_bounds: Vec<usize> = if use_sliding && !force && grouping && worker_count > 1 && tasks.len() >= 10_000 {
        let total_span: usize = task_spans.iter().map(|&s| s as usize).sum();
        if total_span >= tasks.len() * 16 {
            let target = (total_span / (worker_count * 4)).clamp(8_192, 524_288);
            let mut bounds = vec![0usize];
            let mut acc = 0usize;
            for (i, &span) in task_spans.iter().enumerate() {
                acc += span as usize;
                let run_len = i + 1 - bounds[bounds.len() - 1];
                if (acc >= target && run_len >= 16) || run_len >= 8_192 {
                    if i + 1 < tasks.len() {
                        bounds.push(i + 1);
                    }
                    acc = 0;
                }
            }
            if *bounds.last().unwrap() != tasks.len() {
                bounds.push(tasks.len());
            }
            bounds
        } else {
            Vec::new()
        }
    } else if use_sliding && !force && worker_count > 1 && tasks.len() >= 10_000 {
        let total_span = tasks.iter().map(|task| task.max_expr_index()).max().unwrap_or(0);
        if total_span >= tasks.len() * 16 {
            // About four runs per worker: every run switch repeats work
            // the previous worker had cached, so longer runs cut total
            // steps (paired A/B, 5 reps each: std t8 -0.84%, t4 -0.66%;
            // init t4 about -0.8%). Four was chosen over eight only
            // after work stealing landed: simulating claim+steal over
            // per-declaration t1 steps, the makespan imbalance at four
            // runs stays at 0.1-0.6% on init/std at t4/t8 (stealing the
            // later half of the longest held run absorbs the tail that
            // four runs would otherwise strand at 11-16%). Two runs
            // gained nothing further on init or std t4.
            let target = (total_span / (worker_count * 4)).clamp(8_192, 524_288);
            let mut bounds = vec![0usize];
            let mut acc = 0usize;
            let mut prefix_max = 0usize;
            for (i, task) in tasks.iter().enumerate() {
                let m = task.max_expr_index();
                acc += m.saturating_sub(prefix_max);
                prefix_max = prefix_max.max(m);
                let run_len = i + 1 - bounds[bounds.len() - 1];
                if (acc >= target && run_len >= 16) || run_len >= 8_192 {
                    if i + 1 < tasks.len() {
                        bounds.push(i + 1);
                    }
                    acc = 0;
                }
            }
            if *bounds.last().unwrap() != tasks.len() {
                bounds.push(tasks.len());
            }
            bounds
        } else {
            Vec::new()
        }
    } else {
        Vec::new()
    };
    drop(task_spans);
    // Grouped tasks are scattered over the whole arena, so the
    // claim-driven eviction below (keyed on how far claims have
    // advanced) never fires again once a grouped run touches the end
    // of the arena. Instead each worker publishes a window around its
    // current declaration and, when resident file pages exceed the
    // budget, evicts everything outside the workers' windows.
    let grouped_evict = |worker: usize, index: usize| {
        const WINDOW_IE: usize = 1 << 16;
        let m = tasks[index].max_expr_index();
        active_lo[worker].store(
            m.saturating_sub(WINDOW_IE).max(evict_start),
            std::sync::atomic::Ordering::Release,
        );
        active_hi[worker].store(
            (m + WINDOW_IE).min(arena_total),
            std::sync::atomic::Ordering::Release,
        );
        if crate::arena::interner::resident_file_bytes()
            .is_none_or(|bytes| bytes <= file_budget)
        {
            return;
        }
        let Ok(_guard) = evict_lock.try_lock() else {
            return;
        };
        let mut busy = [(0usize, 0usize); 32];
        let mut n_busy = 0usize;
        for w in 0..worker_count.min(32) {
            let alo = active_lo[w].load(std::sync::atomic::Ordering::Acquire);
            let ahi = active_hi[w].load(std::sync::atomic::Ordering::Acquire);
            if alo < ahi {
                busy[n_busy] = (alo, ahi);
                n_busy += 1;
            }
        }
        busy[..n_busy].sort_unstable();
        let mut cursor = evict_start;
        for &(alo, ahi) in &busy[..n_busy] {
            if alo > cursor {
                seed.evict_arena_range(cursor, alo & !511);
            }
            cursor = cursor.max(ahi);
        }
        if arena_total > cursor {
            seed.evict_arena_range(cursor, arena_total & !511);
        }
    };
    let claim = |worker: usize, size: usize| -> Option<std::ops::Range<usize>> {
        #[cfg(feature = "attribution")]
        let wait = std::time::Instant::now();
        if use_sliding {
            loop {
                let cur = next_pos.load(Relaxed);
                if cur >= tasks.len() {
                    active_lo[worker].store(usize::MAX, Relaxed);
                    active_hi[worker].store(0, Relaxed);
                    return None;
                }
                let rem = tasks.len() - cur;
                let small_file = tasks.len() < 10_000;
                let step = if !run_bounds.is_empty() {
                    // Claims always land on a run boundary.
                    match run_bounds.binary_search(&cur) {
                        Ok(i) if i + 1 < run_bounds.len() => run_bounds[i + 1] - cur,
                        _ => size.min(rem),
                    }
                } else if small_file && rem <= worker_count * 128 {
                    1
                } else if !small_file && rem <= worker_count * 4 {
                    1
                } else if rem < size * worker_count * 2 {
                    let min_step = if small_file { 1 } else { 16 };
                    let div = if small_file { 4 } else { 2 };
                    (rem / (worker_count * div)).max(min_step).min(size)
                } else {
                    size
                }
                .min(rem);
                if next_pos
                    .compare_exchange_weak(cur, cur + step, Relaxed, Relaxed)
                    .is_ok()
                {
                    let mut max_proof_ie = 0usize;
                    for task in &tasks[cur..cur + step] {
                        let m = task.max_expr_index();
                        if m >= evict_start && m > max_proof_ie {
                            max_proof_ie = m;
                        }
                    }
                    let delta = if max_proof_ie >= evict_start {
                        let hi_ie = max_proof_ie
                            .saturating_add(1)
                            .next_multiple_of(WAVE_ALIGN)
                            .min(arena_total);
                        let prev_max = max_claimed_ie.fetch_max(hi_ie, Relaxed);
                        let lo_ie = prev_max
                            .min(hi_ie)
                            .saturating_sub(EVICT_MARGIN_IE)
                            .max(evict_start);
                        active_lo[worker].store(lo_ie, std::sync::atomic::Ordering::Release);
                        active_hi[worker].store(hi_ie, std::sync::atomic::Ordering::Release);
                        if !eager_metas && !grouping {
                            let fill_range = {
                                let mut filled = metas_filled_to.lock().unwrap();
                                if hi_ie > *filled {
                                    let from = *filled;
                                    *filled = hi_ie;
                                    Some((from, hi_ie))
                                } else {
                                    None
                                }
                            };
                            if let Some((from, to)) = fill_range {
                                seed.fill_arena_metas_range(from, to);
                            }
                        }
                        hi_ie.saturating_sub(prev_max)
                    } else {
                        active_lo[worker].store(usize::MAX, std::sync::atomic::Ordering::Release);
                        active_hi[worker].store(0, std::sync::atomic::Ordering::Release);
                        0
                    };
                    let due = delta > 0
                        && checked_since_evict.fetch_add(delta, Relaxed) + delta >= EVICT_STEP_IE;
                    // One worker's arena is not split: what it reads again
                    // lies among the proofs behind it, and is evicted once
                    // that is too much.
                    let over = worker_count == 1
                        && crate::arena::interner::resident_file_bytes()
                            .map_or(due, |bytes| bytes > file_budget);
                    if (due || over)
                        && let Ok(mut evicted_floor) = evict_lock.try_lock()
                    {
                        checked_since_evict.store(0, Relaxed);
                        let limit = max_claimed_ie.load(Relaxed);
                        let mut busy = [(0usize, 0usize); 32];
                        let mut n_busy = 0usize;
                        for w in 0..worker_count.min(32) {
                            let alo = active_lo[w].load(std::sync::atomic::Ordering::Acquire);
                            let ahi = active_hi[w].load(std::sync::atomic::Ordering::Acquire);
                            if alo < ahi {
                                busy[n_busy] = (alo, ahi);
                                n_busy += 1;
                            }
                        }
                        busy[..n_busy].sort_unstable();
                        let (ref mut evicted_floor, ref mut sweep_count) = *evicted_floor;
                        *sweep_count = sweep_count.wrapping_add(1);
                        let full_sweep = if worker_count == 1 {
                            over
                        } else if arena_total >= 100_000_000 {
                            (*sweep_count & 3) == 0
                        } else {
                            (*sweep_count & 7) == 0
                        };
                        if *sweep_count % 4 == 0 {
                            seed.evict_name_text();
                            // SAFETY: `tasks` is alive and only read.
                            unsafe { task_pages.evict() };
                        }
                        let floor = if full_sweep { evict_start } else { *evicted_floor };
                        let safe_prefix = if n_busy > 0 {
                            busy[0].0.min(limit)
                        } else {
                            limit
                        } & !511;
                        let mut cursor = floor;
                        if safe_prefix > cursor {
                            seed.evict_arena_range(cursor, safe_prefix);
                            if safe_prefix > *evicted_floor {
                                *evicted_floor = safe_prefix;
                            }
                            cursor = safe_prefix;
                        }
                        for &(alo, ahi) in &busy[..n_busy] {
                            let end = alo.min(limit) & !511;
                            if end > cursor {
                                seed.evict_arena_range(cursor, end);
                            }
                            cursor = cursor.max(ahi);
                        }
                        if limit > cursor {
                            let end = limit & !511;
                            if end > cursor {
                                seed.evict_arena_range(cursor, end);
                            }
                        }
                    }
                    #[cfg(feature = "attribution")]
                    crate::attribution::queued(wait.elapsed().as_nanos() as u64);
                    return Some(cur..cur + step);
                }
            }
        }
        let mut parts = parts.lock().unwrap();
        #[cfg(feature = "attribution")]
        crate::attribution::queued(wait.elapsed().as_nanos() as u64);
        if parts[worker].is_empty() {
            let (victim, len) = parts
                .iter()
                .map(|part| part.len())
                .enumerate()
                .max_by_key(|&(_, len)| len)?;
            if len == 0 {
                return None;
            }
            #[cfg(feature = "attribution")]
            crate::attribution::stolen();
            let part = parts[victim].clone();
            let mid = part.start + len / 2;
            parts[victim] = part.start..mid;
            parts[worker] = mid..part.end;
        }
        let part = parts[worker].clone();
        let end = part.start + size.min(part.len());
        parts[worker] = end..part.end;
        Some(part.start..end)
    };
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        unsafe extern "C" {
            fn malloc_trim(pad: usize) -> std::ffi::c_int;
        }
        unsafe {
            malloc_trim(0);
        }
    }
    // What each worker still holds of the run it claimed, as `start << 32 | end`.
    // Once no run is left to claim, an idle worker takes the later half of the
    // longest: a single declaration can take most of a second, and the rest of
    // its run would wait for it.
    let held: Vec<AtomicU64> = (0..worker_count).map(|_| AtomicU64::new(0)).collect();
    let pack = |start: usize, end: usize| (start as u64) << 32 | end as u64;
    let unpack = |run: u64| ((run >> 32) as usize, run as u32 as usize);
    let next_held = |worker: usize| -> Option<usize> {
        let mut run = held[worker].load(Relaxed);
        loop {
            let (start, end) = unpack(run);
            if start >= end {
                return None;
            }
            match held[worker].compare_exchange_weak(run, pack(start + 1, end), Relaxed, Relaxed) {
                Ok(_) => return Some(start),
                Err(now) => run = now,
            }
        }
    };
    let steal = |worker: usize| -> bool {
        // Shorter runs end before a thief has warmed up.
        const MIN_LEFT: usize = 32;
        loop {
            let (left, victim, run) = held
                .iter()
                .enumerate()
                .map(|(victim, slot)| {
                    let run = slot.load(Relaxed);
                    let (start, end) = unpack(run);
                    (end.saturating_sub(start), victim, run)
                })
                .max()
                .expect("at least one worker");
            if left < MIN_LEFT {
                return false;
            }
            let (start, end) = unpack(run);
            let mid = start + left / 2;
            if held[victim]
                .compare_exchange(run, pack(start, mid), Relaxed, Relaxed)
                .is_ok()
            {
                use std::sync::atomic::Ordering::Release;
                active_lo[worker].store(active_lo[victim].load(Relaxed), Release);
                active_hi[worker].store(active_hi[victim].load(Relaxed), Release);
                held[worker].store(pack(mid, end), Relaxed);
                return true;
            }
        }
    };
    let next_slice = AtomicUsize::new(0);
    let finished = (Mutex::new(0usize), std::sync::Condvar::new());
    let panicked = std::sync::atomic::AtomicBool::new(false);
    struct FinishGuard<'a> {
        finished: &'a (Mutex<usize>, std::sync::Condvar),
        panicked: &'a std::sync::atomic::AtomicBool,
        total: usize,
    }
    impl Drop for FinishGuard<'_> {
        fn drop(&mut self) {
            let is_panic = std::thread::panicking();
            if is_panic {
                self.panicked.store(true, Relaxed);
            }
            let (lock, cvar) = self.finished;
            let mut count = lock.lock().unwrap_or_else(|e| e.into_inner());
            *count += 1;
            if *count == self.total || is_panic {
                cvar.notify_one();
            }
        }
    }
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..worker_count)
            .map(|_| {
                std::thread::Builder::new()
                    .stack_size(WORKER_STACK)
                    .spawn_scoped(scope, || {
                        crate::sampler::register();
                        let _guard = FinishGuard {
                            finished: &finished,
                            panicked: &panicked,
                            total: worker_count,
                        };
                        diag::worker_thread();
                        // Small arenas compute metadata eagerly; large arenas
                        // compute it lazily on demand so completed pages can be
                        // evicted behind the file-order sliding window.
                        if eager_metas {
                            seed.fill_arena_metas(next_slice.fetch_add(1, Relaxed), worker_count);
                        }
                        let mut kernel = Some(Kernel::from_seed(&seed, Some(WORKER_RECURSION)));
                        let mut since_renewal = 0;
                        // Each worker takes runs of consecutive declarations,
                        // which share the most work (`Kernel::session`),
                        // shrinking dynamically near the tail to avoid stragglers.
                        let worker = worker_ids.fetch_add(1, Relaxed);
                        #[cfg(feature = "attribution")]
                        crate::attribution::worker(worker);
                        let default_chunk = if use_sliding {
                            // Every switch to a distant run repeats work that the
                            // worker before it had cached, so runs are long.
                            if tasks.len() < 10_000 {
                                (tasks.len() / (worker_count * 24)).clamp(16, 768)
                            } else if worker_count == 1 {
                                // Often enough to look at `file_budget`.
                                64
                            } else {
                                (tasks.len() / (worker_count * 6)).clamp(64, 1024)
                            }
                        } else {
                            16
                        };
                        let chunk = if force { 1 } else { default_chunk };
                        let mut local_done = 0usize;
                        let mut prev_orig: Option<u32> = None;
                        let cost = crate::declcost::enabled().then(crate::declcost::Counter::new);
                        let mut costs = Vec::new();
                        loop {
                            if panicked.load(Relaxed) {
                                break;
                            }
                            let mut stolen = false;
                            let next = next_held(worker).or_else(|| {
                                if local_done > 0 {
                                    done.fetch_add(local_done, Relaxed);
                                    local_done = 0;
                                }
                                #[cfg(feature = "attribution")]
                                let claim_time = std::time::Instant::now();
                                let claimed = claim(worker, chunk).unwrap_or(0..0);
                                held[worker].store(pack(claimed.start, claimed.end), Relaxed);
                                #[cfg(feature = "attribution")]
                                crate::attribution::claimed(claimed.len(), claim_time.elapsed().as_nanos() as u64);
                                if claimed.is_empty() {
                                    stolen = steal(worker);
                                }
                                next_held(worker)
                            });
                            let Some(pos) = next else {
                                // Others may have taken all it stole.
                                if stolen {
                                    continue;
                                }
                                break;
                            };
                            let index = pos;
                            // A fresh kernel now and then frees what the old
                            // one accumulated (caches, interned levels). What
                            // is stolen comes before declarations this worker
                            // has checked, so it starts from nothing, not even
                            // the values that a renewal keeps.
                            since_renewal += 1;
                            let renewal = if tasks.len() > 200_000 {
                                LARGE_RENEWAL
                            } else {
                                RENEWAL
                            };
                            // A group boundary: the visibility limit
                            // regresses, so order-sensitive caches are
                            // cleared below before checking.
                            let descent = grouping
                                && prev_orig.is_some_and(|p| orig_of[index] < p);
                            if grouping {
                                prev_orig = Some(orig_of[index]);
                            }
                            if grouping && local_done % 64 == 0 {
                                grouped_evict(worker, index);
                            }
                            if since_renewal > renewal || stolen {
                                since_renewal = 0;
                                #[cfg(feature = "attribution")]
                                if let Some(old) = kernel.as_ref() {
                                    crate::attribution::memory(serde_json::json!({
                                        "event":"clear", "reason":"worker_renewal", "worker":worker,
                                        "before":old.profile_tables()
                                    }));
                                }
                                let old = kernel.take();
                                let storage = if stolen {
                                    drop(old);
                                    None
                                } else {
                                    old.map(|mut k| k.take_hc_storage())
                                };
                                #[cfg(all(target_os = "linux", target_env = "gnu"))]
                                {
                                    static TRIM_TICK: std::sync::atomic::AtomicUsize =
                                        std::sync::atomic::AtomicUsize::new(0);
                                    if TRIM_TICK.fetch_add(1, Relaxed) % 4 == 0 {
                                        unsafe extern "C" {
                                            fn malloc_trim(pad: usize) -> std::ffi::c_int;
                                        }
                                        unsafe {
                                            malloc_trim(0);
                                        }
                                    }
                                }
                                let mut fresh = Kernel::from_seed(&seed, Some(WORKER_RECURSION));
                                if let Some(storage) = storage {
                                    fresh.reuse_hc_storage(storage);
                                }
                                kernel = Some(fresh);
                            }
                            let kernel = kernel.as_mut().expect("worker kernel");
                            if descent {
                                kernel.clear_session_caches();
                            }
                            #[cfg(feature = "attribution")]
                            if repeated[index] && let Some(span) = kernel.task_span(&tasks[index]) {
                                crate::attribution::update(|s| s.path = "duplicate");
                                span.finish("skipped", kernel.checkpoint(), || kernel.profile_tables());
                            }
                            if let Some(next_task) = tasks.get(index + 1) {
                                kernel.prefetch_task_roots(next_task);
                            }
                            if orig_at(index) < first_fail_idx.load(Relaxed) && !repeated[index] {
                                let before = cost.as_ref().map(|c| c.read());
                                kernel.set_line(tasks[index].line);
                                let result = kernel.check_task(&tasks[index]);
                                if let (Some(c), Some(before)) = (&cost, before) {
                                    let task = &tasks[index];
                                    let (value, unit) = c.delta(before);
                                    costs.push((task.line, value, task.name.as_str(), unit));
                                }
                                match result {
                                    Ok(()) => mark_checked(orig_at(index)),
                                    Err(err) if err.message == "kernel recursion limit exceeded" => {
                                        retry.lock().unwrap().push(index);
                                    }
                                    Err(err) => {
                                        mark_checked(orig_at(index));
                                        fail(index, err);
                                    }
                                }
                            }
                            local_done += 1;
                        }
                        if local_done > 0 {
                            done.fetch_add(local_done, Relaxed);
                        }
                        if cost.is_some() {
                            crate::declcost::record(costs);
                        }
                        #[cfg(feature = "attribution")]
                        crate::attribution::worker_done();
                        crate::profiler::flush_thread();
                    })
                    .expect("cannot start a checker thread")
            })
            .collect();
        let (lock, cvar) = &finished;
        let mut count = lock.lock().unwrap_or_else(|e| e.into_inner());
        while *count < worker_count && !panicked.load(Relaxed) {
            let (guard, timeout) = cvar
                .wait_timeout(count, std::time::Duration::from_secs(1))
                .unwrap_or_else(|e| e.into_inner());
            count = guard;
            if timeout.timed_out() {
                diag::parallel_progress(done.load(Relaxed), tasks.len(), first_failure().is_some());
            }
        }
        drop(count);
        for worker in workers {
            if let Err(payload) = worker.join() {
                std::panic::resume_unwind(payload);
            }
        }
    });
    // A declaration nobody took must not pass for a checked one.
    assert_eq!(done.load(Relaxed), tasks.len(), "declarations lost by the scheduler");
    // Retry with the full recursion limit, on a thread with a full stack.
    let mut retry = retry.into_inner().unwrap();
    retry.sort_unstable_by_key(|&i| orig_at(i));
    for index in retry {
        if first_failure().is_some_and(|first| first < orig_at(index)) {
            break;
        }
        let result = std::thread::scope(|scope| {
            std::thread::Builder::new()
                .stack_size(1024 * 1024 * 1024)
                .spawn_scoped(scope, || {
                    crate::sampler::register();
                    diag::worker_thread();
                    #[cfg(feature = "attribution")]
                    crate::attribution::worker(worker_count);
                    let mut kernel = Kernel::from_seed(&seed, None);
                    kernel.set_line(tasks[index].line);
                    let result = kernel.check_task(&tasks[index]);
                    #[cfg(feature = "attribution")]
                    crate::attribution::worker_done();
                    crate::profiler::flush_thread();
                    result
                })
                .expect("cannot start a checker thread")
                .join()
        });
        match result {
            Ok(Ok(())) => mark_checked(orig_at(index)),
            Ok(Err(err)) => {
                mark_checked(orig_at(index));
                fail(index, err);
            }
            Err(_) => fail(index, Error::new("checker thread panicked".into())),
        }
    }
    // Grouped-failure fallback: checking out of file order can, rarely,
    // reject a declaration that file order accepts (cache state at a
    // group boundary; observed on mathlib.susz). Recheck every failing
    // declaration on a fresh kernel, interleaved in file order with
    // everything the grouped run skipped after its first failure; the
    // first failure in that pass decides the verdict, and accepting
    // requires the whole pass to pass.
    if grouping && first_failure().is_some() {
        let fresh_check = |index: usize| -> std::result::Result<(), Error> {
            std::thread::scope(|scope| {
                std::thread::Builder::new()
                    .stack_size(1024 * 1024 * 1024)
                    .spawn_scoped(scope, || {
                        crate::sampler::register();
                        diag::worker_thread();
                        let mut kernel = Kernel::from_seed(&seed, None);
                        kernel.set_line(tasks[index].line);
                        kernel.check_task(&tasks[index])
                    })
                    .expect("cannot start a checker thread")
                    .join()
                    .unwrap_or_else(|_| Err(Error::new("checker thread panicked".into())))
            })
        };
        let mut failing = failing.into_inner().unwrap();
        failing.sort_unstable_by_key(|&i| orig_of[i]);
        failing.dedup();
        let failing_set: crate::hash::HashSet<usize> = failing.iter().copied().collect();
        // One file-order pass over everything the grouped run did not
        // conclusively check: its failures (rechecked on fresh kernels,
        // so no grouped cache state can reject them again) interleaved
        // with the declarations skipped after the first failure (checked
        // on one ascending kernel). The first failure in file order
        // decides, exactly as an ungrouped run would report it. A
        // deduped declaration needs no recheck: its identical earlier
        // representative is in this pass whenever it was not checked.
        let mut order: Vec<usize> = (0..tasks.len()).collect();
        order.sort_unstable_by_key(|&i| orig_of[i]);
        let mut kernel = Kernel::from_seed(&seed, Some(WORKER_RECURSION));
        let mut since_renewal = 0usize;
        let mut verdict: Option<Error> = None;
        for index in order {
            let orig = orig_of[index] as usize;
            let was_checked =
                (checked[orig >> 6].load(Relaxed) >> (orig & 63)) & 1 == 1;
            if repeated[index] || (was_checked && !failing_set.contains(&index)) {
                continue;
            }
            let result = if failing_set.contains(&index) {
                fresh_check(index)
            } else {
                since_renewal += 1;
                if since_renewal > RENEWAL {
                    since_renewal = 0;
                    let storage = kernel.take_hc_storage();
                    kernel = Kernel::from_seed(&seed, Some(WORKER_RECURSION));
                    kernel.reuse_hc_storage(storage);
                }
                kernel.set_line(tasks[index].line);
                match kernel.check_task(&tasks[index]) {
                    Err(err) if err.message == "kernel recursion limit exceeded" => {
                        fresh_check(index)
                    }
                    other => other,
                }
            };
            if let Err(err) = result {
                verdict = Some(err.with_prefix(&format!("line {}: ", tasks[index].line)));
                break;
            }
        }
        diag::parallel_progress(tasks.len(), tasks.len(), verdict.is_some());
        crate::declcost::write();
        if diag::level() >= diag::BASIC {
            eprintln!("[aitp] {}", crate::kernel::hc_statistics());
        }
        return verdict;
    }
    diag::parallel_progress(tasks.len(), tasks.len(), first_failure().is_some());
    crate::declcost::write();
    if diag::level() >= diag::BASIC {
        eprintln!("[aitp] {}", crate::kernel::hc_statistics());
    }
    failure.into_inner().unwrap().map(|(_, err)| err)
}

/// Worker threads get smaller stacks than the main checker thread, with a
/// recursion limit to match; the rare declaration that needs more is
/// retried with the full limit.
const WORKER_STACK: usize = 512 * 1024 * 1024;
const WORKER_RECURSION: usize = 1 << 17;

#[cfg(test)]
mod tests {
    use super::unindexed_by_default;

    #[test]
    fn unindexed_for_large_parallel_inputs() {
        assert!(unindexed_by_default(12, true, true));
        assert!(unindexed_by_default(12, true, false));
        assert!(!unindexed_by_default(1, true, true));
        assert!(!unindexed_by_default(12, false, true));
    }
}

