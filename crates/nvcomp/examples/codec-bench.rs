//! Real-CAS comparison of the shared runtime against independent CPU Zstd.
//! Only reads local verified corpus data; never accepts untrusted compressed
//! input for the vendor decoder.
#[path = "codec-bench/reference.rs"]
mod reference;

use gpu_coprocessing::{
    Device, Error, Limits, Memory, Result,
    cuda::{CompletionMode, Cuda},
};
use gpu_coprocessing_nvcomp::{Batch, EncodingOutput, Workload, Zstd};
use reference::Reference;
use std::{
    fs,
    future::Future,
    path::{Path, PathBuf},
    pin::pin,
    sync::Arc,
    task::{Context, Poll, Wake, Waker},
    thread,
    time::{Duration, Instant},
};

struct ThreadWake(thread::Thread);
impl Wake for ThreadWake {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }
}

fn block_on<T>(future: impl Future<Output = T>) -> T {
    let waker = Waker::from(Arc::new(ThreadWake(thread::current())));
    let mut context = Context::from_waker(&waker);
    let mut future = pin!(future);
    loop {
        match future.as_mut().poll(&mut context) {
            Poll::Ready(value) => return value,
            Poll::Pending => thread::park(),
        }
    }
}

#[repr(C)]
struct Timespec {
    seconds: std::ffi::c_long,
    nanos: std::ffi::c_long,
}

unsafe extern "C" {
    fn clock_gettime(clock: i32, time: *mut Timespec) -> i32;
}

fn cpu_time() -> Result<Duration> {
    let mut time = Timespec {
        seconds: 0,
        nanos: 0,
    };
    // SAFETY: Linux CLOCK_PROCESS_CPUTIME_ID, writable native timespec.
    if unsafe { clock_gettime(2, &raw mut time) } != 0 {
        return Err(Error::Driver(std::io::Error::last_os_error().to_string()));
    }
    Ok(Duration::new(
        u64::try_from(time.seconds).map_err(|_| Error::Range)?,
        u32::try_from(time.nanos).map_err(|_| Error::Range)?,
    ))
}

struct Frame {
    raw: Vec<u8>,
    encoded: Vec<u8>,
}

struct Corpus {
    frames: Vec<Frame>,
    raw_bytes: usize,
    objects: usize,
}

impl Corpus {
    fn load(path: &Path, chunk: usize) -> Result<Self> {
        if chunk == 0 {
            return Err(Error::Range);
        }
        let mut files = fs::read_dir(path)
            .map_err(|error| Error::Driver(error.to_string()))?
            .map(|entry| {
                entry
                    .map(|entry| entry.path())
                    .map_err(|error| Error::Driver(error.to_string()))
            })
            .collect::<Result<Vec<_>>>()?;
        files.retain(|file| file.extension().is_some_and(|ext| ext == "bin"));
        files.sort_unstable();
        let mut frames = Vec::new();
        let mut raw_bytes = 0_usize;
        let mut objects = 0;
        let mut cpu = Reference::new()?;
        for file in files {
            let bytes = fs::read(file).map_err(|error| Error::Driver(error.to_string()))?;
            if bytes.is_empty() {
                continue;
            }
            raw_bytes = raw_bytes.checked_add(bytes.len()).ok_or(Error::Range)?;
            objects += 1;
            for raw in bytes.chunks(chunk) {
                let mut encoded = vec![0; cpu.bound(raw.len())];
                let len = cpu.encode(raw, &mut encoded)?;
                encoded.truncate(len);
                frames.push(Frame {
                    raw: raw.to_vec(),
                    encoded,
                });
            }
        }
        if frames.is_empty() {
            return Err(Error::Range);
        }
        Ok(Self {
            frames,
            raw_bytes,
            objects,
        })
    }
}

#[derive(Clone, Copy)]
enum Mode {
    Encode,
    Decode,
}

impl Mode {
    const fn name(self) -> &'static str {
        match self {
            Self::Encode => "encode",
            Self::Decode => "decode",
        }
    }
}

#[derive(Default, Clone, Copy)]
struct Counts {
    compressed: usize,
    stored: usize,
}

impl Counts {
    fn record(&mut self, encoded: usize, plain: usize) {
        self.compressed += encoded;
        self.stored += encoded.min(plain) + 8;
    }

    const fn combine(&mut self, other: Self) {
        self.compressed += other.compressed;
        self.stored += other.stored;
    }
}

fn gpu_batch(
    batch: &mut Batch,
    frames: &[Frame],
    mode: Mode,
    verify: bool,
    reference: Option<&mut Reference>,
) -> Result<Counts> {
    let mut counts = Counts::default();
    match mode {
        Mode::Encode => {
            let lengths = frames
                .iter()
                .map(|frame| frame.raw.len())
                .collect::<Vec<_>>();
            let output = block_on(batch.compress(&lengths, |index, bytes| {
                bytes.copy_from_slice(&frames.get(index).ok_or(Error::Range)?.raw);
                Ok(())
            }))?;
            let mut reference = reference;
            let mut decoded = Vec::new();
            for (index, frame) in frames.iter().enumerate() {
                let encoded = output.frame(index)?;
                counts.record(encoded.len(), frame.raw.len());
                if let Some(cpu) = reference.as_deref_mut() {
                    decoded.resize(frame.raw.len(), 0);
                    if cpu.decode(encoded, &mut decoded)? != frame.raw.len() || decoded != frame.raw
                    {
                        return Err(Error::Driver("GPU encoder reference mismatch".into()));
                    }
                }
            }
            block_on(output.release())?;
        }
        Mode::Decode => {
            let lengths = frames
                .iter()
                .map(|frame| (frame.encoded.len(), frame.raw.len()))
                .collect::<Vec<_>>();
            // SAFETY: all compressed data was produced by the independent
            // trusted CPU Zstd level-1 encoder immediately before this test.
            let output = block_on(unsafe {
                batch.decompress_trusted(&lengths, |index, bytes| {
                    bytes.copy_from_slice(&frames.get(index).ok_or(Error::Range)?.encoded);
                    Ok(())
                })
            })?;
            for (index, frame) in frames.iter().enumerate() {
                let decoded = output.frame(index)?;
                if decoded.len() != frame.raw.len() || (verify && decoded != frame.raw) {
                    return Err(Error::Driver("GPU decoder reference mismatch".into()));
                }
                counts.record(frame.encoded.len(), decoded.len());
            }
            block_on(output.release())?;
        }
    }
    Ok(counts)
}

fn gpu_run(batches: &mut [Batch], corpus: &Corpus, mode: Mode, verify: bool) -> Result<Counts> {
    let slots = batches.len();
    thread::scope(|scope| {
        let handles = batches
            .iter_mut()
            .enumerate()
            .map(|(slot, batch)| {
                scope.spawn(move || {
                    let mut reference = if verify && matches!(mode, Mode::Encode) {
                        Some(Reference::new()?)
                    } else {
                        None
                    };
                    let mut total = Counts::default();
                    let capacity = batch.capacity();
                    for frames in corpus.frames.chunks(capacity).skip(slot).step_by(slots) {
                        total.combine(gpu_batch(batch, frames, mode, verify, reference.as_mut())?);
                    }
                    Ok(total)
                })
            })
            .collect::<Vec<_>>();
        let mut total = Counts::default();
        for handle in handles {
            total.combine(handle.join().map_err(|_| Error::Closed)??);
        }
        Ok(total)
    })
}

fn cpu_run(corpus: &Corpus, mode: Mode, chunk: usize) -> Result<Counts> {
    let mut cpu = Reference::new()?;
    let mut scratch = vec![0; cpu.bound(chunk).max(chunk)];
    let mut counts = Counts::default();
    for frame in &corpus.frames {
        match mode {
            Mode::Encode => {
                let len = cpu.encode(&frame.raw, &mut scratch)?;
                counts.record(len, frame.raw.len());
            }
            Mode::Decode => {
                let len = cpu.decode(&frame.encoded, &mut scratch)?;
                if len != frame.raw.len() {
                    return Err(Error::Driver("CPU decode size mismatch".into()));
                }
                counts.record(frame.encoded.len(), len);
            }
        }
    }
    Ok(counts)
}

fn measured(
    label: &str,
    mode: Mode,
    round: usize,
    corpus: &Corpus,
    run: impl FnOnce() -> Result<Counts>,
) -> Result<()> {
    let cpu = cpu_time()?;
    let start = Instant::now();
    let result = run()?;
    let wall = start.elapsed();
    let cpu = cpu_time()?.checked_sub(cpu).ok_or(Error::Range)?;
    println!(
        "{label},{},{round},{},{},{},{},{},{:.6},{:.6}",
        mode.name(),
        corpus.objects,
        corpus.frames.len(),
        corpus.raw_bytes,
        result.compressed,
        result.stored + corpus.objects * 32,
        wall.as_secs_f64(),
        cpu.as_secs_f64()
    );
    Ok(())
}

struct Config {
    library: PathBuf,
    corpus: PathBuf,
    chunk: usize,
    capacity: usize,
    slots: usize,
    rounds: usize,
    workload: Workload,
    output: EncodingOutput,
    completion: CompletionMode,
}

impl Config {
    fn parse() -> Result<Self> {
        let mut args = std::env::args_os().skip(1);
        let library = args.next().ok_or(Error::Range)?.into();
        let corpus = args.next().ok_or(Error::Range)?.into();
        let mut number = || {
            args.next()
                .ok_or(Error::Range)?
                .into_string()
                .map_err(|_| Error::Range)?
                .parse::<usize>()
                .map_err(|_| Error::Range)
        };
        let chunk = number()?;
        let capacity = number()?;
        let slots = number()?;
        let rounds = number()?;
        let workload = args
            .next()
            .map(|value| value.into_string().map_err(|_| Error::Range))
            .transpose()?;
        let workload = match workload.as_deref() {
            None | Some("both") => Workload::Both,
            Some("encode") => Workload::Encode,
            Some("decode") => Workload::TrustedDecode,
            _ => return Err(Error::Range),
        };
        let output = match args
            .next()
            .map(|value| value.into_string().map_err(|_| Error::Range))
            .transpose()?
            .as_deref()
        {
            None | Some("scatter") => EncodingOutput::Scatter,
            Some("compact") => EncodingOutput::Compact,
            Some("mapped") => EncodingOutput::Mapped,
            _ => return Err(Error::Range),
        };
        let completion = match args
            .next()
            .map(|value| value.into_string().map_err(|_| Error::Range))
            .transpose()?
            .as_deref()
        {
            None | Some("callback") => CompletionMode::Callback,
            Some("event") => CompletionMode::Event,
            Some(interval) => {
                let (initial, maximum) = interval.split_once(':').unwrap_or((interval, interval));
                CompletionMode::Query {
                    initial: Duration::from_micros(initial.parse().map_err(|_| Error::Range)?),
                    maximum: Duration::from_micros(maximum.parse().map_err(|_| Error::Range)?),
                }
            }
        };
        if chunk == 0 || capacity == 0 || slots == 0 || rounds == 0 || args.next().is_some() {
            return Err(Error::Range);
        }
        Ok(Self {
            library,
            corpus,
            chunk,
            capacity,
            slots,
            rounds,
            workload,
            output,
            completion,
        })
    }
}

fn main() -> Result<()> {
    let config = Config::parse()?;
    let corpus = Corpus::load(&config.corpus, config.chunk)?;
    // SAFETY: explicit local vendor library from the trusted SDK distribution.
    let codec = unsafe { Zstd::load(&config.library) }?;
    let device = Device::open(
        Limits {
            memory: Memory {
                host: 512 * 1024 * 1024,
                device: 2 * 1024 * 1024 * 1024,
            },
            pending: config.slots.checked_mul(8).ok_or(Error::Range)?,
            streams: config.slots,
        },
        move |_| Cuda::open_with_completion(0, config.completion),
    )?;
    let mut batches = (0..config.slots)
        .map(|_| {
            block_on(codec.batch(
                &device,
                config.capacity,
                config.chunk,
                config.workload,
                config.output,
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    let stats = device.statistics()?.wait()?;
    eprintln!(
        "arenas={} chunk={} frames={} output={:?} completion={:?} pinned={} device={}",
        config.slots,
        config.chunk,
        config.capacity,
        config.output,
        config.completion,
        stats.reserved.host,
        stats.reserved.device
    );
    let modes: &[Mode] = match config.workload {
        Workload::Encode => &[Mode::Encode],
        Workload::TrustedDecode => &[Mode::Decode],
        Workload::Both => &[Mode::Encode, Mode::Decode],
    };
    // Warm up and verify every reference byte separately from timed runs.
    for &mode in modes {
        let result = gpu_run(&mut batches, &corpus, mode, true)?;
        eprintln!(
            "verified {}: objects={} frames={} stored_bytes={}",
            mode.name(),
            corpus.objects,
            corpus.frames.len(),
            result.stored + corpus.objects * 32
        );
    }
    println!(
        "backend,mode,round,objects,frames,raw_bytes,compressed_bytes,wire_bytes,wall_seconds,cpu_seconds"
    );
    for round in 0..config.rounds {
        for &mode in modes {
            measured("cpu", mode, round, &corpus, || {
                cpu_run(&corpus, mode, config.chunk)
            })?;
            measured("gpu", mode, round, &corpus, || {
                gpu_run(&mut batches, &corpus, mode, false)
            })?;
        }
    }
    eprintln!(
        "peak_in_flight={}",
        device.statistics()?.wait()?.peak_in_flight
    );
    drop(batches);
    device.shutdown()
}
