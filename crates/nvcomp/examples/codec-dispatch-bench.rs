//! Calibrate actual CPU and GPU service costs, then compare bounded mixed
//! cross-blob execution with CPU-only execution on the same independent frames.
#[path = "codec-bench/host.rs"]
mod host;
#[path = "codec-bench/reference.rs"]
mod reference;

use gpu_coprocessing::{
    Device, Error, Memory, Result,
    cuda::{CompletionMode, Cuda},
    dispatch::{
        self, EncodedFrame, Encoder, Executor, FrameResult, Kind, Placement, Profile, Request,
        Sample, Worker,
    },
};
use gpu_coprocessing_nvcomp::{Batch, EncodingOutput, Workload, Zstd};
use host::{block_on, cpu_time};
use reference::Reference;
use std::{
    fs,
    path::{Path, PathBuf},
    sync::{Condvar, Mutex},
    thread,
    time::{Duration, Instant},
};

struct Cpu(Reference);
impl Encoder for Cpu {
    fn encode(&mut self, frames: &[&[u8]]) -> Result<Vec<Vec<u8>>> {
        frames
            .iter()
            .map(|frame| {
                let mut out = vec![0; self.0.bound(frame.len())];
                let len = self.0.encode(frame, &mut out)?;
                out.truncate(len);
                Ok(out)
            })
            .collect()
    }
}

struct Config {
    library: PathBuf,
    corpus: PathBuf,
    chunk: usize,
    capacity: usize,
    cpu_workers: usize,
    gpu_workers: usize,
    producers: usize,
    burst: usize,
    rounds: usize,
    deadline: Option<Duration>,
    completion: CompletionMode,
    calibration_parallelism: usize,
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
        let cpu_workers = number()?;
        let gpu_workers = number()?;
        let producers = number()?;
        let burst = number()?;
        let rounds = number()?;
        let deadline = number()?;
        let deadline = if deadline == 0 {
            None
        } else {
            Some(Duration::from_millis(
                u64::try_from(deadline).map_err(|_| Error::Range)?,
            ))
        };
        let mode = args
            .next()
            .ok_or(Error::Range)?
            .into_string()
            .map_err(|_| Error::Range)?;
        let completion = match mode.as_str() {
            "callback" => CompletionMode::Callback,
            "event" => CompletionMode::Event,
            "query" => CompletionMode::Query {
                initial: Duration::from_micros(10),
                maximum: Duration::from_micros(200),
            },
            _ => return Err(Error::Range),
        };
        let calibration_parallelism = args
            .next()
            .map(|value| {
                value
                    .into_string()
                    .map_err(|_| Error::Range)?
                    .parse::<usize>()
                    .map_err(|_| Error::Range)
            })
            .transpose()?
            .unwrap_or(0);
        if calibration_parallelism > gpu_workers
            || [
                chunk,
                capacity,
                cpu_workers,
                gpu_workers,
                producers,
                burst,
                rounds,
            ]
            .contains(&0)
            || args.next().is_some()
        {
            return Err(Error::Range);
        }
        Ok(Self {
            library,
            corpus,
            chunk,
            capacity,
            cpu_workers,
            gpu_workers,
            producers,
            burst,
            rounds,
            deadline,
            completion,
            calibration_parallelism,
        })
    }
}

fn load(path: &Path, chunk: usize) -> Result<Vec<Box<[u8]>>> {
    let mut files = fs::read_dir(path)
        .map_err(|error| driver(&error))?
        .map(|e| e.map(|e| e.path()).map_err(|error| driver(&error)))
        .collect::<Result<Vec<_>>>()?;
    files.retain(|p| p.extension().is_some_and(|e| e == "bin"));
    files.sort_unstable();
    let mut frames = Vec::new();
    for path in files {
        let bytes = fs::read(path).map_err(|error| driver(&error))?;
        frames.extend(bytes.chunks(chunk).map(|p| p.to_vec().into_boxed_slice()));
    }
    if frames.is_empty() {
        return Err(Error::Range);
    }
    Ok(frames)
}

fn driver(error: &std::io::Error) -> Error {
    Error::Driver(error.to_string())
}

fn quantile(values: &mut [Duration], percent: usize) -> Result<Duration> {
    values.sort_unstable();
    let index = values
        .len()
        .checked_sub(1)
        .ok_or(Error::Range)?
        .checked_mul(percent)
        .ok_or(Error::Range)?
        / 100;
    values.get(index).copied().ok_or(Error::Range)
}
fn millis(time: Duration) -> f64 {
    time.as_secs_f64() * 1000.0
}

fn arena(device: &Device<Cuda>, codec: Zstd, config: &Config) -> Result<Batch> {
    block_on(codec.batch(
        device,
        config.capacity,
        config.chunk,
        Workload::Encode,
        EncodingOutput::Mapped,
    ))
}

fn verify(reference: &mut Reference, plain: &[u8], encoded: &[u8]) -> Result<()> {
    let mut decoded = vec![0; plain.len()];
    if reference.decode(encoded, &mut decoded)? != plain.len() || decoded != plain {
        return Err(Error::Driver("dispatch reference mismatch".into()));
    }
    Ok(())
}

struct CalibrationRun {
    output: Vec<Vec<u8>>,
    elapsed: Duration,
}

fn measure_encoder(encoder: &mut impl Encoder, frames: &[&[u8]]) -> Result<CalibrationRun> {
    let start = Instant::now();
    let output = encoder.encode(frames)?;
    Ok(CalibrationRun {
        output,
        elapsed: start.elapsed(),
    })
}

fn measure_gpu(arenas: &mut [Batch], batches: &[Vec<&[u8]>]) -> Result<Vec<CalibrationRun>> {
    if arenas.len() != batches.len() {
        return Err(Error::Range);
    }
    if let ([arena], [frames]) = (&mut *arenas, batches) {
        return Ok(vec![measure_encoder(arena, frames)?]);
    }
    // Release every worker together only after all have been created.
    // If thread creation fails, wake and abort the already-created workers.
    let gate = (Mutex::new(None), Condvar::new());
    thread::scope(|scope| {
        let mut handles = Vec::with_capacity(arenas.len());
        let mut failure = None;
        for (arena, frames) in arenas.iter_mut().zip(batches) {
            let gate = &gate;
            match thread::Builder::new().spawn_scoped(scope, move || {
                let ready = gate.0.lock().map_err(|_| Error::Closed)?;
                let ready = gate
                    .1
                    .wait_while(ready, |ready| ready.is_none())
                    .map_err(|_| Error::Closed)?;
                if *ready != Some(true) {
                    return Err(Error::Closed);
                }
                drop(ready);
                measure_encoder(arena, frames)
            }) {
                Ok(handle) => handles.push(handle),
                Err(error) => {
                    failure = Some(driver(&error));
                    break;
                }
            }
        }
        *gate.0.lock().map_err(|_| Error::Closed)? = Some(failure.is_none());
        gate.1.notify_all();
        if let Some(error) = failure {
            return Err(error);
        }
        handles
            .into_iter()
            .map(|handle| handle.join().map_err(|_| Error::Closed)?)
            .collect()
    })
}

fn calibrate(
    corpus: &[Box<[u8]>],
    sizes: &[usize],
    counts: &[usize],
    kind: Kind,
    parallelism: usize,
    mut measure: impl FnMut(&[Vec<&[u8]>]) -> Result<Vec<CalibrationRun>>,
) -> Result<Profile> {
    let mut reference = Reference::new()?;
    let mut samples = Vec::new();
    for &size in sizes {
        let parts = corpus
            .iter()
            .flat_map(|frame| frame.chunks(size))
            .filter(|frame| frame.len() == size)
            .collect::<Vec<_>>();
        if parts.is_empty() {
            return Err(Error::Range);
        }
        for &count in counts {
            let mut wall = Vec::new();
            let mut cpu = Vec::new();
            for round in 0..10 {
                let batches = (0..parallelism)
                    .map(|lane| {
                        (0..count)
                            .map(|i| {
                                parts[((round * parallelism + lane) * count + i) % parts.len()]
                            })
                            .collect::<Vec<_>>()
                    })
                    .collect::<Vec<_>>();
                let process = cpu_time()?;
                let runs = measure(&batches)?;
                let process = cpu_time()?.checked_sub(process).ok_or(Error::Range)?;
                if runs.len() != batches.len() {
                    return Err(Error::Range);
                }
                for (frames, run) in batches.iter().zip(runs) {
                    if run.output.len() != frames.len() {
                        return Err(Error::Range);
                    }
                    for (plain, encoded) in frames.iter().zip(run.output) {
                        verify(&mut reference, plain, &encoded)?;
                    }
                    if round != 0 {
                        wall.push(run.elapsed);
                    }
                }
                if round != 0 {
                    cpu.push(process);
                }
            }
            let median = quantile(&mut wall, 50)?;
            let p90 = quantile(&mut wall, 90)?;
            let service = if kind == Kind::Cpu { median } else { p90 };
            eprintln!(
                "calibration,{kind:?},{parallelism},{count},{size},{:.6},{:.6},{:.6}",
                millis(median),
                millis(p90),
                millis(quantile(&mut cpu, 50)?)
            );
            samples.push(Sample {
                frames: count,
                frame_bytes: size,
                service,
            });
        }
    }
    Profile::new(samples)
}

fn workers(
    config: &Config,
    cpu: &Profile,
    gpu: Option<(&[Profile], &Device<Cuda>, Zstd)>,
) -> Result<Vec<Worker>> {
    let mut workers = (0..config.cpu_workers)
        .map(|_| Worker {
            placement: Placement::Cpu,
            profile: cpu.clone(),
            factory: Box::new(|| Ok(Box::new(Cpu(Reference::new()?)))),
        })
        .collect::<Vec<_>>();
    if let Some((profiles, device, codec)) = gpu {
        let (profile, shared) = profiles.split_first().ok_or(Error::Range)?;
        for index in 0..config.gpu_workers {
            let batch = arena(device, codec, config)?;
            workers.push(Worker {
                placement: Placement::Gpu {
                    // Nonzero calibration argument reproduces the former
                    // independent-arena model for controlled comparison.
                    device: if config.calibration_parallelism == 0 {
                        0
                    } else {
                        index
                    },
                    shared: shared.to_vec(),
                },
                profile: profile.clone(),
                factory: Box::new(move || Ok(Box::new(batch))),
            });
        }
    }
    Ok(workers)
}

fn produce(
    executor: &Executor,
    corpus: &[Box<[u8]>],
    config: &Config,
    producer: usize,
) -> Result<Vec<(usize, FrameResult)>> {
    let mut results = Vec::new();
    let indices = (producer..corpus.len())
        .step_by(config.producers)
        .collect::<Vec<_>>();
    for group in indices.chunks(config.burst) {
        let deadline = config.deadline.and_then(|d| Instant::now().checked_add(d));
        let requests = group
            .iter()
            .map(|&i| Request {
                bytes: corpus[i].clone(),
                deadline,
            })
            .collect();
        let completions = executor.try_submit(requests).map_err(|e| e.error)?;
        for (&index, completion) in group.iter().zip(completions) {
            results.push((index, completion.wait()?));
        }
    }
    Ok(results)
}

fn run(
    executor: &Executor,
    corpus: &[Box<[u8]>],
    config: &Config,
) -> Result<Vec<(usize, FrameResult)>> {
    thread::scope(|scope| {
        let handles = (0..config.producers)
            .map(|producer| scope.spawn(move || produce(executor, corpus, config, producer)))
            .collect::<Vec<_>>();
        let mut output = Vec::new();
        for handle in handles {
            output.extend(handle.join().map_err(|_| Error::Closed)??);
        }
        Ok(output)
    })
}

struct Summary {
    wire: usize,
    gpu: usize,
    latency: Vec<Duration>,
    dwell: Vec<Duration>,
}

impl Summary {
    fn collect(corpus: &[Box<[u8]>], output: Vec<(usize, FrameResult)>) -> Result<Self> {
        let mut summary = Self {
            wire: 0,
            gpu: 0,
            latency: Vec::new(),
            dwell: Vec::new(),
        };
        let mut seen = vec![false; corpus.len()];
        let mut reference = Reference::new()?;
        for (index, result) in output {
            let plain = corpus.get(index).ok_or(Error::Range)?;
            if std::mem::replace(&mut seen[index], true) {
                return Err(Error::Range);
            }
            summary.wire += 8 + match result.frame {
                EncodedFrame::Raw(bytes) => {
                    if &bytes != plain {
                        return Err(Error::Range);
                    }
                    bytes.len()
                }
                EncodedFrame::Compressed(bytes) => {
                    verify(&mut reference, plain, &bytes)?;
                    bytes.len()
                }
            };
            summary.gpu += usize::from(result.kind == Kind::Gpu);
            summary.latency.push(result.latency);
            summary.dwell.push(result.dwell);
        }
        if seen.iter().any(|&v| !v) {
            return Err(Error::Range);
        }
        Ok(summary)
    }
}

fn benchmark(
    label: &str,
    executor: &Executor,
    corpus: &[Box<[u8]>],
    config: &Config,
    round: usize,
) -> Result<()> {
    let raw = corpus.iter().map(|f| f.len()).sum::<usize>();
    let before = executor.statistics();
    let cpu = cpu_time()?;
    let start = Instant::now();
    let output = run(executor, corpus, config)?;
    let wall = start.elapsed();
    let cpu = cpu_time()?.checked_sub(cpu).ok_or(Error::Range)?;
    let after = executor.statistics();
    let mut s = Summary::collect(corpus, output)?;
    if after.frames != 0 || after.bytes != 0 || after.failed_frames != 0 || after.gpu_failures != 0
    {
        return Err(Error::Closed);
    }
    println!(
        "{label},{round},{},{raw},{},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{},{},{},{},{},{},{},{}",
        corpus.len(),
        s.wire,
        wall.as_secs_f64(),
        cpu.as_secs_f64(),
        millis(quantile(&mut s.latency, 50)?),
        millis(quantile(&mut s.latency, 95)?),
        millis(quantile(&mut s.latency, 99)?),
        millis(quantile(&mut s.dwell, 50)?),
        millis(quantile(&mut s.dwell, 95)?),
        millis(quantile(&mut s.dwell, 99)?),
        s.gpu,
        after.gpu_batches - before.gpu_batches,
        after.peak_batch,
        after.late_frames - before.late_frames,
        after.peak_bytes,
        after.gpu_reviews - before.gpu_reviews,
        after.shared_gpu_batches - before.shared_gpu_batches,
        after.peak_gpu_parallelism
    );
    Ok(())
}

fn main() -> Result<()> {
    let config = Config::parse()?;
    let corpus = load(&config.corpus, config.chunk)?;
    // SAFETY: explicitly installed trusted vendor library, used only for encoding.
    let codec = unsafe { Zstd::load(&config.library) }?;
    let completion = config.completion;
    let device = Device::open(
        gpu_coprocessing::Limits {
            memory: Memory {
                host: 512 * 1024 * 1024,
                device: 2 * 1024 * 1024 * 1024,
            },
            pending: config.gpu_workers.checked_mul(8).ok_or(Error::Range)?,
            streams: config.gpu_workers,
        },
        move |_| Cuda::open_with_completion(0, completion),
    )?;
    let mut sizes = vec![
        8192.min(config.chunk),
        32768.min(config.chunk),
        65536.min(config.chunk),
        config.chunk,
    ];
    sizes.sort_unstable();
    sizes.dedup();
    let mut counts = vec![1, 4, 16, 32, 64, config.capacity];
    counts.retain(|&n| n <= config.capacity);
    counts.sort_unstable();
    counts.dedup();
    eprintln!("calibration,kind,parallelism,frames,frame_bytes,median_ms,p90_ms,process_cpu_ms");
    let mut cpu_encoder = Cpu(Reference::new()?);
    let cpu = calibrate(&corpus, &sizes, &[1], Kind::Cpu, 1, |batches| {
        let [frames] = batches else {
            return Err(Error::Range);
        };
        Ok(vec![measure_encoder(&mut cpu_encoder, frames)?])
    })?;
    let levels = if config.calibration_parallelism == 0 {
        1..=config.gpu_workers
    } else {
        config.calibration_parallelism..=config.calibration_parallelism
    };
    let mut gpu = Vec::new();
    for parallelism in levels {
        let mut arenas = (0..parallelism)
            .map(|_| arena(&device, codec, &config))
            .collect::<Result<Vec<_>>>()?;
        gpu.push(calibrate(
            &corpus,
            &sizes,
            &counts,
            Kind::Gpu,
            parallelism,
            |batches| measure_gpu(&mut arenas, batches),
        )?);
    }
    let frames = config
        .producers
        .checked_mul(config.burst)
        .ok_or(Error::Range)?;
    let limits = dispatch::Limits {
        frames,
        bytes: frames.checked_mul(config.chunk).ok_or(Error::Range)?,
        frame_bytes: config.chunk,
        history_weight: 8,
    };
    println!(
        "mode,round,frames,raw_bytes,wire_bytes,wall_seconds,cpu_seconds,latency_p50_ms,latency_p95_ms,latency_p99_ms,dwell_p50_ms,dwell_p95_ms,dwell_p99_ms,gpu_frames,gpu_batches,peak_batch,late_frames,peak_bytes,gpu_reviews,shared_gpu_batches,peak_gpu_parallelism"
    );
    let cpu_only = Executor::new(limits, workers(&config, &cpu, None)?)?;
    let mixed = Executor::new(
        limits,
        workers(&config, &cpu, Some((&gpu, &device, codec)))?,
    )?;
    Summary::collect(&corpus, run(&cpu_only, &corpus, &config)?)?;
    Summary::collect(&corpus, run(&mixed, &corpus, &config)?)?;
    for round in 0..config.rounds {
        let modes = if round % 2 == 0 {
            [("cpu", &cpu_only), ("mixed", &mixed)]
        } else {
            [("mixed", &mixed), ("cpu", &cpu_only)]
        };
        for (label, executor) in modes {
            benchmark(label, executor, &corpus, &config, round)?;
        }
    }
    drop(mixed);
    drop(cpu_only);
    device.shutdown()
}
