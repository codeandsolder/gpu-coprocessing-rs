//! Measure the complete runtime fence path independently of codec work.
use gpu_coprocessing::{
    Device, Error, Limits, Memory, Result,
    cuda::{CompletionMode, Cuda, Launch},
};
use std::time::{Duration, Instant};

const NOOP: &str =
    ".version 6.0\n.target sm_50\n.address_size 64\n.visible .entry noop() { ret; }\n";

fn sample(device: &Device<Cuda>, kernels: usize) -> Result<(Duration, Duration, Duration)> {
    let start = Instant::now();
    // SAFETY: the trusted no-op kernel accesses no allocations, takes no
    // arguments, and runs on the runtime-selected stream.
    let (begin, end) = unsafe {
        device.submit(&[], move |cuda, _| {
            let begin = Instant::now();
            for _ in 0..kernels {
                cuda.launch_ptx(
                    NOOP,
                    c"noop",
                    Launch {
                        grid: [1, 1, 1],
                        block: [32, 1, 1],
                        shared_bytes: 0,
                    },
                    &mut [],
                )?;
            }
            Ok((begin, Instant::now()))
        })
    }?
    .wait()?;
    Ok((
        begin.duration_since(start),
        end.duration_since(begin),
        end.elapsed(),
    ))
}

fn percentile(values: &mut [Duration], numerator: usize) -> Result<f64> {
    values.sort_unstable();
    let index = values.len().checked_sub(1).ok_or(Error::Range)? * numerator / 100;
    Ok(values.get(index).ok_or(Error::Range)?.as_secs_f64() * 1e6)
}

const fn query(initial: u64, maximum: u64) -> CompletionMode {
    CompletionMode::Query {
        initial: Duration::from_micros(initial),
        maximum: Duration::from_micros(maximum),
    }
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let rounds: usize = args
        .next()
        .ok_or(Error::Range)?
        .parse()
        .map_err(|_| Error::Range)?;
    if rounds == 0 || args.next().is_some() {
        return Err(Error::Range);
    }
    println!(
        "completion,kernels,samples,queue_p50_us,submit_p50_us,retire_p50_us,retire_p95_us,total_p50_us,total_p95_us"
    );
    for (name, mode) in [
        ("callback", CompletionMode::Callback),
        ("event", CompletionMode::Event),
        ("poll10", query(10, 10)),
        ("poll50", query(50, 50)),
        ("poll200", query(200, 200)),
        ("adaptive200", query(10, 200)),
        ("adaptive1000", query(10, 1000)),
    ] {
        let device = Device::open(
            Limits {
                memory: Memory { host: 0, device: 0 },
                pending: 4,
                streams: 1,
            },
            move |_| Cuda::open_with_completion(0, mode),
        )?;
        for kernels in [0, 1, 4, 16] {
            for _ in 0..16 {
                sample(&device, kernels)?;
            }
            let (mut queue, mut submit, mut retire, mut total) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for _ in 0..rounds {
                let (q, s, r) = sample(&device, kernels)?;
                queue.push(q);
                submit.push(s);
                retire.push(r);
                total.push(q + s + r);
            }
            println!(
                "{name},{kernels},{rounds},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2}",
                percentile(&mut queue, 50)?,
                percentile(&mut submit, 50)?,
                percentile(&mut retire, 50)?,
                percentile(&mut retire, 95)?,
                percentile(&mut total, 50)?,
                percentile(&mut total, 95)?
            );
        }
        device.shutdown()?;
    }
    Ok(())
}
