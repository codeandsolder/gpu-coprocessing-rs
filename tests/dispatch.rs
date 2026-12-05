use gpu_coprocessing::{
    Error, Result,
    dispatch::{
        EncodedFrame, Encoder, Executor, FrameResult, Kind, Limits, Placement, Profile, Request,
        Sample, Worker,
    },
};
use std::{
    sync::mpsc,
    time::{Duration, Instant},
};

struct Mock {
    calls: mpsc::Sender<Vec<u8>>,
    gate: Option<mpsc::Receiver<()>>,
    fail: bool,
}

impl Encoder for Mock {
    fn encode(&mut self, frames: &[&[u8]]) -> Result<Vec<Vec<u8>>> {
        self.calls
            .send(frames.iter().map(|f| f[0]).collect())
            .map_err(|_| Error::Closed)?;
        if let Some(gate) = &self.gate {
            gate.recv_timeout(Duration::from_secs(3))
                .map_err(|_| Error::Closed)?;
        }
        if self.fail {
            return Err(Error::Driver("mock GPU error".into()));
        }
        Ok(frames
            .iter()
            .map(|f| if f[0] == 0 { f.to_vec() } else { vec![f[0]] })
            .collect())
    }
}

fn sample(frames: usize, millis: u64) -> Sample {
    Sample {
        frames,
        frame_bytes: 64,
        service: Duration::from_millis(millis),
    }
}
fn worker(
    kind: Kind,
    samples: Vec<Sample>,
    calls: mpsc::Sender<Vec<u8>>,
    gate: Option<mpsc::Receiver<()>>,
    fail: bool,
) -> Result<Worker> {
    Ok(Worker {
        placement: match kind {
            Kind::Cpu => Placement::Cpu,
            Kind::Gpu => Placement::Gpu {
                device: 0,
                shared: Vec::new(),
            },
        },
        profile: Profile::new(samples)?,
        factory: Box::new(move || Ok(Box::new(Mock { calls, gate, fail }))),
    })
}
fn limits() -> Limits {
    Limits {
        bytes: 640,
        frames: 10,
        frame_bytes: 64,
        history_weight: 8,
    }
}
fn request(value: u8, deadline: Option<Instant>) -> Request {
    Request {
        bytes: vec![value; 64].into_boxed_slice(),
        deadline,
    }
}
fn submit(
    executor: &Executor,
    requests: Vec<Request>,
) -> Result<Vec<gpu_coprocessing::Completion<FrameResult>>> {
    executor.try_submit(requests).map_err(|e| e.error)
}
fn recv<T>(rx: &mpsc::Receiver<T>) -> Result<T> {
    rx.recv_timeout(Duration::from_secs(3))
        .map_err(|_| Error::Closed)
}

#[test]
fn idle_cpu_and_gpu_batch_skip_expired_request_and_preserve_order() -> Result<()> {
    let (cpu, cpu_rx) = mpsc::channel();
    let (gpu, gpu_rx) = mpsc::channel();
    let (release, gate) = mpsc::channel();
    let executor = Executor::new(
        limits(),
        vec![
            worker(Kind::Cpu, vec![sample(1, 10)], cpu, Some(gate), false)?,
            worker(
                Kind::Gpu,
                vec![sample(1, 20), sample(4, 25)],
                gpu,
                None,
                false,
            )?,
        ],
    )?;
    let mut first = submit(&executor, vec![request(0, None)])?;
    assert_eq!(recv(&cpu_rx)?, vec![0]);
    let requests = vec![
        request(1, Some(Instant::now())),
        request(2, None),
        request(3, None),
        request(4, None),
        request(5, None),
    ];
    let mut results = submit(&executor, requests)?;
    assert_eq!(recv(&gpu_rx)?, vec![2, 3, 4, 5]);
    for (i, completion) in results.drain(1..).enumerate() {
        assert_eq!(
            completion.wait()?.frame,
            EncodedFrame::Compressed(vec![u8::try_from(i + 2).map_err(|_| Error::Range)?])
        );
    }
    assert_eq!(executor.statistics().gpu_frames, 4);
    release.send(()).map_err(|_| Error::Closed)?;
    let raw = first.pop().ok_or(Error::Range)?.wait()?.frame;
    assert_eq!(raw, EncodedFrame::Raw(vec![0; 64].into_boxed_slice()));
    assert_eq!(recv(&cpu_rx)?, vec![1]);
    release.send(()).map_err(|_| Error::Closed)?;
    assert_eq!(
        results.pop().ok_or(Error::Range)?.wait()?.frame,
        EncodedFrame::Compressed(vec![1])
    );
    let stats = executor.statistics();
    assert_eq!(stats.frames, 0);
    assert_eq!(stats.bytes, 0);
    assert_eq!(stats.cpu_frames, 2);
    assert_eq!(stats.gpu_batches, 1);
    assert_eq!(stats.late_frames, 1);
    Ok(())
}

#[test]
fn gpu_failure_requeues_owned_frames_once_and_cpu_remains_available() -> Result<()> {
    let (cpu, cpu_rx) = mpsc::channel();
    let (gpu, gpu_rx) = mpsc::channel();
    let executor = Executor::new(
        limits(),
        vec![
            worker(Kind::Cpu, vec![sample(1, 100)], cpu, None, false)?,
            worker(Kind::Gpu, vec![sample(1, 1), sample(4, 2)], gpu, None, true)?,
        ],
    )?;
    let results = submit(&executor, (1..=4).map(|i| request(i, None)).collect())?;
    assert_eq!(recv(&gpu_rx)?, vec![1, 2, 3, 4]);
    for (i, result) in results.into_iter().enumerate() {
        assert_eq!(
            result.wait()?.frame,
            EncodedFrame::Compressed(vec![u8::try_from(i + 1).map_err(|_| Error::Range)?])
        );
    }
    for i in 1..=4 {
        assert_eq!(recv(&cpu_rx)?, vec![i]);
    }
    let stats = executor.statistics();
    assert_eq!(stats.gpu_failures, 1);
    assert_eq!(stats.cpu_frames, 4);
    assert_eq!(stats.gpu_frames, 0);
    assert_eq!(stats.failed_frames, 0);
    assert_eq!(stats.bytes, 0);
    Ok(())
}

#[test]
fn admission_is_atomic_includes_running_frames_and_returns_input() -> Result<()> {
    let (cpu, cpu_rx) = mpsc::channel();
    let (release, gate) = mpsc::channel();
    let executor = Executor::new(
        Limits {
            bytes: 64,
            frames: 1,
            ..limits()
        },
        vec![worker(
            Kind::Cpu,
            vec![sample(1, 1)],
            cpu,
            Some(gate),
            false,
        )?],
    )?;
    let mut result = submit(&executor, vec![request(0, None)])?;
    assert_eq!(recv(&cpu_rx)?, vec![0]);
    let original = request(9, None);
    let pointer = original.bytes.as_ptr();
    let rejected = executor
        .try_submit(vec![original])
        .err()
        .ok_or(Error::Range)?;
    assert_eq!(rejected.error, Error::Busy);
    assert_eq!(rejected.requests[0].bytes.as_ptr(), pointer);
    let rejected = executor
        .try_submit(vec![request(1, None), request(2, None)])
        .err()
        .ok_or(Error::Range)?;
    assert_eq!(rejected.error, Error::Budget);
    assert_eq!(executor.statistics().bytes, 64);
    release.send(()).map_err(|_| Error::Closed)?;
    drop(result.pop());
    drop(executor);
    Ok(())
}

#[test]
fn optional_gpu_initialization_failure_leaves_cpu_path() -> Result<()> {
    let (cpu, _cpu_rx) = mpsc::channel();
    let executor = Executor::new(
        limits(),
        vec![
            worker(Kind::Cpu, vec![sample(1, 1)], cpu, None, false)?,
            Worker {
                placement: Placement::Gpu {
                    device: 0,
                    shared: Vec::new(),
                },
                profile: Profile::new(vec![sample(1, 1)])?,
                factory: Box::new(|| Err(Error::Unsupported)),
            },
        ],
    )?;
    let result = submit(&executor, vec![request(9, None)])?
        .pop()
        .ok_or(Error::Range)?
        .wait()?;
    assert_eq!(result.frame, EncodedFrame::Compressed(vec![9]));
    assert_eq!(executor.statistics().gpu_failures, 1);
    Ok(())
}

#[test]
fn a_slow_gpu_can_offload_later_frames_without_delaying_the_cpu_prefix() -> Result<()> {
    let (cpu, cpu_rx) = mpsc::channel();
    let (gpu, gpu_rx) = mpsc::channel();
    let (release, gate) = mpsc::channel();
    let executor = Executor::new(
        limits(),
        vec![
            worker(Kind::Cpu, vec![sample(1, 100)], cpu, Some(gate), false)?,
            worker(
                Kind::Gpu,
                vec![sample(1, 300), sample(4, 350)],
                gpu,
                None,
                false,
            )?,
        ],
    )?;
    let results = submit(&executor, (1..=10).map(|i| request(i, None)).collect())?;
    assert_eq!(recv(&cpu_rx)?, vec![1]);
    let offloaded = recv(&gpu_rx)?;
    assert_eq!(offloaded.len(), 4);
    assert!(offloaded.iter().all(|&i| i > 2));
    // Release every CPU request; results are still returned in input order.
    for _ in 0..6 {
        release.send(()).map_err(|_| Error::Closed)?;
    }
    for (index, completion) in results.into_iter().enumerate() {
        let result = completion.wait()?;
        let byte = u8::try_from(index + 1).map_err(|_| Error::Range)?;
        assert_eq!(result.frame, EncodedFrame::Compressed(vec![byte]));
    }
    let stats = executor.statistics();
    assert!(stats.gpu_frames >= 4);
    assert_eq!(stats.gpu_frames + stats.cpu_frames, 10);
    Ok(())
}

#[test]
fn faster_cpu_retirement_does_not_repeat_expensive_gpu_reviews() -> Result<()> {
    let (cpu, _cpu_rx) = mpsc::channel();
    let (gpu, _gpu_rx) = mpsc::channel();
    let executor = Executor::new(
        limits(),
        vec![
            worker(Kind::Cpu, vec![sample(1, 100)], cpu, None, false)?,
            worker(
                Kind::Gpu,
                vec![sample(1, 5000), sample(4, 6000)],
                gpu,
                None,
                false,
            )?,
        ],
    )?;
    let results = submit(&executor, (1..=10).map(|i| request(i, None)).collect())?;
    for result in results {
        assert_eq!(result.wait()?.kind, Kind::Cpu);
    }
    let stats = executor.statistics();
    assert_eq!(stats.gpu_reviews, 1);
    assert_eq!(stats.gpu_frames, 0);
    assert_eq!(stats.cpu_frames, 10);
    Ok(())
}

#[test]
fn failed_gpu_frame_is_replayed_on_cpu_not_a_sibling_arena() -> Result<()> {
    let (cpu, cpu_rx) = mpsc::channel();
    let (fast, fast_rx) = mpsc::channel();
    let (sibling, sibling_rx) = mpsc::channel();
    let executor = Executor::new(
        limits(),
        vec![
            worker(Kind::Cpu, vec![sample(1, 1000)], cpu, None, false)?,
            worker(Kind::Gpu, vec![sample(1, 10)], fast, None, true)?,
            worker(Kind::Gpu, vec![sample(1, 20)], sibling, None, false)?,
        ],
    )?;
    let result = submit(&executor, vec![request(9, None)])?
        .pop()
        .ok_or(Error::Range)?;
    assert_eq!(recv(&fast_rx)?, vec![9]);
    assert_eq!(result.wait()?.kind, Kind::Cpu);
    assert_eq!(recv(&cpu_rx)?, vec![9]);
    assert!(sibling_rx.try_recv().is_err());
    let stats = executor.statistics();
    assert_eq!(stats.gpu_failures, 1);
    assert_eq!(stats.cpu_frames, 1);
    Ok(())
}

fn overlap_case(shared: Option<u64>, other_device: bool, expect_overlap: bool) -> Result<()> {
    let (cpu, cpu_rx) = mpsc::channel();
    let (fast, fast_rx) = mpsc::channel();
    let (release_fast, gate_fast) = mpsc::channel();
    let (sibling, sibling_rx) = mpsc::channel();
    let (release_sibling, gate_sibling) = mpsc::channel();
    let mut a = worker(
        Kind::Gpu,
        vec![sample(1, 100)],
        fast,
        Some(gate_fast),
        false,
    )?;
    let mut b = worker(
        Kind::Gpu,
        vec![sample(1, 200)],
        sibling,
        Some(gate_sibling),
        false,
    )?;
    let shared = shared
        .map(|ms| Profile::new(vec![sample(1, ms)]))
        .transpose()?
        .into_iter()
        .collect::<Vec<_>>();
    a.placement = Placement::Gpu {
        device: 0,
        shared: shared.clone(),
    };
    b.placement = Placement::Gpu {
        device: usize::from(other_device),
        shared,
    };
    let executor = Executor::new(
        limits(),
        vec![
            worker(Kind::Cpu, vec![sample(1, 4000)], cpu, None, false)?,
            a,
            b,
        ],
    )?;
    let first = submit(
        &executor,
        vec![request(1, Some(Instant::now() + Duration::from_secs(2)))],
    )?
    .pop()
    .ok_or(Error::Range)?;
    assert_eq!(recv(&fast_rx)?, vec![1]);
    let second = submit(&executor, vec![request(2, None)])?
        .pop()
        .ok_or(Error::Range)?;
    if expect_overlap {
        assert_eq!(recv(&sibling_rx)?, vec![2]);
        assert_eq!(
            executor.statistics().peak_gpu_parallelism,
            if other_device { 1 } else { 2 }
        );
        release_sibling.send(()).map_err(|_| Error::Closed)?;
        assert_eq!(second.wait()?.kind, Kind::Gpu);
    } else {
        assert_eq!(recv(&cpu_rx)?, vec![2]);
        assert!(sibling_rx.try_recv().is_err());
        assert_eq!(second.wait()?.kind, Kind::Cpu);
    }
    release_fast.send(()).map_err(|_| Error::Closed)?;
    assert_eq!(first.wait()?.kind, Kind::Gpu);
    assert_eq!(
        executor.statistics().shared_gpu_batches,
        if expect_overlap && !other_device {
            2
        } else {
            0
        }
    );
    Ok(())
}

#[test]
fn uncalibrated_and_deadline_conflicting_overlap_is_not_admitted() -> Result<()> {
    overlap_case(None, false, false)?;
    overlap_case(Some(3000), false, false)
}

#[test]
fn calibrated_overlap_and_independent_devices_remain_eligible() -> Result<()> {
    overlap_case(Some(300), false, true)?;
    overlap_case(None, true, true)
}
