//! Bounded, deadline-aware dispatch of independent compression frames.
//!
//! This layer has no storage format, GPU SDK, or CPU codec dependency.
//! Callers supply persistent worker-local encoders and measured profiles.
//! Each accepted frame owns an independent completion, so one native batch
//! can contain frames from unrelated blobs without changing their order.
mod policy;
pub use policy::{Profile, Sample};

use crate::{
    Completion, Error, Result,
    completion::{Sender, pair},
};
use std::{
    collections::VecDeque,
    sync::{Arc, Condvar, Mutex, MutexGuard, mpsc},
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

/// The executor owns the input until completion or a rejected admission.
pub struct Request {
    /// A nonempty independent plaintext frame.
    pub bytes: Box<[u8]>,
    /// Optional absolute latency target. Admission is best effort, not a
    /// real-time guarantee. Requests with deadlines precede unbounded work.
    pub deadline: Option<Instant>,
}

/// Raw bypass preserves original bytes when compression does not shrink them.
#[derive(Debug, PartialEq, Eq)]
pub enum EncodedFrame {
    /// Standard compressed frame from the selected encoder.
    Compressed(Vec<u8>),
    /// Original plaintext, moved without another allocation.
    Raw(Box<[u8]>),
}

/// Completed frame and timing at the executor boundary.
#[derive(Debug)]
pub struct FrameResult {
    /// Original or compressed representation, with raw bypass applied.
    pub frame: EncodedFrame,
    /// Worker that successfully completed this request.
    pub kind: Kind,
    /// Time before the final worker started, including any failed GPU attempt.
    pub dwell: Duration,
    /// Final worker service time (shared by all frames in a batch).
    pub service: Duration,
    /// Submission to retirement, independent of observer polling order.
    pub latency: Duration,
}

/// A rejected atomic admission returns every original request unchanged.
pub struct Rejected {
    /// Why the admission was rejected.
    pub error: Error,
    /// Original requests, still owned by the caller.
    pub requests: Vec<Request>,
}

/// Limits account for queued, assigned and executing input frames together.
/// Worker-local scratch and bounded temporary encoded outputs are separately
/// owned by the encoder (e.g. GPU arena memory limits).
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    /// Maximum total resident input bytes.
    pub bytes: usize,
    /// Maximum total resident requests.
    pub frames: usize,
    /// Maximum individual frame length.
    pub frame_bytes: usize,
    /// EWMA denominator for calibrated geometry observations (>= 1).
    pub history_weight: u32,
}

/// Worker locality determines which dispatch model is used.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// One independent frame per CPU worker.
    Cpu,
    /// A reusable GPU arena, accepting multiple independent frames.
    Gpu,
}

/// Worker-local encoder.
///
/// Outputs correspond exactly to input order. This
/// trait does not require `Send`: the factory initializes it on its own lane.
/// All outputs must be nonempty valid compressed representations. The
/// implementation must bound its transient output and scratch allocations.
pub trait Encoder {
    /// Encode a batch, or fail the entire batch without publishing results.
    /// # Errors
    /// Returns codec, native execution or resource failures.
    fn encode(&mut self, frames: &[&[u8]]) -> Result<Vec<Vec<u8>>>;
}

/// Factory executed once on the persistent worker, not per request.
pub type Factory = Box<dyn FnOnce() -> Result<Box<dyn Encoder>> + Send>;

/// One CPU worker or independent GPU arena, with measured service estimates.
pub struct Worker {
    /// Worker type.
    pub kind: Kind,
    /// Calibration for the worker's supported geometries.
    pub profile: Profile,
    /// Initializes a persistent encoder on its own thread.
    pub factory: Factory,
}

/// Monotonic accounting and current admitted input residency.
#[derive(Clone, Copy, Debug, Default)]
pub struct Statistics {
    /// Current admitted input bytes, including in-flight work.
    pub bytes: usize,
    /// Current admitted input count.
    pub frames: usize,
    /// Maximum simultaneous admitted input bytes.
    pub peak_bytes: usize,
    /// Number of successfully encoded or bypassed CPU frames.
    pub cpu_frames: u64,
    /// Number of successfully encoded or bypassed GPU frames.
    pub gpu_frames: u64,
    /// Number of successful GPU batches.
    pub gpu_batches: u64,
    /// Number of full GPU admission reviews (not per-CPU-frame polling).
    pub gpu_reviews: u64,
    /// Largest successful GPU batch.
    pub peak_batch: usize,
    /// GPU workers disabled after initialization or execution failure.
    pub gpu_failures: u64,
    /// Requests completed with errors (not retried GPU failures).
    pub failed_frames: u64,
    /// Frames completed after their requested deadline.
    pub late_frames: u64,
    /// Total submission-to-final-worker-start duration for completed frames.
    pub queue_dwell: Duration,
    /// Maximum final dispatch dwell observed.
    pub peak_dwell: Duration,
}

struct Job {
    request: Request,
    submitted: Instant,
    sender: Sender<FrameResult>,
}

struct Delivery {
    bytes: usize,
    submitted: Instant,
    deadline: Option<Instant>,
    sender: Sender<FrameResult>,
    result: Result<FrameResult>,
}

struct Assignment {
    jobs: Vec<Job>,
    ready: Instant,
}

enum Phase {
    Idle,
    Assigned(Assignment),
    Running(Instant),
    Offline,
}

struct Lane {
    kind: Kind,
    profile: Profile,
    phase: Phase,
}

struct State {
    limits: Limits,
    lanes: Vec<Lane>,
    pending: VecDeque<Job>,
    stats: Statistics,
    closing: bool,
    gpu_dirty: bool,
    review_at: Instant,
    review_depth: usize,
    review_waiter: Option<usize>,
    wake: Vec<usize>,
}

struct Shared {
    state: Mutex<State>,
    changed: Vec<Condvar>,
}

impl Shared {
    fn notify(&self, state: &mut State) {
        if state.closing && state.stats.frames == 0 {
            for changed in &self.changed {
                changed.notify_one();
            }
            state.wake.clear();
        } else {
            for index in state.wake.drain(..) {
                self.changed[index].notify_one();
            }
        }
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

impl State {
    fn insert(&mut self, job: Job) {
        let index = self.pending.partition_point(|old| {
            deadline_key(old.request.deadline) <= deadline_key(job.request.deadline)
        });
        self.pending.insert(index, job);
    }

    fn cpu_available(&self, now: Instant) -> Vec<(Instant, &Profile)> {
        self.lanes
            .iter()
            .filter_map(|lane| {
                if lane.kind != Kind::Cpu {
                    return None;
                }
                let at = match &lane.phase {
                    Phase::Idle => now,
                    Phase::Assigned(a) => a.ready.max(now),
                    Phase::Running(at) => (*at).max(now),
                    Phase::Offline => return None,
                };
                Some((at, &lane.profile))
            })
            .collect()
    }

    fn projected_cpu(&self, now: Instant) -> Vec<Option<Instant>> {
        let mut cpu = self.cpu_available(now);
        self.pending
            .iter()
            .map(|job| policy::cpu_finish(&mut cpu, std::iter::once(job.request.bytes.len())))
            .collect()
    }

    fn gpu_choice(&self, lane: &Lane, now: Instant, projected: &[Option<Instant>]) -> Vec<usize> {
        // A later frame can benefit from an idle GPU even when the first
        // GPU-sized prefix would lose to CPU.
        let latest = projected
            .iter()
            .copied()
            .try_fold(now, |end, next| Some(end.max(next?)));
        let mut best = Vec::new();
        let mut best_service = Duration::MAX;
        for sample in lane.profile.samples() {
            let Some(end) = policy::add(now, sample.service) else {
                continue;
            };
            if latest.is_some_and(|last| last <= end) {
                continue;
            }
            // Every selected frame is predicted to finish earlier on GPU
            // than in the CPU-only queue, and within its own deadline.
            let mut candidate = self
                .pending
                .iter()
                .zip(projected)
                .enumerate()
                .filter(|(_, (job, cpu_end))| {
                    job.request.bytes.len() <= sample.frame_bytes
                        && job.request.deadline.is_none_or(|due| end <= due)
                        && cpu_end.is_none_or(|finish| end < finish)
                })
                .take(sample.frames)
                .map(|(index, _)| index)
                .collect::<Vec<_>>();
            // An upper geometry may be only partly populated. Recheck its
            // nearest calibrated service estimate if it is more conservative.
            while !candidate.is_empty() {
                let size = candidate
                    .iter()
                    .filter_map(|&i| self.pending.get(i))
                    .map(|job| job.request.bytes.len())
                    .max()
                    .unwrap_or_default();
                let Some(service) = lane.profile.estimate(candidate.len(), size) else {
                    break;
                };
                let service = service.max(sample.service);
                let Some(end) = policy::add(now, service) else {
                    break;
                };
                let count = candidate.len();
                candidate.retain(|&i| {
                    self.pending[i]
                        .request
                        .deadline
                        .is_none_or(|due| end <= due)
                        && projected[i].is_none_or(|finish| end < finish)
                });
                if candidate.len() == count {
                    if count > best.len() || (count == best.len() && service < best_service) {
                        best_service = service;
                        best = candidate;
                    }
                    break;
                }
            }
        }
        best
    }

    fn assign(&mut self, lane: usize, indices: &[usize], now: Instant) {
        let mut jobs = Vec::with_capacity(indices.len());
        for &index in indices.iter().rev() {
            if let Some(job) = self.pending.remove(index) {
                jobs.push(job);
            }
        }
        jobs.reverse();
        let size = max_frame(&jobs);
        let service = self.lanes[lane]
            .profile
            .estimate(jobs.len(), size)
            .unwrap_or_default();
        let ready = policy::add(now, service).unwrap_or(now);
        self.lanes[lane].phase = Phase::Assigned(Assignment { jobs, ready });
        if self.review_waiter == Some(lane) {
            self.review_waiter = None;
        }
        self.wake.push(lane);
    }

    fn gpu_review(&mut self, now: Instant) -> Option<(usize, Vec<usize>)> {
        let idle = self
            .lanes
            .iter()
            .enumerate()
            .filter(|(_, l)| l.kind == Kind::Gpu && matches!(l.phase, Phase::Idle))
            .collect::<Vec<_>>();
        if idle.is_empty() {
            return None;
        }
        // An actual review supersedes any queued timer. Wake its owner only
        // to invalidate/recompute the old deadline, not every worker.
        if let Some(waiter) = self.review_waiter.take() {
            self.wake.push(waiter);
        }
        self.stats.gpu_reviews = self.stats.gpu_reviews.saturating_add(1);
        let projected = self.projected_cpu(now);
        let choice = idle
            .iter()
            .map(|&(i, l)| (i, self.gpu_choice(l, now, &projected)))
            .filter(|(_, jobs)| !jobs.is_empty())
            .max_by_key(|(_, jobs)| jobs.len());
        if choice.is_none() {
            // CPU retirement normally only shortens its projected queue.
            // Reconsider after new work, GPU retirement, or slower observed
            // CPU service. Rate-limit slowdown reviews by a measured GPU
            // service interval, not a per-frame scan or timer thread.
            let interval = idle
                .iter()
                .flat_map(|(_, l)| l.profile.samples())
                .map(|s| s.service)
                .min()
                .unwrap_or_default();
            self.review_at = policy::add(now, interval).unwrap_or(now);
            self.gpu_dirty = false;
            self.review_depth = self.pending.len();
        }
        choice
    }

    fn dispatch(&mut self, now: Instant, force_gpu: bool) {
        let mut review = force_gpu || (self.gpu_dirty && now >= self.review_at);
        while let Some(head) = self.pending.front() {
            let size = head.request.bytes.len();
            let cpu = self
                .lanes
                .iter()
                .enumerate()
                .filter(|(_, l)| l.kind == Kind::Cpu && matches!(l.phase, Phase::Idle))
                .filter_map(|(i, l)| Some((i, l.profile.estimate(1, size)?)))
                .min_by_key(|(_, time)| *time);
            let gpu_single = if review {
                self.lanes
                    .iter()
                    .filter(|l| l.kind == Kind::Gpu && matches!(l.phase, Phase::Idle))
                    .filter_map(|l| l.profile.estimate(1, size))
                    .min()
            } else {
                None
            };
            // Prompt CPU work must not wait for a slower single GPU frame.
            if let Some((lane, time)) = cpu
                && gpu_single.is_none_or(|gpu| time <= gpu)
            {
                self.assign(lane, &[0], now);
                continue;
            }
            if !review {
                break;
            }
            if let Some((lane, jobs)) = self.gpu_review(now) {
                let size = jobs
                    .iter()
                    .filter_map(|&i| self.pending.get(i))
                    .map(|j| j.request.bytes.len())
                    .max()
                    .unwrap_or_default();
                if let Some((cpu_lane, time)) = cpu
                    && (jobs[0] != 0
                        || self.lanes[lane]
                            .profile
                            .estimate(jobs.len(), size)
                            .is_none_or(|gpu| gpu >= time))
                {
                    self.assign(cpu_lane, &[0], now);
                } else {
                    self.assign(lane, &jobs, now);
                }
            } else {
                review = false;
                if let Some((lane, _)) = cpu {
                    self.assign(lane, &[0], now);
                } else {
                    break;
                }
            }
        }
        self.plan_review();
    }

    fn plan_review(&mut self) {
        if self.gpu_dirty
            && !self.pending.is_empty()
            && self.review_waiter.is_none()
            && let Some(index) = self
                .lanes
                .iter()
                .position(|lane| lane.kind == Kind::Gpu && matches!(lane.phase, Phase::Idle))
        {
            self.review_waiter = Some(index);
            self.wake.push(index);
        }
    }

    fn remove_accounting(&mut self, jobs: &[Delivery], started: Instant, kind: Kind) {
        for job in jobs {
            self.stats.bytes -= job.bytes;
            self.stats.frames -= 1;
            let dwell = started.saturating_duration_since(job.submitted);
            self.stats.queue_dwell = self.stats.queue_dwell.saturating_add(dwell);
            self.stats.peak_dwell = self.stats.peak_dwell.max(dwell);
            let count = if job.result.is_err() {
                &mut self.stats.failed_frames
            } else if kind == Kind::Cpu {
                &mut self.stats.cpu_frames
            } else {
                &mut self.stats.gpu_frames
            };
            *count = count.saturating_add(1);
        }
        if kind == Kind::Gpu && jobs.iter().all(|job| job.result.is_ok()) {
            self.stats.gpu_batches = self.stats.gpu_batches.saturating_add(1);
            self.stats.peak_batch = self.stats.peak_batch.max(jobs.len());
        }
    }

    fn mark_retired(&mut self, deliveries: &mut [Delivery], now: Instant) {
        for delivery in deliveries {
            if let Ok(result) = &mut delivery.result {
                result.latency = now.saturating_duration_since(delivery.submitted);
            }
            if delivery.deadline.is_some_and(|deadline| now > deadline) {
                self.stats.late_frames = self.stats.late_frames.saturating_add(1);
            }
        }
    }

    fn has_cpu(&self) -> bool {
        self.lanes
            .iter()
            .any(|l| l.kind == Kind::Cpu && !matches!(l.phase, Phase::Offline))
    }
}

const fn deadline_key(deadline: Option<Instant>) -> (bool, Option<Instant>) {
    (deadline.is_none(), deadline)
}
fn max_frame(jobs: &[Job]) -> usize {
    jobs.iter()
        .map(|j| j.request.bytes.len())
        .max()
        .unwrap_or_default()
}

/// Process-shared frame dispatcher with persistent bounded workers.
///
/// Dropping a completion detaches observation; admitted ownership remains
/// charged until the work retires. Dropping the executor drains all work.
pub struct Executor {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
}

impl Executor {
    /// Start worker-local encoders. Failed optional GPU initialization
    /// leaves CPU workers available; at least one CPU worker must initialize.
    /// # Errors
    /// Returns invalid limits/profile, thread creation or CPU init failures.
    pub fn new(limits: Limits, workers: Vec<Worker>) -> Result<Self> {
        if limits.bytes == 0
            || limits.frames == 0
            || limits.frame_bytes == 0
            || limits.history_weight == 0
            || limits.frame_bytes > limits.bytes
            || !workers.iter().any(|w| w.kind == Kind::Cpu)
            || workers
                .iter()
                .any(|w| w.kind == Kind::Cpu && w.profile.estimate(1, limits.frame_bytes).is_none())
        {
            return Err(Error::Range);
        }
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                limits,
                lanes: workers
                    .iter()
                    .map(|w| Lane {
                        kind: w.kind,
                        profile: w.profile.clone(),
                        phase: Phase::Offline,
                    })
                    .collect(),
                pending: VecDeque::new(),
                stats: Statistics::default(),
                closing: false,
                gpu_dirty: false,
                review_at: Instant::now(),
                review_depth: 0,
                review_waiter: None,
                wake: Vec::with_capacity(workers.len()),
            }),
            changed: (0..workers.len()).map(|_| Condvar::new()).collect(),
        });
        let mut this = Self {
            shared,
            workers: Vec::with_capacity(workers.len()),
        };
        let (ready, receive) = mpsc::channel();
        for (index, worker) in workers.into_iter().enumerate() {
            let shared = Arc::clone(&this.shared);
            let ready = ready.clone();
            this.workers.push(
                thread::Builder::new()
                    .name(format!("frame-encoder-{index}"))
                    .spawn(move || {
                        run_worker(&shared, index, worker.factory, ready);
                    })
                    .map_err(|error| Error::Driver(error.to_string()))?,
            );
        }
        drop(ready);
        for _ in 0..this.workers.len() {
            receive.recv().map_err(|_| Error::Closed)?;
        }
        if !this.shared.lock().has_cpu() {
            return Err(Error::Unsupported);
        }
        Ok(this)
    }

    /// Atomically submit independent frames from one or multiple blobs.
    /// Completions are returned in request order, regardless of execution order.
    /// Rejected admission transfers no bytes or queue ownership.
    /// # Errors
    /// Returns rejected requests on invalid input, exhausted bounds, or closure.
    pub fn try_submit(
        &self,
        requests: Vec<Request>,
    ) -> std::result::Result<Vec<Completion<FrameResult>>, Rejected> {
        let mut state = self.shared.lock();
        let count = requests.len();
        let bytes = requests.iter().try_fold(0_usize, |n, r| {
            (!r.bytes.is_empty() && r.bytes.len() <= state.limits.frame_bytes)
                .then(|| n.checked_add(r.bytes.len()))
                .flatten()
        });
        let Some(bytes) = bytes.filter(|_| count != 0) else {
            return Err(Rejected {
                error: Error::Range,
                requests,
            });
        };
        let error = if state.closing {
            Some(Error::Closed)
        } else if count > state.limits.frames || bytes > state.limits.bytes {
            Some(Error::Budget)
        } else if count > state.limits.frames - state.stats.frames
            || bytes > state.limits.bytes - state.stats.bytes
        {
            Some(Error::Busy)
        } else {
            None
        };
        if let Some(error) = error {
            return Err(Rejected { error, requests });
        }
        let now = Instant::now();
        state.stats.frames += count;
        state.stats.bytes += bytes;
        state.stats.peak_bytes = state.stats.peak_bytes.max(state.stats.bytes);
        let completions = requests
            .into_iter()
            .map(|request| {
                let (sender, completion) = pair();
                state.insert(Job {
                    request,
                    submitted: now,
                    sender,
                });
                completion
            })
            .collect();
        state.gpu_dirty = true;
        // A growing burst may justify a fresh scan before the measured
        // cooldown expires. Geometric growth bounds repeated small-arrival
        // reviews; idle GPU waiters also wake once at the review deadline.
        let grew = state.pending.len() > state.review_depth.saturating_mul(2);
        state.dispatch(now, grew);
        self.shared.notify(&mut state);
        drop(state);
        Ok(completions)
    }

    /// Read current residency and cumulative completion counters.
    #[must_use = "Use the returned statistics"]
    pub fn statistics(&self) -> Statistics {
        self.shared.lock().stats
    }
}

impl Drop for Executor {
    fn drop(&mut self) {
        {
            let mut state = self.shared.lock();
            state.closing = true;
            self.shared.notify(&mut state);
            drop(state);
        }
        // A completion waker can synchronously drop the last executor owner
        // on a worker itself. In that case let all workers drain detached.
        if self
            .workers
            .iter()
            .any(|w| w.thread().id() == thread::current().id())
        {
            return;
        }
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

fn claim(shared: &Shared, index: usize) -> Option<(Vec<Job>, Instant, Kind)> {
    let mut state = shared.lock();
    loop {
        let now = Instant::now();
        if matches!(state.lanes[index].phase, Phase::Assigned(_)) {
            let Phase::Assigned(a) =
                std::mem::replace(&mut state.lanes[index].phase, Phase::Running(now))
            else {
                return None;
            };
            let lane = &mut state.lanes[index];
            let duration = lane
                .profile
                .estimate(a.jobs.len(), max_frame(&a.jobs))
                .unwrap_or_default();
            lane.phase = Phase::Running(policy::add(now, duration).unwrap_or(now));
            return Some((a.jobs, now, lane.kind));
        }
        if matches!(state.lanes[index].phase, Phase::Offline)
            || (state.closing && state.stats.frames == 0)
        {
            return None;
        }
        if state.review_waiter == Some(index) && state.gpu_dirty && !state.pending.is_empty() {
            let wait = state.review_at.saturating_duration_since(now);
            if wait.is_zero() {
                state.review_waiter = None;
                state.dispatch(now, false);
                shared.notify(&mut state);
            } else {
                state = shared.changed[index]
                    .wait_timeout(state, wait)
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .0;
            }
        } else {
            if state.review_waiter == Some(index) {
                state.review_waiter = None;
            }
            state = shared.changed[index]
                .wait(state)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }
}

fn run_worker(shared: &Shared, index: usize, factory: Factory, ready: mpsc::Sender<()>) {
    let init = std::panic::catch_unwind(std::panic::AssertUnwindSafe(factory))
        .unwrap_or(Err(Error::Closed));
    let Ok(mut encoder) = init else {
        let mut state = shared.lock();
        if state.lanes[index].kind == Kind::Gpu {
            state.stats.gpu_failures = state.stats.gpu_failures.saturating_add(1);
        }
        drop(state);
        let _ = ready.send(());
        return;
    };
    shared.lock().lanes[index].phase = Phase::Idle;
    let _ = ready.send(());
    drop(ready);
    while let Some((jobs, started, kind)) = claim(shared, index) {
        let inputs = jobs
            .iter()
            .map(|j| j.request.bytes.as_ref())
            .collect::<Vec<_>>();
        let result =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| encoder.encode(&inputs)));
        let panicked = result.is_err();
        let result = result.unwrap_or(Err(Error::Closed)).and_then(|output| {
            if output.len() != jobs.len() || output.iter().any(Vec::is_empty) {
                Err(Error::Range)
            } else {
                Ok(output)
            }
        });
        if finish(shared, index, kind, jobs, started, result, panicked) {
            break;
        }
    }
}

fn finish(
    shared: &Shared,
    index: usize,
    kind: Kind,
    jobs: Vec<Job>,
    started: Instant,
    result: Result<Vec<Vec<u8>>>,
    panicked: bool,
) -> bool {
    let now = Instant::now();
    let disable = panicked || (kind == Kind::Gpu && result.is_err());
    let mut state = shared.lock();
    state.lanes[index].phase = if disable { Phase::Offline } else { Phase::Idle };
    if kind == Kind::Gpu && result.is_err() && state.has_cpu() {
        state.stats.gpu_failures = state.stats.gpu_failures.saturating_add(1);
        for job in jobs {
            state.insert(job);
        }
        state.dispatch(now, true);
        shared.notify(&mut state);
        drop(state);
        return true;
    }
    if kind == Kind::Gpu && result.is_err() {
        state.stats.gpu_failures = state.stats.gpu_failures.saturating_add(1);
    }
    if result.is_ok() {
        let weight = state.limits.history_weight;
        let slowed = state.lanes[index].profile.observe(
            jobs.len(),
            max_frame(&jobs),
            now.saturating_duration_since(started),
            weight,
        );
        if kind == Kind::Cpu && slowed {
            state.gpu_dirty = true;
        }
    }
    // Convert/destroy all plaintext before returning its admission credit.
    // Raw bypass moves it into the output rather than retaining a second copy.
    let mut deliveries = retire(jobs, result, kind, started, now);
    state.remove_accounting(&deliveries, started, kind);
    let mut abandoned = if state.has_cpu() {
        state.dispatch(Instant::now(), kind == Kind::Gpu || disable);
        Vec::new()
    } else {
        state.closing = true;
        let pending = state.pending.drain(..).collect::<Vec<_>>();
        let pending = retire(pending, Err(Error::Closed), Kind::Cpu, now, now);
        state.remove_accounting(&pending, now, Kind::Cpu);
        pending
    };
    let retired = Instant::now();
    state.mark_retired(&mut deliveries, retired);
    state.mark_retired(&mut abandoned, retired);
    shared.notify(&mut state);
    drop(state);
    publish(deliveries);
    publish(abandoned);
    disable
}

fn retire(
    jobs: Vec<Job>,
    result: Result<Vec<Vec<u8>>>,
    kind: Kind,
    started: Instant,
    finished: Instant,
) -> Vec<Delivery> {
    let mut encoded = match result {
        Ok(output) => Ok(output.into_iter()),
        Err(error) => Err(error),
    };
    jobs.into_iter()
        .map(|job| {
            let Job {
                request,
                submitted,
                sender,
            } = job;
            let Request { bytes, deadline } = request;
            let len = bytes.len();
            let result = match &mut encoded {
                Ok(output) => match output.next() {
                    Some(compressed) if compressed.len() < len => {
                        drop(bytes);
                        Ok(EncodedFrame::Compressed(compressed))
                    }
                    Some(_) => Ok(EncodedFrame::Raw(bytes)),
                    None => {
                        drop(bytes);
                        Err(Error::Range)
                    }
                },
                Err(error) => {
                    drop(bytes);
                    Err(error.clone())
                }
            };
            let result = result.map(|frame| FrameResult {
                frame,
                kind,
                dwell: started.saturating_duration_since(submitted),
                service: finished.saturating_duration_since(started),
                latency: finished.saturating_duration_since(submitted),
            });
            Delivery {
                bytes: len,
                submitted,
                deadline,
                sender,
                result,
            }
        })
        .collect()
}

fn publish(deliveries: Vec<Delivery>) {
    for delivery in deliveries {
        delivery.sender.send(delivery.result);
    }
}
