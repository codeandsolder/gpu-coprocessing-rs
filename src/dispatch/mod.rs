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

/// Physical placement of a worker. Device IDs identify contention domains
/// within this executor, not necessarily native device ordinals.
#[derive(Clone, Debug)]
pub enum Placement {
    /// Independent CPU worker.
    Cpu,
    /// A GPU arena sharing a physical resource with matching device IDs.
    Gpu {
        /// Physical contention domain, supplied by the caller.
        device: usize,
        /// Calibrated service profiles for two, three, ... active arenas.
        /// Missing concurrency levels prohibit further overlap. The worker's
        /// ordinary profile describes exclusive service.
        shared: Vec<Profile>,
    },
}

impl Placement {
    const fn kind(&self) -> Kind {
        match self {
            Self::Cpu => Kind::Cpu,
            Self::Gpu { .. } => Kind::Gpu,
        }
    }
    const fn device(&self) -> Option<usize> {
        match self {
            Self::Cpu => None,
            Self::Gpu { device, .. } => Some(*device),
        }
    }
}

/// One CPU worker or GPU arena, with measured service estimates.
pub struct Worker {
    /// Physical worker placement and calibrated overlap levels.
    pub placement: Placement,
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
    /// Successful batches with overlapping admissions in their domain.
    /// Assignment is included, not just simultaneous native execution.
    pub shared_gpu_batches: u64,
    /// Highest number of simultaneously admitted arenas in one domain.
    pub peak_gpu_parallelism: usize,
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
    gpu_eligible: bool,
}

struct Delivery {
    bytes: usize,
    submitted: Instant,
    deadline: Option<Instant>,
    sender: Sender<FrameResult>,
    result: Result<FrameResult>,
}

#[derive(Clone, Copy)]
struct Active {
    started: Instant,
    ready: Instant,
    // Earliest of the admitted requests' deadline and projected CPU finish.
    latest: Option<Instant>,
    frames: usize,
    bytes: usize,
    parallelism: usize,
}

struct Assignment {
    jobs: Vec<Job>,
    active: Active,
}

enum Phase {
    Idle,
    Assigned(Assignment),
    Running(Active),
    Offline,
}

struct Lane {
    placement: Placement,
    profile: Profile,
    phase: Phase,
}

impl Lane {
    const fn kind(&self) -> Kind {
        self.placement.kind()
    }

    const fn active(&self) -> Option<&Active> {
        match &self.phase {
            Phase::Assigned(a) => Some(&a.active),
            Phase::Running(a) => Some(a),
            _ => None,
        }
    }

    const fn active_mut(&mut self) -> Option<&mut Active> {
        match &mut self.phase {
            Phase::Assigned(a) => Some(&mut a.active),
            Phase::Running(a) => Some(a),
            _ => None,
        }
    }

    fn profile_at(&self, parallelism: usize) -> Option<&Profile> {
        if parallelism == 1 {
            return Some(&self.profile);
        }
        let Placement::Gpu { shared, .. } = &self.placement else {
            return None;
        };
        shared.get(parallelism.checked_sub(2)?)
    }

    fn estimate(&self, parallelism: usize, frames: usize, bytes: usize) -> Option<Duration> {
        // Never predict a speedup merely from adding contention, and do not
        // extrapolate through a missing geometry/concurrency level.
        (1..=parallelism).try_fold(Duration::ZERO, |service, n| {
            Some(service.max(self.profile_at(n)?.estimate(frames, bytes)?))
        })
    }

    fn observe(&mut self, active: Active, elapsed: Duration, weight: u32) -> bool {
        if active.parallelism == 1 {
            return self
                .profile
                .observe(active.frames, active.bytes, elapsed, weight);
        }
        // Partial overlap is not a measurement of full shared service. It
        // can expose a slower bound, but never train that bound downward.
        let Placement::Gpu { shared, .. } = &mut self.placement else {
            return false;
        };
        shared
            .get_mut(active.parallelism - 2)
            .is_some_and(|profile| profile.raise(active.frames, active.bytes, elapsed, weight))
    }
}

struct Choice {
    indices: Vec<usize>,
    service: Duration,
    latest: Option<Instant>,
    parallelism: usize,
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
                if lane.kind() != Kind::Cpu {
                    return None;
                }
                let at = match &lane.phase {
                    Phase::Idle => now,
                    Phase::Assigned(a) => a.active.ready.max(now),
                    Phase::Running(a) => a.ready.max(now),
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

    // Before admitting another arena, re-evaluate every already admitted
    // batch in that physical domain at the new concurrency level. An
    // exclusive batch with insufficient slack cannot be disturbed.
    fn parallelism(&self, index: usize, now: Instant) -> Option<usize> {
        let lane = &self.lanes[index];
        let device = lane.placement.device()?;
        let active = self
            .lanes
            .iter()
            .filter(|l| l.placement.device() == Some(device))
            .filter_map(|l| Some((l, l.active()?)));
        let parallelism = active.clone().count().checked_add(1)?;
        lane.profile_at(parallelism)?;
        for (other, work) in active {
            let n = parallelism.max(work.parallelism);
            let service = other.estimate(n, work.frames, work.bytes)?;
            let start = if matches!(other.phase, Phase::Assigned(_)) {
                now
            } else {
                work.started
            };
            let end = policy::add(start, service)?.max(work.ready);
            if end <= now || work.latest.is_some_and(|latest| end > latest) {
                return None;
            }
        }
        Some(parallelism)
    }

    fn gpu_choice(
        &self,
        index: usize,
        parallelism: usize,
        now: Instant,
        projected: &[Option<Instant>],
    ) -> Option<Choice> {
        let lane = &self.lanes[index];
        let latest = projected
            .iter()
            .copied()
            .try_fold(now, |end, next| Some(end.max(next?)));
        let mut best: Option<Choice> = None;
        for sample in lane.profile_at(parallelism)?.samples() {
            let Some(service) = lane.estimate(parallelism, sample.frames, sample.frame_bytes)
            else {
                continue;
            };
            let Some(end) = policy::add(now, service) else {
                continue;
            };
            if latest.is_some_and(|last| last <= end) {
                continue;
            }
            let mut candidate = self
                .pending
                .iter()
                .zip(projected)
                .enumerate()
                .filter(|(_, (job, cpu_end))| {
                    job.gpu_eligible
                        && job.request.bytes.len() <= sample.frame_bytes
                        && job.request.deadline.is_none_or(|due| end <= due)
                        && cpu_end.is_none_or(|finish| end < finish)
                })
                .take(sample.frames)
                .map(|(index, _)| index)
                .collect::<Vec<_>>();
            while !candidate.is_empty() {
                let size = candidate
                    .iter()
                    .map(|&i| self.pending[i].request.bytes.len())
                    .max()
                    .unwrap_or_default();
                let Some(actual) = lane.estimate(parallelism, candidate.len(), size) else {
                    break;
                };
                let service = actual.max(service);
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
                    if best.as_ref().is_none_or(|old| {
                        count > old.indices.len()
                            || (count == old.indices.len() && service < old.service)
                    }) {
                        let latest = candidate
                            .iter()
                            .flat_map(|&i| [self.pending[i].request.deadline, projected[i]])
                            .flatten()
                            .min();
                        best = Some(Choice {
                            indices: candidate,
                            service,
                            latest,
                            parallelism,
                        });
                    }
                    break;
                }
            }
        }
        best
    }

    fn assign_cpu(&mut self, lane: usize, now: Instant, service: Duration) {
        self.assign(
            lane,
            &Choice {
                indices: vec![0],
                service,
                latest: None,
                parallelism: 1,
            },
            now,
        );
    }

    fn assign(&mut self, lane: usize, choice: &Choice, now: Instant) {
        // Commit the shared-resource prediction in the same locked state
        // transition as assignment. Keep peak overlap until retirement.
        if let Some(device) = self.lanes[lane].placement.device() {
            for other in self
                .lanes
                .iter_mut()
                .filter(|l| l.placement.device() == Some(device))
            {
                if let Some(work) = other.active().copied() {
                    let n = work.parallelism.max(choice.parallelism);
                    let start = if matches!(other.phase, Phase::Assigned(_)) {
                        now
                    } else {
                        work.started
                    };
                    if let Some(ready) = other
                        .estimate(n, work.frames, work.bytes)
                        .and_then(|service| policy::add(start, service))
                        && let Some(active) = other.active_mut()
                    {
                        active.parallelism = n;
                        active.started = start;
                        active.ready = active.ready.max(ready);
                    }
                }
            }
            self.stats.peak_gpu_parallelism =
                self.stats.peak_gpu_parallelism.max(choice.parallelism);
        }
        let mut jobs = Vec::with_capacity(choice.indices.len());
        for &index in choice.indices.iter().rev() {
            if let Some(job) = self.pending.remove(index) {
                jobs.push(job);
            }
        }
        jobs.reverse();
        let active = Active {
            started: now,
            ready: policy::add(now, choice.service).unwrap_or(now),
            latest: choice.latest,
            frames: jobs.len(),
            bytes: max_frame(&jobs),
            parallelism: choice.parallelism,
        };
        self.lanes[lane].phase = Phase::Assigned(Assignment { jobs, active });
        if self.review_waiter == Some(lane) {
            self.review_waiter = None;
        }
        self.wake.push(lane);
    }

    fn gpu_review(&mut self, now: Instant) -> Option<(usize, Choice)> {
        let idle = self
            .lanes
            .iter()
            .enumerate()
            .filter(|(_, l)| l.kind() == Kind::Gpu && matches!(l.phase, Phase::Idle))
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
        let eligible = idle
            .iter()
            .filter_map(|&(i, _)| Some((i, self.parallelism(i, now)?)))
            .collect::<Vec<_>>();
        let choice = if eligible.is_empty() || !self.pending.iter().any(|job| job.gpu_eligible) {
            None
        } else {
            let projected = self.projected_cpu(now);
            eligible
                .into_iter()
                .filter_map(|(i, n)| Some((i, self.gpu_choice(i, n, now, &projected)?)))
                .max_by(|(_, a), (_, b)| {
                    a.indices
                        .len()
                        .cmp(&b.indices.len())
                        .then_with(|| b.service.cmp(&a.service))
                })
        };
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
                .filter(|(_, l)| l.kind() == Kind::Cpu && matches!(l.phase, Phase::Idle))
                .filter_map(|(i, l)| Some((i, l.profile.estimate(1, size)?)))
                .min_by_key(|(_, time)| *time);
            // The exclusive estimate is a lower bound for all shared
            // estimates. Only evaluate actual contention when considering
            // a GPU assignment, not on the common prompt-CPU path.
            let gpu_single = if review && cpu.is_some() && head.gpu_eligible {
                self.lanes
                    .iter()
                    .filter(|l| l.kind() == Kind::Gpu && matches!(l.phase, Phase::Idle))
                    .filter_map(|l| l.profile.estimate(1, size))
                    .min()
            } else {
                None
            };
            // Prompt CPU work must not wait for a slower single GPU frame.
            if let Some((lane, time)) = cpu
                && gpu_single.is_none_or(|gpu| time <= gpu)
            {
                self.assign_cpu(lane, now, time);
                continue;
            }
            if !review {
                break;
            }
            if let Some((lane, choice)) = self.gpu_review(now) {
                if let Some((cpu_lane, time)) = cpu
                    && (choice.indices.first() != Some(&0) || choice.service >= time)
                {
                    self.assign_cpu(cpu_lane, now, time);
                } else {
                    self.assign(lane, &choice, now);
                }
            } else {
                review = false;
                if let Some((lane, time)) = cpu {
                    self.assign_cpu(lane, now, time);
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
                .position(|lane| lane.kind() == Kind::Gpu && matches!(lane.phase, Phase::Idle))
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
            .any(|l| l.kind() == Kind::Cpu && !matches!(l.phase, Phase::Offline))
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
            || !workers.iter().any(|w| w.placement.kind() == Kind::Cpu)
            || workers.iter().any(|w| {
                w.placement.kind() == Kind::Cpu
                    && w.profile.estimate(1, limits.frame_bytes).is_none()
            })
        {
            return Err(Error::Range);
        }
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                limits,
                lanes: workers
                    .iter()
                    .map(|w| Lane {
                        placement: w.placement.clone(),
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
                    gpu_eligible: true,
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
            let lane = &mut state.lanes[index];
            let Phase::Assigned(mut a) = std::mem::replace(&mut lane.phase, Phase::Offline) else {
                return None;
            };
            let duration = a.active.ready.saturating_duration_since(a.active.started);
            a.active.started = now;
            a.active.ready = policy::add(now, duration).unwrap_or(now);
            lane.phase = Phase::Running(a.active);
            return Some((a.jobs, now, lane.kind()));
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
        if state.lanes[index].kind() == Kind::Gpu {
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
    let active = state.lanes[index].active().copied();
    state.lanes[index].phase = if disable { Phase::Offline } else { Phase::Idle };
    if kind == Kind::Gpu && result.is_err() && state.has_cpu() {
        state.stats.gpu_failures = state.stats.gpu_failures.saturating_add(1);
        for mut job in jobs {
            job.gpu_eligible = false;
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
    if result.is_ok()
        && let Some(active) = active
    {
        let weight = state.limits.history_weight;
        let slowed =
            state.lanes[index].observe(active, now.saturating_duration_since(started), weight);
        if kind == Kind::Cpu && slowed {
            state.gpu_dirty = true;
        }
        if kind == Kind::Gpu && active.parallelism > 1 {
            state.stats.shared_gpu_batches = state.stats.shared_gpu_batches.saturating_add(1);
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
                ..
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

#[cfg(test)]
mod contention_tests {
    use super::*;

    fn profile(ms: u64) -> Result<Profile> {
        Profile::new(vec![Sample {
            frames: 1,
            frame_bytes: 64,
            service: Duration::from_millis(ms),
        }])
    }

    fn arena(device: usize, shared: &[u64], phase: Phase) -> Result<Lane> {
        Ok(Lane {
            placement: Placement::Gpu {
                device,
                shared: shared
                    .iter()
                    .map(|&ms| profile(ms))
                    .collect::<Result<_>>()?,
            },
            profile: profile(10)?,
            phase,
        })
    }

    fn state(lanes: Vec<Lane>, now: Instant) -> State {
        State {
            limits: Limits {
                bytes: 1024,
                frames: 16,
                frame_bytes: 64,
                history_weight: 2,
            },
            lanes,
            pending: VecDeque::new(),
            stats: Statistics::default(),
            closing: false,
            gpu_dirty: true,
            review_at: now,
            review_depth: 0,
            review_waiter: None,
            wake: Vec::new(),
        }
    }

    fn active(now: Instant, slack: u64) -> Active {
        Active {
            started: now,
            ready: now + Duration::from_millis(10),
            latest: Some(now + Duration::from_millis(slack)),
            frames: 1,
            bytes: 64,
            parallelism: 1,
        }
    }

    #[test]
    fn same_device_requires_calibration_and_preserves_earlier_slack() -> Result<()> {
        let now = Instant::now();
        let mut s = state(
            vec![
                arena(0, &[30], Phase::Running(active(now, 20)))?,
                arena(0, &[30], Phase::Idle)?,
                arena(1, &[], Phase::Idle)?,
            ],
            now,
        );
        assert_eq!(s.parallelism(1, now), None);
        assert_eq!(s.parallelism(2, now), Some(1));
        s.lanes[0].phase = Phase::Running(active(now, 50));
        assert_eq!(s.parallelism(1, now), Some(2));
        s.lanes[0] = arena(0, &[], Phase::Running(active(now, 50)))?;
        assert_eq!(s.parallelism(1, now), None);
        Ok(())
    }

    #[test]
    fn committing_overlap_preserves_peak_and_separates_learning() -> Result<()> {
        let now = Instant::now();
        let mut s = state(
            vec![
                arena(0, &[30], Phase::Running(active(now, 50)))?,
                arena(0, &[30], Phase::Idle)?,
                arena(0, &[30], Phase::Idle)?,
            ],
            now,
        );
        let (sender, _completion) = pair();
        s.insert(Job {
            request: Request {
                bytes: vec![0; 64].into_boxed_slice(),
                deadline: None,
            },
            submitted: now,
            sender,
            gpu_eligible: true,
        });
        s.assign(
            1,
            &Choice {
                indices: vec![0],
                service: Duration::from_millis(30),
                latest: Some(now + Duration::from_millis(50)),
                parallelism: 2,
            },
            now,
        );
        let a = s.lanes[0].active().copied().ok_or(Error::Range)?;
        assert_eq!(a.parallelism, 2);
        assert_eq!(a.ready, now + Duration::from_millis(30));
        assert_eq!(s.parallelism(2, now), None);
        assert_eq!(s.stats.peak_gpu_parallelism, 2);
        let lane = &mut s.lanes[0];
        assert!(!lane.observe(a, Duration::from_millis(15), 2));
        assert_eq!(lane.estimate(2, 1, 64), Some(Duration::from_millis(30)));
        assert!(lane.observe(a, Duration::from_millis(50), 2));
        assert_eq!(lane.estimate(2, 1, 64), Some(Duration::from_millis(40)));
        assert_eq!(lane.estimate(1, 1, 64), Some(Duration::from_millis(10)));
        Ok(())
    }

    #[test]
    fn overlap_requires_coverage_at_every_level_and_never_predicts_speedup() -> Result<()> {
        let mut l = arena(0, &[5, 20], Phase::Idle)?;
        assert_eq!(l.estimate(2, 1, 64), Some(Duration::from_millis(10)));
        assert_eq!(l.estimate(3, 1, 64), Some(Duration::from_millis(20)));
        assert_eq!(l.estimate(4, 1, 64), None);
        assert_eq!(l.estimate(2, 2, 64), None);
        l.placement = Placement::Gpu {
            device: 0,
            shared: vec![
                Profile::new(vec![Sample {
                    frames: 1,
                    frame_bytes: 32,
                    service: Duration::from_millis(20),
                }])?,
                profile(30)?,
            ],
        };
        assert_eq!(l.estimate(3, 1, 64), None);
        Ok(())
    }
}
