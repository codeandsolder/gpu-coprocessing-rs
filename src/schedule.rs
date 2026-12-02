//! Bounded native submission scheduling. GPU waiters sleep independently of
//! the owning lane; only the lane may mutate backend state or allocate memory.
use crate::{Backend, Error, Result, runtime::State};
use std::{
    collections::{HashSet, VecDeque},
    sync::mpsc,
    thread,
};

/// A native completion wait which may block on a dedicated host thread.
/// It owns any references needed to keep its native fence valid.
pub type FenceWait = Box<dyn FnOnce() -> Result<()> + Send>;

pub type Action<B> = Box<dyn FnOnce(&mut State<B>, usize, Vec<u64>) + Send>;
pub type Retire<B> = Box<dyn FnOnce(&mut State<B>, Result<()>)>;

pub struct Command<B: Backend> {
    /// None is an ordered global barrier; Some is a buffer access set.
    pub ids: Option<Vec<u64>>,
    pub asynchronous: bool,
    pub action: Action<B>,
}

pub enum Message<B: Backend> {
    Work(Command<B>),
    Complete(usize, Result<()>),
    Stop,
}

pub struct Flight<B: Backend> {
    pub ids: Vec<u64>,
    pub retire: Retire<B>,
}

struct Waiter {
    tx: mpsc::Sender<FenceWait>,
    worker: thread::JoinHandle<()>,
}

pub struct Scheduler<B: Backend> {
    waiting: VecDeque<Command<B>>,
    pub flights: Vec<Option<Flight<B>>>,
    waiters: Vec<Waiter>,
    in_flight: usize,
    peak: usize,
}

impl<B: Backend> Scheduler<B> {
    pub fn new(count: usize, tx: &mpsc::Sender<Message<B>>) -> Result<Self> {
        let mut this = Self {
            waiting: VecDeque::new(),
            flights: (0..count).map(|_| None).collect(),
            waiters: Vec::with_capacity(count),
            in_flight: 0,
            peak: 0,
        };
        for index in 0..count {
            let (send, receive) = mpsc::channel::<FenceWait>();
            let complete = tx.clone();
            let worker = thread::Builder::new()
                .name(format!("gpu-fence-{index}"))
                .spawn(move || {
                    for wait in receive {
                        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(wait))
                            .unwrap_or(Err(Error::Closed));
                        if complete
                            .send(Message::Complete(index + 1, outcome))
                            .is_err()
                        {
                            break;
                        }
                    }
                })
                .map_err(|error| Error::Driver(error.to_string()))?;
            this.waiters.push(Waiter { tx: send, worker });
        }
        Ok(this)
    }

    pub fn push(&mut self, command: Command<B>) {
        self.waiting.push_back(command);
    }

    pub fn stop(&mut self) {
        self.push(Command {
            ids: None,
            asynchronous: false,
            action: Box::new(|state, _, _| state.stopping = true),
        });
    }

    /// Find a runnable command without overtaking a conflicting earlier
    /// command. Global commands are barriers; unrelated buffer sets may pass.
    pub fn next(&mut self) -> Option<(Command<B>, usize)> {
        let front = self.waiting.front()?;
        if self.in_flight == 0 {
            let slot = usize::from(front.asynchronous);
            return self.waiting.pop_front().map(|command| (command, slot));
        }
        let mut blocked = self
            .flights
            .iter()
            .flatten()
            .flat_map(|flight| flight.ids.iter().copied())
            .collect::<HashSet<_>>();
        let idle = self
            .flights
            .iter()
            .position(Option::is_none)
            .map(|index| index + 1);
        for (index, command) in self.waiting.iter().enumerate() {
            let Some(ids) = &command.ids else {
                break;
            };
            let slot = if command.asynchronous { idle } else { Some(0) };
            if let Some(slot) = slot
                && !ids.iter().any(|id| blocked.contains(id))
            {
                return self.waiting.remove(index).map(|work| (work, slot));
            }
            blocked.extend(ids.iter().copied());
        }
        None
    }

    pub fn start(
        &mut self,
        slot: usize,
        wait: FenceWait,
        flight: Flight<B>,
    ) -> std::result::Result<(), Flight<B>> {
        let Some((index, entry)) = slot
            .checked_sub(1)
            .and_then(|index| self.flights.get_mut(index).map(|entry| (index, entry)))
        else {
            return Err(flight);
        };
        if entry.is_some() {
            return Err(flight);
        }
        let Some(waiter) = self.waiters.get(index) else {
            return Err(flight);
        };
        if waiter.tx.send(wait).is_err() {
            return Err(flight);
        }
        *entry = Some(flight);
        self.in_flight += 1;
        self.peak = self.peak.max(self.in_flight);
        Ok(())
    }

    pub fn take(&mut self, slot: usize) -> Option<Flight<B>> {
        let flight = slot
            .checked_sub(1)
            .and_then(|index| self.flights.get_mut(index))
            .and_then(Option::take)?;
        self.in_flight -= 1;
        Some(flight)
    }

    pub const fn peak(&self) -> usize {
        self.peak
    }

    pub const fn count(&self) -> usize {
        self.flights.len()
    }
}

impl<B: Backend> Drop for Scheduler<B> {
    fn drop(&mut self) {
        // Close all waiter channels before joining any worker. Native handles
        // remain alive in State until the scheduler has been dropped.
        let workers = self
            .waiters
            .drain(..)
            .map(|waiter| {
                drop(waiter.tx);
                waiter.worker
            })
            .collect::<Vec<_>>();
        for worker in workers {
            let _ = worker.join();
        }
    }
}
