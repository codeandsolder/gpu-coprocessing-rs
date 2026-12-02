use crate::{Error, Result};
use std::{
    future::Future,
    pin::Pin,
    sync::{Arc, Condvar, Mutex, MutexGuard},
    task::{Context, Poll, Waker},
};

struct State<T> {
    result: Option<Result<T>>,
    waker: Option<Waker>,
    finished: bool,
}

struct Shared<T> {
    state: Mutex<State<T>>,
    ready: Condvar,
}

impl<T> Shared<T> {
    fn lock(&self) -> MutexGuard<'_, State<T>> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn complete(&self, result: Result<T>) {
        let waker = {
            let mut state = self.lock();
            state.result = Some(result);
            state.finished = true;
            state.waker.take()
        };
        self.ready.notify_all();
        if let Some(waker) = waker {
            // An executor-provided waker can panic. Completion is already
            // published; do not unwind a driver lane or a Sender destructor.
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| waker.wake()));
        }
    }
}

/// A submitted operation. Dropping this future detaches the observer, not the
/// operation or its memory leases. Both async and sleeping blocking waits are
/// supported.
#[must_use = "Use the returned value or explicitly discard it"]
pub struct Completion<T>(Arc<Shared<T>>);

pub struct Sender<T>(Option<Arc<Shared<T>>>);

pub fn pair<T>() -> (Sender<T>, Completion<T>) {
    let shared = Arc::new(Shared {
        state: Mutex::new(State {
            result: None,
            waker: None,
            finished: false,
        }),
        ready: Condvar::new(),
    });
    (Sender(Some(Arc::clone(&shared))), Completion(shared))
}

impl<T> Sender<T> {
    pub fn send(mut self, result: Result<T>) {
        if let Some(shared) = self.0.take() {
            shared.complete(result);
        }
    }
}

impl<T> Drop for Sender<T> {
    fn drop(&mut self) {
        if let Some(shared) = self.0.take() {
            shared.complete(Err(Error::Closed));
        }
    }
}

impl<T> Completion<T> {
    /// Wait without polling or spinning.
    ///
    /// # Errors
    /// Returns the operation's failure or a closed device error.
    pub fn wait(self) -> Result<T> {
        let mut state = self.0.lock();
        loop {
            if let Some(result) = state.result.take() {
                return result;
            }
            if state.finished {
                return Err(Error::Closed);
            }
            state = self
                .0
                .ready
                .wait(state)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }
}

impl<T> Future for Completion<T> {
    type Output = Result<T>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let mut state = self.0.lock();
        state.result.take().map_or_else(
            || {
                if state.finished {
                    return Poll::Ready(Err(Error::Closed));
                }
                if state
                    .waker
                    .as_ref()
                    .is_none_or(|old| !old.will_wake(cx.waker()))
                {
                    state.waker = Some(cx.waker().clone());
                }
                Poll::Pending
            },
            Poll::Ready,
        )
    }
}
