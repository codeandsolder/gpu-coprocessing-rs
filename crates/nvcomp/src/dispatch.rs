//! Bridge a reusable CUDA arena to a persistent owned-frame worker.
use crate::Batch;
use gpu_coprocessing::{Error, Result, dispatch::Encoder};
use std::{
    future::Future,
    pin::pin,
    sync::Arc,
    task::{Context, Poll, Wake, Waker},
    thread,
};

struct ThreadWake(thread::Thread);
impl Wake for ThreadWake {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }
}

fn wait<T>(future: impl Future<Output = T>) -> T {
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

impl Encoder for Batch {
    fn encode(&mut self, frames: &[&[u8]]) -> Result<Vec<Vec<u8>>> {
        let lengths = frames.iter().map(|frame| frame.len()).collect::<Vec<_>>();
        wait(async {
            let output = self
                .compress(&lengths, |index, bytes| {
                    bytes.copy_from_slice(frames.get(index).ok_or(Error::Range)?);
                    Ok(())
                })
                .await?;
            let result = (0..output.len())
                .map(|i| output.frame(i).map(<[u8]>::to_vec))
                .collect::<Result<Vec<_>>>()?;
            output.release().await?;
            Ok(result)
        })
    }
}
