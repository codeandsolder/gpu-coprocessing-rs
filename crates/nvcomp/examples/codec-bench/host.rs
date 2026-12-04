use gpu_coprocessing::{Error, Result};
use std::{
    future::Future,
    pin::pin,
    sync::Arc,
    task::{Context, Poll, Wake, Waker},
    thread,
    time::Duration,
};

struct ThreadWake(thread::Thread);
impl Wake for ThreadWake {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }
}

pub fn block_on<T>(future: impl Future<Output = T>) -> T {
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

pub fn cpu_time() -> Result<Duration> {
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
