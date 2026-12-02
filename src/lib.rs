//! Shared GPU resource ownership. Native operations execute on a device-owned
//! lane; codecs and other domain algorithms remain in their callers.
mod completion;
pub mod dispatch;
mod host;
mod mapping;
mod runtime;
mod schedule;

#[cfg(feature = "cuda")]
pub mod cuda;
#[cfg(feature = "vulkan")]
pub mod vulkan;

pub use completion::Completion;
pub use host::HostMemory;
pub use mapping::{HostAccess, HostBatch, Region};
pub use runtime::{
    Backend, Buffer, Capabilities, Device, Limits, Memory, Placement, Statistics, Transfer,
    TransferDirection,
};
pub use schedule::FenceWait;

/// An allocation, execution or admission failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// The driver rejected an operation.
    Driver(String),
    /// The requested backend or memory placement is unavailable.
    Unsupported,
    /// The device's memory budget cannot accommodate this request.
    Budget,
    /// The bounded submission queue is full.
    Busy,
    /// The device has shut down or lost its execution lane.
    Closed,
    /// A buffer belongs to a different device.
    ForeignBuffer,
    /// Invalid size or range.
    Range,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for Error {}

/// Runtime operation result.
pub type Result<T> = std::result::Result<T, Error>;
