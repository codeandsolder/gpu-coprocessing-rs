use crate::{Backend, Buffer, Completion, Error, Result};
use std::ptr::NonNull;

/// How the host intends to access a region.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostAccess {
    /// Download the latest bytes; read-only host access.
    Read,
    /// Read the initialized host storage as-is, without a device download.
    /// The caller is responsible for making its contents current (for example
    /// via an ordered native operation writing directly to mapped host memory).
    ReadHost,
    /// Download the latest bytes and upload modifications on release.
    ReadWrite,
    /// Skip download. The caller must replace the entire requested region.
    Overwrite,
}

impl HostAccess {
    pub(crate) const fn downloads(self) -> bool {
        matches!(self, Self::Read | Self::ReadWrite)
    }

    pub(crate) const fn uploads(self) -> bool {
        matches!(self, Self::ReadWrite | Self::Overwrite)
    }
}

/// A nonempty checked range within an owned buffer.
pub struct Region<B: Backend> {
    pub(crate) buffer: Buffer<B>,
    pub(crate) offset: usize,
    pub(crate) len: usize,
}

impl<B: Backend> Clone for Region<B> {
    fn clone(&self) -> Self {
        Self {
            buffer: self.buffer.clone(),
            offset: self.offset,
            len: self.len,
        }
    }
}

impl<B: Backend> Region<B> {
    /// Construct a range, without copying any data.
    ///
    /// # Errors
    /// Returns Range for empty or out-of-bounds intervals.
    pub fn new(buffer: &Buffer<B>, offset: usize, len: usize) -> Result<Self> {
        if len == 0 || offset.checked_add(len).is_none_or(|end| end > buffer.len()) {
            return Err(Error::Range);
        }
        Ok(Self {
            buffer: buffer.clone(),
            offset,
            len,
        })
    }

    /// The full logical extent.
    #[must_use = "Use the returned value or explicitly discard it"]
    pub fn whole(buffer: &Buffer<B>) -> Self {
        Self {
            buffer: buffer.clone(),
            offset: 0,
            len: buffer.len(),
        }
    }

    /// Byte offset.
    #[must_use = "Use the returned value or explicitly discard it"]
    pub const fn offset(&self) -> usize {
        self.offset
    }

    /// Byte length.
    #[must_use = "Use the returned value or explicitly discard it"]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Regions are nonempty.
    #[must_use = "Use the returned value or explicitly discard it"]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

pub struct Pointer {
    pub(crate) address: NonNull<u8>,
    pub(crate) len: usize,
}

// SAFETY: the unsafe Backend contract guarantees stable, thread-accessible
// host mappings; each pointer is owned by an exclusive mapping lease, and
// no driver work can touch the mapped allocation until the lease is released.
unsafe impl Send for Pointer {}

pub struct Mapping<B: Backend> {
    pub(crate) regions: Vec<Region<B>>,
    pub(crate) pointers: Vec<Pointer>,
    pub(crate) access: HostAccess,
}

/// Exclusive host access to nonoverlapping regions.
///
/// The caller can perform disk IO, network IO or CPU work off the device lane. Native
/// work on other allocations may proceed while this mapping exists.
///
/// Releasing (including dropping) uploads write regions, in command order.
/// Use `release()` to observe errors and completion before native submission.
#[must_use = "Use the returned value or explicitly discard it"]
pub struct HostBatch<B: Backend>(pub(crate) Option<Mapping<B>>);

impl<B: Backend> HostBatch<B> {
    /// Number of mapped regions, in request order.
    #[must_use = "Use the returned value or explicitly discard it"]
    pub fn len(&self) -> usize {
        self.0.as_ref().map_or(0, |mapping| mapping.pointers.len())
    }

    /// Whether this mapping is empty.
    #[must_use = "Use the returned value or explicitly discard it"]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Borrow the requested region for host reads.
    /// `Overwrite` and `ReadHost` mappings contain initialized but potentially stale bytes.
    ///
    /// # Errors
    /// Returns Range for an invalid region index.
    pub fn bytes(&self, index: usize) -> Result<&[u8]> {
        let p = self
            .0
            .as_ref()
            .and_then(|mapping| mapping.pointers.get(index))
            .ok_or(Error::Range)?;
        // SAFETY: the lease prevents device and other host accesses, and
        // this slice cannot outlive the exclusive mapping.
        Ok(unsafe { std::slice::from_raw_parts(p.address.as_ptr(), p.len) })
    }

    /// Borrow the requested region for host writes.
    ///
    /// # Errors
    /// Returns Unsupported for a read-only mapping or Range for invalid index.
    pub fn bytes_mut(&mut self, index: usize) -> Result<&mut [u8]> {
        let mapping = self.0.as_mut().ok_or(Error::Closed)?;
        if !mapping.access.uploads() {
            return Err(Error::Unsupported);
        }
        let p = mapping.pointers.get_mut(index).ok_or(Error::Range)?;
        // SAFETY: unique mapping borrow; requested intervals do not overlap.
        Ok(unsafe { std::slice::from_raw_parts_mut(p.address.as_ptr(), p.len) })
    }

    /// Return host ownership to the runtime, uploading write regions.
    ///
    /// # Errors
    /// Returns Closed if the device has stopped. Transfer errors are returned
    /// through the completion.
    pub fn release(mut self) -> Result<Completion<()>> {
        let mapping = self.0.take().ok_or(Error::Closed)?;
        crate::runtime::release_mapping(mapping)
    }
}

impl<B: Backend> Drop for HostBatch<B> {
    fn drop(&mut self) {
        if let Some(mapping) = self.0.take() {
            let _ = crate::runtime::release_mapping(mapping);
        }
    }
}
