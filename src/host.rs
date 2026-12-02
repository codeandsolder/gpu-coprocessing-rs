use crate::{Error, Result};
use std::{
    alloc::{Layout, alloc_zeroed, dealloc},
    ptr::NonNull,
};

/// An initialized, aligned host allocation whose ownership can be transferred
/// into a device mapping.
///
/// Alignment and padded size must satisfy the backend's
/// import capabilities (including the host page size).
pub struct HostMemory {
    pointer: NonNull<u8>,
    layout: Layout,
    len: usize,
}

// SAFETY: the allocation is uniquely owned; slices borrow that ownership.
unsafe impl Send for HostMemory {}

impl HostMemory {
    /// Allocate initialized aligned memory.
    ///
    /// # Errors
    /// Returns Range for invalid sizes/alignment or Budget on allocation failure.
    pub fn new(len: usize, alignment: usize) -> Result<Self> {
        if len == 0 || !alignment.is_power_of_two() {
            return Err(Error::Range);
        }
        let size = len
            .checked_next_multiple_of(alignment)
            .ok_or(Error::Range)?;
        let layout = Layout::from_size_align(size, alignment).map_err(|_| Error::Range)?;
        // SAFETY: nonzero valid layout; successful allocation is initialized.
        let pointer = NonNull::new(unsafe { alloc_zeroed(layout) }).ok_or(Error::Budget)?;
        Ok(Self {
            pointer,
            layout,
            len,
        })
    }

    /// The logical bytes.
    #[must_use = "Use the returned value or explicitly discard it"]
    pub const fn bytes(&self) -> &[u8] {
        // SAFETY: uniquely owned initialized allocation, valid logical extent.
        unsafe { std::slice::from_raw_parts(self.pointer.as_ptr(), self.len) }
    }

    /// The logical bytes, exclusively borrowed.
    #[must_use = "Use the returned value or explicitly discard it"]
    pub const fn bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: exclusive borrow and initialized allocation.
        unsafe { std::slice::from_raw_parts_mut(self.pointer.as_ptr(), self.len) }
    }

    /// Actual allocation size, including alignment padding.
    #[must_use = "Use the returned value or explicitly discard it"]
    pub const fn allocated_bytes(&self) -> usize {
        self.layout.size()
    }

    /// Allocation alignment.
    #[must_use = "Use the returned value or explicitly discard it"]
    pub const fn alignment(&self) -> usize {
        self.layout.align()
    }

    /// Logical length.
    #[must_use = "Use the returned value or explicitly discard it"]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Allocations are never empty.
    #[must_use = "Use the returned value or explicitly discard it"]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Pointer for native import. Dereferencing requires the appropriate
    /// ownership and synchronization guarantees.
    #[must_use = "Use the returned value or explicitly discard it"]
    pub const fn as_ptr(&self) -> *mut u8 {
        self.pointer.as_ptr()
    }
}

impl Drop for HostMemory {
    fn drop(&mut self) {
        // SAFETY: this is the original allocation and exact layout.
        unsafe {
            dealloc(self.pointer.as_ptr(), self.layout);
        }
    }
}
