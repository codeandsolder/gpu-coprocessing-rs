//! Vulkan compute backend with topology-aware coherent host memory, explicit
//! staging on discrete devices and caller-owned host allocations where the
//! device supports `VK_EXT_external_memory_host`.
use crate::{
    Backend, Capabilities, Error, HostMemory, Memory, Placement, Result, Transfer,
    TransferDirection,
};
use ash::{Entry, vk};
use std::{collections::HashMap, ffi::CStr, ptr::NonNull, sync::Arc};

fn driver(error: vk::Result) -> Error {
    Error::Driver(format!("Vulkan {error:?}"))
}

struct Instance {
    _entry: Entry,
    raw: ash::Instance,
}

impl Instance {
    fn host_import_alignment(&self, physical: vk::PhysicalDevice) -> Result<usize> {
        // SAFETY: physical device belongs to this live instance.
        unsafe {
            let extension = self
                .raw
                .enumerate_device_extension_properties(physical)
                .map_err(driver)?
                .iter()
                .any(|e| {
                    CStr::from_ptr(e.extension_name.as_ptr())
                        == ash::ext::external_memory_host::NAME
                });
            let mut import_alignment = 0;
            if extension {
                let mut host_props = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
                self.raw.get_physical_device_properties2(
                    physical,
                    &mut vk::PhysicalDeviceProperties2::default().push_next(&mut host_props),
                );
                let info = vk::PhysicalDeviceExternalBufferInfo::default()
                    .usage(
                        vk::BufferUsageFlags::STORAGE_BUFFER
                            | vk::BufferUsageFlags::TRANSFER_SRC
                            | vk::BufferUsageFlags::TRANSFER_DST,
                    )
                    .handle_type(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT);
                let mut external = vk::ExternalBufferProperties::default();
                self.raw.get_physical_device_external_buffer_properties(
                    physical,
                    &info,
                    &mut external,
                );
                if external
                    .external_memory_properties
                    .external_memory_features
                    .contains(vk::ExternalMemoryFeatureFlags::IMPORTABLE)
                    && !external
                        .external_memory_properties
                        .external_memory_features
                        .contains(vk::ExternalMemoryFeatureFlags::DEDICATED_ONLY)
                {
                    import_alignment =
                        usize::try_from(host_props.min_imported_host_pointer_alignment)
                            .map_err(|_| Error::Range)?;
                }
            }
            Ok(import_alignment)
        }
    }
}

impl Drop for Instance {
    fn drop(&mut self) {
        // SAFETY: all logical devices retain the instance until destruction.
        unsafe {
            self.raw.destroy_instance(None);
        }
    }
}

struct Native {
    device: ash::Device,
    instance: Arc<Instance>,
}

impl Drop for Native {
    fn drop(&mut self) {
        // SAFETY: native allocations and command lane retain this owner.
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_device(None);
        }
    }
}

/// A Vulkan physical device available to the compute runtime.
#[derive(Debug, Clone)]
pub struct Adapter {
    /// Index in the physical-device enumeration for this instance.
    pub ordinal: usize,
    /// Driver-reported device name.
    pub name: String,
    /// Whether this is an integrated GPU.
    pub integrated: bool,
    /// Whether a compute-capable queue is available.
    pub compute: bool,
}

fn instance() -> Result<Arc<Instance>> {
    // SAFETY: dynamically load the system Vulkan loader and create an
    // instance with no enabled instance extensions or callback pointers.
    unsafe {
        let entry = Entry::load().map_err(|_| Error::Unsupported)?;
        let app = vk::ApplicationInfo::default()
            .application_name(c"gpu-coprocessing")
            .api_version(vk::API_VERSION_1_1);
        let raw = entry
            .create_instance(
                &vk::InstanceCreateInfo::default().application_info(&app),
                None,
            )
            .map_err(driver)?;
        Ok(Arc::new(Instance { _entry: entry, raw }))
    }
}

/// Enumerate Vulkan adapters without allocating compute resources.
///
/// # Errors
/// Returns loader and enumeration errors.
pub fn adapters() -> Result<Vec<Adapter>> {
    let instance = instance()?;
    // SAFETY: live Vulkan instance; properties are driver-initialized.
    unsafe {
        Ok(instance
            .raw
            .enumerate_physical_devices()
            .map_err(driver)?
            .into_iter()
            .enumerate()
            .map(|(ordinal, physical)| {
                let props = instance.raw.get_physical_device_properties(physical);
                let compute = instance
                    .raw
                    .get_physical_device_queue_family_properties(physical)
                    .iter()
                    .any(|q| q.queue_count != 0 && q.queue_flags.contains(vk::QueueFlags::COMPUTE));
                Adapter {
                    ordinal,
                    name: CStr::from_ptr(props.device_name.as_ptr())
                        .to_string_lossy()
                        .into_owned(),
                    integrated: props.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU,
                    compute,
                }
            })
            .collect())
    }
}

struct RawBuffer {
    owner: Arc<Native>,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    mapping: Option<NonNull<u8>>,
    imported: Option<HostMemory>,
    size: usize,
}

impl RawBuffer {
    fn new(owner: Arc<Native>, size: usize, import: bool) -> Result<Self> {
        let mut external = vk::ExternalMemoryBufferCreateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT);
        let mut info = vk::BufferCreateInfo::default()
            .size(u64::try_from(size).map_err(|_| Error::Range)?)
            .usage(
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        if import {
            info = info.push_next(&mut external);
        }
        // SAFETY: valid create info, live logical device.
        let buffer = unsafe { owner.device.create_buffer(&info, None) }.map_err(driver)?;
        Ok(Self {
            owner,
            buffer,
            memory: vk::DeviceMemory::null(),
            mapping: None,
            imported: None,
            size,
        })
    }

    fn requirements(&self) -> vk::MemoryRequirements {
        // SAFETY: buffer belongs to the retained device.
        unsafe {
            self.owner
                .device
                .get_buffer_memory_requirements(self.buffer)
        }
    }

    fn bind(
        &mut self,
        size: u64,
        index: u32,
        host: bool,
        imported: Option<HostMemory>,
    ) -> Result<()> {
        let mut import_info = vk::ImportMemoryHostPointerInfoEXT::default();
        let mut alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(size)
            .memory_type_index(index);
        if let Some(memory) = &imported {
            import_info = import_info
                .handle_type(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT)
                .host_pointer(memory.as_ptr().cast());
            alloc = alloc.push_next(&mut import_info);
        }
        // SAFETY: memory requirements and import alignment are checked by the
        // caller. The imported allocation remains owned through native free.
        unsafe {
            self.memory = self
                .owner
                .device
                .allocate_memory(&alloc, None)
                .map_err(driver)?;
            self.imported = imported;
            self.owner
                .device
                .bind_buffer_memory(self.buffer, self.memory, 0)
                .map_err(driver)?;
            if host && self.imported.is_none() {
                let ptr = self
                    .owner
                    .device
                    .map_memory(self.memory, 0, size, vk::MemoryMapFlags::empty())
                    .map_err(driver)?;
                self.mapping = Some(NonNull::new(ptr.cast::<u8>()).ok_or(Error::Budget)?);
                std::ptr::write_bytes(ptr.cast::<u8>(), 0, self.size);
            }
        }
        Ok(())
    }

    fn pointer(&self) -> Result<*mut u8> {
        self.imported
            .as_ref()
            .map(HostMemory::as_ptr)
            .or_else(|| self.mapping.map(NonNull::as_ptr))
            .ok_or(Error::Unsupported)
    }
}

impl Drop for RawBuffer {
    fn drop(&mut self) {
        // SAFETY: retained device; runtime has established completion before
        // reclamation. Imported storage drops after the Vulkan memory object.
        unsafe {
            if self.mapping.is_some() {
                self.owner.device.unmap_memory(self.memory);
            }
            self.owner.device.destroy_buffer(self.buffer, None);
            if self.memory != vk::DeviceMemory::null() {
                self.owner.device.free_memory(self.memory, None);
            }
        }
    }
}

/// A scoped device buffer and optional coherent host mirror.
pub struct Allocation {
    device: RawBuffer,
    staging: Option<RawBuffer>,
    bytes: usize,
    host: bool,
}

impl Allocation {
    /// Native storage buffer.
    #[must_use = "Use the returned value or explicitly discard it"]
    pub const fn buffer(&self) -> vk::Buffer {
        self.device.buffer
    }
    /// Logical length, not padded native transfer size.
    #[must_use = "Use the returned value or explicitly discard it"]
    pub const fn len(&self) -> usize {
        self.bytes
    }
    /// Allocations are nonempty.
    #[must_use = "Use the returned value or explicitly discard it"]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn host_buffer(&self) -> Result<&RawBuffer> {
        if self.host {
            Ok(self.staging.as_ref().unwrap_or(&self.device))
        } else {
            Err(Error::Unsupported)
        }
    }
}

/// One ordered Vulkan compute queue and reusable command/fence state.
pub struct Vulkan {
    owner: Arc<Native>,
    physical: vk::PhysicalDevice,
    memory: vk::PhysicalDeviceMemoryProperties,
    queue: vk::Queue,
    pool: vk::CommandPool,
    command: vk::CommandBuffer,
    fence: vk::Fence,
    pending: bool,
    integrated: bool,
    host_import: Option<ash::ext::external_memory_host::Device>,
    import_alignment: usize,
}

impl Vulkan {
    /// Open a physical device by its enumeration ordinal.
    ///
    /// # Errors
    /// Returns loader, capability and initialization failures.
    pub fn open(ordinal: usize) -> Result<Self> {
        let instance = instance()?;
        // SAFETY: all handles are produced by the live instance and device;
        // initialization failures are cleaned by the owning RAII objects.
        unsafe {
            let physical = *instance
                .raw
                .enumerate_physical_devices()
                .map_err(driver)?
                .get(ordinal)
                .ok_or(Error::Range)?;
            let properties = instance.raw.get_physical_device_properties(physical);
            let integrated = properties.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU;
            let family = instance
                .raw
                .get_physical_device_queue_family_properties(physical)
                .iter()
                .position(|q| q.queue_count > 0 && q.queue_flags.contains(vk::QueueFlags::COMPUTE))
                .ok_or(Error::Unsupported)?;
            let family = u32::try_from(family).map_err(|_| Error::Range)?;
            let import_alignment = instance.host_import_alignment(physical)?;
            let priority = [1.0];
            let queues = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(family)
                .queue_priorities(&priority)];
            let ext = [ash::ext::external_memory_host::NAME.as_ptr()];
            let extensions = if import_alignment != 0 { &ext[..] } else { &[] };
            let device = instance
                .raw
                .create_device(
                    physical,
                    &vk::DeviceCreateInfo::default()
                        .queue_create_infos(&queues)
                        .enabled_extension_names(extensions),
                    None,
                )
                .map_err(driver)?;
            let queue = device.get_device_queue(family, 0);
            let host_import = (import_alignment != 0)
                .then(|| ash::ext::external_memory_host::Device::new(&instance.raw, &device));
            let memory = instance.raw.get_physical_device_memory_properties(physical);
            let owner = Arc::new(Native { device, instance });
            let mut this = Self {
                owner,
                physical,
                memory,
                queue,
                pool: vk::CommandPool::null(),
                command: vk::CommandBuffer::null(),
                fence: vk::Fence::null(),
                pending: false,
                integrated,
                host_import,
                import_alignment,
            };
            let device = &this.owner.device;
            this.pool = device
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(family)
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
                .map_err(driver)?;
            this.command = *device
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(this.pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
                .map_err(driver)?
                .first()
                .ok_or(Error::Unsupported)?;
            this.fence = device
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .map_err(driver)?;
            Ok(this)
        }
    }

    /// Minimum host pointer alignment for imported allocations, if supported.
    #[must_use = "Use the returned value or explicitly discard it"]
    pub const fn import_alignment(&self) -> Option<usize> {
        if self.import_alignment == 0 {
            None
        } else {
            Some(self.import_alignment)
        }
    }

    /// Native logical device, for creating application-specific pipelines.
    #[must_use = "Use the returned value or explicitly discard it"]
    pub fn native_device(&self) -> &ash::Device {
        &self.owner.device
    }

    /// Native physical device.
    #[must_use = "Use the returned value or explicitly discard it"]
    pub const fn physical_device(&self) -> vk::PhysicalDevice {
        self.physical
    }

    /// Native instance for querying device properties.
    #[must_use = "Use the returned value or explicitly discard it"]
    pub fn native_instance(&self) -> &ash::Instance {
        &self.owner.instance.raw
    }

    /// Record a batch into the ordered compute command buffer. The runtime
    /// establishes completion after the outer submission returns.
    ///
    /// # Safety
    /// Record only valid commands referencing live resources from this device.
    /// All resources must remain valid until completion; the callback must not
    /// submit/reset/free the command buffer or panic.
    ///
    /// # Errors
    /// Returns record, submission and driver errors.
    pub unsafe fn record(
        &mut self,
        commands: impl FnOnce(&ash::Device, vk::CommandBuffer) -> Result<()>,
    ) -> Result<()> {
        // SAFETY: owning lane; ordered work must finish before reuse.
        unsafe { self.finish() }?;
        let d = &self.owner.device;
        let cmd = self.command;
        // SAFETY: owning lane, previous submission completed, valid command
        // pool and fence. Broad barriers cover host/transfer/compute accesses.
        unsafe {
            d.reset_fences(&[self.fence]).map_err(driver)?;
            d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .map_err(driver)?;
            d.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .map_err(driver)?;
            let before = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::MEMORY_WRITE | vk::AccessFlags::HOST_WRITE)
                .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)];
            d.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::ALL_COMMANDS | vk::PipelineStageFlags::HOST,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &before,
                &[],
                &[],
            );
            commands(d, cmd)?;
            let after = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ)];
            d.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &after,
                &[],
                &[],
            );
            d.end_command_buffer(cmd).map_err(driver)?;
            let buffers = [cmd];
            d.queue_submit(
                self.queue,
                &[vk::SubmitInfo::default().command_buffers(&buffers)],
                self.fence,
            )
            .map_err(driver)?;
            self.pending = true;
        }
        Ok(())
    }

    fn memory_type(&self, bits: u32, host: bool) -> Result<u32> {
        let required = if host {
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT
        } else {
            vk::MemoryPropertyFlags::DEVICE_LOCAL
        };
        (0..self.memory.memory_type_count)
            .filter(|i| bits & (1 << i) != 0)
            .filter_map(|i| {
                self.memory
                    .memory_types
                    .get(i as usize)
                    .map(|t| (i, t.property_flags))
            })
            .filter(|(_, flags)| flags.contains(required))
            .max_by_key(|(_, flags)| {
                (
                    host && flags.contains(vk::MemoryPropertyFlags::HOST_CACHED),
                    flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL),
                )
            })
            .map(|(index, _)| index)
            .ok_or(Error::Unsupported)
    }
}

// SAFETY: native allocations retain their logical device; the owning lane
// serializes all access and waits on its fence before exposing host slices.
unsafe impl Backend for Vulkan {
    type Allocation = Allocation;

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            backend: "vulkan",
            shared_host_memory: self.integrated,
            host_import: self.host_import.is_some(),
            import_alignment: self.import_alignment(),
        }
    }

    unsafe fn allocate(
        &mut self,
        bytes: usize,
        placement: Placement,
        available: Memory,
    ) -> Result<(Allocation, Memory)> {
        let size = bytes.checked_next_multiple_of(4).ok_or(Error::Range)?;
        if size == 0 {
            return Err(Error::Range);
        }
        let host = placement == Placement::HostDevice;
        let shared = host && self.integrated;
        let mut device = RawBuffer::new(Arc::clone(&self.owner), size, false)?;
        let mut staging = if host && !shared {
            Some(RawBuffer::new(Arc::clone(&self.owner), size, false)?)
        } else {
            None
        };
        let req = device.requirements();
        let staging_req = staging.as_ref().map(RawBuffer::requirements);
        let device_cost = usize::try_from(req.size).map_err(|_| Error::Range)?;
        let host_cost = if shared {
            device_cost
        } else {
            usize::try_from(staging_req.map_or(0, |r| r.size)).map_err(|_| Error::Range)?
        };
        let cost = Memory {
            host: host_cost,
            device: if shared { 0 } else { device_cost },
        };
        if cost.host > available.host || cost.device > available.device {
            return Err(Error::Budget);
        }
        device.bind(
            req.size,
            self.memory_type(req.memory_type_bits, shared)?,
            shared,
            None,
        )?;
        if let (Some(staging), Some(req)) = (&mut staging, staging_req) {
            staging.bind(
                req.size,
                self.memory_type(req.memory_type_bits, true)?,
                true,
                None,
            )?;
        }
        let allocation = Allocation {
            device,
            staging,
            bytes,
            host,
        };
        // SAFETY: newly allocated buffer, no other accesses.
        let result = unsafe { self.clear(&allocation) };
        // SAFETY: owning lane; ordered work must finish before reuse.
        unsafe { self.finish() }?;
        result?;
        Ok((allocation, cost))
    }

    unsafe fn import(
        &mut self,
        memory: HostMemory,
        available: Memory,
    ) -> Result<(Allocation, Memory)> {
        let ext = self.host_import.as_ref().ok_or(Error::Unsupported)?;
        let bytes = memory.len();
        let size = bytes.checked_next_multiple_of(4).ok_or(Error::Range)?;
        let allocated = memory.allocated_bytes();
        if allocated > available.host {
            return Err(Error::Budget);
        }
        if memory.alignment() < self.import_alignment
            || !allocated.is_multiple_of(self.import_alignment)
        {
            return Err(Error::Range);
        }
        let mut buffer = RawBuffer::new(Arc::clone(&self.owner), size, true)?;
        let req = buffer.requirements();
        if req.size > u64::try_from(allocated).map_err(|_| Error::Range)? {
            return Err(Error::Range);
        }
        let mut properties = vk::MemoryHostPointerPropertiesEXT::default();
        // SAFETY: pointer is from a live aligned owned allocation.
        let status = unsafe {
            (ext.fp().get_memory_host_pointer_properties_ext)(
                self.owner.device.handle(),
                vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT,
                memory.as_ptr().cast(),
                &raw mut properties,
            )
        };
        if status != vk::Result::SUCCESS {
            return Err(driver(status));
        }
        let index = self.memory_type(req.memory_type_bits & properties.memory_type_bits, true)?;
        buffer.bind(
            u64::try_from(allocated).map_err(|_| Error::Range)?,
            index,
            true,
            Some(memory),
        )?;
        Ok((
            Allocation {
                device: buffer,
                staging: None,
                bytes,
                host: true,
            },
            Memory {
                host: allocated,
                device: 0,
            },
        ))
    }

    unsafe fn clear(&mut self, allocation: &Allocation) -> Result<()> {
        if allocation.host {
            let host = allocation.host_buffer()?;
            // SAFETY: idle initialized allocation; no GPU accesses in flight.
            unsafe {
                std::ptr::write_bytes(host.pointer()?, 0, allocation.bytes);
            }
        }
        // SAFETY: valid buffer, transfer usage, padded length is a multiple of 4.
        unsafe {
            self.record(|d, cmd| {
                d.cmd_fill_buffer(cmd, allocation.device.buffer, 0, vk::WHOLE_SIZE, 0);
                Ok(())
            })
        }
    }

    unsafe fn host_pointer(&mut self, allocation: &Allocation) -> Result<NonNull<u8>> {
        NonNull::new(allocation.host_buffer()?.pointer()?).ok_or(Error::Unsupported)
    }

    unsafe fn transfer(
        &mut self,
        regions: &[Transfer<'_, Allocation>],
        direction: TransferDirection,
    ) -> Result<()> {
        let mut copies = HashMap::<_, Vec<vk::BufferCopy>>::new();
        for region in regions {
            let allocation = region.allocation;
            allocation.host_buffer()?;
            if region.len == 0
                || region
                    .offset
                    .checked_add(region.len)
                    .is_none_or(|end| end > allocation.bytes)
            {
                return Err(Error::Range);
            }
            if let Some(staging) = &allocation.staging {
                let (source, destination) = match direction {
                    TransferDirection::Upload => (staging.buffer, allocation.device.buffer),
                    TransferDirection::Download => (allocation.device.buffer, staging.buffer),
                };
                let offset = u64::try_from(region.offset).map_err(|_| Error::Range)?;
                let size = u64::try_from(region.len).map_err(|_| Error::Range)?;
                copies.entry((source, destination)).or_default().push(
                    vk::BufferCopy::default()
                        .src_offset(offset)
                        .dst_offset(offset)
                        .size(size),
                );
            }
        }
        if copies.is_empty() {
            return Ok(());
        }
        // SAFETY: valid distinct host/device mirrors; independent in-bounds
        // copies, all recorded in one command buffer and fenced by the runtime.
        unsafe {
            self.record(|device, command| {
                for ((source, destination), regions) in &copies {
                    device.cmd_copy_buffer(command, *source, *destination, regions);
                }
                Ok(())
            })
        }
    }

    unsafe fn finish(&mut self) -> Result<()> {
        if self.pending {
            // SAFETY: fence belongs to the submitted command on this lane.
            unsafe {
                self.owner
                    .device
                    .wait_for_fences(&[self.fence], true, u64::MAX)
                    .map_err(driver)?;
            }
            self.pending = false;
        }
        Ok(())
    }
}

impl Drop for Vulkan {
    fn drop(&mut self) {
        // SAFETY: exclusive queue access; complete submitted work before
        // destroying command state. Native owner retains logical device.
        unsafe {
            let _ = self.owner.device.device_wait_idle();
            if self.fence != vk::Fence::null() {
                self.owner.device.destroy_fence(self.fence, None);
            }
            if self.pool != vk::CommandPool::null() {
                self.owner.device.destroy_command_pool(self.pool, None);
            }
        }
    }
}
