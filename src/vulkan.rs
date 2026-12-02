//! Vulkan compute backend with topology-aware coherent host memory, explicit
//! staging on discrete devices and caller-owned host allocations where the
//! device supports `VK_EXT_external_memory_host`.
use crate::{
    Backend, Capabilities, Error, FenceWait, HostMemory, Memory, Placement, Result, Transfer,
    TransferDirection,
};
use ash::{Entry, vk};
use std::{cell::Cell, collections::HashMap, ffi::CStr, ptr::NonNull, sync::Arc};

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
            .api_version(vk::API_VERSION_1_2);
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
    last: Cell<Option<Dependency>>,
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

#[derive(Clone, Copy)]
struct Dependency {
    semaphore: vk::Semaphore,
    value: u64,
}

struct Slot {
    owner: Arc<Native>,
    pool: vk::CommandPool,
    command: vk::CommandBuffer,
    fence: vk::Fence,
    timeline: vk::Semaphore,
    value: u64,
    pending: bool,
    recording: bool,
    dependencies: HashMap<vk::Semaphore, u64>,
}

impl Slot {
    fn new(owner: Arc<Native>, family: u32) -> Result<Self> {
        let mut slot = Self {
            owner,
            pool: vk::CommandPool::null(),
            command: vk::CommandBuffer::null(),
            fence: vk::Fence::null(),
            timeline: vk::Semaphore::null(),
            value: 0,
            pending: false,
            recording: false,
            dependencies: HashMap::new(),
        };
        let device = &slot.owner.device;
        // SAFETY: valid device and family; slot owns every created handle.
        unsafe {
            slot.pool = device
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(family)
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
                .map_err(driver)?;
            slot.command = *device
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(slot.pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
                .map_err(driver)?
                .first()
                .ok_or(Error::Unsupported)?;
            slot.fence = device
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .map_err(driver)?;
            let mut kind = vk::SemaphoreTypeCreateInfo::default()
                .semaphore_type(vk::SemaphoreType::TIMELINE)
                .initial_value(0);
            slot.timeline = device
                .create_semaphore(
                    &vk::SemaphoreCreateInfo::default().push_next(&mut kind),
                    None,
                )
                .map_err(driver)?;
        }
        Ok(slot)
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        // SAFETY: the owning lane drains all work and joins waiters before
        // dropping slots. Partial initialization has no submitted work.
        unsafe {
            if self.timeline != vk::Semaphore::null() {
                self.owner.device.destroy_semaphore(self.timeline, None);
            }
            if self.fence != vk::Fence::null() {
                self.owner.device.destroy_fence(self.fence, None);
            }
            if self.pool != vk::CommandPool::null() {
                self.owner.device.destroy_command_pool(self.pool, None);
            }
        }
    }
}

/// Vulkan compute queue with independently fenced command buffer slots.
pub struct Vulkan {
    owner: Arc<Native>,
    physical: vk::PhysicalDevice,
    memory: vk::PhysicalDeviceMemoryProperties,
    queues: Vec<vk::Queue>,
    family: u32,
    slots: Vec<Slot>,
    selected: usize,
    integrated: bool,
    host_import: Option<ash::ext::external_memory_host::Device>,
    import_alignment: usize,
}

impl Vulkan {
    /// Open a physical device by its enumeration ordinal.
    ///
    /// # Errors
    /// Returns loader, capability and initialization failures.
    pub fn open(ordinal: usize, streams: usize) -> Result<Self> {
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
            if properties.api_version < vk::API_VERSION_1_2 {
                return Err(Error::Unsupported);
            }
            let mut timeline = vk::PhysicalDeviceTimelineSemaphoreFeatures::default();
            instance.raw.get_physical_device_features2(
                physical,
                &mut vk::PhysicalDeviceFeatures2::default().push_next(&mut timeline),
            );
            if timeline.timeline_semaphore == vk::FALSE {
                return Err(Error::Unsupported);
            }
            let families = instance
                .raw
                .get_physical_device_queue_family_properties(physical);
            let (family, properties) = families
                .iter()
                .enumerate()
                .filter(|(_, q)| {
                    q.queue_count > 0 && q.queue_flags.contains(vk::QueueFlags::COMPUTE)
                })
                .max_by_key(|(_, q)| {
                    (
                        q.queue_count,
                        !q.queue_flags.contains(vk::QueueFlags::GRAPHICS),
                    )
                })
                .ok_or(Error::Unsupported)?;
            let family = u32::try_from(family).map_err(|_| Error::Range)?;
            let count = usize::try_from(properties.queue_count)
                .map_err(|_| Error::Range)?
                .min(streams.checked_add(1).ok_or(Error::Range)?);
            let import_alignment = instance.host_import_alignment(physical)?;
            let priority = vec![1.0; count];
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
                        .enabled_extension_names(extensions)
                        .push_next(&mut timeline),
                    None,
                )
                .map_err(driver)?;
            let queues = (0..u32::try_from(count).map_err(|_| Error::Range)?)
                .map(|index| device.get_device_queue(family, index))
                .collect();
            let host_import = (import_alignment != 0)
                .then(|| ash::ext::external_memory_host::Device::new(&instance.raw, &device));
            let memory = instance.raw.get_physical_device_memory_properties(physical);
            let owner = Arc::new(Native { device, instance });
            let slot = Slot::new(Arc::clone(&owner), family)?;
            Ok(Self {
                owner,
                physical,
                memory,
                queues,
                family,
                slots: vec![slot],
                selected: 0,
                integrated,
                host_import,
                import_alignment,
            })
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
    /// Include every accessed leased allocation in allocations. Record only
    /// valid commands referencing live resources from this device. All resources
    /// must remain valid until completion; the callback must not
    /// submit/reset/free the command buffer or panic.
    ///
    /// # Errors
    /// Returns record, submission and driver errors.
    pub unsafe fn record(
        &mut self,
        allocations: &[&Allocation],
        commands: impl FnOnce(&ash::Device, vk::CommandBuffer) -> Result<()>,
    ) -> Result<()> {
        let d = &self.owner.device;
        let slot = self.slots.get_mut(self.selected).ok_or(Error::Range)?;
        if slot.pending {
            return Err(Error::Busy);
        }
        let cmd = slot.command;
        let next = slot.value.checked_add(1).ok_or(Error::Range)?;
        // SAFETY: the scheduler reserves this slot until its previous fence
        // retires. Only reset/begin once for the complete outer submission.
        unsafe {
            if !slot.recording {
                d.reset_fences(&[slot.fence]).map_err(driver)?;
                d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                    .map_err(driver)?;
                d.begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(driver)?;
                slot.dependencies.clear();
                slot.recording = true;
            }
            for allocation in allocations {
                if let Some(last) = allocation.last.get()
                    && (last.semaphore != slot.timeline || last.value != next)
                {
                    slot.dependencies
                        .entry(last.semaphore)
                        .and_modify(|value| *value = (*value).max(last.value))
                        .or_insert(last.value);
                }
                // The runtime holds the complete access set through sealing
                // and retirement. A second stage of this very command buffer
                // must not wait on its own future timeline signal.
                allocation.last.set(Some(Dependency {
                    semaphore: slot.timeline,
                    value: next,
                }));
            }
            // Order prior recorded transfer/compute writes and host writes
            // against this stage, without a host-observed intermediate fence.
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
        }
        // A callback may return an error after recording valid commands.
        // The runtime still seals and fences the entire partial chain.
        commands(d, cmd)
    }

    fn submit_recorded(&mut self) -> Result<()> {
        let d = &self.owner.device;
        let queue = *self
            .queues
            .get(self.selected % self.queues.len())
            .ok_or(Error::Range)?;
        let slot = self.slots.get_mut(self.selected).ok_or(Error::Range)?;
        if !slot.recording {
            return Ok(());
        }
        let next = slot.value.checked_add(1).ok_or(Error::Range)?;
        let cmd = slot.command;
        let (wait_semaphores, wait_values): (Vec<_>, Vec<_>) = slot.dependencies.drain().unzip();
        let wait_stages = vec![vk::PipelineStageFlags::ALL_COMMANDS; wait_values.len()];
        let signals = [slot.timeline];
        let signal_values = [next];
        let mut timeline = vk::TimelineSemaphoreSubmitInfo::default()
            .wait_semaphore_values(&wait_values)
            .signal_semaphore_values(&signal_values);
        // SAFETY: selected slot exclusively owns its recording, fence and
        // queue submission. Every recorded allocation is leased by the runtime.
        unsafe {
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
            slot.recording = false;
            let buffers = [cmd];
            d.queue_submit(
                queue,
                &[vk::SubmitInfo::default()
                    .command_buffers(&buffers)
                    .wait_semaphores(&wait_semaphores)
                    .wait_dst_stage_mask(&wait_stages)
                    .signal_semaphores(&signals)
                    .push_next(&mut timeline)],
                slot.fence,
            )
            .map_err(driver)?;
        }
        slot.pending = true;
        slot.value = next;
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
            native_queues: self.queues.len(),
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
            last: Cell::new(None),
        };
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
                last: Cell::new(None),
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
            self.record(&[allocation], |d, cmd| {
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
                let ranges = copies.entry((source, destination)).or_default();
                if let Some(last) = ranges.last_mut()
                    && last.src_offset.checked_add(last.size) == Some(offset)
                {
                    last.size = last.size.checked_add(size).ok_or(Error::Range)?;
                } else {
                    ranges.push(
                        vk::BufferCopy::default()
                            .src_offset(offset)
                            .dst_offset(offset)
                            .size(size),
                    );
                }
            }
        }
        if copies.is_empty() {
            return Ok(());
        }
        let allocations = regions
            .iter()
            .map(|region| region.allocation)
            .collect::<Vec<_>>();
        // SAFETY: valid distinct host/device mirrors; independent in-bounds
        // copies, all recorded in one command buffer and fenced by the runtime.
        unsafe {
            self.record(&allocations, |device, command| {
                for ((source, destination), regions) in &copies {
                    device.cmd_copy_buffer(command, *source, *destination, regions);
                }
                Ok(())
            })
        }
    }

    fn configure_slots(&mut self, requested: usize) -> Result<usize> {
        let total = requested.checked_add(1).ok_or(Error::Range)?;
        while self.slots.len() < total {
            self.slots
                .push(Slot::new(Arc::clone(&self.owner), self.family)?);
        }
        Ok(self.slots.len() - 1)
    }

    unsafe fn select_slot(&mut self, index: usize) {
        self.selected = index;
    }

    unsafe fn seal(&mut self) -> Result<Option<FenceWait>> {
        self.submit_recorded()?;
        let slot = self.slots.get_mut(self.selected).ok_or(Error::Range)?;
        if !slot.pending {
            return Ok(None);
        }
        // SAFETY: this is an owned, submitted fence. Query once to avoid
        // waking another thread when the device has already completed.
        if unsafe {
            self.owner
                .device
                .get_fence_status(slot.fence)
                .map_err(driver)?
        } {
            slot.pending = false;
            return Ok(None);
        }
        let owner = Arc::clone(&slot.owner);
        let fence = slot.fence;
        // Scheduler will not reuse the slot until the fence waiter returns.
        slot.pending = false;
        Ok(Some(Box::new(move || {
            // SAFETY: native owner and fence remain live and reserved by the
            // runtime. vkWaitForFences can run concurrently with queue submits.
            unsafe {
                owner
                    .device
                    .wait_for_fences(&[fence], true, u64::MAX)
                    .map_err(driver)
            }
        })))
    }

    unsafe fn drain(&mut self) -> Result<()> {
        // SAFETY: the owning lane serializes all queue submissions.
        // Vulkan explicitly permits destruction after device loss; other
        // failures are not proof that pending accesses have completed.
        match unsafe { self.owner.device.device_wait_idle() } {
            Ok(()) | Err(vk::Result::ERROR_DEVICE_LOST) => {
                for slot in &mut self.slots {
                    slot.pending = false;
                    slot.recording = false;
                    slot.dependencies.clear();
                }
                Ok(())
            }
            Err(error) => Err(driver(error)),
        }
    }

    unsafe fn finish(&mut self) -> Result<()> {
        self.submit_recorded()?;
        let slot = self.slots.get_mut(self.selected).ok_or(Error::Range)?;
        if slot.pending {
            // SAFETY: selected slot belongs exclusively to this operation.
            unsafe {
                self.owner
                    .device
                    .wait_for_fences(&[slot.fence], true, u64::MAX)
                    .map_err(driver)?;
            }
            slot.pending = false;
        }
        Ok(())
    }
}

impl Drop for Vulkan {
    fn drop(&mut self) {
        // SAFETY: no new work can be issued during teardown.
        let _ = unsafe { self.drain() };
    }
}
