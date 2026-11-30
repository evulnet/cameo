//! The overlay's side of keeping frames on the GPU (see `cameo_core::gpu_share`): on
//! Windows, D3D12 buffers on wgpu's device that other APIs (CUDA) can open and write
//! matted frames into.

use std::sync::Arc;

use cameo_core::gpu_share::FrameRing;

pub struct SharedRing {
    pub ring: Arc<FrameRing>,
    /// wgpu's view of each slot's buffer.
    pub buffers: Vec<wgpu::Buffer>,
    #[cfg(windows)]
    _keep: imp::Keep,
}

/// `None` where it isn't supported (not D3D12, or rows the copy can't take as they are).
/// `pci_bus` is the GPU's, as wgpu reports it.
pub fn create(device: &wgpu::Device, width: u32, height: u32, pci_bus: &str) -> Option<SharedRing> {
    if std::env::var_os("CAMEO_NO_GPU_SHARE").is_some() {
        return None;
    }
    // Buffer-to-texture copies need rows of a multiple of 256 bytes.
    if !(width * 4).is_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) {
        log::debug!("not sharing frame buffers: {width} px rows aren't aligned for copying");
        return None;
    }
    imp::create(device, width, height, cameo_core::gpu_share::parse_pci_bus(pci_bus))
}

#[cfg(windows)]
mod imp {
    use windows::Win32::Foundation::{CloseHandle, GENERIC_ALL, HANDLE};
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
    use windows::core::PCWSTR;

    use super::*;

    /// Slots in the ring: one being written, one waiting to be drawn, one being copied.
    const SLOTS: usize = 3;

    /// Keeps the D3D12 resources and their shared handles open while the ring is in use.
    pub struct Keep {
        _resources: Vec<ID3D12Resource>,
        handles: Vec<HANDLE>,
    }

    impl Drop for Keep {
        fn drop(&mut self) {
            for h in &self.handles {
                // SAFETY: handles we created and haven't closed.
                let _ = unsafe { CloseHandle(*h) };
            }
        }
    }

    pub fn create(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        pci_bus: Option<cameo_core::gpu_share::PciBus>,
    ) -> Option<SharedRing> {
        // SAFETY: only used to create resources on wgpu's device.
        let hal = unsafe { device.as_hal::<wgpu::hal::api::Dx12>() }?;
        let raw = hal.raw_device().clone();
        drop(hal);
        match make(device, &raw, width, height, pci_bus) {
            Ok(r) => Some(r),
            Err(e) => {
                log::info!("couldn't make shared frame buffers: {e}");
                None
            }
        }
    }

    fn make(
        device: &wgpu::Device,
        raw: &ID3D12Device,
        width: u32,
        height: u32,
        pci_bus: Option<cameo_core::gpu_share::PciBus>,
    ) -> windows::core::Result<SharedRing> {
        let bytes = width as u64 * height as u64 * 4;
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Alignment: 0,
            Width: bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_NONE,
        };
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        // SAFETY: a valid buffer description.
        let allocation = unsafe { raw.GetResourceAllocationInfo(0, &[desc]) }.SizeInBytes;

        let mut keep = Keep { _resources: Vec::new(), handles: Vec::new() };
        let mut buffers = Vec::new();
        for i in 0..SLOTS {
            let mut resource: Option<ID3D12Resource> = None;
            // SAFETY: valid descriptions; the out-parameter receives the new resource.
            unsafe {
                raw.CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_SHARED,
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut resource,
                )?
            };
            let resource = resource.ok_or_else(windows::core::Error::empty)?;
            // SAFETY: `resource` was created shareable; we close the handle in `Keep`'s drop.
            let handle = unsafe { raw.CreateSharedHandle(&resource, None, GENERIC_ALL.0, PCWSTR::null()) }?;
            keep.handles.push(handle);
            // SAFETY: `resource` is a buffer of `bytes` on wgpu's device, which wgpu only
            // copies from.
            let buffer = unsafe {
                let hal = wgpu::hal::dx12::Device::buffer_from_raw(resource.clone(), bytes);
                device.create_buffer_from_hal::<wgpu::hal::api::Dx12>(
                    hal,
                    &wgpu::BufferDescriptor {
                        label: Some(&format!("shared frame {i}")),
                        size: bytes,
                        usage: wgpu::BufferUsages::COPY_SRC,
                        mapped_at_creation: false,
                    },
                )
            };
            buffers.push(buffer);
            keep._resources.push(resource);
        }
        let handles = keep.handles.iter().map(|h| h.0 as isize).collect();
        let ring = FrameRing::new(width, height, handles, allocation, pci_bus);
        Ok(SharedRing { ring, buffers, _keep: keep })
    }
}

#[cfg(not(windows))]
mod imp {
    pub fn create(
        _: &wgpu::Device,
        _: u32,
        _: u32,
        _: Option<cameo_core::gpu_share::PciBus>,
    ) -> Option<super::SharedRing> {
        None
    }
}
