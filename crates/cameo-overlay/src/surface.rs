//! Frames VideoToolbox decoded, read by Metal straight from their IOSurfaces (on macOS),
//! instead of copied back to the CPU and uploaded again.

use cameo_core::gpu_share::SurfaceNv12;
use objc2_io_surface::IOSurfaceRef;
use objc2_metal::{MTLDevice, MTLPixelFormat, MTLTextureDescriptor, MTLTextureType, MTLTextureUsage};

/// The frame's luma and interleaved chroma planes, as textures to copy from. `None` if the
/// device isn't Metal's.
pub fn planes(device: &wgpu::Device, frame: &SurfaceNv12) -> Option<[wgpu::Texture; 2]> {
    // SAFETY: `frame` holds its IOSurface.
    let surface: &IOSurfaceRef = unsafe { &*frame.surface.cast::<IOSurfaceRef>() };
    let formats = [
        (wgpu::TextureFormat::R8Unorm, MTLPixelFormat::R8Unorm),
        (wgpu::TextureFormat::Rg8Unorm, MTLPixelFormat::RG8Unorm),
    ];
    let raw = {
        // SAFETY: only used to make textures, which are handed back to wgpu.
        let hal = unsafe { device.as_hal::<wgpu::hal::api::Metal>() }?;
        let mut raw = Vec::with_capacity(2);
        for (plane, (format, mtl_format)) in formats.into_iter().enumerate() {
            let (w, h) = (surface.width_of_plane(plane), surface.height_of_plane(plane));
            // SAFETY: a valid format and size.
            let desc = unsafe {
                MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(mtl_format, w, h, false)
            };
            desc.setUsage(MTLTextureUsage::ShaderRead);
            let texture = hal.raw_device().newTextureWithDescriptor_iosurface_plane(&desc, surface, plane)?;
            raw.push((texture, format, w as u32, h as u32));
        }
        raw
    };
    let mut textures = raw.into_iter().map(|(texture, format, width, height)| {
        // SAFETY: a 2D texture of this size and format, without mips, from this device.
        let hal = unsafe {
            wgpu::hal::metal::Device::texture_from_raw(
                texture,
                format,
                MTLTextureType::Type2D,
                1,
                1,
                wgpu::hal::CopyExtent { width, height, depth: 1 },
                None,
            )
        };
        let desc = wgpu::TextureDescriptor {
            label: Some("decoded plane"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        };
        // SAFETY: as described, and written (by the decoder). Metal has no layouts to track.
        unsafe { device.create_texture_from_hal::<wgpu::hal::api::Metal>(hal, &desc, wgpu::TextureUses::COPY_SRC) }
    });
    Some([textures.next()?, textures.next()?])
}
