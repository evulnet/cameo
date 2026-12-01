//! YUV frames to RGBA on the GPU (yuv.wgsl). At 4K, ffmpeg's own conversion to RGBA
//! takes most of a 60 fps frame's time; here it's a quick compute pass.

use cameo_core::{Yuv, YuvColour};

/// Where a frame's NV12 planes are, when they're on the GPU already.
pub enum GpuPlanes<'a> {
    /// A ring slot's buffer, laid out as `nv12_layout` says.
    Buffer(&'a wgpu::Buffer),
    /// Luma (R8) and chroma (RG8) textures, at least the frame's size.
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    Textures(&'a [wgpu::Texture; 2]),
}

pub struct YuvToRgba {
    pipeline: wgpu::ComputePipeline,
    group: wgpu::BindGroup,
    /// Y, U, V, alpha, and U and V interleaved (NV12's second plane).
    planes: [wgpu::Texture; 5],
    params: wgpu::Buffer,
    /// What `params` is set for: the colours, and whether NV12.
    set_for: Option<(YuvColour, bool)>,
    size: (u32, u32),
}

impl YuvToRgba {
    /// For `width` x `height` frames, converted into `target` (RGBA8, with storage use).
    pub fn new(device: &wgpu::Device, target: &wgpu::Texture, width: u32, height: u32) -> Self {
        let shader = device.create_shader_module(wgpu::include_wgsl!("yuv.wgsl"));
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("yuv"),
            layout: None,
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let (cw, ch) = Yuv::chroma_size(width, height);
        let plane = |label, width, height, format| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            })
        };
        let r8 = wgpu::TextureFormat::R8Unorm;
        let planes = [
            plane("y", width, height, r8),
            plane("u", cw, ch, r8),
            plane("v", cw, ch, r8),
            plane("alpha", width, height, r8),
            plane("uv", cw, ch, wgpu::TextureFormat::Rg8Unorm),
        ];
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("yuv params"),
            size: 64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("chroma"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let views: Vec<_> = planes.iter().map(|t| t.create_view(&Default::default())).collect();
        let out = target.create_view(&Default::default());
        let mut entries: Vec<wgpu::BindGroupEntry> = views
            .iter()
            .enumerate()
            // The interleaved plane after the sampler, params and output.
            .map(|(i, v)| wgpu::BindGroupEntry {
                binding: if i == 4 { 7 } else { i as u32 },
                resource: wgpu::BindingResource::TextureView(v),
            })
            .collect();
        entries.push(wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&sampler) });
        entries.push(wgpu::BindGroupEntry { binding: 5, resource: params.as_entire_binding() });
        entries.push(wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&out) });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("yuv"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        Self { pipeline, group, planes, params, set_for: None, size: (width, height) }
    }

    /// Uploads `yuv` and converts it into the target, in `encoder`. `gpu` is where its
    /// planes are, if they're on the GPU.
    pub fn run(&mut self, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder, yuv: &Yuv, gpu: Option<GpuPlanes>) {
        let (w, h) = self.size;
        let (cw, ch) = Yuv::chroma_size(w, h);
        let planes_ok = match &gpu {
            Some(GpuPlanes::Buffer(_)) => yuv.nv12,
            Some(GpuPlanes::Textures([luma, chroma])) => {
                let fits = |t: &wgpu::Texture, width, height| t.width() >= width && t.height() >= height;
                yuv.nv12 && fits(luma, w, h) && fits(chroma, cw, ch)
            }
            None => yuv.planes.len() == Yuv::planes_len(w, h),
        };
        if !planes_ok || yuv.alpha.len() != w as usize * h as usize {
            log::warn!("dropping a YUV frame of the wrong size");
            return;
        }
        if self.set_for != Some((yuv.colour, yuv.nv12)) {
            self.set_for = Some((yuv.colour, yuv.nv12));
            let (m, o) = yuv.colour.to_rgb();
            let mut values: Vec<f32> = (0..3).flat_map(|i| [m[i][0], m[i][1], m[i][2], o[i]]).collect();
            values.extend([if yuv.nv12 { 1.0 } else { 0.0 }, 0.0, 0.0, 0.0]);
            let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
            queue.write_buffer(&self.params, 0, &bytes);
        }
        let (luma, chroma) = (w as usize * h as usize, cw as usize * ch as usize);
        let [y, u, v, alpha, uv] = &self.planes;
        if let Some(gpu) = gpu {
            match gpu {
                GpuPlanes::Buffer(buffer) => {
                    // Rows a copyable pitch apart.
                    let (pitch, chroma, _) = cameo_core::gpu_share::nv12_layout(w, h);
                    for (texture, offset, width, height) in [(y, 0, w, h), (uv, chroma, cw, ch)] {
                        encoder.copy_buffer_to_texture(
                            wgpu::TexelCopyBufferInfo {
                                buffer,
                                layout: wgpu::TexelCopyBufferLayout {
                                    offset,
                                    bytes_per_row: Some(pitch),
                                    rows_per_image: Some(height),
                                },
                            },
                            texture.as_image_copy(),
                            wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
                        );
                    }
                }
                GpuPlanes::Textures([luma, chroma]) => {
                    for (from, to, width, height) in [(luma, y, w, h), (chroma, uv, cw, ch)] {
                        encoder.copy_texture_to_texture(
                            from.as_image_copy(),
                            to.as_image_copy(),
                            wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
                        );
                    }
                }
            }
            queue.write_texture(
                alpha.as_image_copy(),
                &yuv.alpha,
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w), rows_per_image: Some(h) },
                wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            );
            self.dispatch(encoder);
            return;
        }
        // (plane, data, width, height, bytes per pixel)
        let mut parts = vec![(y, &yuv.planes[..luma], w, h, 1), (alpha, &yuv.alpha[..], w, h, 1)];
        if yuv.nv12 {
            parts.push((uv, &yuv.planes[luma..], cw, ch, 2));
        } else {
            parts.push((u, &yuv.planes[luma..luma + chroma], cw, ch, 1));
            parts.push((v, &yuv.planes[luma + chroma..], cw, ch, 1));
        }
        for (texture, data, width, height, bytes) in parts {
            queue.write_texture(
                texture.as_image_copy(),
                data,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(width * bytes),
                    rows_per_image: Some(height),
                },
                wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            );
        }
        self.dispatch(encoder);
    }

    fn dispatch(&self, encoder: &mut wgpu::CommandEncoder) {
        let (w, h) = self.size;
        let mut pass =
            encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("yuv"), timestamp_writes: None });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.group, &[]);
        pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cameo_core::YuvMatrix;

    /// Converts on the CPU, as the shader should.
    #[test]
    fn converts_like_the_cpu() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())) else {
            eprintln!("no GPU adapter; skipping");
            return;
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).unwrap();
        // Odd sizes, so the chroma planes round up.
        let (w, h) = (37u32, 21u32);
        let (cw, ch) = Yuv::chroma_size(w, h);
        let mut planes = vec![0u8; Yuv::planes_len(w, h)];
        let luma = (w * h) as usize;
        for (i, p) in planes[..luma].iter_mut().enumerate() {
            *p = 16 + (i * 7 % 220) as u8;
        }
        // Chroma in smooth gradients, so where it's sited shows, but not the GPU's few
        // bits of interpolation weights.
        for (i, p) in planes[luma..].iter_mut().enumerate() {
            let (plane, at) = (i / (cw * ch) as usize, i % (cw * ch) as usize);
            let (x, y) = (at % cw as usize, at / cw as usize);
            *p = if plane == 0 { 40 + 5 * x + 3 * y } else { 200 - 4 * x - 6 * y } as u8;
        }
        let alpha: Vec<u8> = (0..luma).map(|i| (i * 13 % 256) as u8).collect();
        let colour = YuvColour { matrix: YuvMatrix::Bt709, full_range: false };
        let yuv = Yuv { planes, alpha, colour, nv12: false, gpu: None, cuda: None, surface: None };
        // The same as NV12: U and V interleaved.
        let mut nv12 = yuv.clone();
        nv12.nv12 = true;
        let chroma = (cw * ch) as usize;
        let (u, v) = yuv.planes[luma..].split_at(chroma);
        nv12.planes[luma..].copy_from_slice(&u.iter().zip(v).flat_map(|(u, v)| [*u, *v]).collect::<Vec<_>>());

        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let mut convert = YuvToRgba::new(&device, &target, w, h);
        let row = (w * 4).div_ceil(256) * 256;
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (row * h) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // As `Yuv::to_rgba` has it (as MatAnyone 2's worker does too), with the alpha.
        let mut want = yuv.to_rgba(w, h);
        for (px, a) in want.as_chunks_mut::<4>().0.iter_mut().zip(&yuv.alpha) {
            px[3] = *a;
        }
        for input in [&yuv, &nv12] {
            let mut encoder = device.create_command_encoder(&Default::default());
            convert.run(&queue, &mut encoder, input, None);
            encoder.copy_texture_to_buffer(
                target.as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &buffer,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(row),
                        rows_per_image: Some(h),
                    },
                },
                target.size(),
            );
            queue.submit([encoder.finish()]);
            buffer.slice(..).map_async(wgpu::MapMode::Read, |_| {});
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            {
                let view = buffer.slice(..).get_mapped_range().unwrap();
                let gpu: Vec<u8> =
                    (0..h as usize).flat_map(|y| view[y * row as usize..][..w as usize * 4].to_vec()).collect();
                let worst = gpu.iter().zip(&want).map(|(a, b)| a.abs_diff(*b)).max().unwrap();
                // Within 1 on GPUs; software rasterisers (llvmpipe, in CI) filter in 8 bits,
                // rounding interpolated chroma, which the matrix doubles for blue.
                assert!(worst <= 2, "nv12 {}: differs by up to {worst}", input.nv12);
            }
            buffer.unmap();
        }
    }

    /// Decodes clips both ways, as ffmpeg's RGBA and as YUV converted here, and compares;
    /// the YUV also decoded on the GPU (as NV12) where there's a GPU decoder.
    /// CAMEO_YUV_TEST_VIDEO adds a video of your own.
    /// Frames NVDEC leaves in a buffer of the shared ring (rows a copyable pitch apart)
    /// come out the same as the same frame uploaded from the CPU.
    #[test]
    fn reads_the_shared_buffer_like_an_upload() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())) else {
            eprintln!("no GPU adapter; skipping");
            return;
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).unwrap();
        for (w, h) in [(37u32, 21u32), (320, 180)] {
            let (cw, ch) = Yuv::chroma_size(w, h);
            let luma = (w * h) as usize;
            // Chroma that varies, so any shift shows.
            let planes: Vec<u8> = (0..Yuv::planes_len(w, h)).map(|i| (16 + i * 37 % 224) as u8).collect();
            let alpha: Vec<u8> = (0..luma).map(|i| (i * 13 % 256) as u8).collect();
            let colour = YuvColour { matrix: YuvMatrix::Bt709, full_range: false };
            let yuv = Yuv { planes, alpha, colour, nv12: true, gpu: None, cuda: None, surface: None };
            let (pitch, chroma, total) = cameo_core::gpu_share::nv12_layout(w, h);
            let mut laid_out = vec![0u8; total as usize];
            for y in 0..h as usize {
                laid_out[y * pitch as usize..][..w as usize]
                    .copy_from_slice(&yuv.planes[y * w as usize..][..w as usize]);
            }
            let row = 2 * cw as usize;
            for y in 0..ch as usize {
                laid_out[chroma as usize + y * pitch as usize..][..row]
                    .copy_from_slice(&yuv.planes[luma + y * row..][..row]);
            }
            let shared = device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: total,
                usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            queue.write_buffer(&shared, 0, &laid_out);
            let target = device.create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let mut convert = YuvToRgba::new(&device, &target, w, h);
            let out_row = (w * 4).div_ceil(256) * 256;
            let readback = device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: (out_row * h) as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut outputs = Vec::new();
            for from in [None, Some(GpuPlanes::Buffer(&shared))] {
                let mut encoder = device.create_command_encoder(&Default::default());
                convert.run(&queue, &mut encoder, &yuv, from);
                encoder.copy_texture_to_buffer(
                    target.as_image_copy(),
                    wgpu::TexelCopyBufferInfo {
                        buffer: &readback,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(out_row),
                            rows_per_image: Some(h),
                        },
                    },
                    target.size(),
                );
                queue.submit([encoder.finish()]);
                readback.slice(..).map_async(wgpu::MapMode::Read, |_| {});
                device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
                let view = readback.slice(..).get_mapped_range().unwrap();
                outputs.push(
                    (0..h as usize)
                        .flat_map(|y| view[y * out_row as usize..][..w as usize * 4].to_vec())
                        .collect::<Vec<u8>>(),
                );
                drop(view);
                readback.unmap();
            }
            assert!(outputs[0] == outputs[1], "{w}x{h}: the shared buffer's frame differs");
        }
    }

    /// Held by tests that open videos, as whether decoders hand over IOSurfaces is global.
    static DECODING: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// Frames VideoToolbox leaves in IOSurfaces come out the same as the same frames
    /// copied back to the CPU and uploaded. Needs ffmpeg with libx264 and libx265.
    #[cfg(target_os = "macos")]
    #[test]
    fn reads_iosurfaces_like_an_upload() {
        use cameo_core::FrameSource;
        #[link(name = "IOSurface", kind = "framework")]
        unsafe extern "C" {
            fn IOSurfaceLock(s: *mut std::ffi::c_void, options: u32, seed: *mut u32) -> i32;
            fn IOSurfaceUnlock(s: *mut std::ffi::c_void, options: u32, seed: *mut u32) -> i32;
            fn IOSurfaceGetBaseAddressOfPlane(s: *mut std::ffi::c_void, plane: usize) -> *const u8;
            fn IOSurfaceGetBytesPerRowOfPlane(s: *mut std::ffi::c_void, plane: usize) -> usize;
        }
        // The frame's planes, as tightly packed NV12.
        let download = |s: *mut std::ffi::c_void, w: usize, h: usize| {
            let (cw, ch) = Yuv::chroma_size(w as u32, h as u32);
            let mut out = Vec::new();
            // SAFETY: the frame holds the surface; read while locked.
            unsafe {
                assert_eq!(IOSurfaceLock(s, 1, std::ptr::null_mut()), 0);
                for (plane, row, rows) in [(0, w, h), (1, 2 * cw as usize, ch as usize)] {
                    let (base, pitch) =
                        (IOSurfaceGetBaseAddressOfPlane(s, plane), IOSurfaceGetBytesPerRowOfPlane(s, plane));
                    for y in 0..rows {
                        out.extend_from_slice(std::slice::from_raw_parts(base.add(y * pitch), row));
                    }
                }
                IOSurfaceUnlock(s, 1, std::ptr::null_mut());
            }
            out
        };
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())) else {
            eprintln!("no GPU adapter; skipping");
            return;
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).unwrap();
        let dir = std::env::temp_dir().join(format!("cameo-surface-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for (encoder, size) in [("libx264", "322x180"), ("libx265", "854x480"), ("libx264", "1920x1080")] {
            let clip = dir.join(format!("{encoder}-{size}.mp4"));
            let made = std::process::Command::new("ffmpeg")
                .args(["-v", "error", "-y", "-f", "lavfi", "-i", &format!("testsrc2=size={size}:rate=30:duration=1")])
                .args(["-c:v", encoder, "-pix_fmt", "yuv420p"])
                .arg(&clip)
                .status()
                .is_ok_and(|s| s.success());
            if !made {
                eprintln!("ffmpeg (with {encoder}) not found; skipping it");
                continue;
            }
            let hwdec = cameo_decode::HwDecode::Method("videotoolbox".into());
            let opts = cameo_decode::DecodeOptions { yuv: true, hwdec, ..Default::default() };
            let mut surfaces = {
                let _lock = DECODING.lock().unwrap_or_else(|e| e.into_inner());
                cameo_core::gpu_share::publish_surfaces(true);
                let surfaces = cameo_decode::FfmpegSource::open(&clip, opts);
                cameo_core::gpu_share::publish_surfaces(false);
                surfaces.unwrap()
            };
            let info = surfaces.info();
            let (w, h) = (info.width, info.height);
            let target = device.create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let mut convert = YuvToRgba::new(&device, &target, w, h);
            let row = (w * 4).div_ceil(256) * 256;
            let readback = device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: (row * h) as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut frames = 0;
            while let Some(frame) = surfaces.next_frame().unwrap() {
                let mut on_gpu = *frame.yuv.expect("YUV");
                on_gpu.alpha = vec![255; (w * h) as usize];
                let surface = on_gpu.surface.clone().expect("an IOSurface");
                let uploaded =
                    Yuv { planes: download(surface.surface, w as usize, h as usize), surface: None, ..on_gpu.clone() };
                let mut outputs = Vec::new();
                for yuv in [on_gpu, uploaded] {
                    let planes = yuv.surface.as_ref().map(|s| crate::surface::planes(&device, s).unwrap());
                    assert_eq!(planes.is_some(), outputs.is_empty(), "{size}: surfaces from one only");
                    let mut encoder = device.create_command_encoder(&Default::default());
                    convert.run(&queue, &mut encoder, &yuv, planes.as_ref().map(GpuPlanes::Textures));
                    encoder.copy_texture_to_buffer(
                        target.as_image_copy(),
                        wgpu::TexelCopyBufferInfo {
                            buffer: &readback,
                            layout: wgpu::TexelCopyBufferLayout {
                                offset: 0,
                                bytes_per_row: Some(row),
                                rows_per_image: Some(h),
                            },
                        },
                        target.size(),
                    );
                    queue.submit([encoder.finish()]);
                    readback.slice(..).map_async(wgpu::MapMode::Read, |_| {});
                    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
                    let view = readback.slice(..).get_mapped_range().unwrap();
                    outputs.push(
                        (0..h as usize)
                            .flat_map(|y| view[y * row as usize..][..w as usize * 4].to_vec())
                            .collect::<Vec<u8>>(),
                    );
                    drop(view);
                    readback.unmap();
                }
                assert!(outputs[0] == outputs[1], "{size}: frame {frames} differs");
                frames += 1;
            }
            assert_eq!(frames, 30, "{size}");
            eprintln!("{encoder} {size}: the same");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn matches_ffmpeg() {
        use cameo_core::FrameSource;
        let _lock = DECODING.lock().unwrap_or_else(|e| e.into_inner());
        let Some((device, queue)) = pollster::block_on(async {
            let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
            let adapter = instance.request_adapter(&wgpu::RequestAdapterOptions::default()).await.ok()?;
            adapter.request_device(&wgpu::DeviceDescriptor::default()).await.ok()
        }) else {
            eprintln!("no GPU adapter; skipping");
            return;
        };
        let ffmpeg = |args: &[&str]| {
            std::process::Command::new("ffmpeg")
                .args(["-y", "-loglevel", "error"])
                .args(args)
                .status()
                .is_ok_and(|s| s.success())
        };
        let dir = std::env::temp_dir().join(format!("cameo-yuv-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut clips = Vec::new();
        for (name, extra) in [
            ("untagged.mp4", vec![]),
            ("bt709.mp4", vec!["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"]),
            ("full.mp4", vec!["-color_range", "pc", "-colorspace", "bt709"]),
        ] {
            let path = dir.join(name);
            let mut args = vec![
                "-f",
                "lavfi",
                "-i",
                "gradients=size=322x180:rate=10:duration=1:speed=0.05:seed=1",
                "-pix_fmt",
                "yuv420p",
            ];
            args.extend(extra);
            args.push(path.to_str().unwrap());
            if !ffmpeg(&args) {
                eprintln!("ffmpeg not found; skipping");
                return;
            }
            clips.push(path);
        }
        clips.extend(std::env::var_os("CAMEO_YUV_TEST_VIDEO").map(std::path::PathBuf::from));
        let runs = clips.iter().flat_map(|c| [(c, cameo_decode::HwDecode::Off), (c, cameo_decode::HwDecode::Auto)]);
        for (clip, hwdec) in runs {
            let open = |yuv, hwdec| {
                let opts = cameo_decode::DecodeOptions { yuv, hwdec, ..Default::default() };
                cameo_decode::FfmpegSource::open(clip, opts).unwrap()
            };
            let (mut rgba, mut yuv) = (open(false, cameo_decode::HwDecode::Off), open(true, hwdec.clone()));
            let info = rgba.info();
            let (w, h) = (info.width, info.height);
            let target = device.create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let mut convert = YuvToRgba::new(&device, &target, w, h);
            let row = (w * 4).div_ceil(256) * 256;
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: (row * h) as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let (mut sum, mut n, mut big) = (0u64, 0u64, 0u64);
            for _ in 0..5 {
                let (Some(want), Some(mut got)) = (rgba.next_frame().unwrap(), yuv.next_frame().unwrap()) else {
                    break;
                };
                let frame_yuv = got.yuv.as_mut().unwrap();
                frame_yuv.alpha = vec![255; (w * h) as usize];
                let mut encoder = device.create_command_encoder(&Default::default());
                convert.run(&queue, &mut encoder, frame_yuv, None);
                encoder.copy_texture_to_buffer(
                    target.as_image_copy(),
                    wgpu::TexelCopyBufferInfo {
                        buffer: &buffer,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(row),
                            rows_per_image: Some(h),
                        },
                    },
                    target.size(),
                );
                queue.submit([encoder.finish()]);
                buffer.slice(..).map_async(wgpu::MapMode::Read, |_| {});
                device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
                {
                    let view = buffer.slice(..).get_mapped_range().unwrap();
                    for y in 0..h as usize {
                        let got = &view[y * row as usize..][..w as usize * 4];
                        let want = &want.rgba[y * w as usize * 4..][..w as usize * 4];
                        for (a, b) in got.iter().zip(want) {
                            let d = a.abs_diff(*b) as u64;
                            sum += d;
                            n += 1;
                            big += (d > 12) as u64;
                        }
                    }
                }
                buffer.unmap();
            }
            let mean = sum as f64 / n.max(1) as f64;
            let share_big = big as f64 / n.max(1) as f64;
            eprintln!(
                "{} ({hwdec} decoding): mean difference {mean:.2}, {:.2}% over 12",
                clip.file_name().unwrap().to_string_lossy(),
                share_big * 100.0
            );
            assert!(n > 0);
            // ffmpeg's fast converter is about a level brighter or darker here and there, and it
            // doesn't interpolate chroma (so smooth clips: sharp colour edges would differ more).
            assert!(
                mean < 2.0 && share_big < 0.001,
                "{}: mean {mean:.2}, {:.2}% over 12",
                clip.display(),
                share_big * 100.0
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
