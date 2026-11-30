//! YUV frames to RGBA on the GPU (yuv.wgsl). At 4K, ffmpeg's own conversion to RGBA
//! takes most of a 60 fps frame's time; here it's a quick compute pass.

use cameo_core::{Yuv, YuvColour};

pub struct YuvToRgba {
    pipeline: wgpu::ComputePipeline,
    group: wgpu::BindGroup,
    /// Y, U, V and alpha.
    planes: [wgpu::Texture; 4],
    params: wgpu::Buffer,
    colour: Option<YuvColour>,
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
        let plane = |label, width, height| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            })
        };
        let planes = [plane("y", width, height), plane("u", cw, ch), plane("v", cw, ch), plane("alpha", width, height)];
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("yuv params"),
            size: 48,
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
            .map(|(i, v)| wgpu::BindGroupEntry { binding: i as u32, resource: wgpu::BindingResource::TextureView(v) })
            .collect();
        entries.push(wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&sampler) });
        entries.push(wgpu::BindGroupEntry { binding: 5, resource: params.as_entire_binding() });
        entries.push(wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&out) });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("yuv"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        Self { pipeline, group, planes, params, colour: None, size: (width, height) }
    }

    /// Uploads `yuv` and converts it into the target, in `encoder`.
    pub fn run(&mut self, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder, yuv: &Yuv) {
        let (w, h) = self.size;
        let (cw, ch) = Yuv::chroma_size(w, h);
        if yuv.planes.len() != Yuv::planes_len(w, h) || yuv.alpha.len() != w as usize * h as usize {
            log::warn!("dropping a YUV frame of the wrong size");
            return;
        }
        if self.colour != Some(yuv.colour) {
            self.colour = Some(yuv.colour);
            let (m, o) = yuv.colour.to_rgb();
            let values: Vec<f32> = (0..3).flat_map(|i| [m[i][0], m[i][1], m[i][2], o[i]]).collect();
            let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
            queue.write_buffer(&self.params, 0, &bytes);
        }
        let (luma, chroma) = (w as usize * h as usize, cw as usize * ch as usize);
        let parts = [
            (&yuv.planes[..luma], w, h),
            (&yuv.planes[luma..luma + chroma], cw, ch),
            (&yuv.planes[luma + chroma..], cw, ch),
            (&yuv.alpha[..], w, h),
        ];
        for (texture, (data, width, height)) in self.planes.iter().zip(parts) {
            queue.write_texture(
                texture.as_image_copy(),
                data,
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(width), rows_per_image: Some(height) },
                wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            );
        }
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
    fn cpu(yuv: &Yuv, w: u32, h: u32) -> Vec<u8> {
        let (cw, ch) = Yuv::chroma_size(w, h);
        let (m, o) = yuv.colour.to_rgb();
        let luma = (w * h) as usize;
        let mut out = Vec::new();
        for y in 0..h {
            for x in 0..w {
                // The test's chroma is flat, so interpolating it changes nothing.
                let c = ((y / 2).min(ch - 1) * cw + (x / 2).min(cw - 1)) as usize;
                let v = [
                    yuv.planes[(y * w + x) as usize] as f32 / 255.0,
                    yuv.planes[luma + c] as f32 / 255.0,
                    yuv.planes[luma + (cw * ch) as usize + c] as f32 / 255.0,
                ];
                for i in 0..3 {
                    let r = m[i];
                    out.push(((r[0] * v[0] + r[1] * v[1] + r[2] * v[2] + o[i]).clamp(0.0, 1.0) * 255.0).round() as u8);
                }
                out.push(yuv.alpha[(y * w + x) as usize]);
            }
        }
        out
    }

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
        // Flat chroma, so interpolation doesn't change it.
        planes[luma..luma + (cw * ch) as usize].fill(90);
        planes[luma + (cw * ch) as usize..].fill(170);
        let alpha: Vec<u8> = (0..luma).map(|i| (i * 13 % 256) as u8).collect();
        let yuv = Yuv { planes, alpha, colour: YuvColour { matrix: YuvMatrix::Bt709, full_range: false } };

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
        let mut encoder = device.create_command_encoder(&Default::default());
        convert.run(&queue, &mut encoder, &yuv);
        encoder.copy_texture_to_buffer(
            target.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(h) },
            },
            target.size(),
        );
        queue.submit([encoder.finish()]);
        buffer.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let view = buffer.slice(..).get_mapped_range().unwrap();
        let gpu: Vec<u8> = (0..h as usize).flat_map(|y| view[y * row as usize..][..w as usize * 4].to_vec()).collect();
        let want = cpu(&yuv, w, h);
        let worst = gpu.iter().zip(&want).map(|(a, b)| a.abs_diff(*b)).max().unwrap();
        assert!(worst <= 1, "differs by up to {worst}");
    }

    /// Decodes clips both ways, as ffmpeg's RGBA and as YUV converted here, and compares.
    /// CAMEO_YUV_TEST_VIDEO adds a video of your own.
    #[test]
    fn matches_ffmpeg() {
        use cameo_core::FrameSource;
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
        for clip in &clips {
            let open = |yuv| {
                cameo_decode::FfmpegSource::open(clip, cameo_decode::DecodeOptions { yuv, ..Default::default() })
                    .unwrap()
            };
            let (mut rgba, mut yuv) = (open(false), open(true));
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
                convert.run(&queue, &mut encoder, frame_yuv);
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
                "{}: mean difference {mean:.2}, {:.2}% over 12",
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
