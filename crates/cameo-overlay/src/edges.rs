//! Edge colours and touch-ups on the GPU (edges.wgsl): estimates the subject's own colour
//! at soft edges for mattes that come without it, and makes edges softer or crisper.
//! Runs on the frame texture after each upload, into a texture of its own that's drawn
//! instead.

use wgpu::util::DeviceExt;

/// Box blur radii: the coarse pass's at a quarter of the resolution (11 there is 45 at
/// full size, as cameo-matte's CPU version), the fine one's at full size.
const COARSE_RADIUS: i32 = 11;
const FINE_RADIUS: i32 = 3;
const SCALE: u32 = 4;

/// How the edges are touched up.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EdgeOptions {
    /// How much of the background's colour is taken out of soft edges, 0..1, for mattes
    /// that come without the subject's colour (MatAnyone 2).
    pub cleanup: f32,
    /// -1..1: negative makes edges crisper, positive softer; 0 leaves them as matted.
    pub softness: f32,
}

impl Default for EdgeOptions {
    fn default() -> Self {
        Self { cleanup: 1.0, softness: 0.0 }
    }
}

impl EdgeOptions {
    /// Whether frames need the passes: to estimate their edge colours (`estimate`), or for
    /// the softness.
    pub fn needed(&self, estimate: bool) -> bool {
        (estimate && self.cleanup > 0.0) || self.softness != 0.0
    }
}

pub struct Edges {
    down: wgpu::ComputePipeline,
    blur: wgpu::ComputePipeline,
    est: wgpu::ComputePipeline,
    finish: wgpu::ComputePipeline,
    /// Bind groups, in the order the passes run, with their sizes.
    groups: [(wgpu::BindGroup, (u32, u32)); 7],
    params: wgpu::Buffer,
    pub output: wgpu::Texture,
}

impl Edges {
    /// For frames in `frame` (`width` x `height`).
    pub fn new(device: &wgpu::Device, frame: &wgpu::Texture, width: u32, height: u32) -> Self {
        let shader = device.create_shader_module(wgpu::include_wgsl!("edges.wgsl"));
        let pipeline = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let (down, blur, est, finish) = (pipeline("down"), pipeline("blur_pass"), pipeline("est"), pipeline("finish"));

        let (qw, qh) = (width.div_ceil(SCALE), height.div_ceil(SCALE));
        let texture = |label: &str, w: u32, h: u32, format: wgpu::TextureFormat| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            })
        };
        let half = wgpu::TextureFormat::Rgba16Float;
        let quarter = [0, 1, 2, 3].map(|i| texture(&format!("edges quarter {i}"), qw, qh, half));
        let full = [0, 1, 2, 3].map(|i| texture(&format!("edges full {i}"), width, height, half));
        let output = texture("edges output", width, height, wgpu::TextureFormat::Rgba8Unorm);
        let view = |t: &wgpu::Texture| t.create_view(&wgpu::TextureViewDescriptor::default());
        let (frame_view, out_view) = (view(frame), view(&output));
        let (q, f) = (quarter.each_ref().map(view), full.each_ref().map(view));

        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("edges params"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let blur_params = |dir: [i32; 2], radius: i32| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("edges blur"),
                contents: &[dir[0], dir[1], radius, 0].map(i32::to_le_bytes).concat(),
                usage: wgpu::BufferUsages::UNIFORM,
            })
        };
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("edges"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        use wgpu::BindingResource as R;
        let group = |pipeline: &wgpu::ComputePipeline, entries: &[(u32, R)]| {
            let entries: Vec<_> = entries
                .iter()
                .map(|(binding, resource)| wgpu::BindGroupEntry { binding: *binding, resource: resource.clone() })
                .collect();
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("edges"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &entries,
            })
        };
        let blur_group = |src: [&wgpu::TextureView; 2], dst: [&wgpu::TextureView; 2], params: &wgpu::Buffer| {
            group(
                &blur,
                &[
                    (1, R::TextureView(src[0])),
                    (2, R::TextureView(src[1])),
                    (3, R::TextureView(dst[0])),
                    (4, R::TextureView(dst[1])),
                    (6, params.as_entire_binding()),
                ],
            )
        };
        let (coarse_x, coarse_y) = (blur_params([1, 0], COARSE_RADIUS), blur_params([0, 1], COARSE_RADIUS));
        let (fine_x, fine_y) = (blur_params([1, 0], FINE_RADIUS), blur_params([0, 1], FINE_RADIUS));
        let groups = [
            (
                group(
                    &down,
                    &[(0, R::TextureView(&frame_view)), (3, R::TextureView(&q[0])), (4, R::TextureView(&q[1]))],
                ),
                (qw, qh),
            ),
            (blur_group([&q[0], &q[1]], [&q[2], &q[3]], &coarse_x), (qw, qh)),
            (blur_group([&q[2], &q[3]], [&q[0], &q[1]], &coarse_y), (qw, qh)),
            (
                group(
                    &est,
                    &[
                        (0, R::TextureView(&frame_view)),
                        (1, R::TextureView(&q[0])),
                        (2, R::TextureView(&q[1])),
                        (3, R::TextureView(&f[0])),
                        (4, R::TextureView(&f[1])),
                        (7, R::Sampler(&sampler)),
                    ],
                ),
                (width, height),
            ),
            (blur_group([&f[0], &f[1]], [&f[2], &f[3]], &fine_x), (width, height)),
            (blur_group([&f[2], &f[3]], [&f[0], &f[1]], &fine_y), (width, height)),
            (
                group(
                    &finish,
                    &[
                        (0, R::TextureView(&frame_view)),
                        (1, R::TextureView(&f[0])),
                        (2, R::TextureView(&f[1])),
                        (5, params.as_entire_binding()),
                        (8, R::TextureView(&out_view)),
                    ],
                ),
                (width, height),
            ),
        ];
        Self { down, blur, est, finish, groups, params, output }
    }

    pub fn set(&self, queue: &wgpu::Queue, options: EdgeOptions, estimate: bool) {
        let values = [options.cleanup.clamp(0.0, 1.0), options.softness.clamp(-1.0, 1.0), estimate as u32 as f32, 0.0];
        queue.write_buffer(&self.params, 0, &values.map(f32::to_le_bytes).concat());
    }

    /// Records the passes, from the frame texture into `output`.
    pub fn run(&self, encoder: &mut wgpu::CommandEncoder) {
        let mut pass =
            encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("edges"), timestamp_writes: None });
        let pipelines = [&self.down, &self.blur, &self.blur, &self.est, &self.blur, &self.blur, &self.finish];
        for (pipeline, (group, (w, h))) in pipelines.into_iter().zip(&self.groups) {
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cameo_core::Frame;
    use std::time::Duration;

    /// A device without a window, if this machine has a GPU (or a software one) wgpu can use.
    fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())).ok()?;
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).ok()
    }

    /// Runs the passes on `frame` and reads the result back.
    fn run(device: &wgpu::Device, queue: &wgpu::Queue, frame: &Frame, options: EdgeOptions) -> Vec<u8> {
        let (w, h) = (frame.width, frame.height);
        let texture = device.create_texture_with_data(
            queue,
            &wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            Default::default(),
            &frame.rgba,
        );
        let edges = Edges::new(device, &texture, w, h);
        edges.set(queue, options, true);
        let row = (w * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: row as u64 * h as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        edges.run(&mut encoder);
        encoder.copy_texture_to_buffer(
            edges.output.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(h) },
            },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        queue.submit([encoder.finish()]);
        buffer.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let view = buffer.slice(..).get_mapped_range().unwrap();
        (0..h as usize).flat_map(|y| view[y * row as usize..][..w as usize * 4].to_vec()).collect()
    }

    /// A subject (a red disc, with a soft rim) over a background in two colours.
    fn scene(w: u32, h: u32) -> Frame {
        let mut frame = Frame::new(w, h, Duration::ZERO);
        for y in 0..h as usize {
            for x in 0..w as usize {
                let d = ((x as f32 - w as f32 / 2.0).powi(2) + (y as f32 - h as f32 / 2.0).powi(2)).sqrt();
                let a = ((60.0 - d) / 12.0).clamp(0.0, 1.0);
                let bg = if x < w as usize / 2 { [0.1, 0.2, 0.9] } else { [0.9, 0.9, 0.2] };
                let fg = [0.9, 0.1, 0.1];
                let px = &mut frame.rgba[(y * w as usize + x) * 4..][..4];
                for c in 0..3 {
                    px[c] = ((fg[c] * a + bg[c] * (1.0 - a)) * 255.0).round() as u8;
                }
                px[3] = (a * 255.0).round() as u8;
            }
        }
        frame
    }

    /// The GPU's edge colours match the CPU's (cameo-matte's ForegroundEstimator) closely,
    /// solid pixels are left alone, and softness changes alpha the right way.
    #[test]
    fn matches_the_cpu_estimate() {
        let Some((device, queue)) = device() else {
            eprintln!("no GPU adapter; skipping");
            return;
        };
        let (w, h) = (203, 157); // not multiples of 4 or 8
        let frame = scene(w, h);
        let gpu = run(&device, &queue, &frame, EdgeOptions::default());
        let mut cpu = frame.clone();
        cameo_matte::ForegroundEstimator::new().apply(&mut cpu);
        let (mut worst, mut sum, mut n) = (0i32, 0i64, 0i64);
        for (i, (g, c)) in gpu.as_chunks::<4>().0.iter().zip(cpu.rgba.as_chunks::<4>().0).enumerate() {
            assert_eq!(g[3], c[3], "alpha changed at {i}");
            if c[3] == 0 || c[3] == 255 {
                assert_eq!(g, &frame.rgba[i * 4..][..4], "solid pixel {i} changed");
                continue;
            }
            for k in 0..3 {
                let d = (g[k] as i32 - c[k] as i32).abs();
                worst = worst.max(d);
                sum += d as i64;
                n += 1;
            }
        }
        let mean = sum as f64 / n.max(1) as f64;
        eprintln!("GPU vs CPU edge colours: mean difference {mean:.2}, worst {worst} (of 255)");
        assert!(n > 0 && mean < 3.0 && worst < 40, "mean {mean:.2}, worst {worst}");

        // Softer edges: more partly transparent pixels; crisper: fewer.
        let soft = |rgba: &[u8]| rgba.as_chunks::<4>().0.iter().filter(|p| p[3] != 0 && p[3] != 255).count();
        let base = soft(&gpu);
        let softer = run(&device, &queue, &frame, EdgeOptions { softness: 1.0, ..Default::default() });
        let crisper = run(&device, &queue, &frame, EdgeOptions { softness: -1.0, ..Default::default() });
        assert!(soft(&softer) > base && soft(&crisper) < base, "{} {base} {}", soft(&softer), soft(&crisper));
        // No clean-up: edge colours are the original ones.
        let none = run(&device, &queue, &frame, EdgeOptions { cleanup: 0.0, softness: 0.0 });
        assert_eq!(none, frame.rgba);
    }
}
