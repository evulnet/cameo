//! Crossfading from the frame shown last into the ones after it, on the GPU: for a loop
//! going back to its start, so the jump dissolves rather than cuts.

use wgpu::util::DeviceExt;

pub struct Fade {
    pipeline: wgpu::ComputePipeline,
    /// The frame shown before the jump, and a copy of each frame faded with it.
    held: wgpu::Texture,
    now: wgpu::Texture,
    params: wgpu::Buffer,
    /// Bind groups writing into each target (the frame texture, the edge passes' output).
    groups: Vec<(wgpu::Texture, wgpu::BindGroup)>,
    size: (u32, u32),
}

impl Fade {
    pub fn new(device: &wgpu::Device, width: u32, height: u32) -> Self {
        let shader = device.create_shader_module(wgpu::include_wgsl!("fade.wgsl"));
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("fade"),
            layout: None,
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let texture = |label| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            })
        };
        let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fade params"),
            contents: &[0u8; 16],
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        Self {
            pipeline,
            held: texture("fade held"),
            now: texture("fade now"),
            params,
            groups: Vec::new(),
            size: (width, height),
        }
    }

    fn copy(encoder: &mut wgpu::CommandEncoder, from: &wgpu::Texture, to: &wgpu::Texture) {
        encoder.copy_texture_to_texture(from.as_image_copy(), to.as_image_copy(), from.size());
    }

    /// Keeps `shown` (what's on screen now) to fade from.
    pub fn hold(&self, encoder: &mut wgpu::CommandEncoder, shown: &wgpu::Texture) {
        Self::copy(encoder, shown, &self.held);
    }

    /// Mixes the held frame into `target` (the frame just drawn into it): `t` of the new.
    pub fn apply(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::Texture,
        t: f32,
    ) {
        Self::copy(encoder, target, &self.now);
        queue.write_buffer(&self.params, 0, &[t.to_le_bytes(), [0; 4], [0; 4], [0; 4]].concat());
        let i = match self.groups.iter().position(|(t, _)| t == target) {
            Some(i) => i,
            None => {
                let (held, now, out) = (
                    self.held.create_view(&Default::default()),
                    self.now.create_view(&Default::default()),
                    target.create_view(&Default::default()),
                );
                let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("fade"),
                    layout: &self.pipeline.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&held) },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&now) },
                        wgpu::BindGroupEntry { binding: 2, resource: self.params.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&out) },
                    ],
                });
                self.groups.push((target.clone(), group));
                self.groups.len() - 1
            }
        };
        let mut pass =
            encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("fade"), timestamp_writes: None });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.groups[i].1, &[]);
        pass.dispatch_workgroups(self.size.0.div_ceil(8), self.size.1.div_ceil(8), 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A quarter of the way, an opaque frame over one held is mixed a quarter of the new;
    /// over a transparent one, the new colour fades in (not darkened). Skipped without a GPU.
    #[test]
    fn mixes_the_held_frame_into_the_new() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())) else {
            eprintln!("no GPU; skipping");
            return;
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).unwrap();
        let (w, h) = (64u32, 8u32);
        let frame = device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::STORAGE_BINDING,
            view_formats: &[],
        });
        // Left half opaque red, right half transparent.
        let held: Vec<u8> = (0..w * h).flat_map(|i| if i % w < w / 2 { [200, 0, 0, 255] } else { [0; 4] }).collect();
        let now: Vec<u8> = (0..w * h).flat_map(|_| [0, 0, 200, 255]).collect();
        let put = |rgba: &[u8]| {
            queue.write_texture(
                frame.as_image_copy(),
                rgba,
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 4), rows_per_image: None },
                frame.size(),
            )
        };
        let mut fade = Fade::new(&device, w, h);
        put(&held);
        let mut encoder = device.create_command_encoder(&Default::default());
        fade.hold(&mut encoder, &frame);
        queue.submit([encoder.finish()]);
        put(&now);
        let out = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (w * h * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        fade.apply(&device, &queue, &mut encoder, &frame, 0.25);
        encoder.copy_texture_to_buffer(
            frame.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &out,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 4), rows_per_image: None },
            },
            frame.size(),
        );
        queue.submit([encoder.finish()]);
        out.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let bytes = out.slice(..).get_mapped_range().unwrap().to_vec();
        let px = |x: u32| &bytes[(x * 4) as usize..][..4];
        let near = |a: &[u8], b: [u8; 4]| a.iter().zip(b).all(|(a, b)| a.abs_diff(b) <= 2);
        assert!(near(px(0), [150, 0, 50, 255]), "over opaque: {:?}", px(0));
        assert!(near(px(w - 1), [0, 0, 200, 64]), "over transparent: {:?}", px(w - 1));
    }
}
