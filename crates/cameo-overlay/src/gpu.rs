use std::sync::Arc;

use anyhow::Context;
use cameo_core::{Frame, StreamInfo};
use winit::window::Window;

/// Slices of the timeline in the seek bar's "ready" texture.
pub const READY_SLICES: u32 = 512;

const PARAMS_SIZE: u64 = 80;

/// Per-frame drawing parameters. Keep in sync with `Params` in shader.wgsl.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Ui {
    pub highlight: bool,
    pub show_bar: bool,
    pub progress: f32,
    /// Progress towards being able to play, 0..1, while buffering.
    pub buffering: Option<f32>,
    pub paused: bool,
    /// Seek bar track in window pixels: x0, y0, x1, y1.
    pub bar: [f32; 4],
    pub looping: bool,
    pub show_volume: bool,
    /// Volume, 0..1; `None` without sound.
    pub volume: Option<f32>,
    pub muted: bool,
    /// Volume bar track in window pixels.
    pub volume_bar: [f32; 4],
}

pub struct Gpu {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    /// Format we render in: the surface's, without the sRGB conversion.
    render_format: wgpu::TextureFormat,
    pipeline: wgpu::RenderPipeline,
    bind_group: wgpu::BindGroup,
    texture: wgpu::Texture,
    params: wgpu::Buffer,
    ready: wgpu::Texture,
    premultiply: f32,
    opacity: f32,
    size: (u32, u32),
}

impl Gpu {
    pub fn new(window: Arc<Window>, info: StreamInfo, opacity: f32) -> anyhow::Result<Self> {
        #[allow(unused_mut)]
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle_from_env();
        // On Windows, only DX12 presenting through DirectComposition gives a window whose
        // transparent pixels show the desktop (Vulkan reports alpha support, but DWM ignores it).
        // WGPU_BACKEND / WGPU_DX12_PRESENTATION_SYSTEM still override this.
        #[cfg(windows)]
        {
            if std::env::var_os("WGPU_BACKEND").is_none() {
                desc.backends = wgpu::Backends::DX12;
            }
            if std::env::var_os("WGPU_DX12_PRESENTATION_SYSTEM").is_none() {
                desc.backend_options.dx12.presentation_system = wgpu::Dx12SwapchainKind::DxgiFromVisual;
            }
        }
        let instance = wgpu::Instance::new(desc);
        let surface = instance.create_surface(window.clone()).context("creating surface")?;
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .context("no suitable GPU adapter")?;
        log::info!("GPU: {:?}", adapter.get_info());
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
            .context("creating device")?;

        let caps = surface.get_capabilities(&adapter);
        let alpha_mode = pick_alpha_mode(&caps.alpha_modes);
        log::info!("surface alpha modes {:?}, using {alpha_mode:?}", caps.alpha_modes);
        if alpha_mode == wgpu::CompositeAlphaMode::Opaque {
            log::warn!("this surface can't be transparent; the background will show as black");
        }
        // Compositors blend premultiplied pixels in gamma-encoded (sRGB) space, so the shader
        // must premultiply encoded values and write them unchanged. An sRGB texture or render
        // target would premultiply in linear light instead, which brightens every soft edge
        // into a visible halo.
        let format = caps.formats.iter().copied().find(|f| !f.is_srgb()).unwrap_or(caps.formats[0]);
        let render_format = format.remove_srgb_suffix();
        let win_size = window.inner_size();
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: win_size.width.max(1),
            height: win_size.height.max(1),
            present_mode: wgpu::PresentMode::Fifo,
            desired_maximum_frame_latency: 2,
            alpha_mode,
            view_formats: if render_format == format { vec![] } else { vec![render_format] },
            color_space: Default::default(),
        };
        surface.configure(&device, &config);

        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("frame"),
            size: wgpu::Extent3d { width: info.width, height: info.height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());

        let ready = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ready"),
            size: wgpu::Extent3d { width: READY_SLICES, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let ready_view = ready.create_view(&wgpu::TextureViewDescriptor::default());

        let premultiply = matches!(alpha_mode, wgpu::CompositeAlphaMode::PreMultiplied) as u32 as f32;
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("params"),
            size: PARAMS_SIZE,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let shader = device.create_shader_module(wgpu::include_wgsl!("shader.wgsl"));
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("overlay"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: render_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("frame"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) },
                wgpu::BindGroupEntry { binding: 1, resource: params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&ready_view) },
            ],
        });

        let gpu = Self {
            surface,
            device,
            queue,
            config,
            render_format,
            pipeline,
            bind_group,
            texture,
            params,
            ready,
            premultiply,
            opacity: opacity.clamp(0.0, 1.0),
            size: (info.width, info.height),
        };
        gpu.set_ui(&Ui::default());
        gpu.set_ready(&[]);
        Ok(gpu)
    }

    pub fn set_ui(&self, ui: &Ui) {
        let flag = |b: bool| b as u32 as f32;
        let values = [
            self.premultiply,
            self.opacity,
            flag(ui.highlight),
            flag(ui.show_bar),
            ui.progress,
            ui.buffering.unwrap_or(-1.0),
            flag(ui.paused),
            self.config.width as f32,
            ui.bar[0],
            ui.bar[1],
            ui.bar[2],
            ui.bar[3],
            ui.volume_bar[0],
            ui.volume_bar[1],
            ui.volume_bar[2],
            ui.volume_bar[3],
            flag(ui.show_volume && ui.volume.is_some()),
            ui.volume.unwrap_or(0.0),
            flag(ui.muted),
            flag(ui.looping),
        ];
        debug_assert_eq!(values.len() * 4, PARAMS_SIZE as usize);
        let bytes: Vec<u8> = values.iter().flat_map(|f| f.to_ne_bytes()).collect();
        self.queue.write_buffer(&self.params, 0, &bytes);
    }

    /// How ready each slice of the timeline is, 0..255; resampled to [`READY_SLICES`].
    pub fn set_ready(&self, slices: &[u8]) {
        let data: Vec<u8> = (0..READY_SLICES as usize)
            .map(|i| match slices.len() {
                0 => 0,
                n => slices[i * n / READY_SLICES as usize],
            })
            .collect();
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.ready,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &data,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(READY_SLICES), rows_per_image: Some(1) },
            wgpu::Extent3d { width: READY_SLICES, height: 1, depth_or_array_layers: 1 },
        );
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if width > 0 && height > 0 {
            self.config.width = width;
            self.config.height = height;
            self.surface.configure(&self.device, &self.config);
        }
    }

    pub fn upload(&mut self, frame: &Frame) {
        if (frame.width, frame.height) != self.size {
            log::warn!(
                "dropping {}x{} frame; overlay expects {}x{}",
                frame.width,
                frame.height,
                self.size.0,
                self.size.1
            );
            return;
        }
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &frame.rgba,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * frame.width),
                rows_per_image: Some(frame.height),
            },
            wgpu::Extent3d { width: frame.width, height: frame.height, depth_or_array_layers: 1 },
        );
    }

    pub fn render(&mut self) -> anyhow::Result<()> {
        use wgpu::CurrentSurfaceTexture as Cst;
        let output = match self.surface.get_current_texture() {
            Cst::Success(t) => t,
            Cst::Suboptimal(t) => {
                // Draw this one, then reconfigure for the next frame.
                self.surface.configure(&self.device, &self.config);
                t
            }
            Cst::Outdated => {
                self.surface.configure(&self.device, &self.config);
                return Ok(());
            }
            Cst::Timeout | Cst::Occluded => return Ok(()),
            other => anyhow::bail!("lost the window surface: {other:?}"),
        };
        let view = output
            .texture
            .create_view(&wgpu::TextureViewDescriptor { format: Some(self.render_format), ..Default::default() });
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("overlay"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
        self.queue.submit([encoder.finish()]);
        self.queue.present(output);
        Ok(())
    }
}

fn pick_alpha_mode(modes: &[wgpu::CompositeAlphaMode]) -> wgpu::CompositeAlphaMode {
    use wgpu::CompositeAlphaMode::*;
    [PreMultiplied, PostMultiplied, Inherit].into_iter().find(|m| modes.contains(m)).unwrap_or(Opaque)
}

#[cfg(test)]
mod tests {
    use super::*;
    use wgpu::CompositeAlphaMode::*;

    #[test]
    fn prefers_premultiplied_alpha() {
        assert_eq!(pick_alpha_mode(&[Opaque, PostMultiplied, PreMultiplied]), PreMultiplied);
        assert_eq!(pick_alpha_mode(&[Opaque, PostMultiplied]), PostMultiplied);
        assert_eq!(pick_alpha_mode(&[Opaque]), Opaque);
    }
}
