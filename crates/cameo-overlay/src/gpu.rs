use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::Context;
use cameo_core::{Frame, StreamInfo};
use winit::window::Window;

use crate::edges::{EdgeOptions, Edges};
use crate::shadow::ShadowOptions;
use crate::yuv::YuvToRgba;

/// Slices of the timeline in the seek bar's "ready" texture.
pub const READY_SLICES: u32 = 512;

const PARAMS_SIZE: u64 = 208;

/// Room for text (see [`crate::text`]): a line, or the controls' table, in pixels.
pub const TEXT_SIZE: (u32, u32) = (1024, 640);

/// How often frames that came on the GPU are read back, for the pixels clicks and
/// placement look at.
const READBACK_EVERY: Duration = Duration::from_millis(150);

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
    /// While waiting for the first frame: a spinner's centre, radius and turn (0..1).
    pub spinner: Option<[f32; 4]>,
    /// While nobody's in the picture: a warning sign's centre and size.
    pub nobody: Option<[f32; 4]>,
    /// Dimmed for a moment: the blink that says a screengrab was taken.
    pub flash: bool,
    /// The subject's feet (left, right, bottom), for a ground shadow.
    pub feet: Option<[f32; 3]>,
    /// Where the video is in the window (x0, y0, x1, y1): the window has room around it
    /// for the shadow. All zero for the whole window.
    pub video: [f32; 4],
    /// Where the text (see [`Gpu::set_text`]) goes, in window pixels: its top left
    /// corner, with its width and height. Zero size for none.
    pub text: [f32; 4],
    /// The dark backdrop around the text: how far it reaches past it across and down,
    /// and its corners' radius.
    pub text_box: [f32; 3],
    /// A loop's start and end, as fractions of the video; while only its start is marked,
    /// that alone.
    pub loop_span: Option<(f32, f32)>,
    pub loop_mark: Option<f32>,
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
    text: wgpu::Texture,
    premultiply: f32,
    opacity: f32,
    /// How much to sharpen after scaling, 0..1.
    sharpen: f32,
    size: (u32, u32),
    /// Buffers the matter can write frames into directly, when it can.
    share: Option<crate::share::SharedRing>,
    readback: Option<Readback>,
    edge_options: EdgeOptions,
    /// The edge passes, made the first time a frame needs them, with the bind group that
    /// draws their output.
    edges: Option<(Edges, wgpu::BindGroup)>,
    /// Whether the frame on screen went through them.
    edges_on: bool,
    shadow: ShadowOptions,
    sampler: wgpu::Sampler,
    /// Converts YUV frames, made for the first one.
    yuv: Option<YuvToRgba>,
    /// Crossfades from the frame shown before, made the first time a frame asks for it.
    fade: Option<crate::fade::Fade>,
    /// Whether the frame on screen was faded (so the next one fades from the same).
    fading: bool,
}

/// Copies of GPU frames on their way to the CPU.
struct Readback {
    buffer: wgpu::Buffer,
    state: Arc<Mutex<ReadState>>,
    last: Option<Instant>,
}

#[derive(Clone, Copy, PartialEq)]
enum ReadState {
    Idle,
    Mapping,
    Mapped,
    Failed,
}

impl Gpu {
    pub fn new(
        window: Arc<Window>,
        info: StreamInfo,
        opacity: f32,
        sharpen: f32,
        edge_options: EdgeOptions,
        shadow: ShadowOptions,
    ) -> anyhow::Result<Self> {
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
        let adapter_info = adapter.get_info();
        log::info!("GPU: {adapter_info:?}");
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
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC
                // YUV frames are converted into it.
                | wgpu::TextureUsages::STORAGE_BINDING,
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
        let text = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("text"),
            size: wgpu::Extent3d { width: TEXT_SIZE.0, height: TEXT_SIZE.1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let text_view = text.create_view(&wgpu::TextureViewDescriptor::default());

        let premultiply = matches!(alpha_mode, wgpu::CompositeAlphaMode::PreMultiplied) as u32 as f32;
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("params"),
            size: PARAMS_SIZE,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // For the shadow, which only blurs alpha (so straight alpha doesn't matter).
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("shadow"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let pipeline = overlay_pipeline(&device, render_format);
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("frame"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) },
                wgpu::BindGroupEntry { binding: 1, resource: params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&ready_view) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&sampler) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&text_view) },
            ],
        });

        let share = crate::share::create(&device, info.width, info.height, &adapter_info.device_pci_bus_id);
        // For frames that only the GPU has (shared, or converted from YUV there).
        let readback = Some(Readback {
            buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("readback"),
                size: padded_row(info.width) as u64 * info.height as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            state: Arc::new(Mutex::new(ReadState::Idle)),
            last: None,
        });
        cameo_core::gpu_share::publish(share.as_ref().map(|s| s.ring.clone()));
        // Decoded frames in IOSurfaces Metal can read, as they are.
        let surfaces = cfg!(target_os = "macos") && adapter_info.backend == wgpu::Backend::Metal;
        cameo_core::gpu_share::publish_surfaces(surfaces);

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
            text,
            premultiply,
            opacity: opacity.clamp(0.0, 1.0),
            sharpen: sharpen.clamp(0.0, 1.0),
            size: (info.width, info.height),
            share,
            readback,
            edge_options,
            edges: None,
            edges_on: false,
            shadow,
            sampler,
            yuv: None,
            fade: None,
            fading: false,
        };
        gpu.set_ui(&Ui::default());
        gpu.set_ready(&[]);
        Ok(gpu)
    }

    pub fn set_ui(&self, ui: &Ui) {
        let size = (self.config.width, self.config.height);
        let bytes = params_bytes(self.premultiply, self.opacity, self.sharpen, size, &self.shadow, ui);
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

    /// The text to show where `Ui::text` says (its top left `width` x `height` pixels).
    pub fn set_text(&self, text: &crate::text::Bitmap) {
        let (w, h) = (text.width.min(TEXT_SIZE.0), text.height.min(TEXT_SIZE.1));
        if w == 0 || h == 0 {
            return;
        }
        let rows: Vec<u8> = (0..h as usize)
            .flat_map(|y| &text.pixels[y * text.width as usize..y * text.width as usize + w as usize])
            .copied()
            .collect();
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.text,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &rows,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w), rows_per_image: Some(h) },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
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
        if frame.fade.is_some() && !self.fading {
            if self.fade.is_none() {
                self.fade = Some(crate::fade::Fade::new(&self.device, self.size.0, self.size.1));
            }
            let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            if let Some(fade) = &self.fade {
                fade.hold(&mut encoder, self.shown());
            }
            self.queue.submit([encoder.finish()]);
        }
        self.fading = frame.fade.is_some();
        self.draw_frame(frame);
        if let (Some(t), Some(fade)) = (frame.fade, &mut self.fade) {
            let target = match &self.edges {
                Some((edges, _)) if self.edges_on => &edges.output,
                _ => &self.texture,
            };
            let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            fade.apply(&self.device, &self.queue, &mut encoder, target, t.clamp(0.0, 1.0));
            self.queue.submit([encoder.finish()]);
        }
    }

    /// Puts `frame` in the frame texture (and through the edge passes, if it needs them).
    fn draw_frame(&mut self, frame: &Frame) {
        if let Some(slot) = &frame.gpu {
            self.copy_shared(slot);
        } else if let Some(yuv) = &frame.yuv {
            // Planes on the GPU already: from NVDEC, in a slot of the shared ring; from
            // VideoToolbox, in an IOSurface.
            #[cfg(target_os = "macos")]
            let decoded = match &yuv.surface {
                Some(surface) => match crate::surface::planes(&self.device, surface) {
                    Some(planes) => Some(planes),
                    None => {
                        log::warn!("dropping a frame Metal couldn't read");
                        return;
                    }
                },
                None => None,
            };
            let shared = match &yuv.gpu {
                Some(slot) => match self.share.as_ref().filter(|s| Arc::ptr_eq(slot.ring(), &s.ring)) {
                    Some(share) => Some(crate::yuv::GpuPlanes::Buffer(&share.buffers[slot.index])),
                    None => {
                        log::warn!("dropping a frame from a buffer the overlay doesn't know");
                        return;
                    }
                },
                #[cfg(target_os = "macos")]
                None => decoded.as_ref().map(crate::yuv::GpuPlanes::Textures),
                #[cfg(not(target_os = "macos"))]
                None => None,
            };
            let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            let (device, texture, (w, h)) = (&self.device, &self.texture, self.size);
            self.yuv.get_or_insert_with(|| YuvToRgba::new(device, texture, w, h)).run(
                &self.queue,
                &mut encoder,
                yuv,
                shared,
            );
            let read = self.queue_readback(&mut encoder);
            self.queue.submit([encoder.finish()]);
            // The decoder can write the slot again once the copy is done.
            if let Some(slot) = yuv.gpu.clone() {
                self.queue.on_submitted_work_done(move || drop(slot));
            }
            // And VideoToolbox its pixel buffer.
            if let Some(surface) = yuv.surface.clone() {
                self.queue.on_submitted_work_done(move || drop(surface));
            }
            if read {
                self.map_readback();
            }
        } else {
            self.write(frame);
        }
        self.edges_on = self.edge_options.needed(frame.edges);
        if self.edges_on {
            let (edges, _) = self.edges.get_or_insert_with(|| {
                let edges = Edges::new(&self.device, &self.texture, self.size.0, self.size.1);
                let view = edges.output.create_view(&wgpu::TextureViewDescriptor::default());
                let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("edges output"),
                    layout: &self.pipeline.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) },
                        wgpu::BindGroupEntry { binding: 1, resource: self.params.as_entire_binding() },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(
                                &self.ready.create_view(&wgpu::TextureViewDescriptor::default()),
                            ),
                        },
                        wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: wgpu::BindingResource::TextureView(
                                &self.text.create_view(&wgpu::TextureViewDescriptor::default()),
                            ),
                        },
                    ],
                });
                (edges, group)
            });
            edges.set(&self.queue, self.edge_options, frame.edges);
            let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            edges.run(&mut encoder);
            self.queue.submit([encoder.finish()]);
        }
    }

    /// The texture drawn: the frame's, or the edge passes' output.
    fn shown(&self) -> &wgpu::Texture {
        match &self.edges {
            Some((edges, _)) if self.edges_on => &edges.output,
            _ => &self.texture,
        }
    }

    fn write(&mut self, frame: &Frame) {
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

    /// Draws a frame from a shared buffer: a copy on the GPU into the frame texture, and
    /// now and then one back to the CPU too (see [`Gpu::take_readback`]).
    fn copy_shared(&mut self, slot: &Arc<cameo_core::gpu_share::Slot>) {
        let Some(share) = self.share.as_ref().filter(|s| Arc::ptr_eq(slot.ring(), &s.ring)) else {
            log::warn!("dropping a frame from a buffer the overlay doesn't know");
            return;
        };
        let (width, height) = self.size;
        let extent = wgpu::Extent3d { width, height, depth_or_array_layers: 1 };
        let layout =
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(width * 4), rows_per_image: Some(height) };
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.copy_buffer_to_texture(
            wgpu::TexelCopyBufferInfo { buffer: &share.buffers[slot.index], layout },
            self.texture.as_image_copy(),
            extent,
        );
        let read = self.queue_readback(&mut encoder);
        self.queue.submit([encoder.finish()]);
        // The matter can write the slot again once the copy is done.
        let slot = slot.clone();
        self.queue.on_submitted_work_done(move || drop(slot));
        if read {
            self.map_readback();
        }
    }

    /// Copies the frame texture for reading back, if it's time for another; true if so.
    /// Call [`Gpu::map_readback`] once that's submitted.
    fn queue_readback(&mut self, encoder: &mut wgpu::CommandEncoder) -> bool {
        let (width, height) = self.size;
        let Some(r) = self.readback.as_mut().filter(|r| {
            *r.state.lock().unwrap() == ReadState::Idle && r.last.is_none_or(|t| t.elapsed() >= READBACK_EVERY)
        }) else {
            return false;
        };
        let layout = wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(padded_row(width)),
            rows_per_image: Some(height),
        };
        encoder.copy_texture_to_buffer(
            self.texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo { buffer: &r.buffer, layout },
            wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        );
        true
    }

    fn map_readback(&mut self) {
        let Some(r) = self.readback.as_mut() else { return };
        r.last = Some(Instant::now());
        *r.state.lock().unwrap() = ReadState::Mapping;
        let state = r.state.clone();
        r.buffer.slice(..).map_async(wgpu::MapMode::Read, move |res| {
            *state.lock().unwrap() = if res.is_ok() { ReadState::Mapped } else { ReadState::Failed };
        });
    }

    /// The frame on screen, read back from the GPU now (waiting for it).
    pub fn read_frame(&self) -> Option<Frame> {
        let (width, height) = self.size;
        // Rows of a texture-to-buffer copy are padded to a multiple of 256 bytes.
        let row = (width * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("screengrab"),
            size: row as u64 * height as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.copy_texture_to_buffer(
            self.shown().as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        );
        self.queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        buffer.slice(..).map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res.is_ok());
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        if rx.recv() != Ok(true) {
            log::warn!("couldn't read the frame back from the GPU");
            return None;
        }
        let mut frame = Frame::new(width, height, Duration::ZERO);
        match buffer.slice(..).get_mapped_range() {
            Ok(view) => {
                for (y, dst) in frame.rgba.chunks_exact_mut(width as usize * 4).enumerate() {
                    let start = y * row as usize;
                    dst.copy_from_slice(&view[start..start + dst.len()]);
                }
            }
            Err(e) => {
                log::warn!("couldn't read the frame back from the GPU: {e}");
                return None;
            }
        }
        buffer.unmap();
        Some(frame)
    }

    /// The latest frame read back from the GPU, if one has arrived since the last call.
    /// Also lets the GPU's finished work free the buffers it used.
    pub fn take_readback(&mut self) -> Option<Frame> {
        let r = self.readback.as_mut()?;
        let _ = self.device.poll(wgpu::PollType::Poll);
        let mut state = r.state.lock().unwrap();
        match *state {
            ReadState::Mapped => {}
            ReadState::Failed => {
                log::warn!("couldn't read a frame back from the GPU; clicks may miss the subject");
                *state = ReadState::Idle;
                return None;
            }
            _ => return None,
        }
        let (width, height) = self.size;
        let mut frame = Frame::new(width, height, Duration::ZERO);
        let copied = match r.buffer.slice(..).get_mapped_range() {
            Ok(view) => {
                let row = padded_row(width) as usize;
                for (y, dst) in frame.rgba.chunks_exact_mut(width as usize * 4).enumerate() {
                    dst.copy_from_slice(&view[y * row..][..dst.len()]);
                }
                true
            }
            Err(e) => {
                log::warn!("couldn't read a frame back from the GPU: {e}");
                false
            }
        };
        r.buffer.unmap();
        *state = ReadState::Idle;
        copied.then_some(frame)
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
            let group = match &self.edges {
                Some((_, group)) if self.edges_on => group,
                _ => &self.bind_group,
            };
            pass.set_bind_group(0, group, &[]);
            pass.draw(0..3, 0..1);
        }
        self.queue.submit([encoder.finish()]);
        self.queue.present(output);
        Ok(())
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        cameo_core::gpu_share::publish_surfaces(false);
        if self.share.is_some() {
            cameo_core::gpu_share::publish(None);
            // Let copies in flight finish (freeing their slots) before the buffers go.
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        }
    }
}

/// Bytes in a row of a texture copied to a buffer: a multiple of 256.
fn padded_row(width: u32) -> u32 {
    (width * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT
}

fn pick_alpha_mode(modes: &[wgpu::CompositeAlphaMode]) -> wgpu::CompositeAlphaMode {
    use wgpu::CompositeAlphaMode::*;
    [PreMultiplied, PostMultiplied, Inherit].into_iter().find(|m| modes.contains(m)).unwrap_or(Opaque)
}

/// The pipeline that draws the frame and the controls over it.
fn overlay_pipeline(device: &wgpu::Device, format: wgpu::TextureFormat) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::include_wgsl!("shader.wgsl"));
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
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
            targets: &[Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    })
}

/// The shader's `Params`.
fn params_bytes(
    premultiply: f32,
    opacity: f32,
    sharpen: f32,
    (width, height): (u32, u32),
    shadow: &ShadowOptions,
    ui: &Ui,
) -> Vec<u8> {
    let flag = |b: bool| b as u32 as f32;
    let video = if ui.video[2] > ui.video[0] && ui.video[3] > ui.video[1] {
        ui.video
    } else {
        [0.0, 0.0, width as f32, height as f32]
    };
    let values = [
        premultiply,
        opacity * if ui.flash { 0.3 } else { 1.0 },
        flag(ui.highlight),
        flag(ui.show_bar),
        ui.progress,
        ui.buffering.unwrap_or(-1.0),
        flag(ui.paused),
        video[2] - video[0],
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
    let values: Vec<f32> = values
        .into_iter()
        .chain(ui.spinner.unwrap_or_default())
        .chain(ui.nobody.unwrap_or_default())
        .chain(shadow.uniform(ui.feet, video[3] - video[1]))
        .chain(video)
        .chain(ui.text)
        .chain(ui.text_box)
        .chain([sharpen])
        .chain(match ui.loop_span {
            Some((a, b)) => [a, b],
            None => [-1.0, -1.0],
        })
        .chain([ui.loop_mark.unwrap_or(-1.0), 0.0])
        .collect();
    debug_assert_eq!(values.len() * 4, PARAMS_SIZE as usize);
    values.iter().flat_map(|f| f.to_ne_bytes()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ShadowStyle;
    use wgpu::CompositeAlphaMode::*;

    #[test]
    fn prefers_premultiplied_alpha() {
        assert_eq!(pick_alpha_mode(&[Opaque, PostMultiplied, PreMultiplied]), PreMultiplied);
        assert_eq!(pick_alpha_mode(&[Opaque, PostMultiplied]), PostMultiplied);
        assert_eq!(pick_alpha_mode(&[Opaque]), Opaque);
    }

    /// Draws a frame (a 20 x 40 block of subject in a 64 x 64 window) and reads back the
    /// alpha the overlay ends up with, straight.
    fn draw(shadow: ShadowOptions, feet: Option<[f32; 3]>) -> Option<Vec<u8>> {
        draw_in(shadow, feet, [0.0; 4])
    }

    /// [`draw`], with the video at `video` in the window.
    fn draw_in(shadow: ShadowOptions, feet: Option<[f32; 3]>, video: [f32; 4]) -> Option<Vec<u8>> {
        let n = 64u32;
        let mut rgba = vec![0u8; (n * n * 4) as usize];
        for y in 10..50 {
            for x in 22..42 {
                rgba[((y * n + x) * 4) as usize..][..4].copy_from_slice(&[200, 150, 100, 255]);
            }
        }
        let out = render(&rgba, shadow, feet, video, 0.0)?;
        Some(out.as_chunks::<4>().0.iter().map(|px| px[3]).collect())
    }

    /// Draws `rgba` (a 64 x 64 frame) in a 64 x 64 window, sharpened by `sharpen`, and
    /// reads back what the overlay ends up with, straight RGBA.
    fn render(
        rgba: &[u8],
        shadow: ShadowOptions,
        feet: Option<[f32; 3]>,
        video: [f32; 4],
        sharpen: f32,
    ) -> Option<Vec<u8>> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())).ok()?;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).ok()?;
        let n = 64u32;
        let texture = |label, format, usage, width, height| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            })
        };
        let frame = texture(
            "frame",
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            n,
            n,
        );
        queue.write_texture(
            frame.as_image_copy(),
            rgba,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(n * 4), rows_per_image: None },
            frame.size(),
        );
        let ready =
            texture("ready", wgpu::TextureFormat::R8Unorm, wgpu::TextureUsages::TEXTURE_BINDING, READY_SLICES, 1);
        let target = texture(
            "target",
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            n,
            n,
        );
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: PARAMS_SIZE,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let ui = Ui { feet, video, ..Default::default() };
        queue.write_buffer(&params, 0, &params_bytes(0.0, 1.0, sharpen, (n, n), &shadow, &ui));
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let pipeline = overlay_pipeline(&device, wgpu::TextureFormat::Rgba8Unorm);
        let view = |t: &wgpu::Texture| t.create_view(&wgpu::TextureViewDescriptor::default());
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view(&frame)) },
                wgpu::BindGroupEntry { binding: 1, resource: params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&view(&ready)) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&sampler) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&view(&ready)) },
            ],
        });
        let out = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (n * n * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let target_view = view(&target);
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target_view,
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
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.draw(0..3, 0..1);
        }
        encoder.copy_texture_to_buffer(
            target.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &out,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(n * 4), rows_per_image: None },
            },
            target.size(),
        );
        queue.submit([encoder.finish()]);
        out.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        device.poll(wgpu::PollType::wait_indefinitely()).ok()?;
        let bytes = out.slice(..).get_mapped_range().ok()?.to_vec();
        Some(bytes)
    }

    /// Sharpening steepens a step in colour (a darker and a lighter line either side),
    /// leaves flat colour and the subject's outline (alpha) as they were, and is off at 0.
    #[test]
    fn sharpens_colour_but_not_the_outline() {
        let n = 64u32;
        let mut rgba = vec![0u8; (n * n * 4) as usize];
        for y in 8..56 {
            for x in 8..56 {
                let v = if x < 32 { 100 } else { 180 };
                rgba[((y * n + x) * 4) as usize..][..4].copy_from_slice(&[v, v, v, 255]);
            }
        }
        let draw = |sharpen| render(&rgba, ShadowOptions::default(), None, [0.0; 4], sharpen);
        let (Some(plain), Some(sharp)) = (draw(0.0), draw(1.0)) else {
            eprintln!("no GPU adapter; skipping");
            return;
        };
        let at = |img: &[u8], x: u32, y: u32| img[((y * n + x) * 4) as usize];
        let alpha = |img: &[u8]| img.as_chunks::<4>().0.iter().map(|px| px[3]).collect::<Vec<_>>();
        assert_eq!(alpha(&plain), alpha(&sharp), "the outline changed");
        assert_eq!(at(&plain, 31, 30), 100);
        assert_eq!(at(&plain, 32, 30), 180);
        assert!(at(&sharp, 31, 30) < 95, "dark side of the step: {}", at(&sharp, 31, 30));
        assert!(at(&sharp, 32, 30) > 185, "light side of the step: {}", at(&sharp, 32, 30));
        for x in [16, 24, 40, 48] {
            assert!(at(&sharp, x, 30).abs_diff(at(&plain, x, 30)) <= 1, "flat colour at {x} changed");
        }
        // Next to the transparent surround, the colour doesn't take its (black) as contrast.
        assert!(at(&sharp, 8, 30).abs_diff(100) <= 1, "edge pixel: {}", at(&sharp, 8, 30));
    }

    #[test]
    fn draws_shadows() {
        let at = |a: &[u8], x: u32, y: u32| a[(y * 64 + x) as usize];
        let Some(off) = draw(ShadowOptions::default(), Some([22.0, 42.0, 50.0])) else {
            eprintln!("no GPU adapter; skipping");
            return;
        };
        assert_eq!((at(&off, 30, 30), at(&off, 45, 52), at(&off, 30, 52)), (255, 0, 0));

        // Light from the top left (shadow down and right by 6 pixels, a little blurred).
        let drop =
            ShadowOptions { style: ShadowStyle::Drop, strength: 0.5, softness: 0.05, angle: -45.0, distance: 0.1 };
        let a = draw(drop, None).unwrap();
        assert_eq!(at(&a, 30, 30), 255);
        let (below_right, above_left) = (at(&a, 44, 52), at(&a, 20, 8));
        assert!(below_right > 100 && below_right < 140, "{below_right}");
        assert_eq!(above_left, 0);

        // Under the feet, fading out to the sides; nothing without feet.
        let ground = ShadowOptions { style: ShadowStyle::Ground, ..drop };
        let a = draw(ground, Some([22.0, 42.0, 50.0])).unwrap();
        let (middle, side, far) = (at(&a, 32, 50), at(&a, 44, 50), at(&a, 32, 60));
        assert!(middle > 80 && middle <= 128, "{middle}");
        assert!(side > 0 && side < middle, "{side}");
        assert_eq!(far, 0);
        assert_eq!(at(&draw(ground, None).unwrap(), 32, 50), 0);
    }

    /// With room around the video (here half size, at 16..48 x 0..32), the subject is
    /// drawn only inside it and the shadow outside it too.
    #[test]
    fn draws_shadows_beside_the_video() {
        let at = |a: &[u8], x: u32, y: u32| a[(y * 64 + x) as usize];
        let video = [16.0, 0.0, 48.0, 32.0];
        let Some(off) = draw_in(ShadowOptions::default(), None, video) else {
            eprintln!("no GPU adapter; skipping");
            return;
        };
        // The block is at 27..37 x 5..25 now.
        assert_eq!((at(&off, 32, 15), at(&off, 24, 15), at(&off, 32, 40), at(&off, 8, 8)), (255, 0, 0, 0));
        // Feet at the bottom of the video: the oval goes on below it.
        let ground = ShadowOptions { style: ShadowStyle::Ground, strength: 0.5, ..Default::default() };
        let a = draw_in(ground, Some([27.0, 37.0, 32.0]), video).unwrap();
        assert!(at(&a, 32, 32) > 40, "{}", at(&a, 32, 32));
        // A drop shadow is the silhouette moved by a share of the video's height (0.25 of
        // 32: 8 pixels down).
        let drop = ShadowOptions { style: ShadowStyle::Drop, softness: 0.0, angle: 0.0, distance: 0.25, ..ground };
        let a = draw_in(drop, None, video).unwrap();
        assert!(at(&a, 32, 30) > 100 && at(&a, 32, 34) == 0, "{} {}", at(&a, 32, 30), at(&a, 32, 34));
    }
}
