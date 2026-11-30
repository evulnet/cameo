//! A borderless, transparent, always-on-top window that shows matted frames.
//!
//! Frames arrive through an [`OverlayHandle`] from any thread; the event loop
//! must own the main thread (a requirement on macOS).

mod gpu;

use std::sync::Arc;

use cameo_core::{Frame, StreamInfo};
use winit::application::ApplicationHandler;
use winit::dpi::{PhysicalPosition, PhysicalSize};
use winit::event::{ElementState, KeyEvent, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop, EventLoopProxy};
use winit::keyboard::{Key, NamedKey};
use winit::window::{Window, WindowAttributes, WindowId, WindowLevel};

#[derive(Debug, Clone)]
pub struct OverlayOptions {
    /// Let mouse clicks pass through to the windows underneath.
    /// When off, you can drag the subject around and press Esc to quit.
    pub click_through: bool,
    /// Window size as a fraction of the video's size.
    pub scale: f64,
    /// Top-left position in physical pixels; centred on the primary monitor if `None`.
    pub position: Option<(i32, i32)>,
    /// Overall opacity multiplier, 0..1.
    pub opacity: f32,
}

impl Default for OverlayOptions {
    fn default() -> Self {
        Self { click_through: true, scale: 1.0, position: None, opacity: 1.0 }
    }
}

pub enum OverlayEvent {
    Frame(Frame),
    /// The stream ended or failed; close the window.
    Finished,
}

/// Cheap to clone; send frames to the overlay from any thread.
#[derive(Clone)]
pub struct OverlayHandle(EventLoopProxy<OverlayEvent>);

impl OverlayHandle {
    /// Returns `false` once the window has closed.
    pub fn send(&self, frame: Frame) -> bool {
        self.0.send_event(OverlayEvent::Frame(frame)).is_ok()
    }

    pub fn finish(&self) {
        let _ = self.0.send_event(OverlayEvent::Finished);
    }
}

pub struct Overlay {
    event_loop: EventLoop<OverlayEvent>,
}

impl Overlay {
    /// Must be called on the main thread.
    pub fn new() -> anyhow::Result<Self> {
        Ok(Self { event_loop: EventLoop::with_user_event().build()? })
    }

    pub fn handle(&self) -> OverlayHandle {
        OverlayHandle(self.event_loop.create_proxy())
    }

    /// Runs until the window is closed or [`OverlayHandle::finish`] is called.
    pub fn run(self, info: StreamInfo, opts: OverlayOptions) -> anyhow::Result<()> {
        let mut app = App { info, opts, window: None, gpu: None, pending: None, error: None };
        self.event_loop.run_app(&mut app)?;
        match app.error {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }
}

struct App {
    info: StreamInfo,
    opts: OverlayOptions,
    window: Option<Arc<Window>>,
    gpu: Option<gpu::Gpu>,
    /// Latest frame not yet drawn. Older undrawn frames are dropped.
    pending: Option<Frame>,
    error: Option<anyhow::Error>,
}

impl App {
    fn create_window(&mut self, el: &ActiveEventLoop) -> anyhow::Result<()> {
        let size = PhysicalSize::new(
            (self.info.width as f64 * self.opts.scale).round().max(1.0) as u32,
            (self.info.height as f64 * self.opts.scale).round().max(1.0) as u32,
        );
        let mut attrs = WindowAttributes::default()
            .with_title("Cameo")
            .with_inner_size(size)
            .with_decorations(false)
            .with_transparent(true)
            .with_resizable(false)
            .with_window_level(WindowLevel::AlwaysOnTop);
        if let Some(pos) = self.position(el, size) {
            attrs = attrs.with_position(pos);
        }
        attrs = platform::attributes(attrs);
        let window = Arc::new(el.create_window(attrs)?);
        if self.opts.click_through
            && let Err(e) = window.set_cursor_hittest(false)
        {
            log::warn!("click-through not supported here: {e}");
        }
        self.gpu = Some(gpu::Gpu::new(window.clone(), self.info, self.opts.opacity)?);
        self.window = Some(window);
        Ok(())
    }

    fn position(&self, el: &ActiveEventLoop, size: PhysicalSize<u32>) -> Option<PhysicalPosition<i32>> {
        if let Some((x, y)) = self.opts.position {
            return Some(PhysicalPosition::new(x, y));
        }
        let mon = el.primary_monitor().or_else(|| el.available_monitors().next())?;
        let (m, p) = (mon.size(), mon.position());
        Some(PhysicalPosition::new(
            p.x + (m.width as i32 - size.width as i32) / 2,
            p.y + (m.height as i32 - size.height as i32) / 2,
        ))
    }

    fn fail(&mut self, el: &ActiveEventLoop, e: anyhow::Error) {
        log::error!("{e:#}");
        self.error = Some(e);
        el.exit();
    }
}

impl ApplicationHandler<OverlayEvent> for App {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if self.window.is_none()
            && let Err(e) = self.create_window(el)
        {
            self.fail(el, e);
        }
    }

    fn user_event(&mut self, el: &ActiveEventLoop, event: OverlayEvent) {
        match event {
            OverlayEvent::Frame(frame) => {
                self.pending = Some(frame);
                if let Some(w) = &self.window {
                    w.request_redraw();
                }
            }
            OverlayEvent::Finished => el.exit(),
        }
    }

    fn window_event(&mut self, el: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => el.exit(),
            WindowEvent::KeyboardInput {
                event: KeyEvent { logical_key: Key::Named(NamedKey::Escape), state: ElementState::Pressed, .. },
                ..
            } => el.exit(),
            WindowEvent::MouseInput { state: ElementState::Pressed, button: MouseButton::Left, .. } => {
                if let Some(w) = &self.window {
                    let _ = w.drag_window();
                }
            }
            WindowEvent::Resized(size) => {
                if let Some(gpu) = &mut self.gpu {
                    gpu.resize(size.width, size.height);
                }
            }
            WindowEvent::RedrawRequested => {
                let (Some(gpu), Some(window)) = (&mut self.gpu, &self.window) else { return };
                if let Some(frame) = self.pending.take() {
                    gpu.upload(&frame);
                }
                window.pre_present_notify();
                if let Err(e) = gpu.render() {
                    self.fail(el, e);
                }
            }
            _ => {}
        }
    }
}

mod platform {
    use winit::window::WindowAttributes;

    #[cfg(target_os = "macos")]
    pub fn attributes(attrs: WindowAttributes) -> WindowAttributes {
        use winit::platform::macos::WindowAttributesExtMacOS;
        attrs.with_has_shadow(false)
    }

    #[cfg(target_os = "windows")]
    pub fn attributes(attrs: WindowAttributes) -> WindowAttributes {
        use winit::platform::windows::WindowAttributesExtWindows;
        // Without this, Windows keeps a GDI surface behind the DirectComposition swapchain
        // and transparent pixels show it (white) instead of the desktop.
        attrs.with_skip_taskbar(true).with_no_redirection_bitmap(true)
    }

    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    pub fn attributes(attrs: WindowAttributes) -> WindowAttributes {
        attrs
    }
}
