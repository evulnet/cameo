//! A borderless, transparent, always-on-top window that shows matted frames.
//!
//! Frames arrive through an [`OverlayHandle`] from any thread; the event loop
//! must own the main thread (a requirement on macOS).
//!
//! By default the subject stands on top of the taskbar, over the Start button.
//!
//! Clicks pass through the transparent parts of the window. Clicking the subject
//! focuses the overlay: it gets an outline and takes keyboard controls (see
//! [`Control`]). Clicking anywhere else, or pressing Esc, unfocuses it. A global
//! hotkey toggles focus too. A seek bar appears over the subject's head while paused,
//! seeking or buffering.

mod cursor;
mod desktop;
pub use desktop::{Screen, screens};
mod edges;
mod fade;
pub use edges::EdgeOptions;
mod gpu;
mod shadow;
#[cfg(target_os = "macos")]
mod surface;
mod text;
mod yuv;
pub use shadow::{ShadowOptions, ShadowStyle};
mod share;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use cameo_core::{Frame, StreamInfo};
use winit::application::ApplicationHandler;
use winit::dpi::{PhysicalPosition, PhysicalSize};
use winit::event::{ElementState, KeyEvent, MouseButton, MouseScrollDelta, StartCause, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop, EventLoopProxy};
use winit::keyboard::{Key, ModifiersState, NamedKey};
use winit::window::{Window, WindowAttributes, WindowId, WindowLevel};

#[derive(Debug, Clone)]
pub struct OverlayOptions {
    /// Let clicks on transparent pixels pass through to the windows underneath.
    /// When off, the whole window takes the mouse.
    pub click_through: bool,
    /// Window size as a fraction of the video's size.
    pub scale: f64,
    /// The video's top-left position in physical pixels. If `None`, the subject stands on
    /// the taskbar.
    pub position: Option<(i32, i32)>,
    /// Overall opacity multiplier, 0..1.
    pub opacity: f32,
    /// How much to sharpen the video after scaling it (contrast adaptive sharpening), 0
    /// (not at all) to 1.
    pub sharpen: f32,
    /// Global hotkey that toggles focus, e.g. "ctrl+alt+KeyC"; `None` for none.
    pub hotkey: Option<String>,
    /// Where along the taskbar the subject stands, without a `position`.
    pub stand: Stand,
    /// Where the user last left the subject: its feet (bottom middle), in screen pixels.
    /// Stood there instead of on the taskbar, if it's on a screen.
    pub stand_at: Option<(i32, i32)>,
    /// Which screen, without a `position`.
    pub screen: OnScreen,
    /// While nobody is in the picture, a warning sign where they'd be, so it's clear the
    /// video is playing.
    pub nobody_sign: bool,
    /// Where S saves screengrabs of the subject (PNGs with transparency); `None` for nowhere.
    pub snapshot_dir: Option<PathBuf>,
    /// Touching up the matte's edges.
    pub edges: EdgeOptions,
    /// A soft shadow under the subject (on screen only).
    pub shadow: ShadowOptions,
}

/// Where along the taskbar (or the bottom of the screen) the subject stands.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum Stand {
    /// Over the Start button.
    #[default]
    Start,
    /// The whole video against the left edge of the screen, so a subject that moves
    /// around stays on screen.
    Left,
    /// The whole video against the right edge.
    Right,
    /// The subject centred this far across the screen, 0..1 (0.5 is the middle).
    At(f64),
}

impl std::str::FromStr for Stand {
    type Err = String;

    /// "start", "left", "center" (or "centre"), "right", or a percentage like "30%".
    fn from_str(s: &str) -> Result<Self, String> {
        let s = s.trim().to_ascii_lowercase();
        Ok(match s.as_str() {
            "start" => Self::Start,
            "left" => Self::Left,
            "right" => Self::Right,
            "center" | "centre" | "middle" => Self::At(0.5),
            _ => {
                let pct: f64 = s
                    .trim_end_matches('%')
                    .trim()
                    .parse()
                    .map_err(|_| format!("expected start, left, center, right or a percentage, got {s:?}"))?;
                if !(0.0..=100.0).contains(&pct) {
                    return Err(format!("{pct}% is off the screen"));
                }
                Self::At(pct / 100.0)
            }
        })
    }
}

/// Which screen the overlay goes on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OnScreen {
    /// The main one (with the Start button, or the menu bar).
    #[default]
    Main,
    /// The one with the mouse pointer when it starts.
    Mouse,
    /// Screens are numbered from 1, left to right (then top to bottom).
    Number(usize),
}

impl std::str::FromStr for OnScreen {
    type Err = String;

    /// "main", "mouse", or a screen's number.
    fn from_str(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "main" | "primary" => Ok(Self::Main),
            "mouse" => Ok(Self::Mouse),
            n => match n.parse() {
                Ok(0) | Err(_) => Err(format!("expected main, mouse or a screen's number (from 1), got {s:?}")),
                Ok(n) => Ok(Self::Number(n)),
            },
        }
    }
}

impl std::fmt::Display for OnScreen {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Main => f.write_str("main"),
            Self::Mouse => f.write_str("mouse"),
            Self::Number(n) => write!(f, "{n}"),
        }
    }
}

impl Default for OverlayOptions {
    fn default() -> Self {
        Self {
            click_through: true,
            scale: 1.0,
            position: None,
            opacity: 1.0,
            sharpen: 0.0,
            hotkey: None,
            stand: Stand::Start,
            stand_at: None,
            screen: OnScreen::Main,
            nobody_sign: true,
            snapshot_dir: None,
            edges: EdgeOptions::default(),
            shadow: ShadowOptions::default(),
        }
    }
}

/// What the user asked for through the overlay's controls.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Control {
    TogglePause,
    /// Jump by this many seconds (negative for back).
    SeekBy(f64),
    /// Jump to this fraction of the video, 0..1.
    SeekTo(f64),
    /// Set the volume, 0..1.
    SetVolume(f32),
    /// Change the volume by this much (negative for quieter).
    VolumeBy(f32),
    ToggleMute,
    /// Turn repeating (the video, or the whole playlist) on or off.
    ToggleLoop,
    /// The next video in the playlist.
    Next,
    /// The previous video in the playlist (or the start of this one, if it's been playing a while).
    Previous,
    /// The overlay was made this size (as `OverlayOptions::scale`), with the mouse wheel:
    /// for remembering.
    Resized(f64),
    /// The user moved the overlay: the subject's feet (bottom middle) are now here, in
    /// screen pixels. For standing it there next time.
    Moved(i32, i32),
    /// Bring up the launcher (the ⚙ by the seek bar, or O).
    OpenLauncher,
    /// B: mark where a loop starts, then where it ends; again to stop looping.
    MarkLoop,
    /// A loop's ends dragged on the seek bar: its start and end, as fractions of the video.
    SetLoop(f64, f64),
}

/// Playback state shown in the seek bar.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PlaybackStatus {
    /// Position as a fraction of the video, 0..1.
    pub progress: f32,
    pub paused: bool,
    /// While waiting for enough matted frames to play smoothly: progress towards that, 0..1.
    pub buffering: Option<f32>,
    /// How much of each slice of the timeline is matted already, 0..255. Empty if
    /// matting happens live.
    pub ready: Vec<u8>,
    /// Volume, 0..1; `None` if the video has no sound.
    pub volume: Option<f32>,
    pub muted: bool,
    /// Repeating the video or playlist.
    pub looping: bool,
    /// The video's name, and how far into it playback is in seconds: to name screengrabs.
    pub title: String,
    pub seconds: f64,
    /// What buffering is waiting for, shown with the spinner or seek bar while it does.
    pub message: Option<String>,
    /// The loop playback keeps to: its start and end, as fractions of the video.
    pub loop_span: Option<(f32, f32)>,
    /// A loop's start, marked, while its end is still to be.
    pub loop_mark: Option<f32>,
}

pub enum OverlayEvent {
    Frame(Frame),
    Status(PlaybackStatus),
    /// The stream ended or failed; close the window.
    Finished,
    Hotkey,
    /// The next video's frames are this size (in a playlist); answered once the overlay
    /// takes them.
    Video(StreamInfo, std::sync::mpsc::Sender<()>),
}

/// Cheap to clone; send frames to the overlay from any thread.
#[derive(Clone)]
pub struct OverlayHandle(EventLoopProxy<OverlayEvent>);

impl OverlayHandle {
    /// Returns `false` once the window has closed.
    pub fn send(&self, frame: Frame) -> bool {
        self.0.send_event(OverlayEvent::Frame(frame)).is_ok()
    }

    pub fn status(&self, status: PlaybackStatus) {
        let _ = self.0.send_event(OverlayEvent::Status(status));
    }

    pub fn finish(&self) {
        let _ = self.0.send_event(OverlayEvent::Finished);
    }

    /// Makes the overlay ready for frames of the next video's size (a playlist's videos
    /// each play at their own), waiting until it is: before the video is opened, so its
    /// decoder finds the GPU buffers it can decode into.
    pub fn video(&self, info: StreamInfo) {
        let (tx, rx) = std::sync::mpsc::channel();
        if self.0.send_event(OverlayEvent::Video(info, tx)).is_ok() {
            let _ = rx.recv_timeout(Duration::from_secs(10));
        }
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
    /// `controls` receives the user's playback requests.
    pub fn run(
        self,
        info: StreamInfo,
        opts: OverlayOptions,
        controls: impl FnMut(Control) + 'static,
    ) -> anyhow::Result<()> {
        let mut app = App {
            info,
            opts,
            proxy: self.event_loop.create_proxy(),
            controls: Box::new(controls),
            window: None,
            gpu: None,
            pending: None,
            shown: None,
            status: PlaybackStatus::default(),
            focused: false,
            hittest: true,
            polled: Instant::now(),
            cursor: None,
            modifiers: ModifiersState::empty(),
            drag: None,
            volume_until: None,
            ui: gpu::Ui::default(),
            label: None,
            help: false,
            hint_until: None,
            hinted: false,
            spot: None,
            placed: false,
            got_frame: false,
            started: Instant::now(),
            buffering_since: None,
            nobody_since: None,
            last_subject: None,
            feet: None,
            pad: [0; 4],
            scale_factor: 1.0,
            flash_until: None,
            moved_by_user: false,
            at_remembered: false,
            reported_feet: None,
            placed_at: None,
            sinking_since: None,
            offscreen_since: None,
            place_checked: None,
            previous: None,
            bar_anchor: None,
            seek_until: None,
            last_press: None,
            hotkey: None,
            error: None,
        };
        self.event_loop.run_app(&mut app)?;
        match app.error {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }
}

/// The share of the frame a subject covers before the window is placed by it: less is
/// likely a title card or a speck, and the window waits for something bigger.
const MIN_COVER: f32 = 0.005;
/// How long the overlay blinks for a screengrab.
const FLASH: Duration = Duration::from_millis(120);
/// How long nobody's in the picture before the nobody sign goes up.
const NOBODY_DELAY: Duration = Duration::from_millis(1500);
/// How long the seek bar (and volume) stay up after clicking the nobody sign, or
/// double-clicking the subject; longer while the mouse is over them.
const SIGN_LINGER: Duration = Duration::from_secs(6);
/// Two clicks this close together in time (Windows' default), and in space (points), are
/// a double-click.
const DOUBLE_CLICK: Duration = Duration::from_millis(500);
const DOUBLE_CLICK_DISTANCE: f64 = 6.0;
/// How long the subject's feet can be below the taskbar before the window is raised.
const SINK_GRACE: Duration = Duration::from_millis(500);
/// How long the subject can be mostly off screen before the window is placed again.
const OFFSCREEN_GRACE: Duration = Duration::from_secs(2);
/// Space between the subject (or its seek bar) and the sides of the screen, in points.
const SIDE_MARGIN: f64 = 32.0;
const PLACE_CHECK: Duration = Duration::from_millis(100);
/// How often the spinner moves.
const SPIN_FRAME: Duration = Duration::from_millis(33);
/// Buffering shorter than this (a seek to a part that's nearly ready) gets no spinner.
const SPIN_DELAY: Duration = Duration::from_millis(400);

/// How often to check what's under the mouse while clicks pass through.
const CURSOR_POLL: Duration = Duration::from_millis(16);
/// Alpha above which a pixel counts as part of the subject for clicks, 0..255.
const HIT_ALPHA: u8 = 96;
/// How long the seek bar stays up after a seek.
const SEEK_LINGER: Duration = Duration::from_millis(2500);
/// How long "Press ? for the controls" shows.
const HINT: Duration = Duration::from_secs(4);
const HINT_TEXT: &str = "Press ? for the controls";
/// Size change per Up / Down press or Ctrl + wheel notch, as a factor.
const SCALE_STEP: f64 = 1.06;
// As the launcher's Size slider.
const SCALE_RANGE: std::ops::RangeInclusive<f64> = 0.25..=3.0;

/// Volume change per wheel notch.
const VOLUME_STEP: f32 = 0.05;

#[derive(Debug, Clone, Copy, PartialEq)]
enum Drag {
    Seek,
    Volume,
    /// A loop's start or end, on the seek bar.
    LoopStart,
    LoopEnd,
}

struct App {
    info: StreamInfo,
    opts: OverlayOptions,
    proxy: EventLoopProxy<OverlayEvent>,
    controls: Box<dyn FnMut(Control)>,
    window: Option<Arc<Window>>,
    gpu: Option<gpu::Gpu>,
    /// Latest frame not yet drawn. Older undrawn frames are dropped.
    pending: Option<Frame>,
    /// The frame on screen, for hit testing.
    shown: Option<Frame>,
    status: PlaybackStatus,
    /// The user is interacting with the overlay: outline, seek bar and keys are on.
    focused: bool,
    /// Whether the window currently takes mouse input.
    hittest: bool,
    /// When the mouse was last looked at (see `poll_cursor`).
    polled: Instant,
    /// Mouse position in window pixels, while it's over the window and taking input.
    cursor: Option<PhysicalPosition<f64>>,
    modifiers: ModifiersState,
    /// Dragging the playhead or the volume knob.
    drag: Option<Drag>,
    /// Keep the volume bar up until then, after a change.
    volume_until: Option<Instant>,
    ui: gpu::Ui,
    /// `status.message` as drawn (at its size in pixels), and as sent to the GPU.
    label: Option<(String, u32, text::Bitmap)>,
    /// The controls are showing (the ? key).
    help: bool,
    /// Until when "Press ? for the controls" shows, after the first focus.
    hint_until: Option<Instant>,
    hinted: bool,
    /// Where the subject should stand, while it hasn't been placed there yet.
    spot: Option<desktop::Spot>,
    /// Moved so the subject stands on `spot` (or the user chose the position).
    placed: bool,
    /// A frame has been shown; until then, a spinner says it's coming.
    got_frame: bool,
    started: Instant,
    /// Since when playback has been waiting for matting (after a seek, say).
    buffering_since: Option<Instant>,
    /// When frames started showing while not yet placed.
    /// Until when the overlay blinks, for a screengrab.
    flash_until: Option<Instant>,
    /// Since when there's been nobody (big enough) in the picture.
    nobody_since: Option<Instant>,
    /// Where the subject last was, in window pixels: where the nobody sign goes.
    last_subject: Option<[f32; 4]>,
    /// The subject's feet in window pixels (left, right, bottom), while there's somebody.
    feet: Option<[f32; 3]>,
    /// Room around the video in the window for the shadow (left, top, right, bottom).
    pad: [u32; 4],
    /// The window's scale factor (its screen's DPI), as `pad` was worked out for.
    scale_factor: f64,
    /// The user chose the position or dragged the window: don't move it again.
    moved_by_user: bool,
    /// Standing the subject where the user left it last time (`OverlayOptions::stand_at`).
    at_remembered: bool,
    /// Where the subject's feet were last reported to be after the user moved it.
    reported_feet: Option<(i32, i32)>,
    /// Where the window was last put, to tell when the user has dragged it.
    placed_at: Option<PhysicalPosition<i32>>,
    /// Since when the subject's feet have been below the taskbar.
    sinking_since: Option<Instant>,
    /// Since when the subject's been mostly off screen.
    offscreen_since: Option<Instant>,
    /// When `place` last looked for the subject.
    place_checked: Option<Instant>,
    /// The window that had keyboard focus before the overlay, to give it back.
    previous: Option<desktop::WindowRef>,
    /// Where the seek bar is while it's shown (it stays put so it's easy to hit), and
    /// whether that was worked out from the subject.
    bar_anchor: Option<([f32; 4], bool)>,
    /// Keep the seek bar up until then, after a seek.
    seek_until: Option<Instant>,
    /// The last click that moved the window (or would have), to tell a double-click.
    last_press: Option<(Instant, PhysicalPosition<f64>)>,
    hotkey: Option<global_hotkey::GlobalHotKeyManager>,
    error: Option<anyhow::Error>,
}

impl App {
    fn create_window(&mut self, el: &ActiveEventLoop) -> anyhow::Result<()> {
        let video = (
            (self.info.width as f64 * self.opts.scale).round().max(1.0) as u32,
            (self.info.height as f64 * self.opts.scale).round().max(1.0) as u32,
        );
        self.pad = self.opts.shadow.padding(video.1 as f32);
        let [l, t, r, b] = self.pad;
        let size = PhysicalSize::new(video.0 + l + r, video.1 + t + b);
        let mut attrs = WindowAttributes::default()
            .with_title("Cameo")
            .with_inner_size(size)
            .with_decorations(false)
            .with_transparent(true)
            .with_resizable(false)
            // Don't take the keyboard from whatever the user is doing.
            .with_active(false)
            .with_window_level(WindowLevel::AlwaysOnTop);
        if let Some(pos) = self.position(el, size) {
            attrs = attrs.with_position(pos);
        }
        attrs = platform::attributes(attrs);
        let window = Arc::new(el.create_window(attrs)?);
        self.scale_factor = window.scale_factor();
        self.gpu = Some(gpu::Gpu::new(
            window.clone(),
            self.info,
            self.opts.opacity,
            self.opts.sharpen,
            self.opts.edges,
            self.opts.shadow,
        )?);
        self.window = Some(window);
        self.label = None; // for the new GPU's texture
        if self.opts.click_through {
            if !cursor::AVAILABLE {
                log::info!("can't track the mouse here: clicks pass through until the hotkey focuses the overlay");
            }
            self.set_hittest(false);
        }
        self.register_hotkey();
        Ok(())
    }

    fn register_hotkey(&mut self) {
        use global_hotkey::{GlobalHotKeyEvent, GlobalHotKeyManager, HotKeyState, hotkey::HotKey};
        let Some(text) = self.opts.hotkey.clone() else { return };
        let result = (|| -> anyhow::Result<GlobalHotKeyManager> {
            let key: HotKey = text.parse()?;
            let manager = GlobalHotKeyManager::new()?;
            manager.register(key)?;
            Ok(manager)
        })();
        match result {
            Ok(manager) => {
                let proxy = self.proxy.clone();
                GlobalHotKeyEvent::set_event_handler(Some(move |e: GlobalHotKeyEvent| {
                    if e.state == HotKeyState::Pressed {
                        let _ = proxy.send_event(OverlayEvent::Hotkey);
                    }
                }));
                log::info!("press {text} to focus the overlay");
                self.hotkey = Some(manager);
            }
            Err(e) => log::warn!("couldn't register the hotkey {text}: {e}"),
        }
    }

    /// Where the window starts. Without a position from the user, it sits on the taskbar
    /// until the first frame shows where the subject's feet are (see [`App::place`]).
    fn position(&mut self, el: &ActiveEventLoop, size: PhysicalSize<u32>) -> Option<PhysicalPosition<i32>> {
        if let Some((x, y)) = self.opts.position {
            self.placed = true;
            self.moved_by_user = true;
            // The video's top left goes there, with the room for the shadow around it.
            return Some(PhysicalPosition::new(x - self.pad[0] as i32, y - self.pad[1] as i32));
        }
        let remembered = self.opts.stand_at.and_then(|(x, y)| {
            let on = el.available_monitors().find(|m| {
                let (p, s) = (m.position(), m.size());
                (p.x..p.x + s.width as i32).contains(&x) && (p.y..p.y + s.height as i32).contains(&y)
            })?;
            let (p, s) = (on.position(), on.size());
            Some(desktop::Spot { floor: y, x, left: p.x, right: p.x + s.width as i32 })
        });
        if self.opts.stand_at.is_some() && remembered.is_none() {
            log::debug!("where the subject was left isn't on a screen now; standing it on the taskbar");
        }
        self.at_remembered = remembered.is_some();
        let monitor = self.pick_monitor(el);
        let spot = match &monitor {
            _ if let Some(spot) = remembered => spot,
            Some(mon) => {
                let (m, p) = (mon.size(), mon.position());
                desktop::spot_on(p.x, p.y, m.width, m.height).unwrap_or(
                    // No taskbar to stand on: the bottom middle of the screen.
                    desktop::Spot {
                        floor: p.y + m.height as i32,
                        x: p.x + m.width as i32 / 2,
                        left: p.x,
                        right: p.x + m.width as i32,
                    },
                )
            }
            None => desktop::spot()?,
        };
        log::debug!("standing the subject on {spot:?}");
        self.spot = Some(spot);
        let w = size.width as i32;
        let [l, _, r, b] = self.pad.map(|v| v as i32);
        // Until the subject's position in the frame is known, guess it's in the middle,
        // with the bottom of the video on the taskbar.
        let middle = (l + w - r) / 2;
        let pos =
            PhysicalPosition::new(self.window_x(spot, w, [middle, middle], 0), spot.floor - (size.height as i32 - b));
        self.placed_at = Some(pos);
        Some(pos)
    }

    /// The screen asked for, if it can be found (and winit knows of any).
    fn pick_monitor(&self, el: &ActiveEventLoop) -> Option<winit::monitor::MonitorHandle> {
        let mut all: Vec<_> = el.available_monitors().collect();
        desktop::number_screens(&mut all, |m| (m.position().x, m.position().y));
        let main = el.primary_monitor().or_else(|| all.first().cloned());
        log::debug!(
            "screens: {:?}",
            all.iter().map(|m| (m.position(), m.size(), m.scale_factor())).collect::<Vec<_>>()
        );
        match self.opts.screen {
            OnScreen::Main => main,
            OnScreen::Number(n) => all.get(n - 1).cloned().or_else(|| {
                log::warn!("there's no screen {n} (there are {}): using the main one", all.len());
                main
            }),
            OnScreen::Mouse => {
                let scale = main.as_ref().map_or(1.0, |m| m.scale_factor());
                let at = cursor::global_position(scale);
                let under = at.and_then(|(x, y)| {
                    all.iter().find(|m| {
                        let (p, s) = (m.position(), m.size());
                        (p.x as f64..p.x as f64 + s.width as f64).contains(&x)
                            && (p.y as f64..p.y as f64 + s.height as f64).contains(&y)
                    })
                });
                under.cloned().or(main)
            }
        }
    }

    /// The window's x for the subject (left and right edges in window pixels) to stand
    /// where asked, keeping it `margin` inside the screen.
    fn window_x(&self, spot: desktop::Spot, width: i32, [l, r]: [i32; 2], margin: i32) -> i32 {
        let target = match self.opts.stand {
            // Where the user left it last time.
            _ if self.at_remembered => spot.x,
            // The video against the edge (its padding for the shadow can go off screen).
            Stand::Left => return spot.left - self.pad[0] as i32,
            Stand::Right => return spot.right - width + self.pad[2] as i32,
            Stand::Start => spot.x,
            Stand::At(f) => spot.left + ((spot.right - spot.left) as f64 * f).round() as i32,
        };
        (target - (l + r) / 2).min(spot.right - margin - r).max(spot.left + margin - l)
    }

    /// The subject in window pixels, from the frame on screen.
    fn subject_rect(&self) -> Option<[f32; 4]> {
        self.subject().map(|(r, _, _)| r)
    }

    /// The subject in window pixels, the share of the frame it covers, and its feet (left,
    /// right, bottom).
    fn subject(&self) -> Option<([f32; 4], f32, [f32; 3])> {
        let (frame, w) = (self.shown.as_ref()?, self.window.as_ref()?);
        let b = desktop::subject_bounds(&frame.rgba, frame.width, frame.height, HIT_ALPHA)?;
        let [x0, y0, x1, y1] = video_rect(w.inner_size(), self.pad);
        let sx = (x1 - x0) / frame.width.max(1) as f32;
        let sy = (y1 - y0) / frame.height.max(1) as f32;
        let cover = b.area as f32 / (frame.width as f32 * frame.height as f32).max(1.0);
        let (x, y) = (|v: u32| x0 + v as f32 * sx, |v: u32| y0 + v as f32 * sy);
        let rect = [x(b.left), y(b.top), x(b.right), y(b.bottom)];
        Some((rect, cover, [x(b.feet[0]), x(b.feet[1]), rect[3]]))
    }

    /// Looks for the subject in the frame shown (now and then: it scans the whole frame),
    /// placing the window by it and noting whether anybody's there. True if the UI needs
    /// refreshing.
    fn check_subject(&mut self) -> bool {
        let now = Instant::now();
        if self.place_checked.is_some_and(|t| now - t < PLACE_CHECK) {
            return false;
        }
        self.place_checked = Some(now);
        let was_nobody = self.nobody();
        let found = self.subject().filter(|(_, cover, _)| *cover >= MIN_COVER);
        let subject = found.map(|(r, _, _)| r);
        match subject {
            Some(rect) => {
                self.nobody_since = None;
                self.last_subject = Some(rect);
            }
            None => {
                self.nobody_since.get_or_insert(now);
            }
        }
        let feet = found.map(|(_, _, feet)| feet).filter(|_| self.opts.shadow.style == ShadowStyle::Ground);
        let feet_moved = match (feet, self.feet) {
            (Some(a), Some(b)) => a.iter().zip(b).any(|(a, b)| (a - b).abs() >= 1.0),
            (a, b) => a.is_some() != b.is_some(),
        };
        if feet_moved {
            self.feet = feet;
        }
        let moved = self.place(subject, now);
        moved || feet_moved || was_nobody != self.nobody()
    }

    /// Moves the window so the subject's feet are on the taskbar and it's over the Start
    /// button, with it and its seek bar entirely on screen. Only by a subject big enough
    /// to go by (not a speck of a title card), and again if the subject ends up off screen
    /// without the user moving it there. True if it moved.
    fn place(&mut self, subject: Option<[f32; 4]>, now: Instant) -> bool {
        self.notice_user_move();
        if self.moved_by_user || subject.is_none() {
            self.offscreen_since = None;
            self.sinking_since = None;
            return false;
        }
        if self.placed {
            if !self.subject_offscreen() {
                self.offscreen_since = None;
                return self.keep_feet_up(subject, now);
            }
            let since = *self.offscreen_since.get_or_insert(now);
            if now - since < OFFSCREEN_GRACE {
                return false;
            }
            log::debug!("the subject is off screen; placing it again");
            self.offscreen_since = None;
        }
        let (Some(spot), Some(rect), Some(w)) = (self.spot, subject, &self.window) else { return false };
        self.placed = true;
        if let Some(frame) = &self.shown {
            log::debug!("placing on a frame with {}", describe(frame));
        }
        // Keep the seek bar's backdrop on screen too, and clear of the screen's edges.
        let [bl, br] = self.bar_backdrop(Some(rect));
        let margin = (SIDE_MARGIN * w.scale_factor()) as i32;
        let [l, _, r, bottom] = rect.map(|v| v.round() as i32);
        let span = [l.min(bl.round() as i32), r.max(br.round() as i32)];
        let x = self.window_x(spot, w.inner_size().width as i32, span, margin);
        let pos = PhysicalPosition::new(x, spot.floor - bottom);
        log::debug!("moving the overlay to {pos:?} so the subject stands on the taskbar");
        w.set_outer_position(pos);
        self.placed_at = Some(pos);
        self.sinking_since = None;
        true
    }

    /// The window is placed by one frame; when the subject's feet later go lower in the
    /// picture (walking towards the camera, say), they'd sink below the taskbar. Once
    /// they've been down there for a moment, raise the window to stand them on it again.
    /// Never lowers it, so it doesn't bob up and down with every step. True if it moved.
    fn keep_feet_up(&mut self, subject: Option<[f32; 4]>, now: Instant) -> bool {
        let (Some(spot), Some([_, _, _, bottom]), Some(w)) = (self.spot, subject, &self.window) else { return false };
        let Ok(pos) = w.outer_position() else { return false };
        let tolerance = 6.0 * (w.scale_factor() as f32).max(1.0);
        if pos.y as f32 + bottom <= spot.floor as f32 + tolerance {
            self.sinking_since = None;
            return false;
        }
        let since = *self.sinking_since.get_or_insert(now);
        if now - since < SINK_GRACE {
            return false;
        }
        let pos = PhysicalPosition::new(pos.x, spot.floor - bottom.round() as i32);
        log::debug!("the subject's feet went below the taskbar; raising the overlay to {pos:?}");
        w.set_outer_position(pos);
        self.placed_at = Some(pos);
        self.sinking_since = None;
        true
    }

    /// Notices when the user has dragged the window from where it was put, after which
    /// it stays where they left it.
    fn notice_user_move(&mut self) {
        if self.moved_by_user {
            return;
        }
        let (Some(at), Some(w)) = (self.placed_at, &self.window) else { return };
        let Ok(pos) = w.outer_position() else { return };
        if (pos.x - at.x).abs() > 4 || (pos.y - at.y).abs() > 4 {
            log::debug!("the overlay was moved to {pos:?}; leaving it there");
            self.moved_by_user = true;
        }
    }

    /// Whether window pixel `p` is on the nobody sign.
    fn on_nobody_sign(&self, p: PhysicalPosition<f64>) -> bool {
        self.nobody_sign().is_some_and(|[x, y, r, _]| (p.x as f32 - x).hypot(p.y as f32 - y) <= r * 1.7)
    }

    /// Whether most of the subject is outside the screen it was put on.
    fn subject_offscreen(&self) -> bool {
        let (Some(spot), Some(rect), Some(w)) = (self.spot, self.subject_rect(), &self.window) else { return false };
        let Ok(pos) = w.inner_position() else { return false };
        let [l, t, r, b] = rect;
        let (l, r) = (pos.x as f32 + l, pos.x as f32 + r);
        let (t, b) = (pos.y as f32 + t, pos.y as f32 + b);
        let across = (r.min(spot.right as f32) - l.max(spot.left as f32)).max(0.0);
        // The floor is the taskbar's top; the screen goes a little further down.
        let up = (b.min(spot.floor as f32 + 64.0) - t.max(0.0)).max(0.0);
        across < (r - l) / 2.0 || up < (b - t) / 2.0
    }

    fn fail(&mut self, el: &ActiveEventLoop, e: anyhow::Error) {
        log::error!("{e:#}");
        self.error = Some(e);
        el.exit();
    }

    fn set_hittest(&mut self, on: bool) {
        if on == self.hittest {
            return;
        }
        let Some(w) = &self.window else { return };
        match w.set_cursor_hittest(on) {
            Ok(()) => self.hittest = on,
            Err(e) => log::warn!("click-through not supported here: {e}"),
        }
        if !on {
            self.cursor = None;
        }
    }

    /// The seek bar's track, in window pixels.
    fn bar_rect(&self) -> [f32; 4] {
        self.bar_anchor.map_or_else(|| self.layout_bar(self.subject_rect()), |(r, _)| r)
    }

    /// A short seek bar just above the subject's head, centred on it. Its backdrop
    /// reaches 4.4 bar heights left of the track (room for the pause icon), 3.4 right of
    /// it (the loop icon) and 1.2 above and below (see shader.wgsl).
    fn layout_bar(&self, subject: Option<[f32; 4]>) -> [f32; 4] {
        let Some(w) = &self.window else { return [0.0; 4] };
        let size = w.inner_size();
        let (wd, ht) = (size.width as f32, size.height as f32);
        let unit = (w.scale_factor() as f32).max(1.0);
        let h = 6.0 * unit;
        let (left_pad, pad) = (4.4 * h, 1.2 * h);
        let margin = 8.0 * unit;
        let gap = 16.0 * unit;
        // Without a subject, the middle of the window.
        let [sl, st, sr, sb] = subject.unwrap_or_else(|| {
            let [x0, y0, x1, y1] = video_rect(size, self.pad);
            let (x, y) = ((x0 + x1) * 0.5, (y0 + y1) * 0.5);
            [x - (x1 - x0) * 0.2, y, x + (x1 - x0) * 0.2, y]
        });
        let width = ((sr - sl) * 1.2).clamp(220.0 * unit, 420.0 * unit).min(wd - 2.0 * margin);
        let left = ((sl + sr - width) / 2.0).clamp(margin, (wd - margin - width).max(margin));
        // The window can start above the screen (to stand the subject on the taskbar),
        // and macOS's menu bar takes the top of it: keep the bar below both.
        let screen_top = w
            .current_monitor()
            .zip(w.inner_position().ok())
            .map_or(0.0, |(m, p)| (m.position().y - p.y) as f32 + (desktop::top_inset() * w.scale_factor()) as f32)
            .max(0.0);
        let first = screen_top + margin;
        let mut top = st - gap - pad - h;
        if top - pad < first {
            // No room above the head: over the lower legs.
            top = (sb - gap - pad - h).clamp(first + pad, (ht - margin - pad - h).max(first + pad));
        }
        [left + left_pad, top, left + width - pad - 4.4 * h, top + h]
    }

    /// The left and right edges of the seek bar's backdrop for `subject`, in window pixels.
    fn bar_backdrop(&self, subject: Option<[f32; 4]>) -> [f32; 2] {
        let unit = self.window.as_ref().map_or(1.0, |w| (w.scale_factor() as f32).max(1.0));
        let h = 6.0 * unit;
        let [l, _, r, _] = self.layout_bar(subject);
        [l - 4.4 * h, r + 5.6 * h]
    }

    /// Generous hit area around the bar, so it's easy to click.
    fn on_bar(&self, p: PhysicalPosition<f64>) -> bool {
        self.bar_visible() && near(self.bar_rect(), p)
    }

    fn bar_fraction(&self, p: PhysicalPosition<f64>) -> f64 {
        fraction(self.bar_rect(), p)
    }

    fn bar_visible(&self) -> bool {
        // Before there's a picture, the spinner shows the buffering instead.
        self.got_frame
            && (self.status.paused
                || self.drag.is_some()
                || self.status.buffering.is_some()
                || self.seek_until.is_some_and(|t| Instant::now() < t))
    }

    /// Whether the spinner is up: until the first frame, and while playback waits for
    /// matting (after a seek) for more than a moment.
    fn spinning(&self) -> bool {
        !self.got_frame || self.buffering_since.is_some_and(|t| t.elapsed() >= SPIN_DELAY)
    }

    /// The spinner, on the subject's chest; before there's one, about where it will be
    /// (the window is placed as if it's in the middle, standing on the taskbar).
    fn spinner(&self) -> Option<[f32; 4]> {
        let w = self.window.as_ref().filter(|_| self.spinning())?;
        let unit = (w.scale_factor() as f32).max(1.0);
        let turn = (self.started.elapsed().as_secs_f32() * 0.8).fract();
        let [x, y] = match self.subject_rect() {
            Some([l, t, r, b]) => [(l + r) * 0.5, t + (b - t) * 0.35],
            None => self.video_middle(w),
        };
        // Well inside the screen, with what it's waiting for (see label_rect) centred under
        // it and room for that below.
        let r = 18.0 * unit;
        let margin = 24.0 * unit;
        let half = self.label.as_ref().map_or(r, |(_, _, b)| (b.width as f32 * 0.5 + b.height as f32 * 0.75).max(r));
        let [l, t, rr, b] = self.visible(w);
        let (lo, hi) = (l + margin + half, rr - margin - half);
        let x = if lo <= hi { x.clamp(lo, hi) } else { (l + rr) * 0.5 };
        let y = y.clamp(t + margin + r, (b - margin - r - 64.0 * unit).max(t + margin + r));
        Some([x, y, r, turn])
    }

    /// The part of the window that's on screen (above the taskbar), in window pixels: the
    /// window can go past the screen's edges (to stand the subject over the Start button,
    /// say). The whole window if that isn't known.
    fn visible(&self, w: &Window) -> [f32; 4] {
        let size = w.inner_size();
        let window = [0.0, 0.0, size.width as f32, size.height as f32];
        let (Some(spot), Ok(pos)) = (self.spot, w.inner_position()) else { return window };
        let top =
            w.current_monitor().map_or(i32::MIN, |m| m.position().y) + (desktop::top_inset() * w.scale_factor()) as i32;
        let screen =
            [spot.left - pos.x, top.saturating_sub(pos.y), spot.right - pos.x, spot.floor - pos.y].map(|v| v as f32);
        let area =
            [screen[0].max(window[0]), screen[1].max(window[1]), screen[2].min(window[2]), screen[3].min(window[3])];
        if area[0] < area[2] && area[1] < area[3] { area } else { window }
    }

    /// Where a subject's chest would be with none to go by: the middle of the video, a
    /// little low.
    fn video_middle(&self, w: &Window) -> [f32; 2] {
        let [x0, y0, x1, y1] = video_rect(w.inner_size(), self.pad);
        [(x0 + x1) * 0.5, y0 + (y1 - y0) * 0.6]
    }

    /// Whether the nobody sign is up: playing, but nobody in the picture for a while.
    fn nobody(&self) -> bool {
        self.opts.nobody_sign
            && self.got_frame
            && !self.spinning()
            && self.nobody_since.is_some_and(|t| t.elapsed() >= NOBODY_DELAY)
    }

    /// The nobody sign: where the subject last was (or where the spinner would be), and
    /// as big as the spinner.
    fn nobody_sign(&self) -> Option<[f32; 4]> {
        let w = self.window.as_ref().filter(|_| self.nobody())?;
        let unit = (w.scale_factor() as f32).max(1.0);
        let [x, y] = match self.last_subject {
            Some([l, t, r, b]) => [(l + r) * 0.5, t + (b - t) * 0.35],
            None => self.video_middle(w),
        };
        Some([x, y, 18.0 * unit, 0.0])
    }

    /// With sound, a short volume bar under the seek bar, whenever that's up or the
    /// volume has just changed.
    fn volume_visible(&self) -> bool {
        self.status.volume.is_some() && (self.bar_visible() || self.volume_until.is_some_and(|t| Instant::now() < t))
    }

    /// The volume bar's track, in window pixels: centred under the seek bar (over it if
    /// there's no room below).
    fn volume_rect(&self) -> [f32; 4] {
        let Some(w) = &self.window else { return [0.0; 4] };
        let [x0, y0, x1, y1] = self.bar_rect();
        let unit = (w.scale_factor() as f32).max(1.0);
        let h = y1 - y0;
        let pad = 1.2 * h;
        let gap = 6.0 * unit;
        let track = (110.0 * unit).min(x1 - x0);
        // The seek bar's backdrop spans x0 - 4.4h .. x1 + 5.6h; the volume bar's, track +
        // 5.6h with the speaker on the left.
        let centre = (x0 - 4.4 * h + x1 + pad + 4.4 * h) / 2.0;
        let left = centre - (track + 5.6 * h) / 2.0 + 4.4 * h;
        let below = y1 + pad + gap + pad;
        let top =
            if below + h + pad + 8.0 * unit <= w.inner_size().height as f32 { below } else { y0 - pad - gap - pad - h };
        [left, top, left + track, top + h]
    }

    /// The ⚙ at the right end of the seek bar, after the loop toggle: the launcher.
    fn on_cog(&self, p: PhysicalPosition<f64>) -> bool {
        let [_, y0, x1, y1] = self.bar_rect();
        let h = y1 - y0;
        let (cx, cy) = (x1 + 4.3 * h, (y0 + y1) / 2.0);
        self.bar_visible() && (p.x as f32 - cx).hypot(p.y as f32 - cy) <= 1.1 * h
    }

    /// The loop toggle at the right end of the seek bar.
    fn on_loop_icon(&self, p: PhysicalPosition<f64>) -> bool {
        let [_, y0, x1, y1] = self.bar_rect();
        let h = y1 - y0;
        let (cx, cy) = (x1 + 2.1 * h, (y0 + y1) / 2.0);
        self.bar_visible() && (p.x as f32 - cx).hypot(p.y as f32 - cy) <= 1.6 * h
    }

    fn on_volume(&self, p: PhysicalPosition<f64>) -> bool {
        self.volume_visible() && near(self.volume_rect(), p)
    }

    /// Whether the mouse needs watching: to let clicks through all but the subject, or
    /// through the shadow's room around the video (which needs its position).
    fn polls_cursor(&self) -> bool {
        self.opts.click_through || (cursor::AVAILABLE && self.pad != [0; 4])
    }

    /// Whether window pixel `p` is on the video (not the room around it for the shadow).
    fn on_video(&self, p: PhysicalPosition<f64>) -> bool {
        let Some(w) = &self.window else { return false };
        let [x0, y0, x1, y1] = video_rect(w.inner_size(), self.pad).map(|v| v as f64);
        (x0..x1).contains(&p.x) && (y0..y1).contains(&p.y)
    }

    /// Whether window pixel `p` shows the subject.
    fn on_subject(&self, p: PhysicalPosition<f64>) -> bool {
        let (Some(frame), Some(w)) = (&self.shown, &self.window) else { return false };
        let [x0, y0, x1, y1] = video_rect(w.inner_size(), self.pad).map(|v| v as f64);
        let fx = (p.x - x0) * frame.width as f64 / (x1 - x0).max(1.0);
        let fy = (p.y - y0) * frame.height as f64 / (y1 - y0).max(1.0);
        // Look at a few pixels around the point, so thin limbs and soft edges still count.
        [(0, 0), (-2, 0), (2, 0), (0, -2), (0, 2)].iter().any(|(dx, dy)| {
            let (x, y) = (fx as i64 + dx, fy as i64 + dy);
            (0..frame.width as i64).contains(&x)
                && (0..frame.height as i64).contains(&y)
                && frame.rgba[(y as usize * frame.width as usize + x as usize) * 4 + 3] >= HIT_ALPHA
        })
    }

    /// While clicks pass through, take the mouse only over the subject (and the seek bar
    /// when it's shown), so clicks anywhere else reach the windows underneath. Without
    /// click-through, over the whole video but not the room around it for the shadow.
    fn poll_cursor(&mut self) {
        if !self.polls_cursor() || self.drag.is_some() {
            return;
        }
        let Some(w) = &self.window else { return };
        if let Some(fg) = desktop::WindowRef::foreground()
            && Some(fg) != desktop::WindowRef::of(w)
        {
            self.previous = Some(fg);
        }
        let inside = cursor::global_position(w.scale_factor()).and_then(|global| {
            let origin = w.inner_position().ok()?;
            let size = w.inner_size();
            let p = PhysicalPosition::new(global.0 - origin.x as f64, global.1 - origin.y as f64);
            (p.x >= 0.0 && p.y >= 0.0 && p.x < size.width as f64 && p.y < size.height as f64).then_some(p)
        });
        let take = match inside {
            Some(p) if !self.opts.click_through => {
                self.on_video(p) || self.on_bar(p) || self.on_volume(p) || self.on_nobody_sign(p)
            }
            Some(p) => self.on_subject(p) || self.on_bar(p) || self.on_volume(p) || self.on_nobody_sign(p),
            // Mouse position unknown on this platform: take input only while focused.
            None if !cursor::AVAILABLE => self.focused,
            None => false,
        };
        self.set_hittest(take);
        if take && let Some(p) = inside {
            // The window may not have had a CursorMoved yet when the click comes.
            self.cursor = inside;
            self.keep_controls(p);
        }
    }

    fn set_focus(&mut self, on: bool) {
        if on == self.focused {
            return;
        }
        self.focused = on;
        log::debug!("overlay {}", if on { "focused" } else { "unfocused" });
        if !on {
            self.drag = None;
            self.help = false;
            self.hint_until = None;
        } else if !self.hinted {
            self.hinted = true;
            self.hint_until = Some(Instant::now() + HINT);
        }
        self.refresh_ui();
    }

    /// Takes the keyboard, from a hotkey press (which lets a background app do that).
    fn focus(&mut self) {
        let Some(w) = self.window.clone() else { return };
        if !w.has_focus() {
            if let Some(fg) = desktop::WindowRef::foreground()
                && Some(fg) != desktop::WindowRef::of(&w)
            {
                self.previous = Some(fg);
            }
            // winit's focus_window fakes an Alt press to get around Windows' focus rules,
            // which the app being left can take as opening its menu; the hotkey makes that
            // unnecessary.
            let activated = desktop::WindowRef::of(&w).is_some_and(|me| me.activate());
            log::debug!("taking the keyboard from {:?}: {}", self.previous, if activated { "ok" } else { "refused" });
            if !activated {
                w.focus_window();
            }
        }
        self.set_focus(true);
    }

    /// Stops taking keys and hands the keyboard back to the app that had it.
    fn unfocus(&mut self) {
        self.set_focus(false);
        let has_keyboard = self.window.as_ref().is_some_and(|w| w.has_focus());
        if has_keyboard && let Some(prev) = self.previous.take() {
            prev.activate();
        }
    }

    /// Where `status.message` goes (see `gpu::Ui::text`): under the spinner, or above the
    /// seek bar (below it if there's no room). Zero size for nowhere.
    fn label_rect(&mut self, show_bar: bool) -> ([f32; 4], [f32; 3]) {
        if self.help {
            return self.help_rect();
        }
        let message = self.status.message.clone().filter(|_| self.status.buffering.is_some() || !self.got_frame);
        let hint = self.hint_until.is_some_and(|t| Instant::now() < t);
        let (message, alone) = match message {
            Some(m) => (Some(m), false),
            None => (hint.then(|| HINT_TEXT.to_string()), true),
        };
        let none = ([0.0; 4], [0.0; 3]);
        let (Some(message), Some(w)) = (message, self.window.clone()) else { return none };
        let spinner = self.spinner();
        if spinner.is_none() && !show_bar && !alone {
            return none;
        }
        let size = w.inner_size();
        let unit = (w.scale_factor() as f32).max(1.0);
        let px = (14.0 * unit).round() as u32;
        if self.label.as_ref().is_none_or(|(m, p, _)| *m != message || *p != px) {
            let room = (size.width as f32 - 40.0 * unit).max(0.0) as u32;
            let Some(bitmap) = text::rasterize(&message, px as f32, room.min(gpu::TEXT_SIZE.0), gpu::TEXT_SIZE.1)
            else {
                return none;
            };
            if let Some(gpu) = &self.gpu {
                gpu.set_text(&bitmap);
            }
            self.label = Some((message, px, bitmap));
        }
        let Some((_, _, b)) = &self.label else { return none };
        let (tw, th) = (b.width as f32, b.height as f32);
        let pad = th * 0.45;
        let text_box = [pad * 1.6, pad, th * 0.5 + pad];
        let (cx, y) = match spinner {
            Some([x, y, r, _]) => (x, y + r * 1.7 + pad + 6.0 * unit),
            None if !show_bar => {
                // The hint on its own: in the middle of the video.
                let [x0, y0, x1, y1] = video_rect(size, self.pad);
                ((x0 + x1) * 0.5, ((y0 + y1 - th) * 0.5).max(0.0))
            }
            None => {
                let [x0, y0, x1, y1] = self.bar_rect();
                let backdrop = 1.2 * (y1 - y0);
                let above = y0 - backdrop - 6.0 * unit - pad - th;
                let below = y1
                    + backdrop
                    + 6.0 * unit
                    + pad
                    + if self.volume_visible() { 4.0 * (y1 - y0) + 2.0 * backdrop } else { 0.0 };
                ((x0 + x1) * 0.5, if above >= pad + 2.0 * unit { above } else { below })
            }
        };
        let margin = pad * 1.6 + if spinner.is_some() { 24.0 * unit } else { 2.0 * unit };
        let [l, _, r, b] = self.visible(&w);
        let x = (cx - tw * 0.5).clamp(l + margin, (r - tw - margin).max(l + margin));
        let y = y.min((b - th - pad - 2.0 * unit).max(0.0));
        ([x.round(), y.round(), tw, th], text_box)
    }

    /// The controls' table, in the middle of the video, as big as fits (up to the usual
    /// text size). Zero size if it doesn't fit at all.
    fn help_rect(&mut self) -> ([f32; 4], [f32; 3]) {
        let none = ([0.0; 4], [0.0; 3]);
        let Some(w) = self.window.clone() else { return none };
        let size = w.inner_size();
        let unit = (w.scale_factor() as f32).max(1.0);
        let [x0, y0, x1, y1] = video_rect(size, self.pad);
        let pad = 14.0 * unit;
        let room_w = ((size.width as f32 - 2.0 * pad - 4.0 * unit).max(0.0) as u32).min(gpu::TEXT_SIZE.0);
        let room_h = ((size.height as f32 - 2.0 * pad - 4.0 * unit).max(0.0) as u32).min(gpu::TEXT_SIZE.1);
        let rows = help_rows(self.opts.hotkey.as_deref());
        let rows: Vec<(&str, &str)> = rows.iter().map(|(k, a)| (k.as_str(), a.as_str())).collect();
        let largest = (14.0 * unit).round() as u32;
        let key = "\u{1}help".to_string();
        if self
            .label
            .as_ref()
            .is_none_or(|(m, p, b)| *m != key || *p != largest || b.width > room_w || b.height > room_h)
        {
            let Some(bitmap) =
                (8..=largest.max(8)).rev().find_map(|px| text::rasterize_table(&rows, px as f32, room_w, room_h))
            else {
                return none;
            };
            if let Some(gpu) = &self.gpu {
                gpu.set_text(&bitmap);
            }
            self.label = Some((key, largest, bitmap));
        }
        let Some((_, _, b)) = &self.label else { return none };
        let (tw, th) = (b.width as f32, b.height as f32);
        let x = ((x0 + x1 - tw) * 0.5).clamp(pad, (size.width as f32 - tw - pad).max(pad));
        let y = ((y0 + y1 - th) * 0.5).clamp(pad, (size.height as f32 - th - pad).max(pad));
        ([x.round(), y.round(), tw, th], [pad, pad, pad])
    }

    fn refresh_ui(&mut self) {
        let show_bar = self.bar_visible();
        let show_volume = self.volume_visible();
        if !show_bar && !show_volume {
            self.bar_anchor = None;
        } else if !self.bar_anchor.is_some_and(|(_, on_subject)| on_subject) {
            // Pin the bar where it appears; place it again once there's a subject. With
            // nobody in the picture, where they last were (over the nobody sign).
            let subject = self.subject_rect();
            self.bar_anchor = Some((self.layout_bar(subject.or(self.last_subject)), subject.is_some()));
        }
        let (text, text_box) = self.label_rect(show_bar);
        let ui = gpu::Ui {
            text,
            text_box,
            highlight: self.focused,
            show_bar,
            progress: self.status.progress,
            buffering: self.status.buffering,
            paused: self.status.paused,
            bar: self.bar_rect(),
            looping: self.status.looping,
            show_volume,
            volume: self.status.volume,
            muted: self.status.muted,
            volume_bar: self.volume_rect(),
            spinner: self.spinner(),
            nobody: self.nobody_sign(),
            flash: self.flash_until.is_some_and(|t| Instant::now() < t),
            feet: self.feet,
            video: self.window.as_ref().map_or([0.0; 4], |w| video_rect(w.inner_size(), self.pad)),
            loop_span: self.status.loop_span,
            loop_mark: self.status.loop_mark,
        };
        if ui != self.ui {
            self.ui = ui;
            if let Some(gpu) = &self.gpu {
                gpu.set_ui(&ui);
            }
            if let Some(w) = &self.window {
                w.request_redraw();
            }
        }
    }

    fn key(&mut self, el: &ActiveEventLoop, key: &Key) {
        let shift = self.modifiers.shift_key();
        let step = if shift { 30.0 } else { 5.0 };
        let control = match key {
            Key::Named(NamedKey::Escape) if self.help => {
                self.help = false;
                self.refresh_ui();
                return;
            }
            Key::Named(NamedKey::Escape) => {
                self.unfocus();
                return;
            }
            Key::Character(c) if c == "?" || c == "/" => {
                self.help = !self.help;
                self.hint_until = None;
                self.refresh_ui();
                return;
            }
            Key::Named(NamedKey::F1) => {
                self.help = !self.help;
                self.hint_until = None;
                self.refresh_ui();
                return;
            }
            Key::Character(c) if c.eq_ignore_ascii_case("q") => {
                el.exit();
                return;
            }
            Key::Character(c) if c.eq_ignore_ascii_case("s") => {
                self.snapshot();
                return;
            }
            Key::Named(NamedKey::Space) => Control::TogglePause,
            Key::Character(c) if c == "k" => Control::TogglePause,
            Key::Named(NamedKey::ArrowLeft) => Control::SeekBy(-step),
            Key::Named(NamedKey::ArrowRight) => Control::SeekBy(step),
            Key::Character(c) if c == "j" => Control::SeekBy(-10.0),
            Key::Character(c) if c == "l" => Control::SeekBy(10.0),
            Key::Named(NamedKey::Home) => Control::SeekTo(0.0),
            Key::Named(NamedKey::ArrowUp | NamedKey::ArrowDown) => {
                let up = *key == Key::Named(NamedKey::ArrowUp);
                self.rescale(if up { SCALE_STEP } else { 1.0 / SCALE_STEP });
                return;
            }
            Key::Character(c) if c.eq_ignore_ascii_case("m") => Control::ToggleMute,
            Key::Character(c) if c.eq_ignore_ascii_case("r") => Control::ToggleLoop,
            Key::Character(c) if c.eq_ignore_ascii_case("b") => Control::MarkLoop,
            Key::Character(c) if c.eq_ignore_ascii_case("o") => Control::OpenLauncher,
            Key::Character(c) if c.eq_ignore_ascii_case("n") => Control::Next,
            Key::Character(c) if c.eq_ignore_ascii_case("p") => Control::Previous,
            Key::Named(NamedKey::MediaTrackNext) => Control::Next,
            Key::Named(NamedKey::MediaTrackPrevious) => Control::Previous,
            Key::Named(NamedKey::MediaPlayPause) => Control::TogglePause,
            Key::Character(c) if c.len() == 1 && c.as_bytes()[0].is_ascii_digit() => {
                Control::SeekTo((c.as_bytes()[0] - b'0') as f64 / 10.0)
            }
            _ => return,
        };
        self.control(control);
    }

    /// Saves the subject as it is on screen: a PNG with transparency, cropped to them.
    fn snapshot(&mut self) {
        let Some(dir) = self.opts.snapshot_dir.clone() else { return };
        let Some(frame) = self.gpu.as_ref().and_then(|g| g.read_frame()) else { return };
        let Some(image) = crop_to_subject(frame) else {
            log::info!("nobody in the picture to save");
            return;
        };
        self.flash_until = Some(Instant::now() + FLASH);
        self.refresh_ui();
        let name = snapshot_name(&self.status.title, self.status.seconds);
        std::thread::spawn(move || match save_png(&dir, &name, &image) {
            Ok(path) => log::info!("saved a screengrab to {}", path.display()),
            Err(e) => log::warn!("couldn't save the screengrab in {}: {e:#}", dir.display()),
        });
    }

    fn control(&mut self, c: Control) {
        let now = Instant::now();
        match c {
            Control::SeekBy(_) | Control::SeekTo(_) => self.seek_until = Some(now + SEEK_LINGER),
            // Show the change straight away; the player's next status confirms it.
            Control::SetVolume(v) => self.preview_volume(v),
            Control::VolumeBy(d) => self.preview_volume(self.status.volume.unwrap_or(0.0) + d),
            Control::ToggleMute => {
                self.status.muted = !self.status.muted;
                self.volume_until = Some(now + SEEK_LINGER);
            }
            Control::ToggleLoop => {
                self.status.looping = !self.status.looping;
                self.seek_until = Some(now + SEEK_LINGER);
            }
            Control::Next | Control::Previous | Control::MarkLoop | Control::SetLoop(..) => {
                self.seek_until = Some(now + SEEK_LINGER)
            }
            Control::TogglePause | Control::Resized(_) | Control::Moved(..) | Control::OpenLauncher => {}
        }
        (self.controls)(c);
        self.refresh_ui();
    }

    /// Makes the overlay `by` times the size, keeping the subject's feet (or the bottom of
    /// the video, with nobody there) where they are.
    fn rescale(&mut self, by: f64) {
        let scale = (self.opts.scale * by).clamp(*SCALE_RANGE.start(), *SCALE_RANGE.end());
        let Some(w) = self.window.clone() else { return };
        let video = (
            (self.info.width as f64 * scale).round().max(1.0) as u32,
            (self.info.height as f64 * scale).round().max(1.0) as u32,
        );
        if scale == self.opts.scale || video.1 < 16 {
            return;
        }
        // The point to keep still, as a fraction of the video.
        let [x0, y0, x1, y1] = video_rect(w.inner_size(), self.pad);
        let (fx, fy) = match self.subject_rect().or(self.last_subject) {
            Some([l, _, r, b]) => (((l + r) * 0.5 - x0) / (x1 - x0).max(1.0), (b - y0) / (y1 - y0).max(1.0)),
            None => (0.5, 1.0),
        };
        let (fx, fy) = (fx.clamp(0.0, 1.0) as f64, fy.clamp(0.0, 1.0) as f64);
        let pad = self.opts.shadow.padding(video.1 as f32);
        let Ok(pos) = w.inner_position() else { return };
        let anchor =
            (pos.x as f64 + x0 as f64 + fx * (x1 - x0) as f64, pos.y as f64 + y0 as f64 + fy * (y1 - y0) as f64);
        let at = PhysicalPosition::new(
            (anchor.0 - pad[0] as f64 - fx * video.0 as f64).round() as i32,
            (anchor.1 - pad[1] as f64 - fy * video.1 as f64).round() as i32,
        );
        // Placement (standing on the taskbar) carries on from here, so this isn't the user
        // moving it.
        self.notice_user_move();
        self.opts.scale = scale;
        self.pad = pad;
        let [l, t, r, b] = pad;
        let _ = w.request_inner_size(PhysicalSize::new(video.0 + l + r, video.1 + t + b));
        w.set_outer_position(at);
        if self.placed_at.is_some() {
            self.placed_at = Some(at);
        }
        self.bar_anchor = None;
        self.last_subject = None;
        self.place_checked = None;
        self.control(Control::Resized(scale));
        w.request_redraw();
    }

    /// Takes frames of `info`'s size from now on: a new window size (at the same scale)
    /// and GPU buffers to match. Placed as the first video was, on the taskbar by the
    /// subject; if the user moved it, with the subject's feet where they were.
    fn switch_video(&mut self, info: StreamInfo) -> anyhow::Result<()> {
        let same = (info.width, info.height) == (self.info.width, self.info.height);
        self.info = info;
        let Some(w) = self.window.clone() else { return Ok(()) };
        if same {
            return Ok(());
        }
        log::debug!("next video is {}x{}", info.width, info.height);
        let video = (
            (info.width as f64 * self.opts.scale).round().max(1.0) as u32,
            (info.height as f64 * self.opts.scale).round().max(1.0) as u32,
        );
        let pad = self.opts.shadow.padding(video.1 as f32);
        self.notice_user_move();
        if self.moved_by_user {
            // The subject's feet stay where they were (the bottom middle of the video
            // without one).
            let [x0, _, x1, y1] = video_rect(w.inner_size(), self.pad);
            let (fx, fy) = match self.subject_rect().or(self.last_subject) {
                Some([l, _, r, b]) => ((l + r) * 0.5, b),
                None => ((x0 + x1) * 0.5, y1),
            };
            if let Ok(pos) = w.inner_position() {
                let at = PhysicalPosition::new(
                    (pos.x as f64 + fx as f64 - pad[0] as f64 - video.0 as f64 * 0.5).round() as i32,
                    (pos.y as f64 + fy as f64 - pad[1] as f64 - video.1 as f64).round() as i32,
                );
                w.set_outer_position(at);
            }
        } else {
            // Placed again by the new video's first frames.
            self.placed = false;
            self.placed_at = None;
        }
        self.pad = pad;
        let [l, t, r, b] = pad;
        let _ = w.request_inner_size(PhysicalSize::new(video.0 + l + r, video.1 + t + b));
        // Its buffers go (and stop being offered to decoders) before new ones are made.
        self.gpu = None;
        self.gpu = Some(gpu::Gpu::new(
            w.clone(),
            info,
            self.opts.opacity,
            self.opts.sharpen,
            self.opts.edges,
            self.opts.shadow,
        )?);
        if let Some(gpu) = &mut self.gpu {
            gpu.set_ready(&self.status.ready);
            gpu.resize(w.inner_size().width, w.inner_size().height);
        }
        self.label = None;
        self.pending = None;
        self.shown = None;
        self.got_frame = false;
        self.started = Instant::now();
        self.bar_anchor = None;
        self.last_subject = None;
        self.feet = None;
        self.nobody_since = None;
        self.place_checked = None;
        self.sinking_since = None;
        self.offscreen_since = None;
        w.request_redraw();
        Ok(())
    }

    /// After the user moves the overlay, says where the subject's feet are now, to stand
    /// it there next time.
    fn report_move(&mut self) {
        self.notice_user_move();
        if !self.moved_by_user || self.opts.position.is_some() {
            return;
        }
        let Some(w) = self.window.clone() else { return };
        let Ok(pos) = w.inner_position() else { return };
        let [x0, _, x1, y1] = video_rect(w.inner_size(), self.pad);
        let (fx, fy) = match self.subject_rect().or(self.last_subject) {
            Some([l, _, r, b]) => ((l + r) * 0.5, b),
            None => ((x0 + x1) * 0.5, y1),
        };
        let feet = (pos.x + fx.round() as i32, pos.y + fy.round() as i32);
        if self.reported_feet != Some(feet) {
            self.reported_feet = Some(feet);
            self.control(Control::Moved(feet.0, feet.1));
        }
    }

    fn preview_volume(&mut self, v: f32) {
        if let Some(volume) = &mut self.status.volume {
            *volume = v.clamp(0.0, 1.0);
            if v > 0.0 {
                self.status.muted = false;
            }
        }
        self.volume_until = Some(Instant::now() + SEEK_LINGER);
    }

    fn mouse_down(&mut self) {
        let Some(w) = self.window.clone() else { return };
        if !self.focused {
            w.focus_window();
            self.set_focus(true);
        }
        let cursor = self.cursor;
        match cursor {
            Some(p) if self.on_cog(p) => self.control(Control::OpenLauncher),
            Some(p) if self.on_loop_icon(p) => self.control(Control::ToggleLoop),
            Some(p) if let Some(end) = self.on_loop_handle(p) => {
                self.drag = Some(end);
                self.preview_loop(p);
            }
            Some(p) if self.on_bar(p) => {
                self.drag = Some(Drag::Seek);
                self.preview_seek(p);
            }
            Some(p) if self.on_volume(p) => {
                self.drag = Some(Drag::Volume);
                self.control(Control::SetVolume(fraction(self.volume_rect(), p) as f32));
            }
            // Nobody to see: bring up the seek bar, to skip to where they are.
            Some(p) if self.on_nobody_sign(p) => {
                self.seek_until = Some(Instant::now() + SIGN_LINGER);
                self.refresh_ui();
            }
            // Double-clicking the subject brings up the seek bar and volume.
            Some(p) if self.double_click(p, w.scale_factor()) => {
                let until = Instant::now() + SIGN_LINGER;
                self.seek_until = Some(until);
                self.volume_until = Some(until);
                self.refresh_ui();
            }
            // Anywhere else that takes clicks: move the window by dragging.
            _ => {
                let _ = w.drag_window();
            }
        }
    }

    /// Whether a click at `p` is the second of a double-click; otherwise it's remembered
    /// as a possible first.
    fn double_click(&mut self, p: PhysicalPosition<f64>, scale: f64) -> bool {
        let now = Instant::now();
        let near = DOUBLE_CLICK_DISTANCE * scale.max(1.0);
        let double = self
            .last_press
            .is_some_and(|(t, q)| now.duration_since(t) <= DOUBLE_CLICK && (p.x - q.x).hypot(p.y - q.y) <= near);
        self.last_press = if double { None } else { Some((now, p)) };
        double
    }

    /// With the mouse over the seek bar or volume, they stay up (once the reason they
    /// came up has passed, for a moment after it leaves).
    fn keep_controls(&mut self, p: PhysicalPosition<f64>) {
        if self.on_bar(p) || self.on_volume(p) {
            let until = Instant::now() + SEEK_LINGER;
            for t in [&mut self.seek_until, &mut self.volume_until] {
                if t.is_some_and(|t| t > Instant::now()) {
                    *t = Some(t.unwrap().max(until));
                }
            }
        }
    }

    /// Move the playhead under the mouse while scrubbing; seek on release.
    fn preview_seek(&mut self, p: PhysicalPosition<f64>) {
        self.status.progress = self.bar_fraction(p) as f32;
        self.refresh_ui();
    }

    /// Which end of the loop (if any) a press at `p` takes hold of: one within a bar's
    /// height or so of it, on the seek bar.
    fn on_loop_handle(&self, p: PhysicalPosition<f64>) -> Option<Drag> {
        let (start, end) = self.status.loop_span?;
        if !self.on_bar(p) {
            return None;
        }
        let [x0, y0, x1, y1] = self.bar_rect();
        let x = |f: f32| x0 + (x1 - x0) * f;
        let reach = (y1 - y0) * 1.5;
        let (ds, de) = ((p.x as f32 - x(start)).abs(), (p.x as f32 - x(end)).abs());
        match (ds <= reach, de <= reach) {
            (true, true) => Some(if ds <= de { Drag::LoopStart } else { Drag::LoopEnd }),
            (true, false) => Some(Drag::LoopStart),
            (false, true) => Some(Drag::LoopEnd),
            _ => None,
        }
    }

    /// Moves the end of the loop being dragged to `p`, to show (it's set when let go). The
    /// ends keep a little apart.
    fn preview_loop(&mut self, p: PhysicalPosition<f64>) {
        let Some((start, end)) = self.status.loop_span else { return };
        let f = self.bar_fraction(p) as f32;
        let gap = 0.002;
        self.status.loop_span = Some(match self.drag {
            Some(Drag::LoopStart) => (f.min(end - gap).max(0.0), end),
            Some(Drag::LoopEnd) => (start, f.max(start + gap).min(1.0)),
            _ => return,
        });
        self.refresh_ui();
    }
}

impl ApplicationHandler<OverlayEvent> for App {
    fn new_events(&mut self, _el: &ActiveEventLoop, cause: StartCause) {
        // Whatever woke the loop: a video's frames can come more often than the poll, and
        // each would put off a poll that waited for its own wake-up.
        let now = Instant::now();
        if now >= self.polled + CURSOR_POLL {
            self.polled = now;
            self.poll_cursor();
        }
        if matches!(cause, StartCause::ResumeTimeReached { .. }) {
            self.refresh_ui(); // the seek bar may be due to go
        }
    }

    fn resumed(&mut self, el: &ActiveEventLoop) {
        if self.window.is_none()
            && let Err(e) = self.create_window(el)
        {
            self.fail(el, e);
        }
    }

    fn about_to_wait(&mut self, el: &ActiveEventLoop) {
        let now = Instant::now();
        let poll = (self.polls_cursor() && cursor::AVAILABLE).then(|| (self.polled + CURSOR_POLL).max(now));
        let hide = [self.seek_until, self.volume_until, self.flash_until, self.hint_until]
            .into_iter()
            .flatten()
            .filter(|t| *t > now);
        // While buffering, also wake when the spinner is due to appear.
        let spin = (self.spinning() || self.buffering_since.is_some()).then(|| now + SPIN_FRAME);
        match poll.into_iter().chain(hide).chain(spin).min() {
            Some(t) => el.set_control_flow(ControlFlow::WaitUntil(t)),
            None => el.set_control_flow(ControlFlow::Wait),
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
            OverlayEvent::Status(status) => {
                if status.ready != self.status.ready
                    && let Some(gpu) = &self.gpu
                {
                    gpu.set_ready(&status.ready);
                }
                let (progress, volume) = (self.status.progress, self.status.volume);
                match (self.status.buffering.is_some(), status.buffering.is_some()) {
                    (false, true) => self.buffering_since = Some(Instant::now()),
                    (_, false) => self.buffering_since = None,
                    _ => {}
                }
                let span = self.status.loop_span;
                self.status = status;
                match self.drag {
                    Some(Drag::Seek) => self.status.progress = progress,
                    Some(Drag::Volume) => self.status.volume = volume,
                    Some(Drag::LoopStart | Drag::LoopEnd) => self.status.loop_span = span,
                    None => {}
                }
                self.refresh_ui();
            }
            OverlayEvent::Hotkey => {
                // Focused means having the keyboard too; if something took it, focus again.
                let on = !(self.focused && self.window.as_ref().is_some_and(|w| w.has_focus()));
                log::debug!("hotkey pressed: {}", if on { "focusing" } else { "unfocusing" });
                if on {
                    self.focus();
                } else {
                    self.unfocus();
                }
                self.poll_cursor();
            }
            OverlayEvent::Finished => el.exit(),
            OverlayEvent::Video(info, done) => {
                if let Err(e) = self.switch_video(info) {
                    self.error = Some(e);
                    el.exit();
                }
                let _ = done.send(());
            }
        }
    }

    fn window_event(&mut self, el: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => el.exit(),
            WindowEvent::Moved(_) => self.report_move(),
            WindowEvent::Focused(on) => {
                log::debug!("window {}", if on { "activated" } else { "deactivated" });
                self.set_focus(on)
            }
            WindowEvent::ModifiersChanged(m) => self.modifiers = m.state(),
            WindowEvent::KeyboardInput {
                event: KeyEvent { logical_key, state: ElementState::Pressed, .. }, ..
            } => {
                if self.focused {
                    self.key(el, &logical_key);
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                self.cursor = Some(position);
                match self.drag {
                    Some(Drag::Seek) => self.preview_seek(position),
                    Some(Drag::LoopStart | Drag::LoopEnd) => self.preview_loop(position),
                    Some(Drag::Volume) => {
                        self.control(Control::SetVolume(fraction(self.volume_rect(), position) as f32))
                    }
                    None => self.keep_controls(position),
                }
            }
            WindowEvent::CursorLeft { .. } if self.drag.is_none() => self.cursor = None,
            WindowEvent::MouseWheel { delta, .. } => {
                let notches = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(p) => (p.y / 40.0) as f32,
                };
                // The volume; with Ctrl, the subject's size (as Up / Down).
                if notches == 0.0 {
                } else if self.modifiers.control_key() {
                    self.rescale(SCALE_STEP.powf(notches as f64));
                } else if self.status.volume.is_some() {
                    self.control(Control::VolumeBy(notches * VOLUME_STEP));
                }
            }
            WindowEvent::MouseInput { state, button: MouseButton::Left, .. } => match state {
                ElementState::Pressed => self.mouse_down(),
                ElementState::Released if self.drag.is_some() => {
                    match self.drag.take() {
                        Some(Drag::Seek) if let Some(p) = self.cursor => {
                            let fraction = self.bar_fraction(p);
                            self.control(Control::SeekTo(fraction));
                        }
                        Some(Drag::LoopStart | Drag::LoopEnd) if let Some((a, b)) = self.status.loop_span => {
                            self.control(Control::SetLoop(a as f64, b as f64));
                        }
                        _ => {}
                    }
                    self.poll_cursor();
                }
                ElementState::Released => {}
            },
            WindowEvent::ScaleFactorChanged { scale_factor, .. } => {
                // Moved to a screen with another DPI: Windows resizes the window to look as
                // big there, and the room for the shadow goes with it.
                let ratio = scale_factor / self.scale_factor.max(0.01);
                self.pad = self.pad.map(|p| (p as f64 * ratio).round() as u32);
                self.scale_factor = scale_factor;
                log::debug!("scale factor now {scale_factor}");
            }
            WindowEvent::Resized(size) => {
                if let Some(gpu) = &mut self.gpu {
                    gpu.resize(size.width, size.height);
                }
                self.refresh_ui();
            }
            WindowEvent::RedrawRequested => {
                if let (Some(gpu), Some(frame)) = (&mut self.gpu, self.pending.take()) {
                    gpu.upload(&frame);
                    if !self.got_frame {
                        self.got_frame = true;
                        self.refresh_ui();
                    }
                    // A frame on the GPU has no pixels here (and holding it would keep its
                    // buffer from the matter): clicks and placement use a copy read back now
                    // and then instead.
                    if frame.gpu.is_none() && frame.yuv.is_none() {
                        self.shown = Some(frame);
                    }
                }
                if let Some(frame) = self.gpu.as_mut().and_then(|g| g.take_readback()) {
                    static FIRST: std::sync::Once = std::sync::Once::new();
                    FIRST.call_once(|| log::debug!("first frame read back from the GPU: {}", describe(&frame)));
                    self.shown = Some(frame);
                }
                if self.shown.is_some() && self.check_subject() {
                    self.refresh_ui();
                }
                let (Some(gpu), Some(window)) = (&mut self.gpu, &self.window) else { return };
                window.pre_present_notify();
                if let Err(e) = gpu.render() {
                    self.fail(el, e);
                }
            }
            _ => {}
        }
    }
}

/// How much of a frame is subject, and its average colour, for checking it in logs.
fn describe(frame: &Frame) -> String {
    let (mut n, mut sum) = (0u64, [0u64; 3]);
    for px in frame.rgba.as_chunks::<4>().0.iter().filter(|p| p[3] > 127) {
        n += 1;
        for c in 0..3 {
            sum[c] += px[c] as u64;
        }
    }
    let mean = sum.map(|v| v / n.max(1));
    format!("{:.1}% opaque, mean colour {mean:?}", 100.0 * n as f64 / frame.pixel_count().max(1) as f64)
}

/// Where `p` falls along a track, 0..1.
/// Where the video is in a window of `size` with `pad` around it for the shadow (x0, y0,
/// x1, y1), in window pixels.
/// What the keys and mouse do, for the ? key: (input, action).
fn help_rows(hotkey: Option<&str>) -> Vec<(String, String)> {
    let unfocus = match hotkey.map(hotkey_name) {
        Some(h) => format!("Esc or {h}"),
        None => "Esc".into(),
    };
    [
        ("Space or K", "Pause / play"),
        ("Left / Right", "Back / forward 5 s (Shift: 30 s)"),
        ("J / L", "Back / forward 10 s"),
        ("0-9, Home", "Jump to 0%-90%, to the start"),
        ("Mouse wheel", "Volume"),
        ("Up / Down, Ctrl + wheel", "Bigger / smaller (remembered)"),
        ("M", "Mute"),
        ("R", "Repeat on / off"),
        ("B", "Loop part (A-B): at its start, again at its end; again to stop"),
        ("Drag a loop's end", "Move it"),
        ("N / P", "Next / previous video"),
        ("S", "Save a screengrab"),
        ("O or ⚙", "Open the launcher (settings, playlist)"),
        ("Drag", "Move (remembered)"),
        ("Double-click", "Show the seek bar and volume"),
        ("?", "Show / hide the controls"),
        (unfocus.as_str(), "Unfocus (or click elsewhere)"),
        ("Q", "Quit"),
    ]
    .into_iter()
    .map(|(k, a)| (k.to_string(), a.to_string()))
    .collect()
}

/// A hotkey as people write it: "ctrl+alt+KeyC" is "Ctrl+Alt+C".
fn hotkey_name(hotkey: &str) -> String {
    hotkey
        .split('+')
        .map(|part| {
            let part = part.trim();
            let part = part.strip_prefix("Key").or_else(|| part.strip_prefix("Digit")).unwrap_or(part);
            let mut c = part.chars();
            match c.next() {
                Some(first) => first.to_uppercase().chain(c).collect(),
                None => String::new(),
            }
        })
        .collect::<Vec<_>>()
        .join("+")
}

fn video_rect(size: PhysicalSize<u32>, [l, t, r, b]: [u32; 4]) -> [f32; 4] {
    let (w, h) = (size.width as f32, size.height as f32);
    let x0 = (l as f32).min(w - 1.0).max(0.0);
    let y0 = (t as f32).min(h - 1.0).max(0.0);
    [x0, y0, (w - r as f32).max(x0 + 1.0), (h - b as f32).max(y0 + 1.0)]
}

fn fraction([x0, _, x1, _]: [f32; 4], p: PhysicalPosition<f64>) -> f64 {
    ((p.x as f32 - x0) / (x1 - x0).max(1.0)).clamp(0.0, 1.0) as f64
}

/// Whether `p` is on a track or close to it: a generous target, so it's easy to hit.
fn near([x0, y0, x1, y1]: [f32; 4], p: PhysicalPosition<f64>) -> bool {
    let slack = (y1 - y0) * 2.0;
    let (x, y) = (p.x as f32, p.y as f32);
    x >= x0 - slack && x <= x1 + slack && y >= y0 - slack && y <= y1 + slack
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_hotkeys_and_lists_them() {
        assert_eq!(hotkey_name("ctrl+alt+KeyC"), "Ctrl+Alt+C");
        assert_eq!(hotkey_name("shift+Digit5"), "Shift+5");
        let rows = help_rows(Some("ctrl+alt+KeyC"));
        assert!(rows.iter().any(|(k, a)| k.contains("Ctrl+Alt+C") && a.starts_with("Unfocus")));
        assert!(rows.iter().any(|(k, _)| k == "?"));
    }

    #[test]
    fn parses_which_screen() {
        assert_eq!("Main".parse::<OnScreen>(), Ok(OnScreen::Main));
        assert_eq!(" mouse".parse::<OnScreen>(), Ok(OnScreen::Mouse));
        assert_eq!("2".parse::<OnScreen>(), Ok(OnScreen::Number(2)));
        assert!("0".parse::<OnScreen>().is_err() && "left".parse::<OnScreen>().is_err());
        for s in [OnScreen::Main, OnScreen::Mouse, OnScreen::Number(3)] {
            assert_eq!(s.to_string().parse::<OnScreen>(), Ok(s));
        }
    }

    #[test]
    fn parses_where_to_stand() {
        assert_eq!("start".parse(), Ok(Stand::Start));
        assert_eq!("Left".parse(), Ok(Stand::Left));
        assert_eq!("centre".parse(), Ok(Stand::At(0.5)));
        assert_eq!("25%".parse(), Ok(Stand::At(0.25)));
        assert_eq!("75".parse(), Ok(Stand::At(0.75)));
        assert!("150%".parse::<Stand>().is_err());
        assert!("up".parse::<Stand>().is_err());
    }
}

/// The subject's part of `frame` (with a few pixels round it, for soft edges), with the
/// see-through parts black: their colour is the background's, which viewers that ignore
/// alpha would show. `None` if there's nobody.
fn crop_to_subject(frame: Frame) -> Option<Frame> {
    let b = desktop::subject_bounds(&frame.rgba, frame.width, frame.height, 8)?;
    const PAD: u32 = 4;
    let (left, top) = (b.left.saturating_sub(PAD), b.top.saturating_sub(PAD));
    let (right, bottom) = ((b.right + PAD).min(frame.width), (b.bottom + PAD).min(frame.height));
    let mut out = Frame::new(right - left, bottom - top, frame.pts);
    let row = out.width as usize * 4;
    for (y, dst) in out.rgba.chunks_exact_mut(row).enumerate() {
        let start = ((top as usize + y) * frame.width as usize + left as usize) * 4;
        dst.copy_from_slice(&frame.rgba[start..start + row]);
    }
    for px in out.rgba.as_chunks_mut::<4>().0 {
        if px[3] < 4 {
            *px = [0; 4];
        }
    }
    Some(out)
}

/// "Video 1m02.500s", from where in the video it is.
fn snapshot_name(title: &str, seconds: f64) -> String {
    let title = if title.is_empty() { "Cameo" } else { title };
    let minutes = (seconds / 60.0).floor();
    format!("{title} {minutes:.0}m{:06.3}s", seconds - minutes * 60.0)
}

/// Writes `image` as `dir/name.png`, or `name (2).png` and so on if that's taken.
fn save_png(dir: &Path, name: &str, image: &Frame) -> anyhow::Result<PathBuf> {
    use anyhow::Context;
    std::fs::create_dir_all(dir).context("making the folder")?;
    let path = (1..)
        .map(|n| dir.join(if n == 1 { format!("{name}.png") } else { format!("{name} ({n}).png") }))
        .find(|p| !p.exists())
        .expect("a free name");
    let file = std::io::BufWriter::new(std::fs::File::create(&path).context("creating the file")?);
    let mut encoder = png::Encoder::new(file, image.width, image.height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.write_header()?.write_image_data(&image.rgba)?;
    Ok(path)
}

#[cfg(test)]
mod snapshot_tests {
    use super::*;

    #[test]
    fn crops_to_the_subject_and_names_by_time() {
        let mut frame = Frame::new(40, 30, Duration::ZERO);
        for y in 10..20 {
            for x in 15..25 {
                let i = (y * 40 + x) * 4;
                frame.rgba[i..i + 4].copy_from_slice(&[200, 100, 50, 255]);
            }
        }
        frame.rgba[3] = 2; // faint noise, cleared
        frame.rgba[0] = 99;
        let out = crop_to_subject(frame).unwrap();
        assert_eq!((out.width, out.height), (18, 18));
        assert_eq!(&out.rgba[..4], &[0, 0, 0, 0]);
        assert!(crop_to_subject(Frame::new(8, 8, Duration::ZERO)).is_none());
        assert_eq!(snapshot_name("Tai Chi", 62.5), "Tai Chi 1m02.500s");
        assert_eq!(snapshot_name("", 3.0), "Cameo 0m03.000s");
    }
}
