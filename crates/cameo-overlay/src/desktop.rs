//! Where on the desktop the subject should stand by default: on top of the taskbar,
//! over the Start button.

/// In physical pixels, like winit's window positions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Spot {
    /// The y the subject's feet go on: the top of the taskbar.
    pub floor: i32,
    /// The x to centre the subject on.
    pub x: i32,
    /// The subject should stay within these x bounds.
    pub left: i32,
    pub right: i32,
}

/// How much of a screen's top is taken (by macOS's menu bar), in points; 0 elsewhere.
pub fn top_inset() -> f64 {
    #[cfg(target_os = "macos")]
    if let Some(mtm) = objc2::MainThreadMarker::new()
        && let Some(screen) = objc2_app_kit::NSScreen::mainScreen(mtm)
    {
        let (frame, visible) = (screen.frame(), screen.visibleFrame());
        return (frame.origin.y + frame.size.height - (visible.origin.y + visible.size.height)).max(0.0);
    }
    0.0
}

/// `None` where the taskbar can't be found; the caller falls back to the monitor's bottom.
pub fn spot() -> Option<Spot> {
    imp::spot()
}

/// A screen (monitor), in physical pixels on the whole desktop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Screen {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
    pub primary: bool,
}

/// The screens, in the order they're numbered (see [`number_screens`]), in physical pixels
/// once winit has made the process DPI aware (it does on creating its event loop). Empty where they
/// can't be listed without a window (other than on Windows).
pub fn screens() -> Vec<Screen> {
    let mut all = imp::screens();
    number_screens(&mut all, |s| (s.x, s.y));
    all
}

/// Screens are numbered left to right (then top to bottom), from 1.
pub fn number_screens<T>(screens: &mut [T], position: impl Fn(&T) -> (i32, i32)) {
    screens.sort_by_key(|s| position(s));
}

/// Where to stand on the screen at `x, y` sized `width` x `height`: on its taskbar.
/// `None` where the taskbar can't be found.
pub fn spot_on(x: i32, y: i32, width: u32, height: u32) -> Option<Spot> {
    imp::spot_on([x, y, x + width as i32, y + height as i32])
}

/// Where to stand on a screen (`monitor`: left, top, right, bottom) from the part of it
/// that isn't taskbar (`work`); `centred` if Start is in the middle of the taskbar
/// (Windows 11's default). Where there's no taskbar (or it hides), the middle of the
/// bottom.
#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
fn spot_in(monitor: [i32; 4], work: [i32; 4], centred: bool) -> Spot {
    let ([ml, _, mr, mb], [wl, _, wr, wb]) = (monitor, work);
    let x = if wb < mb {
        // Start is the taskbar's first, square button.
        let button = mb - wb;
        if centred { (ml + mr) / 2 - button * 2 } else { ml + button / 2 }
    } else if wl > ml {
        // A vertical taskbar has Start at its top; stand at the bottom on that side.
        wl
    } else if wr < mr {
        wr
    } else {
        (wl + wr) / 2
    };
    Spot { floor: wb, x, left: wl, right: wr }
}

/// A top-level window, for handing keyboard focus back to the app that had it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WindowRef(isize);

impl WindowRef {
    pub fn of(window: &winit::window::Window) -> Option<Self> {
        use winit::raw_window_handle::{HasWindowHandle, RawWindowHandle};
        match window.window_handle().ok()?.as_raw() {
            RawWindowHandle::Win32(h) => Some(Self(h.hwnd.get())),
            // On macOS, focus goes app to app: ours is our process.
            RawWindowHandle::AppKit(_) => Some(Self(std::process::id() as isize)),
            _ => None,
        }
    }

    /// The window with keyboard focus, where that can be found (Windows; on macOS, the
    /// frontmost app).
    pub fn foreground() -> Option<Self> {
        imp::foreground().map(Self)
    }

    /// Gives this window keyboard focus. `false` if that wasn't possible.
    pub fn activate(self) -> bool {
        imp::activate(self.0)
    }
}

/// Where the subject stands within a frame: its bounding box, in frame pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bounds {
    pub left: u32,
    pub top: u32,
    pub right: u32,
    pub bottom: u32,
    /// How many pixels inside count.
    pub area: u32,
    /// Left and right of the subject's lowest rows (their feet, mostly).
    pub feet: [u32; 2],
}

/// The box around pixels with alpha of at least `min_alpha`. Rows and columns with only
/// a few such pixels (specks of noise in the matte) don't count. `None` if there's no subject.
pub fn subject_bounds(rgba: &[u8], width: u32, height: u32, min_alpha: u8) -> Option<Bounds> {
    let (w, h) = (width as usize, height as usize);
    if w == 0 || h == 0 || rgba.len() < w * h * 4 {
        return None;
    }
    let mut rows = vec![0u32; h];
    let mut cols = vec![0u32; w];
    for (y, row) in rgba[..w * h * 4].chunks_exact(w * 4).enumerate() {
        for (x, px) in row.as_chunks::<4>().0.iter().enumerate() {
            if px[3] >= min_alpha {
                rows[y] += 1;
                cols[x] += 1;
            }
        }
    }
    let min_row = (w as u32 / 500).max(2);
    let min_col = (h as u32 / 500).max(2);
    let top = rows.iter().position(|n| *n >= min_row)?;
    let bottom = rows.iter().rposition(|n| *n >= min_row)?;
    let left = cols.iter().position(|n| *n >= min_col)?;
    let right = cols.iter().rposition(|n| *n >= min_col)?;
    let area = rows[top..=bottom].iter().sum();
    let low = bottom - ((bottom - top) / 25).max(1).min(bottom - top);
    let mut feet = [right, left];
    for row in rgba[low * w * 4..(bottom + 1) * w * 4].chunks_exact(w * 4) {
        let px = &row.as_chunks::<4>().0[left..=right];
        let inside = |p: &[u8; 4]| p[3] >= min_alpha;
        if let (Some(l), Some(r)) = (px.iter().position(inside), px.iter().rposition(inside)) {
            feet = [feet[0].min(left + l), feet[1].max(left + r + 1)];
        }
    }
    if feet[0] >= feet[1] {
        feet = [left, right + 1];
    }
    Some(Bounds {
        left: left as u32,
        top: top as u32,
        right: right as u32 + 1,
        bottom: bottom as u32 + 1,
        area,
        feet: [feet[0] as u32, feet[1] as u32],
    })
}

#[cfg(target_os = "windows")]
mod imp {
    use std::ffi::c_void;

    use super::Spot;

    #[repr(C)]
    #[derive(Default, Clone, Copy)]
    struct Rect {
        left: i32,
        top: i32,
        right: i32,
        bottom: i32,
    }

    #[repr(C)]
    struct AppBarData {
        size: u32,
        window: *mut c_void,
        callback_message: u32,
        edge: u32,
        rect: Rect,
        param: isize,
    }

    const SPI_GETWORKAREA: u32 = 0x30;
    const ABM_GETTASKBARPOS: u32 = 5;
    const ABE_LEFT: u32 = 0;
    const ABE_RIGHT: u32 = 2;
    const ABE_BOTTOM: u32 = 3;
    const RRF_RT_REG_DWORD: u32 = 0x10;
    const RRF_RT_REG_SZ: u32 = 0x2;
    // The predefined keys are (HKEY)(LONG)0x8000000n, sign-extended.
    const HKEY_CURRENT_USER: isize = 0x8000_0001_u32 as i32 as isize;
    const HKEY_LOCAL_MACHINE: isize = 0x8000_0002_u32 as i32 as isize;

    #[repr(C)]
    #[derive(Default)]
    struct MonitorInfo {
        size: u32,
        monitor: Rect,
        work: Rect,
        flags: u32,
    }

    #[repr(C)]
    struct Point {
        x: i32,
        y: i32,
    }

    const MONITORINFOF_PRIMARY: u32 = 1;
    const MONITOR_DEFAULTTONULL: u32 = 0;

    type MonitorEnum = unsafe extern "system" fn(isize, isize, *mut Rect, isize) -> i32;

    #[link(name = "user32")]
    unsafe extern "system" {
        fn EnumDisplayMonitors(dc: isize, clip: *const Rect, callback: MonitorEnum, data: isize) -> i32;
        fn GetMonitorInfoW(monitor: isize, info: *mut MonitorInfo) -> i32;
        fn MonitorFromPoint(point: Point, flags: u32) -> isize;
        fn SystemParametersInfoW(action: u32, param: u32, out: *mut c_void, ini: u32) -> i32;
        fn GetForegroundWindow() -> isize;
        fn SetForegroundWindow(window: isize) -> i32;
        fn IsWindow(window: isize) -> i32;
        fn IsWindowVisible(window: isize) -> i32;
    }

    fn monitor_info(monitor: isize) -> Option<MonitorInfo> {
        let mut info = MonitorInfo { size: std::mem::size_of::<MonitorInfo>() as u32, ..Default::default() };
        // SAFETY: fills in `info`, whose size field is set. In physical pixels, as winit
        // makes the process per-monitor DPI aware.
        (unsafe { GetMonitorInfoW(monitor, &mut info) } != 0).then_some(info)
    }

    pub fn screens() -> Vec<super::Screen> {
        unsafe extern "system" fn each(monitor: isize, _dc: isize, _rect: *mut Rect, data: isize) -> i32 {
            // SAFETY: `data` is the Vec below, for the length of the call.
            let found = unsafe { &mut *(data as *mut Vec<isize>) };
            found.push(monitor);
            1
        }
        let mut found: Vec<isize> = Vec::new();
        // SAFETY: the callback only pushes onto `found`, which outlives the call.
        unsafe { EnumDisplayMonitors(0, std::ptr::null(), each, (&mut found as *mut Vec<isize>) as isize) };
        found
            .into_iter()
            .filter_map(monitor_info)
            .map(|i| super::Screen {
                x: i.monitor.left,
                y: i.monitor.top,
                width: (i.monitor.right - i.monitor.left).max(0) as u32,
                height: (i.monitor.bottom - i.monitor.top).max(0) as u32,
                primary: i.flags & MONITORINFOF_PRIMARY != 0,
            })
            .collect()
    }

    pub fn spot_on([l, t, r, b]: [i32; 4]) -> Option<Spot> {
        // SAFETY: no pointers; 0 if no monitor is there.
        let monitor = unsafe { MonitorFromPoint(Point { x: (l + r) / 2, y: (t + b) / 2 }, MONITOR_DEFAULTTONULL) };
        let info = (monitor != 0).then(|| monitor_info(monitor)).flatten()?;
        if info.flags & MONITORINFOF_PRIMARY != 0 {
            return spot();
        }
        let rect = |r: Rect| [r.left, r.top, r.right, r.bottom];
        let centred = is_windows_11() && taskbar_left_aligned() != Some(true);
        Some(super::spot_in(rect(info.monitor), rect(info.work), centred))
    }

    pub fn foreground() -> Option<isize> {
        // SAFETY: no arguments; returns 0 when no window has focus.
        Some(unsafe { GetForegroundWindow() }).filter(|h| *h != 0)
    }

    pub fn activate(window: isize) -> bool {
        // SAFETY: checks the handle still names a visible window before using it. Windows
        // only lets a process take focus in response to input (such as the hotkey).
        unsafe { IsWindow(window) != 0 && IsWindowVisible(window) != 0 && SetForegroundWindow(window) != 0 }
    }

    #[link(name = "shell32")]
    unsafe extern "system" {
        fn SHAppBarMessage(message: u32, data: *mut AppBarData) -> usize;
    }

    #[link(name = "advapi32")]
    unsafe extern "system" {
        fn RegGetValueW(
            key: isize,
            subkey: *const u16,
            value: *const u16,
            flags: u32,
            kind: *mut u32,
            data: *mut c_void,
            len: *mut u32,
        ) -> i32;
    }

    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain([0]).collect()
    }

    /// Windows 11's "Taskbar alignment" setting: `Some(true)` for left.
    fn taskbar_left_aligned() -> Option<bool> {
        let key = wide(r"Software\Microsoft\Windows\CurrentVersion\Explorer\Advanced");
        let name = wide("TaskbarAl");
        let mut value = 0u32;
        let mut len = 4u32;
        // SAFETY: reads one DWORD into `value`.
        let status = unsafe {
            RegGetValueW(
                HKEY_CURRENT_USER,
                key.as_ptr(),
                name.as_ptr(),
                RRF_RT_REG_DWORD,
                std::ptr::null_mut(),
                (&mut value as *mut u32).cast(),
                &mut len,
            )
        };
        (status == 0).then_some(value == 0)
    }

    fn is_windows_11() -> bool {
        // Build numbers from 22000 are Windows 11 (which still calls itself 10.0).
        let key = wide(r"Software\Microsoft\Windows NT\CurrentVersion");
        let name = wide("CurrentBuildNumber");
        let mut buf = [0u16; 16];
        let mut len = std::mem::size_of_val(&buf) as u32;
        // SAFETY: reads a string of at most `len` bytes into `buf`.
        let status = unsafe {
            RegGetValueW(
                HKEY_LOCAL_MACHINE,
                key.as_ptr(),
                name.as_ptr(),
                RRF_RT_REG_SZ,
                std::ptr::null_mut(),
                buf.as_mut_ptr().cast(),
                &mut len,
            )
        };
        status == 0 && String::from_utf16_lossy(&buf).trim_end_matches('\0').parse::<u32>().is_ok_and(|b| b >= 22000)
    }

    pub fn spot() -> Option<Spot> {
        let mut work = Rect::default();
        // SAFETY: writes one RECT. winit makes the process per-monitor DPI aware, so it's
        // in physical pixels.
        if unsafe { SystemParametersInfoW(SPI_GETWORKAREA, 0, (&mut work as *mut Rect).cast(), 0) } == 0 {
            return None;
        }
        let mut bar = AppBarData {
            size: std::mem::size_of::<AppBarData>() as u32,
            window: std::ptr::null_mut(),
            callback_message: 0,
            edge: 0,
            rect: Rect::default(),
            param: 0,
        };
        // SAFETY: fills in `bar`, whose size field is set.
        let found = unsafe { SHAppBarMessage(ABM_GETTASKBARPOS, &mut bar) } != 0;
        let mut spot = Spot { floor: work.bottom, x: work.left, left: work.left, right: work.right };
        if !found {
            return Some(spot);
        }
        let r = bar.rect;
        match bar.edge {
            ABE_BOTTOM => {
                spot.floor = r.top;
                // Start is the taskbar's first, square button: on the left, unless Windows
                // 11 centres the buttons (its default), when it's just left of the middle.
                let centred = is_windows_11() && taskbar_left_aligned() != Some(true);
                let button = r.bottom - r.top;
                spot.x = if centred { (r.left + r.right) / 2 - button * 2 } else { r.left + button / 2 };
            }
            // A vertical taskbar has Start at its top; stand at the bottom on that side.
            ABE_LEFT => spot.x = work.left,
            ABE_RIGHT => spot.x = work.right,
            _ => {}
        }
        Some(spot)
    }
}

#[cfg(not(target_os = "windows"))]
mod imp {
    pub fn spot() -> Option<super::Spot> {
        None
    }

    pub fn spot_on(_rect: [i32; 4]) -> Option<super::Spot> {
        None
    }

    pub fn screens() -> Vec<super::Screen> {
        Vec::new()
    }

    #[cfg(not(target_os = "macos"))]
    pub fn foreground() -> Option<isize> {
        None
    }

    #[cfg(not(target_os = "macos"))]
    pub fn activate(_window: isize) -> bool {
        false
    }

    /// The frontmost app's process.
    #[cfg(target_os = "macos")]
    pub fn foreground() -> Option<isize> {
        use objc2_app_kit::NSWorkspace;
        let app = NSWorkspace::sharedWorkspace().frontmostApplication()?;
        Some(app.processIdentifier() as isize).filter(|&pid| pid > 0)
    }

    /// Brings the app with this process to the front, if it's still running.
    #[cfg(target_os = "macos")]
    pub fn activate(pid: isize) -> bool {
        use objc2_app_kit::{NSApplicationActivationOptions, NSRunningApplication};
        let Some(app) = NSRunningApplication::runningApplicationWithProcessIdentifier(pid as i32) else {
            return false;
        };
        app.activateWithOptions(NSApplicationActivationOptions::empty())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_the_subject_and_ignores_specks() {
        let (w, h) = (100u32, 80u32);
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        let mut set = |x: u32, y: u32| rgba[((y * w + x) * 4 + 3) as usize] = 255;
        for y in 10..70 {
            for x in 30..50 {
                set(x, y);
            }
        }
        set(95, 2); // a lone speck
        let b = subject_bounds(&rgba, w, h, 96).unwrap();
        assert_eq!(b, Bounds { left: 30, top: 10, right: 50, bottom: 70, area: 20 * 60, feet: [30, 50] });
        assert_eq!(subject_bounds(&vec![0; (w * h * 4) as usize], w, h, 96), None);
    }

    #[test]
    fn stands_on_any_screens_taskbar() {
        // A second screen to the right, 2560 x 1440, with a 48 px taskbar along the bottom.
        let monitor = [3840, 0, 6400, 1440];
        let bottom = spot_in(monitor, [3840, 0, 6400, 1392], false);
        assert_eq!(bottom, Spot { floor: 1392, x: 3840 + 24, left: 3840, right: 6400 });
        // Start in the middle, two buttons left of it.
        assert_eq!(spot_in(monitor, [3840, 0, 6400, 1392], true).x, 5120 - 96);
        // On the left: stand by it, at the bottom.
        assert_eq!(
            spot_in(monitor, [3900, 0, 6400, 1440], false),
            Spot { floor: 1440, x: 3900, left: 3900, right: 6400 }
        );
        // None: the middle of the bottom.
        assert_eq!(spot_in(monitor, monitor, true), Spot { floor: 1440, x: 5120, left: 3840, right: 6400 });
    }

    /// Needs a desktop: `cargo test -p cameo-overlay lists_screens -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn lists_screens() {
        let all = screens();
        eprintln!("{all:?}");
        assert_eq!(all.iter().filter(|s| s.primary).count(), 1);
        let main = all.iter().find(|s| s.primary).unwrap();
        assert_eq!(spot_on(main.x, main.y, main.width, main.height), spot());
    }

    #[test]
    fn numbers_screens_left_to_right() {
        let mut xy = vec![(1920, 0), (-1280, 200), (0, 0), (0, -1080)];
        number_screens(&mut xy, |p| *p);
        assert_eq!(xy, [(-1280, 200), (0, -1080), (0, 0), (1920, 0)]);
    }

    #[test]
    fn finds_the_feet() {
        // Arms out wide at the top, legs narrower at the bottom.
        let (w, h) = (100u32, 100u32);
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            let (l, r) = if y < 40 { (10, 90) } else { (40, 60) };
            for x in l..r {
                rgba[((y * w + x) * 4 + 3) as usize] = 255;
            }
        }
        let b = subject_bounds(&rgba, w, h, 96).unwrap();
        assert_eq!((b.left, b.right, b.feet), (10, 90, [40, 60]));
    }
}
