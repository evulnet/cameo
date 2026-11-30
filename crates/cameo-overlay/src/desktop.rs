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

/// `None` where the taskbar can't be found; the caller falls back to the monitor's bottom.
pub fn spot() -> Option<Spot> {
    imp::spot()
}

/// A top-level window, for handing keyboard focus back to the app that had it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WindowRef(isize);

impl WindowRef {
    pub fn of(window: &winit::window::Window) -> Option<Self> {
        use winit::raw_window_handle::{HasWindowHandle, RawWindowHandle};
        match window.window_handle().ok()?.as_raw() {
            RawWindowHandle::Win32(h) => Some(Self(h.hwnd.get())),
            _ => None,
        }
    }

    /// The window with keyboard focus, where that can be found (Windows).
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

    #[link(name = "user32")]
    unsafe extern "system" {
        fn SystemParametersInfoW(action: u32, param: u32, out: *mut c_void, ini: u32) -> i32;
        fn GetForegroundWindow() -> isize;
        fn SetForegroundWindow(window: isize) -> i32;
        fn IsWindow(window: isize) -> i32;
        fn IsWindowVisible(window: isize) -> i32;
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

    pub fn foreground() -> Option<isize> {
        None
    }

    pub fn activate(_window: isize) -> bool {
        false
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
