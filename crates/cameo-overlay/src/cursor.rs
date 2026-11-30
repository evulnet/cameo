//! The mouse position anywhere on screen, so the overlay can decide whether to take
//! clicks while they're passing through it (and it gets no mouse events).

/// In the same coordinate space as winit's `inner_position` for a window with this
/// scale factor. `None` where this isn't available (Linux for now).
pub fn global_position(scale_factor: f64) -> Option<(f64, f64)> {
    imp::global_position(scale_factor)
}

/// Whether [`global_position`] works on this platform.
pub const AVAILABLE: bool = cfg!(any(target_os = "windows", target_os = "macos"));

#[cfg(target_os = "windows")]
mod imp {
    #[repr(C)]
    struct Point {
        x: i32,
        y: i32,
    }

    #[link(name = "user32")]
    unsafe extern "system" {
        fn GetCursorPos(point: *mut Point) -> i32;
    }

    pub fn global_position(_scale_factor: f64) -> Option<(f64, f64)> {
        let mut p = Point { x: 0, y: 0 };
        // SAFETY: GetCursorPos writes one POINT. winit makes the process per-monitor DPI
        // aware, so this is in physical pixels like the window position.
        (unsafe { GetCursorPos(&mut p) } != 0).then_some((p.x as f64, p.y as f64))
    }
}

#[cfg(target_os = "macos")]
mod imp {
    use std::ffi::c_void;

    #[repr(C)]
    struct CgPoint {
        x: f64,
        y: f64,
    }

    #[link(name = "CoreGraphics", kind = "framework")]
    unsafe extern "C" {
        fn CGEventCreate(source: *const c_void) -> *mut c_void;
        fn CGEventGetLocation(event: *mut c_void) -> CgPoint;
    }

    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        fn CFRelease(cf: *const c_void);
    }

    pub fn global_position(scale_factor: f64) -> Option<(f64, f64)> {
        // SAFETY: CGEventCreate(NULL) makes an event holding the current mouse state; it's
        // released right after reading the location.
        let p = unsafe {
            let event = CGEventCreate(std::ptr::null());
            if event.is_null() {
                return None;
            }
            let p = CGEventGetLocation(event);
            CFRelease(event);
            p
        };
        // Points from the top-left of the main display. winit reports window positions
        // as points times the window's scale factor.
        Some((p.x * scale_factor, p.y * scale_factor))
    }
}

#[cfg(not(any(target_os = "windows", target_os = "macos")))]
mod imp {
    pub fn global_position(_scale_factor: f64) -> Option<(f64, f64)> {
        None
    }
}
