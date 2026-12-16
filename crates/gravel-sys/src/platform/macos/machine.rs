//! Whether this Mac can run Gravel: Apple Silicon only (owner, 2026-12-16).

use std::ffi::CString;

/// `sysctl.proc_translated`: 1 when this process is x86-64 code running under Rosetta, 0 or absent otherwise.
fn translated() -> bool {
    let Ok(name) = CString::new("sysctl.proc_translated") else {
        return false;
    };
    let mut value: libc::c_int = 0;
    let mut size = size_of::<libc::c_int>();
    // SAFETY: the name is NUL-terminated, and the output pointer and size describe `value`.
    let status = unsafe {
        libc::sysctlbyname(
            name.as_ptr(),
            (&raw mut value).cast(),
            &raw mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    status == 0 && value == 1
}

/// Why Gravel cannot run on this Mac, or `None` if it can: it needs Apple Silicon and the arm64 build.
pub(crate) fn refusal() -> Option<String> {
    if cfg!(target_arch = "aarch64") {
        return None;
    }

    Some(if translated() {
        "this is the x86-64 build of Gravel running under Rosetta; Gravel on macOS needs the arm64 build".to_owned()
    } else {
        "Gravel on macOS needs Apple Silicon (arm64, M1 or later); this is an Intel Mac".to_owned()
    })
}
