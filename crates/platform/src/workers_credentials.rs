//! Read only the dedicated HopeCUT Workers AI entry from Windows Credential Manager.
pub fn workers_credentials() -> Result<(String, String), String> {
    use windows_sys::Win32::Security::Credentials::{CredFree, CredReadW, CRED_TYPE_GENERIC};
    let name = windows_sys::w!("WebYT.HopeCUT.WorkersAI");
    let mut raw = std::ptr::null_mut();
    // SAFETY: CredReadW returns a single allocation valid until CredFree.
    // Copy the username and length-delimited UTF-16 blob before releasing it.
    unsafe {
        if CredReadW(name, CRED_TYPE_GENERIC, 0, &mut raw) == 0 || raw.is_null() {
            return Err("Add WebYT.HopeCUT.WorkersAI in Windows Credential Manager.".into());
        }
        let c = &*raw;
        let pair = if c.UserName.is_null() || c.CredentialBlob.is_null() || c.CredentialBlobSize % 2 != 0 {
            None
        } else {
            let mut len = 0;
            while len < 33 && *c.UserName.add(len) != 0 {
                len += 1;
            }
            let id = String::from_utf16_lossy(std::slice::from_raw_parts(c.UserName, len));
            let bytes = std::slice::from_raw_parts(c.CredentialBlob, c.CredentialBlobSize as usize);
            let units: Vec<_> = bytes.chunks_exact(2).map(|p| u16::from_le_bytes([p[0], p[1]])).collect();
            String::from_utf16(&units).ok().map(|token| (id, token))
        };
        CredFree(raw.cast());
        pair.ok_or_else(|| "Invalid Workers AI credential".into())
    }
}
