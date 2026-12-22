//! Taking focus when the user launches Mend (Linux, X11 / XWayland).
//!
//! Window managers with focus-stealing prevention (KWin especially) only focus a new
//! window if it presents the startup token its launcher passed in `DESKTOP_STARTUP_ID`
//! / `XDG_ACTIVATION_TOKEN`. winit can do that, but eframe doesn't pass the token to
//! it, so the window was raised without focus. This does the same after creation:
//! set `_NET_STARTUP_ID`, announce the end of the startup sequence, and ask for
//! activation. Only done when a launcher gave us a token, i.e. the user started Mend;
//! launched from a script or in the background it doesn't grab focus.
//!
//! On a Wayland session KWin (6.6+, "X11<->Wayland activation interoperability") lets an
//! XWayland window take focus when the app's startup "remove" message carries the
//! launcher's Wayland token (`XDG_ACTIVATION_TOKEN`), checked against our pid. On X11 the
//! token is the startup id in `DESKTOP_STARTUP_ID`. A launcher may set both, so both are
//! announced.

use anyhow::{Context, Result};
use raw_window_handle::{HasWindowHandle, RawWindowHandle};
use x11rb::connection::Connection;
use x11rb::protocol::xproto::{self, ClientMessageEvent, ConnectionExt, EventMask, PropMode};
use x11rb::wrapper::ConnectionExt as _;

/// Startup tokens from the launcher.
#[derive(Clone, Debug, Default)]
pub struct LaunchTokens {
    /// X11 startup id (`DESKTOP_STARTUP_ID`).
    pub x11: Option<String>,
    /// Wayland activation token (`XDG_ACTIVATION_TOKEN`).
    pub wayland: Option<String>,
}

/// The launcher's startup tokens, removed from the environment so child processes
/// (e.g. the file dialog) don't reuse them. `None` if there are none.
pub fn take_launch_token() -> Option<LaunchTokens> {
    let get = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
    let t = LaunchTokens { x11: get("DESKTOP_STARTUP_ID"), wayland: get("XDG_ACTIVATION_TOKEN") };
    // SAFETY: called at startup before any other threads exist.
    unsafe {
        std::env::remove_var("DESKTOP_STARTUP_ID");
        std::env::remove_var("XDG_ACTIVATION_TOKEN");
    }
    log::info!("launch tokens: {t:?}");
    (t.x11.is_some() || t.wayland.is_some()).then_some(t)
}

/// Our own X connection, kept open from `announce` until `activate` so the window
/// manager associates the startup-notification messages with this process.
pub struct Announcement {
    conn: x11rb::rust_connection::RustConnection,
    root: u32,
    tokens: LaunchTokens,
    launched: std::time::Instant,
}

impl Announcement {
    /// Whether the launch is recent enough that taking focus is still what the user expects.
    pub fn is_recent(&self) -> bool {
        self.launched.elapsed() < std::time::Duration::from_secs(5)
    }
}

/// Sends the startup notification "remove" message for the launcher's tokens *before*
/// our window exists, as a window toolkit would when creating its first window. KWin
/// decides about focus when the window is mapped, so doing this afterwards is too late.
pub fn announce(tokens: LaunchTokens) -> Result<Announcement> {
    let (conn, screen) = x11rb::connect(None).context("connecting to X")?;
    let root = conn.setup().roots[screen].root;
    // Messages need a source window: a tiny unmapped input-only window of ours.
    let src = conn.generate_id()?;
    conn.create_window(0, src, root, -1, -1, 1, 1, 0, xproto::WindowClass::INPUT_ONLY, 0, &xproto::CreateWindowAux::new())?;
    let (begin, more) = (atom(&conn, "_NET_STARTUP_INFO_BEGIN")?, atom(&conn, "_NET_STARTUP_INFO")?);
    let mut ids: Vec<&String> = tokens.wayland.iter().chain(tokens.x11.iter()).collect();
    ids.dedup();
    for id in ids {
        let mut msg = format!("remove: ID={}", quote(id)).into_bytes();
        msg.push(0);
        for (i, chunk) in msg.chunks(20).enumerate() {
            let mut data = [0u8; 20];
            data[..chunk.len()].copy_from_slice(chunk);
            let ev = ClientMessageEvent::new(8, src, if i == 0 { begin } else { more }, data);
            conn.send_event(false, root, EventMask::PROPERTY_CHANGE, ev)?;
        }
    }
    conn.flush()?;
    log::info!("announced startup completion for launch tokens");
    Ok(Announcement { conn, root, tokens, launched: std::time::Instant::now() })
}

fn x11_window(window: &impl HasWindowHandle) -> Result<Option<u32>> {
    Ok(match window.window_handle().context("window handle")?.as_raw() {
        RawWindowHandle::Xlib(h) => Some(h.window as u32),
        RawWindowHandle::Xcb(h) => Some(h.window.get()),
        _ => None,
    })
}

/// Puts the startup id on our window. Call while the window is still unmapped (eframe
/// shows it after the first frame): the window manager reads it when the window maps.
pub fn mark(window: &impl HasWindowHandle, a: &Announcement) -> Result<()> {
    let Some(xwin) = x11_window(window)? else { return Ok(()) };
    let conn = &a.conn;
    if let Some(id) = a.tokens.x11.as_ref().or(a.tokens.wayland.as_ref()) {
        conn.change_property8(PropMode::REPLACE, xwin, atom(conn, "_NET_STARTUP_ID")?, atom(conn, "UTF8_STRING")?, id.as_bytes())?;
        conn.flush()?;
        log::info!("set startup id on window {xwin:#x} before it is shown");
    }
    Ok(())
}

/// Once the window is shown: ask to be activated, in case the window manager wants an
/// explicit request. Source 2 means "on the user's behalf" (pager/taskbar), which is
/// accurate: the user just launched Mend.
pub fn activate(window: &impl HasWindowHandle, a: &Announcement) -> Result<()> {
    let Some(xwin) = x11_window(window)? else { return Ok(()) };
    let conn = &a.conn;
    let ev = ClientMessageEvent::new(32, xwin, atom(conn, "_NET_ACTIVE_WINDOW")?, [2u32, x11rb::CURRENT_TIME, 0, 0, 0]);
    conn.send_event(false, a.root, EventMask::SUBSTRUCTURE_REDIRECT | EventMask::SUBSTRUCTURE_NOTIFY, ev)?;
    conn.flush()?;
    log::info!("requested activation of window {xwin:#x}");
    Ok(())
}

fn atom(conn: &impl Connection, name: &str) -> Result<u32> {
    Ok(conn.intern_atom(false, name.as_bytes())?.reply()?.atom)
}

/// Quoting for startup-notification values: backslash before `"`, `\` and spaces.
fn quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        if matches!(c, '"' | '\\' | ' ') {
            out.push('\\');
        }
        out.push(c);
    }
    out
}
