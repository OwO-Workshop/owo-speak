//! Native macOS top menu bar `NSStatusItem` for `OwO Speak.app` (`LSUIElement`) with Restart and
//! Quit actions plus fail-closed `.app` bundle relaunch helpers.

use std::cell::RefCell;
use std::ffi::OsStr;
use std::io;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;

use objc2::rc::Retained;
use objc2::runtime::{AnyObject, NSObject};
use objc2::{DefinedClass, MainThreadMarker, MainThreadOnly, define_class, msg_send, sel};
use objc2_app_kit::{
    NSImage, NSMenu, NSMenuItem, NSStatusBar, NSStatusItem, NSVariableStatusItemLength,
};
use objc2_foundation::NSString;

/// User action triggered from the native macOS top menu bar status item.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MenuBarAction {
    /// Cleanly tear down `OwO Speak.app` and relaunch the current `.app` bundle.
    Restart,
    /// Cleanly tear down `OwO Speak.app` and terminate the process.
    Quit,
}

/// Callback invoked on the main thread when a menu bar action is selected.
pub type MenuBarActionCallback = Arc<dyn Fn(MenuBarAction) + Send + Sync + 'static>;

fn is_clean_absolute_path(path: &Path) -> bool {
    let bytes = path.as_os_str().as_encoded_bytes();
    if !path.is_absolute() || bytes.contains(&0) {
        return false;
    }
    if bytes
        .split(|&b| b == b'/')
        .any(|seg| seg == b"." || seg == b"..")
    {
        return false;
    }
    !path
        .components()
        .any(|c| matches!(c, Component::ParentDir | Component::CurDir))
}

/// Validates that `path` is a clean, absolute `.app` bundle path with no traversal segments.
#[must_use]
pub fn validate_app_bundle_path(path: &Path) -> Option<PathBuf> {
    if !is_clean_absolute_path(path) {
        return None;
    }
    let ext = path.extension().and_then(OsStr::to_str)?;
    if !ext.eq_ignore_ascii_case("app") {
        return None;
    }
    let stem = path.file_stem()?;
    if stem.is_empty() {
        return None;
    }
    Some(path.to_path_buf())
}

/// Resolves the enclosing `.app` bundle path from an executable path `<Bundle>.app/Contents/MacOS/<bin>`.
#[must_use]
pub fn resolve_app_bundle_from_exe(exe_path: &Path) -> Option<PathBuf> {
    if !is_clean_absolute_path(exe_path) {
        return None;
    }
    let macos_dir = exe_path.parent()?;
    if macos_dir.file_name() != Some(OsStr::new("MacOS")) {
        return None;
    }
    let contents_dir = macos_dir.parent()?;
    if contents_dir.file_name() != Some(OsStr::new("Contents")) {
        return None;
    }
    let bundle_dir = contents_dir.parent()?;
    validate_app_bundle_path(bundle_dir)
}

/// Resolves the current running process's `.app` bundle directory, returning `None` if not inside a `.app`.
#[must_use]
pub fn resolve_current_app_bundle() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let bundle = resolve_app_bundle_from_exe(&exe)?;
    bundle.is_dir().then_some(bundle)
}

/// Relaunches a validated `.app` bundle directory via `/usr/bin/open -n <bundle_path>` (no shell).
pub fn spawn_app_relaunch(bundle_path: &Path) -> io::Result<()> {
    let validated = validate_app_bundle_path(bundle_path).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "relaunch target must be an absolute .app bundle path",
        )
    })?;
    if !validated.is_dir() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            "relaunch target .app bundle directory does not exist",
        ));
    }
    let _child = Command::new("/usr/bin/open")
        .arg("-n")
        .arg(&validated)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()?;
    Ok(())
}

struct StatusBarTargetIvars {
    callback: RefCell<Option<MenuBarActionCallback>>,
}

define_class!(
    /// Main-thread Objective-C target dispatching `NSStatusItem` menu clicks into Rust.
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[ivars = StatusBarTargetIvars]
    struct OwOStatusBarTarget;

    impl OwOStatusBarTarget {
        #[unsafe(method(onRestartClicked:))]
        fn on_restart_clicked(&self, _sender: Option<&AnyObject>) {
            if let Some(cb) = self.ivars().callback.borrow().as_ref() {
                cb(MenuBarAction::Restart);
            }
        }

        #[unsafe(method(onQuitClicked:))]
        fn on_quit_clicked(&self, _sender: Option<&AnyObject>) {
            if let Some(cb) = self.ivars().callback.borrow().as_ref() {
                cb(MenuBarAction::Quit);
            }
        }
    }
);

impl OwOStatusBarTarget {
    fn new(callback: MenuBarActionCallback, mtm: MainThreadMarker) -> Retained<Self> {
        let this = Self::alloc(mtm).set_ivars(StatusBarTargetIvars {
            callback: RefCell::new(Some(callback)),
        });
        // SAFETY: `NSObject`'s `init` initializes the freshly allocated target instance.
        unsafe { msg_send![super(this), init] }
    }
}

/// Native macOS menu bar status item (`NSStatusItem`) for `OwO Speak.app`.
pub struct OwOStatusBarItem {
    item: Option<Retained<NSStatusItem>>,
    _menu: Retained<NSMenu>,
    target: Retained<OwOStatusBarTarget>,
}

impl OwOStatusBarItem {
    /// Mounts the `OwO Speak` status item in `NSStatusBar::systemStatusBar()` with Restart and Quit items.
    #[must_use]
    pub fn new(callback: MenuBarActionCallback, mtm: MainThreadMarker) -> Self {
        let status_bar = NSStatusBar::systemStatusBar();
        let item = status_bar.statusItemWithLength(NSVariableStatusItemLength);
        if let Some(button) = item.button(mtm) {
            let symbol_name = NSString::from_str("waveform");
            let a11y_desc = NSString::from_str("OwO Speak");
            if let Some(image) = NSImage::imageWithSystemSymbolName_accessibilityDescription(
                &symbol_name,
                Some(&a11y_desc),
            ) {
                image.setTemplate(true);
                button.setImage(Some(&image));
            } else {
                button.setTitle(&NSString::from_str("OwO"));
            }
        }

        let target = OwOStatusBarTarget::new(callback, mtm);
        let menu = NSMenu::initWithTitle(NSMenu::alloc(mtm), &NSString::from_str("OwO Speak"));

        let restart_title = NSString::from_str("Restart OwO Speak");
        let empty_key = NSString::from_str("");
        // SAFETY: `onRestartClicked:` is implemented on `OwOStatusBarTarget` with the standard
        // AppKit action signature `(Option<&AnyObject>)` and `target` is retained by `Self`.
        let restart_item = unsafe {
            NSMenuItem::initWithTitle_action_keyEquivalent(
                NSMenuItem::alloc(mtm),
                &restart_title,
                Some(sel!(onRestartClicked:)),
                &empty_key,
            )
        };
        // SAFETY: `target` outlives the menu item and implements `onRestartClicked:`.
        unsafe {
            restart_item.setTarget(Some(&target));
        }
        menu.addItem(&restart_item);

        let quit_title = NSString::from_str("Quit OwO Speak");
        let quit_key = NSString::from_str("q");
        // SAFETY: `onQuitClicked:` is implemented on `OwOStatusBarTarget` with the standard
        // AppKit action signature `(Option<&AnyObject>)` and `target` is retained by `Self`.
        let quit_item = unsafe {
            NSMenuItem::initWithTitle_action_keyEquivalent(
                NSMenuItem::alloc(mtm),
                &quit_title,
                Some(sel!(onQuitClicked:)),
                &quit_key,
            )
        };
        // SAFETY: `target` outlives the menu item and implements `onQuitClicked:`.
        unsafe {
            quit_item.setTarget(Some(&target));
        }
        menu.addItem(&quit_item);

        item.setMenu(Some(&menu));
        Self {
            item: Some(item),
            _menu: menu,
            target,
        }
    }

    /// Removes the status item from `NSStatusBar::systemStatusBar()` idempotently.
    pub fn remove(&mut self) {
        *self.target.ivars().callback.borrow_mut() = None;
        if let Some(item) = self.item.take() {
            item.setMenu(None);
            NSStatusBar::systemStatusBar().removeStatusItem(&item);
        }
    }
}

impl Drop for OwOStatusBarItem {
    fn drop(&mut self) {
        self.remove();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_app_bundle_accepts_standard_macos_app_executable() {
        let exe = Path::new("/Applications/OwO Speak.app/Contents/MacOS/owo-ui");
        assert_eq!(
            resolve_app_bundle_from_exe(exe),
            Some(PathBuf::from("/Applications/OwO Speak.app"))
        );
    }

    #[test]
    fn resolve_app_bundle_rejects_non_app_and_invalid_paths() {
        let cases = [
            "/target/debug/owo-ui",
            "/Applications/OwO Speak/Contents/MacOS/owo-ui",
            "OwO Speak.app/Contents/MacOS/owo-ui",
            "/Applications/../Applications/OwO Speak.app/Contents/MacOS/owo-ui",
            "/Applications/./OwO Speak.app/Contents/MacOS/owo-ui",
            "/Applications/.app/Contents/MacOS/owo-ui",
            "/Applications/OwO Speak.app/Contents/Resources/owo-ui",
            "/Applications/OwO Speak.app/owo-ui",
            "/Applications/OwO Speak.app/Contents/MacOS/owo-ui\0evil",
            "",
        ];
        for path in cases {
            assert_eq!(
                resolve_app_bundle_from_exe(Path::new(path)),
                None,
                "expected None for {path:?}"
            );
        }
    }

    #[test]
    fn validate_app_bundle_path_rejects_traversal_and_non_app() {
        assert_eq!(
            validate_app_bundle_path(Path::new("/Applications/OwO Speak.app")),
            Some(PathBuf::from("/Applications/OwO Speak.app"))
        );
        assert_eq!(
            validate_app_bundle_path(Path::new("/Applications/OwO Speak")),
            None
        );
        assert_eq!(validate_app_bundle_path(Path::new("OwO Speak.app")), None);
        assert_eq!(
            validate_app_bundle_path(Path::new("/Applications/../OwO Speak.app")),
            None
        );
        assert_eq!(
            validate_app_bundle_path(Path::new("/Applications/.app")),
            None
        );
        assert_eq!(
            validate_app_bundle_path(Path::new("/Applications/OwO Speak.app\0")),
            None
        );
    }

    #[test]
    fn spawn_app_relaunch_rejects_invalid_and_missing_paths_without_panicking() {
        let invalid = spawn_app_relaunch(Path::new("/Applications/not-an-app"));
        assert_eq!(
            invalid.err().map(|e| e.kind()),
            Some(io::ErrorKind::InvalidInput)
        );

        let missing = spawn_app_relaunch(Path::new("/Applications/DoesNotExistOwOSpeak.app"));
        assert_eq!(
            missing.err().map(|e| e.kind()),
            Some(io::ErrorKind::NotFound)
        );
    }
}
