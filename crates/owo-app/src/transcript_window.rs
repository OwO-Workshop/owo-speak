//! Native dark AppKit Live Transcripts & Status window for `OwO Speak.app`.
//!
//! Displays live dictation status, Accessibility/hotkey readiness, exact paste/clipboard
//! delivery outcome, and decrypted local transcripts from the encrypted `owo-store` so
//! users can confirm live transcription and copy text cleanly without touching raw `.owot`
//! ciphertext files on disk.

use std::cell::RefCell;
use std::sync::Arc;

use objc2::rc::Retained;
use objc2::runtime::NSObject;
use objc2::{DefinedClass, MainThreadMarker, MainThreadOnly, define_class, msg_send, sel};
use objc2_app_kit::{
    NSAutoresizingMaskOptions, NSBackingStoreType, NSBezelStyle, NSButton, NSColor, NSFont,
    NSScrollView, NSTextField, NSTextView, NSView, NSWindow, NSWindowStyleMask,
};
use objc2_foundation::{NSPoint, NSRect, NSSize, NSString};
use owo_macos::TriggerKey;

/// Maximum number of decrypted transcript entries retained in the live viewer.
pub const MAX_FEED_ENTRIES: usize = 50;

/// Human-readable shortcut label shown in Live Transcripts hints for `trigger`.
#[must_use]
pub const fn trigger_display_label(trigger: TriggerKey) -> &'static str {
    match trigger {
        TriggerKey::Fn => "Fn",
        TriggerKey::RightOption => "Right Option",
        TriggerKey::CommandO => "Cmd+O",
    }
}

/// Formats the idle ready hint line for `trigger`.
#[must_use]
pub fn ready_delivery_line(trigger: TriggerKey) -> String {
    let key = trigger_display_label(trigger);
    format!("Ready — hold {key} or double-tap {key} to dictate.")
}

/// One rendered transcript item shown in the Live Transcripts window.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TranscriptEntry {
    /// Stable encrypted record identifier (e.g. `dict-1796380021204`).
    pub id: String,
    /// Human-readable header label (e.g. `Dictation` or `Meeting`).
    pub label: String,
    /// Decrypted transcript text.
    pub text: String,
    /// Delivery note (e.g. `Pasted at cursor + kept on clipboard` or `Saved locally`).
    pub delivery: String,
}

/// Pure, headlessly testable state backing [`TranscriptWindow`].
#[derive(Debug, Clone, Default)]
pub struct TranscriptFeedModel {
    status_line: String,
    delivery_line: String,
    trigger: TriggerKey,
    dictation_active: bool,
    entries: Vec<TranscriptEntry>,
}

impl TranscriptFeedModel {
    /// Creates a new model with an initial status header using the default [`TriggerKey::Fn`] copy.
    #[must_use]
    pub fn new(status_line: String) -> Self {
        Self::with_trigger(status_line, TriggerKey::Fn)
    }

    /// Creates a new model with an initial status header and trigger-aware instructions.
    #[must_use]
    pub fn with_trigger(status_line: String, trigger: TriggerKey) -> Self {
        Self {
            status_line,
            delivery_line: ready_delivery_line(trigger),
            trigger,
            dictation_active: false,
            entries: Vec::new(),
        }
    }

    /// Updates the active trigger reflected in empty-feed instructions.
    pub fn set_trigger(&mut self, trigger: TriggerKey) {
        self.trigger = trigger;
    }

    /// Returns the active trigger reflected by this feed model.
    #[must_use]
    pub const fn trigger(&self) -> TriggerKey {
        self.trigger
    }

    /// Updates the top status line and whether dictation is currently active.
    pub fn set_status(&mut self, status_line: String, dictation_active: bool) {
        self.status_line = status_line;
        self.dictation_active = dictation_active;
    }

    /// Updates the secondary delivery/feedback line.
    pub fn set_delivery(&mut self, delivery_line: String) {
        self.delivery_line = delivery_line;
    }

    /// Prepends a new transcript entry (newest first), deduplicating by `id`.
    pub fn push_entry(&mut self, entry: TranscriptEntry) {
        self.entries.retain(|existing| existing.id != entry.id);
        self.entries.insert(0, entry);
        if self.entries.len() > MAX_FEED_ENTRIES {
            self.entries.truncate(MAX_FEED_ENTRIES);
        }
    }

    /// Removes any entry matching `id` (used to clear live streaming preview rows on commit/cancel).
    pub fn remove_entry(&mut self, id: &str) {
        self.entries.retain(|existing| existing.id != id);
    }

    /// Replaces the feed with preloaded startup entries (newest first).
    pub fn set_initial_entries(&mut self, mut entries: Vec<TranscriptEntry>) {
        if entries.len() > MAX_FEED_ENTRIES {
            entries.truncate(MAX_FEED_ENTRIES);
        }
        self.entries = entries;
    }

    /// Returns the most recent transcript text, if any.
    #[must_use]
    pub fn latest_text(&self) -> Option<&str> {
        self.entries.first().map(|e| e.text.as_str())
    }

    /// Returns the current top status line.
    #[must_use]
    pub fn status_line(&self) -> &str {
        &self.status_line
    }

    /// Returns the current secondary delivery line.
    #[must_use]
    pub fn delivery_line(&self) -> &str {
        &self.delivery_line
    }

    /// Returns whether dictation is currently active (drives the Start/Stop button title).
    #[must_use]
    pub const fn is_dictation_active(&self) -> bool {
        self.dictation_active
    }

    /// Returns the number of entries in the feed.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when no transcripts have been recorded or loaded yet.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Renders all entries into a clean, selectable plain-text feed for `NSTextView`.
    #[must_use]
    pub fn render_feed_text(&self) -> String {
        if self.entries.is_empty() {
            let key = trigger_display_label(self.trigger);
            return format!(
                "No transcripts yet.\n\nHold {key} (push-to-talk) or Double-tap {key} (hands-free) and speak, or click \"Start Dictation\" above.\n\nYour transcribed text appears here immediately and copies to your clipboard."
            );
        }
        let mut out = String::new();
        for (idx, entry) in self.entries.iter().enumerate() {
            if idx > 0 {
                out.push_str("\n\n────────────────────────────────────────\n\n");
            }
            out.push_str(&format!(
                "[{}] {} — {}\n",
                entry.label, entry.id, entry.delivery
            ));
            out.push_str(&entry.text);
        }
        out
    }
}

/// Button actions emitted by [`TranscriptWindow`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TranscriptWindowAction {
    /// Copy the latest transcript cleanly to the macOS clipboard.
    CopyLatest,
    /// Toggle live dictation on/off directly from the window.
    ToggleDictation,
}

/// Callback invoked when a button inside [`TranscriptWindow`] is clicked.
pub type TranscriptWindowCallback = Arc<dyn Fn(TranscriptWindowAction) + Send + Sync + 'static>;

struct WindowTargetIvars {
    callback: RefCell<Option<TranscriptWindowCallback>>,
}

define_class!(
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[ivars = WindowTargetIvars]
    struct TranscriptWindowTarget;

    impl TranscriptWindowTarget {
        #[unsafe(method(onCopyLatest:))]
        fn on_copy_latest(&self, _sender: Option<&NSObject>) {
            if let Some(cb) = self.ivars().callback.borrow().as_ref() {
                cb(TranscriptWindowAction::CopyLatest);
            }
        }

        #[unsafe(method(onToggleDictation:))]
        fn on_toggle_dictation(&self, _sender: Option<&NSObject>) {
            if let Some(cb) = self.ivars().callback.borrow().as_ref() {
                cb(TranscriptWindowAction::ToggleDictation);
            }
        }
    }
);

impl TranscriptWindowTarget {
    fn new(callback: TranscriptWindowCallback, mtm: MainThreadMarker) -> Retained<Self> {
        let this = Self::alloc(mtm).set_ivars(WindowTargetIvars {
            callback: RefCell::new(Some(callback)),
        });
        // SAFETY: `NSObject::init` initializes the newly allocated main-thread target.
        unsafe { msg_send![super(this), init] }
    }
}

/// Native dark AppKit window displaying live OwO Speak status and decrypted transcripts.
pub struct TranscriptWindow {
    window: Retained<NSWindow>,
    status_label: Retained<NSTextField>,
    delivery_label: Retained<NSTextField>,
    dictate_button: Retained<NSButton>,
    copy_button: Retained<NSButton>,
    text_view: Retained<NSTextView>,
    _target: Retained<TranscriptWindowTarget>,
}

impl TranscriptWindow {
    /// Creates and initializes the Live Transcripts window on the macOS main thread.
    pub fn new(
        initial: &TranscriptFeedModel,
        on_action: TranscriptWindowCallback,
        mtm: MainThreadMarker,
    ) -> Self {
        let width = 560.0_f64;
        let height = 400.0_f64;
        let frame = NSRect::new(NSPoint::new(120.0, 180.0), NSSize::new(width, height));
        let style = NSWindowStyleMask::Titled
            | NSWindowStyleMask::Closable
            | NSWindowStyleMask::Miniaturizable
            | NSWindowStyleMask::Resizable;

        // SAFETY: Valid main-thread `NSWindow` allocation with buffered backing store.
        let window = unsafe {
            NSWindow::initWithContentRect_styleMask_backing_defer(
                NSWindow::alloc(mtm),
                frame,
                style,
                NSBackingStoreType::Buffered,
                false,
            )
        };
        window.setTitle(&NSString::from_str("OwO Speak — Live Transcripts"));
        // SAFETY: Closing the window hides it so Menu Bar -> Show Live Transcripts Window can reopen it.
        unsafe {
            window.setReleasedWhenClosed(false);
        }
        window.setMinSize(NSSize::new(420.0, 260.0));
        window.setBackgroundColor(Some(&NSColor::colorWithSRGBRed_green_blue_alpha(
            0.063, 0.067, 0.075, 1.0,
        )));

        let target = TranscriptWindowTarget::new(on_action, mtm);

        let root = NSView::initWithFrame(
            NSView::alloc(mtm),
            NSRect::new(NSPoint::new(0.0, 0.0), NSSize::new(width, height)),
        );

        let status_label = make_label(
            NSRect::new(
                NSPoint::new(16.0, height - 34.0),
                NSSize::new(width - 32.0, 22.0),
            ),
            13.5,
            true,
            NSColor::colorWithSRGBRed_green_blue_alpha(0.95, 0.96, 0.98, 1.0),
            mtm,
        );
        status_label.setAutoresizingMask(
            NSAutoresizingMaskOptions::ViewWidthSizable | NSAutoresizingMaskOptions::ViewMinYMargin,
        );
        root.addSubview(&status_label);

        let delivery_label = make_label(
            NSRect::new(
                NSPoint::new(16.0, height - 56.0),
                NSSize::new(width - 250.0, 18.0),
            ),
            12.0,
            false,
            NSColor::colorWithSRGBRed_green_blue_alpha(0.62, 0.65, 0.72, 1.0),
            mtm,
        );
        delivery_label.setAutoresizingMask(
            NSAutoresizingMaskOptions::ViewWidthSizable | NSAutoresizingMaskOptions::ViewMinYMargin,
        );
        root.addSubview(&delivery_label);

        // SAFETY: `onToggleDictation:` is implemented on `TranscriptWindowTarget`, retained by `Self`.
        let dictate_button = unsafe {
            NSButton::buttonWithTitle_target_action(
                &NSString::from_str("Start Dictation"),
                Some(&target),
                Some(sel!(onToggleDictation:)),
                mtm,
            )
        };
        dictate_button.setFrame(NSRect::new(
            NSPoint::new(width - 228.0, height - 64.0),
            NSSize::new(112.0, 28.0),
        ));
        dictate_button.setBezelStyle(NSBezelStyle::Push);
        dictate_button.setAutoresizingMask(
            NSAutoresizingMaskOptions::ViewMinXMargin | NSAutoresizingMaskOptions::ViewMinYMargin,
        );
        root.addSubview(&dictate_button);

        // SAFETY: `onCopyLatest:` is implemented on `TranscriptWindowTarget`, retained by `Self`.
        let copy_button = unsafe {
            NSButton::buttonWithTitle_target_action(
                &NSString::from_str("Copy Latest"),
                Some(&target),
                Some(sel!(onCopyLatest:)),
                mtm,
            )
        };
        copy_button.setFrame(NSRect::new(
            NSPoint::new(width - 110.0, height - 64.0),
            NSSize::new(94.0, 28.0),
        ));
        copy_button.setBezelStyle(NSBezelStyle::Push);
        copy_button.setAutoresizingMask(
            NSAutoresizingMaskOptions::ViewMinXMargin | NSAutoresizingMaskOptions::ViewMinYMargin,
        );
        root.addSubview(&copy_button);

        let scroll_frame = NSRect::new(
            NSPoint::new(16.0, 16.0),
            NSSize::new(width - 32.0, height - 92.0),
        );
        let scroll_view = NSScrollView::initWithFrame(NSScrollView::alloc(mtm), scroll_frame);
        scroll_view.setHasVerticalScroller(true);
        scroll_view.setDrawsBackground(true);
        scroll_view.setBackgroundColor(&NSColor::colorWithSRGBRed_green_blue_alpha(
            0.09, 0.095, 0.11, 1.0,
        ));
        scroll_view.setAutoresizingMask(
            NSAutoresizingMaskOptions::ViewWidthSizable
                | NSAutoresizingMaskOptions::ViewHeightSizable,
        );

        let text_frame = NSRect::new(
            NSPoint::new(0.0, 0.0),
            NSSize::new(scroll_frame.size.width, scroll_frame.size.height),
        );
        let text_view = NSTextView::initWithFrame(NSTextView::alloc(mtm), text_frame);
        text_view.setEditable(false);
        text_view.setSelectable(true);
        text_view.setDrawsBackground(true);
        text_view.setBackgroundColor(&NSColor::colorWithSRGBRed_green_blue_alpha(
            0.09, 0.095, 0.11, 1.0,
        ));
        text_view.setTextColor(Some(&NSColor::colorWithSRGBRed_green_blue_alpha(
            0.94, 0.95, 0.97, 1.0,
        )));
        text_view.setFont(Some(&NSFont::systemFontOfSize(13.5)));
        text_view.setTextContainerInset(NSSize::new(10.0, 10.0));
        text_view.setHorizontallyResizable(false);
        text_view.setVerticallyResizable(true);
        text_view.setAutoresizingMask(NSAutoresizingMaskOptions::ViewWidthSizable);

        scroll_view.setDocumentView(Some(&text_view));
        root.addSubview(&scroll_view);

        window.setContentView(Some(&root));
        window.center();

        let this = Self {
            window,
            status_label,
            delivery_label,
            dictate_button,
            copy_button,
            text_view,
            _target: target,
        };
        this.update(initial);
        this
    }

    /// Shows the window on screen without stealing focus unless requested.
    pub fn show(&self, activate: bool) {
        if activate {
            self.window.makeKeyAndOrderFront(None);
        } else {
            self.window.orderFrontRegardless();
        }
    }

    /// Synchronizes status, delivery line, button states, and decrypted transcript feed.
    pub fn update(&self, model: &TranscriptFeedModel) {
        self.status_label
            .setStringValue(&NSString::from_str(model.status_line()));
        self.delivery_label
            .setStringValue(&NSString::from_str(model.delivery_line()));
        let dictate_title = if model.is_dictation_active() {
            "Stop Dictation"
        } else {
            "Start Dictation"
        };
        self.dictate_button
            .setTitle(&NSString::from_str(dictate_title));
        self.copy_button.setEnabled(model.latest_text().is_some());
        self.text_view
            .setString(&NSString::from_str(&model.render_feed_text()));
    }
}

fn make_label(
    frame: NSRect,
    font_size: f64,
    bold: bool,
    color: Retained<NSColor>,
    mtm: MainThreadMarker,
) -> Retained<NSTextField> {
    let field = NSTextField::labelWithString(&NSString::from_str(""), mtm);
    field.setFrame(frame);
    let font = if bold {
        NSFont::boldSystemFontOfSize(font_size)
    } else {
        NSFont::systemFontOfSize(font_size)
    };
    field.setFont(Some(&font));
    field.setTextColor(Some(&color));
    field
}
