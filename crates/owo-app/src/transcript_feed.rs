//! Pure live transcript feed state for `OwO Speak.app` (no native window).
//!
//! Tracks live dictation status, hotkey readiness, delivery outcome, and the newest decrypted
//! transcripts in RAM so the menu bar can copy the latest text without touching `.owot` files.

use owo_macos::TriggerKey;

/// Maximum number of decrypted transcript entries retained in the live viewer.
pub const MAX_FEED_ENTRIES: usize = 50;

/// Human-readable shortcut label for `trigger` (`Fn`, `Right Option`, `Cmd+O`).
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

/// One transcript item held in the live feed.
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

/// Pure, headlessly testable live transcript feed state.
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

    /// Returns whether dictation is currently active.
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

    /// Renders all entries into a plain-text feed (headless inspection and tests).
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
