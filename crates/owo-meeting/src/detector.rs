//! Pure, clock-injected CoreAudio process-based automatic meeting detector (`MeetingDetector`).
//!
//! Consumes [`AudioProcessInfo`] snapshots produced by [`crate::list_audio_processes`] (zero new
//! TCC permissions, zero Screen Recording, zero network access) and emits typed [`DetectorEvent`]
//! transitions across `Idle -> DebouncingStart -> Prompting / Active -> GraceStopping -> Idle`.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use owo_core::{MeetingAutoDetectMode, MeetingDetectionSettings};

use crate::tap::AudioProcessInfo;

/// OwO Speak's own bundle identifier, always excluded from meeting detection.
const SELF_BUNDLE_ID: &str = "dev.constdecimalserrno.owo-speak";

/// Canonical dedicated conferencing applications triggered by sustained `is_running_input`.
const CONFERENCING_APPS: &[(&str, &str)] = &[
    ("us.zoom.xos", "Zoom"),
    ("com.microsoft.teams2", "Microsoft Teams"),
    ("com.microsoft.teams", "Microsoft Teams"),
    ("com.tinyspeck.slackmacgap", "Slack"),
    ("com.apple.FaceTime", "FaceTime"),
    ("com.hnc.Discord", "Discord"),
    ("com.hnc.DiscordPTB", "Discord"),
    ("com.hnc.DiscordCanary", "Discord"),
    ("com.cisco.webexmeetingsapp", "Webex"),
    ("Cisco-Systems.Spark", "Webex"),
    ("com.webex.meetingmanager", "Webex"),
    ("app.tuple.app", "Tuple"),
    ("com.loom.desktop", "Loom"),
];

/// Canonical web browsers requiring sustained full-duplex (`is_running_input && is_running_output`).
const BROWSER_APPS: &[(&str, &str)] = &[
    ("com.google.Chrome", "Google Chrome"),
    ("com.google.Chrome.canary", "Google Chrome"),
    ("com.google.Chrome.beta", "Google Chrome"),
    ("com.apple.Safari", "Safari"),
    ("com.apple.SafariTechnologyPreview", "Safari"),
    ("company.thebrowser.Browser", "Arc"),
    ("com.brave.Browser", "Brave"),
    ("com.microsoft.edgemac", "Microsoft Edge"),
    ("org.mozilla.firefox", "Firefox"),
    ("org.mozilla.firefoxdeveloperedition", "Firefox"),
    ("com.vivaldi.Vivaldi", "Vivaldi"),
];

/// Identified meeting application emitted by [`MeetingDetector`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DetectedMeetingApp {
    /// Canonical normalized macOS bundle identifier (e.g. `us.zoom.xos`, `com.google.Chrome`).
    pub bundle_id: String,
    /// Human-readable application display name (e.g. `"Zoom"`, `"Google Chrome"`).
    pub display_name: String,
    /// POSIX process identifier of the active audio process.
    pub pid: i32,
}

/// Observable lifecycle state of [`MeetingDetector`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DetectorState {
    /// No qualifying meeting activity detected.
    Idle,
    /// Qualifying activity observed; waiting for `start_debounce_secs` to elapse.
    DebouncingStart,
    /// Prompt shown to user (`MeetingAutoDetectMode::Prompt`); waiting for accept, dismiss, or timeout.
    Prompting,
    /// Meeting is actively being recorded.
    Active,
    /// Active meeting audio went quiet; waiting for `stop_grace_secs` before auto-stopping.
    GraceStopping,
}

/// Edge-triggered events emitted by [`MeetingDetector::poll`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DetectorEvent {
    /// A meeting passed start debounce in [`MeetingAutoDetectMode::Prompt`] mode.
    PromptMeeting(DetectedMeetingApp),
    /// An active prompt timed out or the meeting ended before the user responded.
    PromptExpired(DetectedMeetingApp),
    /// A meeting passed start debounce in [`MeetingAutoDetectMode::AutoRecord`] mode.
    AutoStartMeeting(DetectedMeetingApp),
    /// An active meeting stayed quiet past `stop_grace_secs` with `auto_stop = true`.
    AutoStopMeeting(DetectedMeetingApp),
}

/// Internal state carrying per-phase timestamps and the tracked meeting app.
#[derive(Debug, Clone)]
enum Phase {
    /// No qualifying meeting activity.
    Idle,
    /// Sustaining start debounce for `candidate` since `since`.
    DebouncingStart {
        candidate: DetectedMeetingApp,
        since: Instant,
    },
    /// Prompt displayed for `app` since `since`.
    Prompting {
        app: DetectedMeetingApp,
        since: Instant,
    },
    /// Actively recording `app`.
    Active { app: DetectedMeetingApp },
    /// Waiting out `stop_grace_secs` for `app` since `since`.
    GraceStopping {
        app: DetectedMeetingApp,
        since: Instant,
    },
}

/// Classification of a normalized bundle identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AppKind {
    /// Dedicated conferencing app: triggers on `is_running_input`.
    Conferencing,
    /// Browser: requires full-duplex (`is_running_input && is_running_output`).
    Browser,
}

/// Aggregated audio state for one canonical bundle identifier across helper processes.
#[derive(Debug, Clone)]
struct NormalizedAppActivity {
    bundle_id: String,
    display_name: String,
    kind: AppKind,
    input_pid: Option<i32>,
    has_output: bool,
}

/// Normalizes macOS helper bundle identifiers to their parent application bundle identifier.
///
/// Maps:
/// - `com.apple.WebKit.GPU` / `WebContent` / `Networking` -> `com.apple.Safari`
/// - `com.apple.avconferenced` / `avconferenced` -> `com.apple.FaceTime` only when `com.apple.FaceTime`
///   is also present in `processes`
/// - `us.zoom.caphost` -> `us.zoom.xos`
/// - `org.mozilla.plugincontainer` -> `org.mozilla.firefox`
/// - `*.helper*` (case-insensitive, e.g. Chromium/Electron helpers) -> parent prefix before `.helper`
///
/// Returns `None` when `avconferenced` is active without a running FaceTime process or when the
/// bundle ID is blank.
#[must_use]
pub fn normalize_meeting_bundle_id(
    bundle_id: &str,
    processes: &[AudioProcessInfo],
) -> Option<String> {
    let trimmed = bundle_id.trim();
    if trimmed.is_empty() {
        return None;
    }
    let lower = trimmed.to_ascii_lowercase();

    if lower == "com.apple.webkit.gpu"
        || lower == "com.apple.webkit.webcontent"
        || lower == "com.apple.webkit.networking"
    {
        return Some("com.apple.Safari".to_owned());
    }

    if lower == "com.apple.avconferenced" || lower == "avconferenced" {
        let facetime_running = processes.iter().any(|p| {
            p.bundle_id
                .as_deref()
                .is_some_and(|b| b.eq_ignore_ascii_case("com.apple.FaceTime"))
        });
        return facetime_running.then(|| "com.apple.FaceTime".to_owned());
    }

    if lower == "us.zoom.caphost" {
        return Some("us.zoom.xos".to_owned());
    }

    if lower == "org.mozilla.plugincontainer" {
        return Some("org.mozilla.firefox".to_owned());
    }

    let stripped = match lower.find(".helper") {
        Some(idx) if idx > 0 => &trimmed[..idx],
        _ => trimmed,
    };

    if let Some((canonical, _)) = CONFERENCING_APPS
        .iter()
        .chain(BROWSER_APPS.iter())
        .find(|(id, _)| id.eq_ignore_ascii_case(stripped))
    {
        return Some((*canonical).to_owned());
    }

    Some(stripped.to_owned())
}

/// Pure, clock-injected CoreAudio process-based automatic meeting detector.
///
/// Performs zero CoreAudio or OS calls internally; callers supply [`AudioProcessInfo`] snapshots
/// and monotonic [`Instant`] timestamps so all edge cases are deterministically testable.
#[derive(Debug, Clone)]
pub struct MeetingDetector {
    settings: MeetingDetectionSettings,
    self_pid: i32,
    phase: Phase,
    snoozed: HashMap<(String, i32), Instant>,
}

impl MeetingDetector {
    /// Creates a new detector using `settings` and excluding the current process PID.
    #[must_use]
    pub fn new(settings: MeetingDetectionSettings) -> Self {
        Self {
            settings,
            self_pid: std::process::id() as i32,
            phase: Phase::Idle,
            snoozed: HashMap::new(),
        }
    }

    /// Overrides the excluded self PID for deterministic unit tests.
    #[must_use]
    pub fn with_self_pid(mut self, self_pid: i32) -> Self {
        self.self_pid = self_pid;
        self
    }

    /// Returns the detector's current lifecycle state.
    #[must_use]
    pub fn state(&self) -> DetectorState {
        match &self.phase {
            Phase::Idle => DetectorState::Idle,
            Phase::DebouncingStart { .. } => DetectorState::DebouncingStart,
            Phase::Prompting { .. } => DetectorState::Prompting,
            Phase::Active { .. } => DetectorState::Active,
            Phase::GraceStopping { .. } => DetectorState::GraceStopping,
        }
    }

    /// Returns the currently tracked meeting application, if any.
    #[must_use]
    pub fn active_app(&self) -> Option<&DetectedMeetingApp> {
        match &self.phase {
            Phase::Idle => None,
            Phase::DebouncingStart { candidate, .. } => Some(candidate),
            Phase::Prompting { app, .. }
            | Phase::Active { app }
            | Phase::GraceStopping { app, .. } => Some(app),
        }
    }

    /// Returns the current [`MeetingDetectionSettings`].
    #[must_use]
    pub fn settings(&self) -> &MeetingDetectionSettings {
        &self.settings
    }

    /// Updates runtime detection settings; resets to [`DetectorState::Idle`] when switched to `Off`.
    pub fn update_settings(&mut self, settings: MeetingDetectionSettings) {
        self.settings = settings;
        if self.settings.mode == MeetingAutoDetectMode::Off {
            self.phase = Phase::Idle;
        }
    }

    /// Accepts an active prompt, transitioning `Prompting -> Active`.
    ///
    /// Returns `true` if a prompt was active and accepted.
    pub fn accept_prompt(&mut self) -> bool {
        if let Phase::Prompting { app, .. } = &self.phase {
            self.phase = Phase::Active { app: app.clone() };
            true
        } else {
            false
        }
    }

    /// Dismisses an active prompt, snoozing `(bundle_id, pid)` for `dismiss_cooldown_secs`.
    pub fn dismiss_prompt(&mut self, now: Instant) {
        if let Phase::Prompting { app, .. } = std::mem::replace(&mut self.phase, Phase::Idle) {
            self.snooze_app(&app, now);
        }
    }

    /// Records a manual stop of an active or grace-stopping meeting and snoozes `(bundle_id, pid)`
    /// for `dismiss_cooldown_secs` so the ongoing call does not immediately re-trigger.
    pub fn notify_manual_stop(&mut self, now: Instant) {
        match std::mem::replace(&mut self.phase, Phase::Idle) {
            Phase::Active { app } | Phase::GraceStopping { app, .. } => {
                self.snooze_app(&app, now);
            }
            Phase::Prompting { app, .. } => {
                self.snooze_app(&app, now);
            }
            Phase::Idle | Phase::DebouncingStart { .. } => {}
        }
    }

    /// Evaluates a fresh `processes` snapshot at monotonic timestamp `now` and returns any
    /// edge-triggered [`DetectorEvent`].
    pub fn poll(&mut self, processes: &[AudioProcessInfo], now: Instant) -> Option<DetectorEvent> {
        self.snoozed.retain(|_, &mut expires_at| now < expires_at);

        if self.settings.mode == MeetingAutoDetectMode::Off {
            self.phase = Phase::Idle;
            return None;
        }

        let qualifying = self.collect_qualifying_apps(processes);

        match self.phase.clone() {
            Phase::Idle => {
                if let Some(candidate) = self.first_unsnoozed(&qualifying) {
                    self.phase = Phase::DebouncingStart {
                        candidate,
                        since: now,
                    };
                }
                None
            }
            Phase::DebouncingStart { candidate, since } => {
                if let Some(current) = self.find_unsnoozed_match(&qualifying, &candidate.bundle_id)
                {
                    let debounce =
                        Duration::from_secs(u64::from(self.settings.start_debounce_secs));
                    if now.saturating_duration_since(since) >= debounce {
                        match self.settings.mode {
                            MeetingAutoDetectMode::Off => {
                                self.phase = Phase::Idle;
                                None
                            }
                            MeetingAutoDetectMode::Prompt => {
                                self.phase = Phase::Prompting {
                                    app: current.clone(),
                                    since: now,
                                };
                                Some(DetectorEvent::PromptMeeting(current))
                            }
                            MeetingAutoDetectMode::AutoRecord => {
                                self.phase = Phase::Active {
                                    app: current.clone(),
                                };
                                Some(DetectorEvent::AutoStartMeeting(current))
                            }
                        }
                    } else {
                        self.phase = Phase::DebouncingStart {
                            candidate: current,
                            since,
                        };
                        None
                    }
                } else if let Some(other) = self.first_unsnoozed(&qualifying) {
                    self.phase = Phase::DebouncingStart {
                        candidate: other,
                        since: now,
                    };
                    None
                } else {
                    self.phase = Phase::Idle;
                    None
                }
            }
            Phase::Prompting { app, since } => {
                let timeout = Duration::from_secs(u64::from(self.settings.prompt_timeout_secs));
                if now.saturating_duration_since(since) >= timeout {
                    self.snooze_app(&app, now);
                    self.phase = Phase::Idle;
                    return Some(DetectorEvent::PromptExpired(app));
                }
                if !qualifying
                    .iter()
                    .any(|q| q.bundle_id.eq_ignore_ascii_case(&app.bundle_id))
                {
                    self.phase = Phase::Idle;
                    return Some(DetectorEvent::PromptExpired(app));
                }
                None
            }
            Phase::Active { app } => {
                if let Some(current) = qualifying
                    .iter()
                    .find(|q| q.bundle_id.eq_ignore_ascii_case(&app.bundle_id))
                {
                    self.phase = Phase::Active {
                        app: current.clone(),
                    };
                } else if self.settings.auto_stop {
                    self.phase = Phase::GraceStopping { app, since: now };
                }
                None
            }
            Phase::GraceStopping { app, since } => {
                if let Some(current) = qualifying
                    .iter()
                    .find(|q| q.bundle_id.eq_ignore_ascii_case(&app.bundle_id))
                {
                    self.phase = Phase::Active {
                        app: current.clone(),
                    };
                    return None;
                }
                if !self.settings.auto_stop {
                    self.phase = Phase::Active { app };
                    return None;
                }
                let grace = Duration::from_secs(u64::from(self.settings.stop_grace_secs));
                if now.saturating_duration_since(since) >= grace {
                    self.phase = Phase::Idle;
                    return Some(DetectorEvent::AutoStopMeeting(app));
                }
                None
            }
        }
    }

    fn snooze_app(&mut self, app: &DetectedMeetingApp, now: Instant) {
        let key = (app.bundle_id.to_ascii_lowercase(), app.pid);
        let until = now + Duration::from_secs(u64::from(self.settings.dismiss_cooldown_secs));
        self.snoozed.insert(key, until);
    }

    fn is_snoozed(&self, app: &DetectedMeetingApp) -> bool {
        let key = (app.bundle_id.to_ascii_lowercase(), app.pid);
        self.snoozed.contains_key(&key)
    }

    fn first_unsnoozed(&self, qualifying: &[DetectedMeetingApp]) -> Option<DetectedMeetingApp> {
        qualifying.iter().find(|app| !self.is_snoozed(app)).cloned()
    }

    fn find_unsnoozed_match(
        &self,
        qualifying: &[DetectedMeetingApp],
        bundle_id: &str,
    ) -> Option<DetectedMeetingApp> {
        qualifying
            .iter()
            .find(|app| app.bundle_id.eq_ignore_ascii_case(bundle_id) && !self.is_snoozed(app))
            .cloned()
    }

    fn is_excluded(&self, raw_bundle_id: &str, normalized_bundle_id: &str) -> bool {
        if raw_bundle_id.eq_ignore_ascii_case(SELF_BUNDLE_ID)
            || normalized_bundle_id.eq_ignore_ascii_case(SELF_BUNDLE_ID)
        {
            return true;
        }
        self.settings.excluded_bundle_ids.iter().any(|excluded| {
            excluded.eq_ignore_ascii_case(raw_bundle_id)
                || excluded.eq_ignore_ascii_case(normalized_bundle_id)
        })
    }

    fn classify_app(&self, normalized_bundle_id: &str) -> Option<(AppKind, String)> {
        if let Some((_, display)) = CONFERENCING_APPS
            .iter()
            .find(|(id, _)| id.eq_ignore_ascii_case(normalized_bundle_id))
        {
            return Some((AppKind::Conferencing, (*display).to_owned()));
        }
        if let Some((_, display)) = BROWSER_APPS
            .iter()
            .find(|(id, _)| id.eq_ignore_ascii_case(normalized_bundle_id))
        {
            return Some((AppKind::Browser, (*display).to_owned()));
        }
        if self
            .settings
            .extra_bundle_ids
            .iter()
            .any(|id| id.eq_ignore_ascii_case(normalized_bundle_id))
        {
            let display = normalized_bundle_id
                .rsplit('.')
                .next()
                .filter(|seg| !seg.is_empty())
                .unwrap_or(normalized_bundle_id)
                .to_owned();
            return Some((AppKind::Conferencing, display));
        }
        None
    }

    fn collect_qualifying_apps(&self, processes: &[AudioProcessInfo]) -> Vec<DetectedMeetingApp> {
        let mut by_app: HashMap<String, NormalizedAppActivity> = HashMap::new();

        for proc_info in processes {
            if proc_info.pid == self.self_pid {
                continue;
            }
            if !proc_info.is_running_input && !proc_info.is_running_output {
                continue;
            }
            let Some(raw_bundle) = proc_info.bundle_id.as_deref() else {
                continue;
            };
            let Some(normalized) = normalize_meeting_bundle_id(raw_bundle, processes) else {
                continue;
            };
            if self.is_excluded(raw_bundle, &normalized) {
                continue;
            }
            let Some((kind, display_name)) = self.classify_app(&normalized) else {
                continue;
            };

            let key = normalized.to_ascii_lowercase();
            let entry = by_app.entry(key).or_insert_with(|| NormalizedAppActivity {
                bundle_id: normalized,
                display_name,
                kind,
                input_pid: None,
                has_output: false,
            });

            if proc_info.is_running_input {
                entry.input_pid = Some(match entry.input_pid {
                    Some(existing) => existing.min(proc_info.pid),
                    None => proc_info.pid,
                });
            }
            if proc_info.is_running_output {
                entry.has_output = true;
            }
        }

        let mut qualifying: Vec<DetectedMeetingApp> = by_app
            .into_values()
            .filter_map(|activity| {
                let pid = activity.input_pid?;
                let meets_criteria = match activity.kind {
                    AppKind::Conferencing => true,
                    AppKind::Browser => activity.has_output,
                };
                meets_criteria.then_some(DetectedMeetingApp {
                    bundle_id: activity.bundle_id,
                    display_name: activity.display_name,
                    pid,
                })
            })
            .collect();

        qualifying.sort_by(|a, b| {
            a.bundle_id
                .to_ascii_lowercase()
                .cmp(&b.bundle_id.to_ascii_lowercase())
                .then_with(|| a.pid.cmp(&b.pid))
        });
        qualifying
    }
}
