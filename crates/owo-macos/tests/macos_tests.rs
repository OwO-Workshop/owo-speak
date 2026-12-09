//! Public-API tests for `owo-macos`: hotkey state machine, security abort gates,
//! TOCTOU focus protection, terminal sanitization, AX context extraction & backoff,
//! active repo/shell symbol extraction, Direct-AX verification, rich multi-UTI
//! pasteboard snapshot/restore, `changeCount` guard, Dvorak keycode mapping, and
//! surrogate-pair-safe UTF-16 chunking.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Duration;

use owo_core::{MAX_CONTEXT_CHARS, SensitiveBytes, SensitiveText};
use owo_macos::context::{
    AX_MESSAGING_TIMEOUT_SECS, AxQueryError, ContextExtractError, ContextExtractor,
    ContextExtractorConfig, FrontmostApp, RawAxSnapshot, SystemContextBackend,
};
use owo_macos::error::{ContextAbort, FnConflictStatus, MacOsResult};
use owo_macos::hotkey::{
    DEFAULT_DOUBLE_TAP_WINDOW_NS, DEFAULT_HOLD_THRESHOLD_NS, HotkeyAction, HotkeyConfig,
    HotkeyState, HotkeyStateMachine, KVK_ANSI_O, KVK_ESCAPE, KVK_FUNCTION, KVK_RIGHT_OPTION,
    ModifierFlags, RawTapEvent, TapDisableReason, TriggerKey, is_command_o_modifiers,
};
use owo_macos::injection::{
    DEFAULT_RESTORE_DELAY_MS, DirectAxBackend, DirectAxOutcome, FocusProbeBackend, InjectionConfig,
    InjectionMode, InjectionResult, KeyEventBackend, LiveFocusState, NSPB_TYPE_AUTO_GENERATED,
    NSPB_TYPE_CONCEALED, NSPB_TYPE_STRING, NSPB_TYPE_TRANSIENT, PasteboardAccessBehavior,
    PasteboardBackend, PasteboardItemSnapshot, PasteboardSnapshot, RestoreSkipReason, Sleeper,
    TextInjector, TransientMarkers,
};
use owo_macos::repo::{collect_repo_context, decode_file_url, extract_declaration_symbols};
use owo_macos::security::{
    DEFAULT_SURROUNDING_AFTER_CHARS, DEFAULT_SURROUNDING_BEFORE_CHARS, FocusSnapshot,
    KVK_ANSI_PERIOD, KVK_ANSI_V, KVK_COMMAND_LEFT, MAX_UNICODE_CHUNK_UTF16_UNITS,
    NSPB_TYPE_REMOTE_CLIPBOARD, SecuritySignals, SyntheticKeyEvent, build_cmd_v_event_sequence,
    chunk_utf16_surrogate_safe, clamp_surrounding_range, evaluate_security_gate,
    is_direct_ax_allowlisted_bundle, is_electron_or_chromium_bundle,
    is_remote_handoff_pasteboard_item, parse_apple_fn_usage_type, resolve_char_keycode_with,
    sanitize_for_target, sanitize_for_terminal, slice_utf16_window, verify_focus_unchanged,
};

/// One millisecond in nanoseconds, the hotkey clock's unit.
const MS: u64 = 1_000_000;

/// Boundary (PROG-020): 1 ns below the hold threshold stays `PendingTapOrHold`, exactly at it
/// promotes to `HoldingPushToTalk`, and the release commits.
#[test]
fn fn_hold_past_threshold_starts_immediately_and_commits_on_release() -> MacOsResult<()> {
    let mut sm = HotkeyStateMachine::new(HotkeyConfig::default())?;
    assert_eq!(sm.state(), HotkeyState::Idle);

    let actions = sm.handle_event(RawTapEvent::FlagsChanged {
        timestamp_ns: 100 * MS,
        keycode: KVK_FUNCTION,
        flags: ModifierFlags::SECONDARY_FN,
    });
    assert_eq!(
        actions,
        vec![HotkeyAction::CaptureStart {
            timestamp_ns: 100 * MS
        }]
    );
    assert_eq!(sm.state(), HotkeyState::PendingTapOrHold);

    let before = sm.handle_event(RawTapEvent::Tick {
        timestamp_ns: 100 * MS + DEFAULT_HOLD_THRESHOLD_NS - 1,
    });
    assert!(before.is_empty());
    assert_eq!(sm.state(), HotkeyState::PendingTapOrHold);

    let at = sm.handle_event(RawTapEvent::Tick {
        timestamp_ns: 100 * MS + DEFAULT_HOLD_THRESHOLD_NS,
    });
    assert!(at.is_empty());
    assert_eq!(sm.state(), HotkeyState::HoldingPushToTalk);

    let release = sm.handle_event(RawTapEvent::FlagsChanged {
        timestamp_ns: 450 * MS,
        keycode: KVK_FUNCTION,
        flags: ModifierFlags::empty(),
    });
    assert_eq!(
        release,
        vec![HotkeyAction::CommitDictation {
            timestamp_ns: 450 * MS
        }]
    );
    assert_eq!(sm.state(), HotkeyState::Idle);
    Ok(())
}

/// A release 1 ns before the hold threshold cancels the capture as an accidental tap.
#[test]
fn fn_single_accidental_short_tap_discards_without_pasting() -> MacOsResult<()> {
    let mut sm = HotkeyStateMachine::new(HotkeyConfig::default())?;

    let down = sm.handle_event(RawTapEvent::FlagsChanged {
        timestamp_ns: 1_000 * MS,
        keycode: KVK_FUNCTION,
        flags: ModifierFlags::SECONDARY_FN,
    });
    assert_eq!(
        down,
        vec![HotkeyAction::CaptureStart {
            timestamp_ns: 1_000 * MS
        }]
    );

    let up = sm.handle_event(RawTapEvent::FlagsChanged {
        timestamp_ns: 1_000 * MS + DEFAULT_HOLD_THRESHOLD_NS - 1,
        keycode: KVK_FUNCTION,
        flags: ModifierFlags::empty(),
    });
    assert_eq!(
        up,
        vec![HotkeyAction::CancelDictation {
            timestamp_ns: 1_000 * MS + DEFAULT_HOLD_THRESHOLD_NS - 1
        }]
    );
    assert_eq!(sm.state(), HotkeyState::Idle);
    Ok(())
}

/// Two short Fn taps inside the double-tap window enter hands-free (the first tap's capture
/// cancels); the next tap commits. A second tap starting exactly at the window edge still
/// counts, and Escape cancels hands-free.
#[test]
fn fn_double_tap_enters_hands_free_then_tap_commits_and_escape_cancels() -> MacOsResult<()> {
    let mut sm = HotkeyStateMachine::new(HotkeyConfig::default())?;

    assert_eq!(
        sm.handle_event(RawTapEvent::FlagsChanged {
            timestamp_ns: 0,
            keycode: KVK_FUNCTION,
            flags: ModifierFlags::SECONDARY_FN,
        }),
        vec![HotkeyAction::CaptureStart { timestamp_ns: 0 }]
    );
    assert_eq!(
        sm.handle_event(RawTapEvent::FlagsChanged {
            timestamp_ns: 80 * MS,
            keycode: KVK_FUNCTION,
            flags: ModifierFlags::empty(),
        }),
        vec![HotkeyAction::CancelDictation {
            timestamp_ns: 80 * MS
        }]
    );

    assert_eq!(
        sm.handle_event(RawTapEvent::FlagsChanged {
            timestamp_ns: 200 * MS,
            keycode: KVK_FUNCTION,
            flags: ModifierFlags::SECONDARY_FN,
        }),
        vec![HotkeyAction::CaptureStart {
            timestamp_ns: 200 * MS
        }]
    );
    assert_eq!(
        sm.handle_event(RawTapEvent::FlagsChanged {
            timestamp_ns: 270 * MS,
            keycode: KVK_FUNCTION,
            flags: ModifierFlags::empty(),
        }),
        vec![HotkeyAction::EnterHandsFree {
            timestamp_ns: 270 * MS
        }]
    );
    assert_eq!(sm.state(), HotkeyState::HandsFreeActive);

    assert!(
        sm.handle_event(RawTapEvent::FlagsChanged {
            timestamp_ns: 2_000 * MS,
            keycode: KVK_FUNCTION,
            flags: ModifierFlags::SECONDARY_FN,
        })
        .is_empty()
    );
    assert_eq!(
        sm.handle_event(RawTapEvent::FlagsChanged {
            timestamp_ns: 2_060 * MS,
            keycode: KVK_FUNCTION,
            flags: ModifierFlags::empty(),
        }),
        vec![HotkeyAction::CommitDictation {
            timestamp_ns: 2_060 * MS
        }]
    );
    assert_eq!(sm.state(), HotkeyState::Idle);

    sm.handle_event(RawTapEvent::FlagsChanged {
        timestamp_ns: 5_000 * MS,
        keycode: KVK_FUNCTION,
        flags: ModifierFlags::SECONDARY_FN,
    });
    sm.handle_event(RawTapEvent::FlagsChanged {
        timestamp_ns: 5_050 * MS,
        keycode: KVK_FUNCTION,
        flags: ModifierFlags::empty(),
    });
    sm.handle_event(RawTapEvent::FlagsChanged {
        timestamp_ns: 5_050 * MS + DEFAULT_DOUBLE_TAP_WINDOW_NS,
        keycode: KVK_FUNCTION,
        flags: ModifierFlags::SECONDARY_FN,
    });
    let enter = sm.handle_event(RawTapEvent::FlagsChanged {
        timestamp_ns: 5_050 * MS + DEFAULT_DOUBLE_TAP_WINDOW_NS + 40 * MS,
        keycode: KVK_FUNCTION,
        flags: ModifierFlags::empty(),
    });
    assert_eq!(
        enter,
        vec![HotkeyAction::EnterHandsFree {
            timestamp_ns: 5_050 * MS + DEFAULT_DOUBLE_TAP_WINDOW_NS + 40 * MS
        }]
    );
    assert_eq!(sm.state(), HotkeyState::HandsFreeActive);

    let cancel = sm.handle_event(RawTapEvent::KeyDown {
        timestamp_ns: 6_000 * MS,
        keycode: KVK_ESCAPE,
        flags: ModifierFlags::empty(),
    });
    assert_eq!(
        cancel,
        vec![HotkeyAction::CancelDictation {
            timestamp_ns: 6_000 * MS
        }]
    );
    assert_eq!(sm.state(), HotkeyState::Idle);
    Ok(())
}

/// A second tap starting 1 ns past the double-tap window is a fresh accidental tap and cancels.
#[test]
fn second_tap_past_double_tap_window_does_not_enter_hands_free() -> MacOsResult<()> {
    let mut sm = HotkeyStateMachine::new(HotkeyConfig::default())?;
    sm.handle_event(RawTapEvent::FlagsChanged {
        timestamp_ns: 0,
        keycode: KVK_FUNCTION,
        flags: ModifierFlags::SECONDARY_FN,
    });
    sm.handle_event(RawTapEvent::FlagsChanged {
        timestamp_ns: 50 * MS,
        keycode: KVK_FUNCTION,
        flags: ModifierFlags::empty(),
    });
    sm.handle_event(RawTapEvent::FlagsChanged {
        timestamp_ns: 50 * MS + DEFAULT_DOUBLE_TAP_WINDOW_NS + 1,
        keycode: KVK_FUNCTION,
        flags: ModifierFlags::SECONDARY_FN,
    });
    let release = sm.handle_event(RawTapEvent::FlagsChanged {
        timestamp_ns: 50 * MS + DEFAULT_DOUBLE_TAP_WINDOW_NS + 40 * MS,
        keycode: KVK_FUNCTION,
        flags: ModifierFlags::empty(),
    });
    assert_eq!(
        release,
        vec![HotkeyAction::CancelDictation {
            timestamp_ns: 50 * MS + DEFAULT_DOUBLE_TAP_WINDOW_NS + 40 * MS
        }]
    );
    assert_eq!(sm.state(), HotkeyState::Idle);
    Ok(())
}

/// With Right Option as the trigger, Fn does nothing, and a Right Option hold captures at once
/// and commits on release.
#[test]
fn right_option_fallback_supports_hold_and_ignores_fn() -> MacOsResult<()> {
    let mut sm = HotkeyStateMachine::new(HotkeyConfig {
        trigger: TriggerKey::RightOption,
        ..HotkeyConfig::default()
    })?;

    assert!(
        sm.handle_event(RawTapEvent::FlagsChanged {
            timestamp_ns: 10 * MS,
            keycode: KVK_FUNCTION,
            flags: ModifierFlags::SECONDARY_FN,
        })
        .is_empty()
    );
    assert_eq!(sm.state(), HotkeyState::Idle);

    assert_eq!(
        sm.handle_event(RawTapEvent::FlagsChanged {
            timestamp_ns: 100 * MS,
            keycode: KVK_RIGHT_OPTION,
            flags: ModifierFlags::ALTERNATE,
        }),
        vec![HotkeyAction::CaptureStart {
            timestamp_ns: 100 * MS
        }]
    );
    assert_eq!(
        sm.handle_event(RawTapEvent::FlagsChanged {
            timestamp_ns: 400 * MS,
            keycode: KVK_RIGHT_OPTION,
            flags: ModifierFlags::empty(),
        }),
        vec![HotkeyAction::CommitDictation {
            timestamp_ns: 400 * MS
        }]
    );
    assert_eq!(sm.state(), HotkeyState::Idle);
    Ok(())
}

/// `Cmd+O` trigger: plain `o` and `Cmd+Shift+O` are ignored; a hold ignores key repeats and
/// commits on the `O` key-up; releasing Cmd before `O` also commits and the late key-up is
/// ignored; a double tap enters hands-free, releasing Cmd keeps it, and a third tap commits;
/// Escape cancels a capture.
#[test]
fn cmd_o_supports_hold_with_key_repeats_double_tap_hands_free_and_escape_cancel() -> MacOsResult<()>
{
    let mut sm = HotkeyStateMachine::new(HotkeyConfig {
        trigger: TriggerKey::CommandO,
        ..HotkeyConfig::default()
    })?;

    assert!(!is_command_o_modifiers(ModifierFlags::empty()));
    assert!(!is_command_o_modifiers(
        ModifierFlags::COMMAND.union(ModifierFlags::SHIFT)
    ));
    assert!(is_command_o_modifiers(ModifierFlags::COMMAND));
    assert!(
        sm.handle_event(RawTapEvent::KeyDown {
            timestamp_ns: 10 * MS,
            keycode: KVK_ANSI_O,
            flags: ModifierFlags::COMMAND.union(ModifierFlags::SHIFT),
        })
        .is_empty()
    );
    assert_eq!(sm.state(), HotkeyState::Idle);

    assert_eq!(
        sm.handle_event(RawTapEvent::KeyDown {
            timestamp_ns: 100 * MS,
            keycode: KVK_ANSI_O,
            flags: ModifierFlags::COMMAND,
        }),
        vec![HotkeyAction::CaptureStart {
            timestamp_ns: 100 * MS
        }]
    );
    assert!(
        sm.handle_event(RawTapEvent::KeyDown {
            timestamp_ns: 220 * MS,
            keycode: KVK_ANSI_O,
            flags: ModifierFlags::COMMAND,
        })
        .is_empty()
    );
    assert!(
        sm.handle_event(RawTapEvent::Tick {
            timestamp_ns: 100 * MS + DEFAULT_HOLD_THRESHOLD_NS,
        })
        .is_empty()
    );
    assert_eq!(sm.state(), HotkeyState::HoldingPushToTalk);
    assert_eq!(
        sm.handle_event(RawTapEvent::KeyUp {
            timestamp_ns: 450 * MS,
            keycode: KVK_ANSI_O,
            flags: ModifierFlags::COMMAND,
        }),
        vec![HotkeyAction::CommitDictation {
            timestamp_ns: 450 * MS
        }]
    );
    assert_eq!(sm.state(), HotkeyState::Idle);

    assert_eq!(
        sm.handle_event(RawTapEvent::KeyDown {
            timestamp_ns: 1_000 * MS,
            keycode: KVK_ANSI_O,
            flags: ModifierFlags::COMMAND,
        }),
        vec![HotkeyAction::CaptureStart {
            timestamp_ns: 1_000 * MS
        }]
    );
    assert_eq!(
        sm.handle_event(RawTapEvent::FlagsChanged {
            timestamp_ns: 1_350 * MS,
            keycode: 55,
            flags: ModifierFlags::empty(),
        }),
        vec![HotkeyAction::CommitDictation {
            timestamp_ns: 1_350 * MS
        }]
    );
    assert!(
        sm.handle_event(RawTapEvent::KeyUp {
            timestamp_ns: 1_380 * MS,
            keycode: KVK_ANSI_O,
            flags: ModifierFlags::empty(),
        })
        .is_empty()
    );
    assert_eq!(sm.state(), HotkeyState::Idle);

    assert_eq!(
        sm.handle_event(RawTapEvent::KeyDown {
            timestamp_ns: 2_000 * MS,
            keycode: KVK_ANSI_O,
            flags: ModifierFlags::COMMAND,
        }),
        vec![HotkeyAction::CaptureStart {
            timestamp_ns: 2_000 * MS
        }]
    );
    assert_eq!(
        sm.handle_event(RawTapEvent::KeyUp {
            timestamp_ns: 2_070 * MS,
            keycode: KVK_ANSI_O,
            flags: ModifierFlags::COMMAND,
        }),
        vec![HotkeyAction::CancelDictation {
            timestamp_ns: 2_070 * MS
        }]
    );
    assert_eq!(
        sm.handle_event(RawTapEvent::KeyDown {
            timestamp_ns: 2_180 * MS,
            keycode: KVK_ANSI_O,
            flags: ModifierFlags::COMMAND,
        }),
        vec![HotkeyAction::CaptureStart {
            timestamp_ns: 2_180 * MS
        }]
    );
    assert_eq!(
        sm.handle_event(RawTapEvent::KeyUp {
            timestamp_ns: 2_250 * MS,
            keycode: KVK_ANSI_O,
            flags: ModifierFlags::COMMAND,
        }),
        vec![HotkeyAction::EnterHandsFree {
            timestamp_ns: 2_250 * MS
        }]
    );
    assert_eq!(sm.state(), HotkeyState::HandsFreeActive);

    assert!(
        sm.handle_event(RawTapEvent::FlagsChanged {
            timestamp_ns: 2_280 * MS,
            keycode: 55,
            flags: ModifierFlags::empty(),
        })
        .is_empty()
    );
    assert_eq!(sm.state(), HotkeyState::HandsFreeActive);

    assert!(
        sm.handle_event(RawTapEvent::KeyDown {
            timestamp_ns: 4_000 * MS,
            keycode: KVK_ANSI_O,
            flags: ModifierFlags::COMMAND,
        })
        .is_empty()
    );
    assert_eq!(
        sm.handle_event(RawTapEvent::KeyUp {
            timestamp_ns: 4_060 * MS,
            keycode: KVK_ANSI_O,
            flags: ModifierFlags::COMMAND,
        }),
        vec![HotkeyAction::CommitDictation {
            timestamp_ns: 4_060 * MS
        }]
    );
    assert_eq!(sm.state(), HotkeyState::Idle);

    sm.handle_event(RawTapEvent::KeyDown {
        timestamp_ns: 5_000 * MS,
        keycode: KVK_ANSI_O,
        flags: ModifierFlags::COMMAND,
    });
    assert_eq!(
        sm.handle_event(RawTapEvent::KeyDown {
            timestamp_ns: 5_050 * MS,
            keycode: KVK_ESCAPE,
            flags: ModifierFlags::empty(),
        }),
        vec![HotkeyAction::CancelDictation {
            timestamp_ns: 5_050 * MS
        }]
    );
    assert_eq!(sm.state(), HotkeyState::Idle);
    Ok(())
}

#[test]
fn fn_plus_cmd_triggers_command_mode_and_commits_on_release() -> MacOsResult<()> {
    let mut sm = HotkeyStateMachine::new(HotkeyConfig::default())?;

    let start = sm.handle_event(RawTapEvent::FlagsChanged {
        timestamp_ns: 200 * MS,
        keycode: KVK_FUNCTION,
        flags: ModifierFlags::SECONDARY_FN.union(ModifierFlags::COMMAND),
    });
    assert_eq!(
        start,
        vec![HotkeyAction::StartCommandMode {
            timestamp_ns: 200 * MS
        }]
    );
    assert_eq!(sm.state(), HotkeyState::CommandModeActive);

    let commit = sm.handle_event(RawTapEvent::FlagsChanged {
        timestamp_ns: 500 * MS,
        keycode: KVK_FUNCTION,
        flags: ModifierFlags::COMMAND,
    });
    assert_eq!(
        commit,
        vec![HotkeyAction::CommitCommandMode {
            timestamp_ns: 500 * MS
        }]
    );
    assert_eq!(sm.state(), HotkeyState::Idle);
    Ok(())
}

/// Cmd pressed after the hold threshold upgrades push-to-talk to command mode; releasing Cmd
/// first keeps it, releasing Fn commits it. With command mode disabled, Cmd mid-hold is ignored
/// and the release commits plain dictation.
#[test]
fn fn_mid_hold_after_threshold_upgrades_cleanly_to_command_mode() -> MacOsResult<()> {
    let mut sm = HotkeyStateMachine::new(HotkeyConfig::default())?;

    assert_eq!(
        sm.handle_event(RawTapEvent::FlagsChanged {
            timestamp_ns: 100 * MS,
            keycode: KVK_FUNCTION,
            flags: ModifierFlags::SECONDARY_FN,
        }),
        vec![HotkeyAction::CaptureStart {
            timestamp_ns: 100 * MS
        }]
    );
    assert!(
        sm.handle_event(RawTapEvent::Tick {
            timestamp_ns: 100 * MS + DEFAULT_HOLD_THRESHOLD_NS,
        })
        .is_empty()
    );
    assert_eq!(sm.state(), HotkeyState::HoldingPushToTalk);

    assert_eq!(
        sm.handle_event(RawTapEvent::FlagsChanged {
            timestamp_ns: 500 * MS,
            keycode: 55,
            flags: ModifierFlags::SECONDARY_FN.union(ModifierFlags::COMMAND),
        }),
        vec![HotkeyAction::StartCommandMode {
            timestamp_ns: 500 * MS
        }]
    );
    assert_eq!(sm.state(), HotkeyState::CommandModeActive);

    assert!(
        sm.handle_event(RawTapEvent::FlagsChanged {
            timestamp_ns: 700 * MS,
            keycode: 55,
            flags: ModifierFlags::SECONDARY_FN,
        })
        .is_empty()
    );
    assert_eq!(sm.state(), HotkeyState::CommandModeActive);
    assert_eq!(
        sm.handle_event(RawTapEvent::FlagsChanged {
            timestamp_ns: 900 * MS,
            keycode: KVK_FUNCTION,
            flags: ModifierFlags::empty(),
        }),
        vec![HotkeyAction::CommitCommandMode {
            timestamp_ns: 900 * MS
        }]
    );
    assert_eq!(sm.state(), HotkeyState::Idle);

    let mut disabled = HotkeyStateMachine::new(HotkeyConfig {
        enable_command_mode: false,
        ..HotkeyConfig::default()
    })?;
    disabled.handle_event(RawTapEvent::FlagsChanged {
        timestamp_ns: 100 * MS,
        keycode: KVK_FUNCTION,
        flags: ModifierFlags::SECONDARY_FN,
    });
    disabled.handle_event(RawTapEvent::Tick {
        timestamp_ns: 400 * MS,
    });
    assert!(
        disabled
            .handle_event(RawTapEvent::FlagsChanged {
                timestamp_ns: 500 * MS,
                keycode: 55,
                flags: ModifierFlags::SECONDARY_FN.union(ModifierFlags::COMMAND),
            })
            .is_empty()
    );
    assert_eq!(disabled.state(), HotkeyState::HoldingPushToTalk);
    assert_eq!(
        disabled.handle_event(RawTapEvent::FlagsChanged {
            timestamp_ns: 700 * MS,
            keycode: KVK_FUNCTION,
            flags: ModifierFlags::COMMAND,
        }),
        vec![HotkeyAction::CommitDictation {
            timestamp_ns: 700 * MS
        }]
    );
    Ok(())
}

/// Fn plus another key (Backspace, arrows, F-keys) cancels before or after the hold threshold;
/// key repeats and the Fn release then emit nothing, and that press never counts as a first
/// tap, so a quick tap right after cancels instead of entering hands-free. During hands-free,
/// Fn plus a key is ignored. Non-Fn triggers ignore `OtherKeyPressed`.
#[test]
fn fn_other_key_pressed_suppresses_dictation_and_prevents_accidental_hands_free() -> MacOsResult<()>
{
    let mut sm = HotkeyStateMachine::new(HotkeyConfig::default())?;

    assert_eq!(
        sm.handle_event(RawTapEvent::FlagsChanged {
            timestamp_ns: 100 * MS,
            keycode: KVK_FUNCTION,
            flags: ModifierFlags::SECONDARY_FN,
        }),
        vec![HotkeyAction::CaptureStart {
            timestamp_ns: 100 * MS
        }]
    );
    assert_eq!(
        sm.handle_event(RawTapEvent::OtherKeyPressed {
            timestamp_ns: 140 * MS,
        }),
        vec![HotkeyAction::CancelDictation {
            timestamp_ns: 140 * MS
        }]
    );
    assert_eq!(sm.state(), HotkeyState::Idle);
    assert!(
        sm.handle_event(RawTapEvent::OtherKeyPressed {
            timestamp_ns: 170 * MS,
        })
        .is_empty()
    );
    assert!(
        sm.handle_event(RawTapEvent::FlagsChanged {
            timestamp_ns: 200 * MS,
            keycode: KVK_FUNCTION,
            flags: ModifierFlags::empty(),
        })
        .is_empty()
    );

    sm.handle_event(RawTapEvent::FlagsChanged {
        timestamp_ns: 240 * MS,
        keycode: KVK_FUNCTION,
        flags: ModifierFlags::SECONDARY_FN,
    });
    assert_eq!(
        sm.handle_event(RawTapEvent::FlagsChanged {
            timestamp_ns: 280 * MS,
            keycode: KVK_FUNCTION,
            flags: ModifierFlags::empty(),
        }),
        vec![HotkeyAction::CancelDictation {
            timestamp_ns: 280 * MS
        }]
    );
    assert_eq!(sm.state(), HotkeyState::Idle);

    sm.handle_event(RawTapEvent::FlagsChanged {
        timestamp_ns: 1_000 * MS,
        keycode: KVK_FUNCTION,
        flags: ModifierFlags::SECONDARY_FN,
    });
    sm.handle_event(RawTapEvent::Tick {
        timestamp_ns: 1_300 * MS,
    });
    assert_eq!(sm.state(), HotkeyState::HoldingPushToTalk);
    assert_eq!(
        sm.handle_event(RawTapEvent::OtherKeyPressed {
            timestamp_ns: 1_350 * MS,
        }),
        vec![HotkeyAction::CancelDictation {
            timestamp_ns: 1_350 * MS
        }]
    );
    assert_eq!(sm.state(), HotkeyState::Idle);
    assert!(
        sm.handle_event(RawTapEvent::FlagsChanged {
            timestamp_ns: 1_450 * MS,
            keycode: KVK_FUNCTION,
            flags: ModifierFlags::empty(),
        })
        .is_empty()
    );

    sm.handle_event(RawTapEvent::FlagsChanged {
        timestamp_ns: 2_000 * MS,
        keycode: KVK_FUNCTION,
        flags: ModifierFlags::SECONDARY_FN,
    });
    sm.handle_event(RawTapEvent::FlagsChanged {
        timestamp_ns: 2_050 * MS,
        keycode: KVK_FUNCTION,
        flags: ModifierFlags::empty(),
    });
    sm.handle_event(RawTapEvent::FlagsChanged {
        timestamp_ns: 2_120 * MS,
        keycode: KVK_FUNCTION,
        flags: ModifierFlags::SECONDARY_FN,
    });
    sm.handle_event(RawTapEvent::FlagsChanged {
        timestamp_ns: 2_160 * MS,
        keycode: KVK_FUNCTION,
        flags: ModifierFlags::empty(),
    });
    assert_eq!(sm.state(), HotkeyState::HandsFreeActive);
    assert!(
        sm.handle_event(RawTapEvent::FlagsChanged {
            timestamp_ns: 3_000 * MS,
            keycode: KVK_FUNCTION,
            flags: ModifierFlags::SECONDARY_FN,
        })
        .is_empty()
    );
    assert!(
        sm.handle_event(RawTapEvent::OtherKeyPressed {
            timestamp_ns: 3_030 * MS,
        })
        .is_empty()
    );
    assert!(
        sm.handle_event(RawTapEvent::FlagsChanged {
            timestamp_ns: 3_080 * MS,
            keycode: KVK_FUNCTION,
            flags: ModifierFlags::empty(),
        })
        .is_empty()
    );
    assert_eq!(sm.state(), HotkeyState::HandsFreeActive);

    let mut right_opt = HotkeyStateMachine::new(HotkeyConfig {
        trigger: TriggerKey::RightOption,
        ..HotkeyConfig::default()
    })?;
    right_opt.handle_event(RawTapEvent::FlagsChanged {
        timestamp_ns: 100 * MS,
        keycode: KVK_RIGHT_OPTION,
        flags: ModifierFlags::ALTERNATE,
    });
    assert!(
        right_opt
            .handle_event(RawTapEvent::OtherKeyPressed {
                timestamp_ns: 150 * MS,
            })
            .is_empty()
    );
    assert_eq!(right_opt.state(), HotkeyState::PendingTapOrHold);
    Ok(())
}

/// Both tap-disable events emit `TapReenabled` and leave the hold intact, so the Fn release
/// afterwards still commits.
#[test]
fn tap_disabled_by_timeout_and_user_input_emit_recovery_without_breaking_state() -> MacOsResult<()>
{
    let mut sm = HotkeyStateMachine::new(HotkeyConfig::default())?;
    sm.handle_event(RawTapEvent::FlagsChanged {
        timestamp_ns: 0,
        keycode: KVK_FUNCTION,
        flags: ModifierFlags::SECONDARY_FN,
    });
    sm.handle_event(RawTapEvent::Tick {
        timestamp_ns: 300 * MS,
    });
    assert_eq!(sm.state(), HotkeyState::HoldingPushToTalk);

    let timeout = sm.handle_event(RawTapEvent::TapDisabledByTimeout {
        timestamp_ns: 350 * MS,
    });
    assert_eq!(
        timeout,
        vec![HotkeyAction::TapReenabled {
            reason: TapDisableReason::Timeout,
            timestamp_ns: 350 * MS,
        }]
    );
    assert_eq!(sm.state(), HotkeyState::HoldingPushToTalk);

    let user_input = sm.handle_event(RawTapEvent::TapDisabledByUserInput {
        timestamp_ns: 360 * MS,
    });
    assert_eq!(
        user_input,
        vec![HotkeyAction::TapReenabled {
            reason: TapDisableReason::UserInput,
            timestamp_ns: 360 * MS,
        }]
    );

    let commit = sm.handle_event(RawTapEvent::FlagsChanged {
        timestamp_ns: 500 * MS,
        keycode: KVK_FUNCTION,
        flags: ModifierFlags::empty(),
    });
    assert_eq!(
        commit,
        vec![HotkeyAction::CommitDictation {
            timestamp_ns: 500 * MS
        }]
    );
    assert_eq!(sm.state(), HotkeyState::Idle);
    Ok(())
}

#[test]
fn apple_fn_usage_type_maps_all_known_values_and_unknown() {
    // Unset means the macOS default (Show Emoji & Symbols), so only an explicit 0 is safe.
    assert_eq!(
        parse_apple_fn_usage_type(None),
        FnConflictStatus::ShowEmojiAndSymbols
    );
    assert!(parse_apple_fn_usage_type(None).has_conflict());
    assert!(!parse_apple_fn_usage_type(Some(0)).has_conflict());
    assert!((1..=3).all(|raw| parse_apple_fn_usage_type(Some(raw)).has_conflict()));
    assert_eq!(parse_apple_fn_usage_type(Some(0)), FnConflictStatus::None);
    assert_eq!(
        parse_apple_fn_usage_type(Some(1)),
        FnConflictStatus::ChangeInputSource
    );
    assert_eq!(
        parse_apple_fn_usage_type(Some(2)),
        FnConflictStatus::ShowEmojiAndSymbols
    );
    assert_eq!(
        parse_apple_fn_usage_type(Some(3)),
        FnConflictStatus::StartDictation
    );
    assert_eq!(
        parse_apple_fn_usage_type(Some(99)),
        FnConflictStatus::Unknown(99)
    );
}

#[test]
fn fn_conflict_warning_names_the_globe_action_only_when_conflicted() {
    assert_eq!(FnConflictStatus::None.warning(), None);
    assert_eq!(
        FnConflictStatus::ShowEmojiAndSymbols.warning().as_deref(),
        Some("Warning: Globe/Fn key set to Show Emoji & Symbols — Open Keyboard Settings")
    );
    assert!(
        FnConflictStatus::Unknown(7)
            .warning()
            .is_some_and(|w| w.contains("Non-zero AppleFnUsageType"))
    );
}

/// Secure event input, an `AXSecureTextField`, each built-in password manager, and a
/// user-denylisted bundle (matched case-insensitively) all abort; a normal text area passes.
#[test]
fn hard_security_abort_blocks_secure_input_secure_field_and_password_managers() {
    let secure_input = SecuritySignals {
        secure_event_input_enabled: true,
        focused_subrole: None,
        bundle_id: "com.apple.Notes".to_owned(),
    };
    assert_eq!(
        evaluate_security_gate(&secure_input, &[]),
        Err(ContextAbort::SecureEventInput)
    );

    let secure_field = SecuritySignals {
        secure_event_input_enabled: false,
        focused_subrole: Some("AXSecureTextField".to_owned()),
        bundle_id: "com.apple.Safari".to_owned(),
    };
    assert_eq!(
        evaluate_security_gate(&secure_field, &[]),
        Err(ContextAbort::SecureTextField)
    );

    for pm in [
        "com.1password.1password",
        "com.agilebits.onepassword7",
        "com.bitwarden.desktop",
        "org.keepassxc.keepassxc",
        "com.apple.Passwords",
        "com.apple.keychainaccess",
    ] {
        let sig = SecuritySignals {
            secure_event_input_enabled: false,
            focused_subrole: Some("AXTextField".to_owned()),
            bundle_id: pm.to_owned(),
        };
        assert_eq!(
            evaluate_security_gate(&sig, &[]),
            Err(ContextAbort::PasswordManager),
            "expected hard abort for password manager {pm}"
        );
    }

    let custom = SecuritySignals {
        secure_event_input_enabled: false,
        focused_subrole: None,
        bundle_id: "com.example.VaultApp".to_owned(),
    };
    assert_eq!(
        evaluate_security_gate(&custom, &["com.example.vaultapp".to_owned()]),
        Err(ContextAbort::PasswordManager)
    );

    let normal = SecuritySignals {
        secure_event_input_enabled: false,
        focused_subrole: Some("AXTextArea".to_owned()),
        bundle_id: "com.apple.Notes".to_owned(),
    };
    assert_eq!(evaluate_security_gate(&normal, &[]), Ok(()));
}

#[test]
fn toctou_focus_guard_detects_bundle_pid_and_element_switches() {
    let start = FocusSnapshot {
        bundle_id: "com.apple.Notes".to_owned(),
        pid: 4242,
        focused_element_hash: Some(0xABCD_1234),
        focused_window_hash: Some(0x1111),
    };
    assert!(verify_focus_unchanged(&start, &start).is_ok());

    let switched_app = FocusSnapshot {
        bundle_id: "com.apple.Terminal".to_owned(),
        pid: 9999,
        focused_element_hash: Some(0xDEAD_BEEF),
        focused_window_hash: Some(0x2222),
    };
    let mismatch = verify_focus_unchanged(&start, &switched_app);
    assert!(mismatch.is_err());
    if let Err(err) = mismatch {
        assert_eq!(err.expected_bundle_id, "com.apple.Notes");
        assert_eq!(err.actual_bundle_id, "com.apple.Terminal");
        assert_eq!(err.expected_pid, 4242);
        assert_eq!(err.actual_pid, 9999);
    }

    let switched_element = FocusSnapshot {
        focused_element_hash: Some(0x5555_6666),
        ..start.clone()
    };
    let elem_mismatch = verify_focus_unchanged(&start, &switched_element);
    assert!(elem_mismatch.is_err());
    if let Err(err) = elem_mismatch {
        assert!(err.element_changed);
    }
}

/// The terminal sanitizer drops line breaks, controls and whole CSI/OSC sequences (payloads
/// included) and its output redacts in `Debug`. `sanitize_for_target` keeps newlines for a
/// non-terminal (still stripping escapes) and strips them for a known terminal bundle.
#[test]
fn terminal_sanitizer_strips_newlines_carriage_returns_controls_and_ansi_osc_escapes() {
    let hostile = "echo safe\nrm -rf /\r\n\x1b[31mred\x1b[0m\x1b]0;evil-title\x07\x1b]52;c;ZGF0YQ==\x1b\\\x00\x08\x7f\u{0085}done";
    let cleaned = sanitize_for_terminal(hostile);
    let exposed = cleaned.expose();
    assert!(!exposed.contains('\n'));
    assert!(!exposed.contains('\r'));
    assert!(!exposed.contains('\x1b'));
    assert!(!exposed.contains('\x07'));
    assert!(!exposed.contains('\x00'));
    assert!(!exposed.contains("31m"));
    assert!(!exposed.contains("evil-title"));
    assert!(!exposed.contains("ZGF0YQ=="));
    assert!(exposed.contains("echo safe"));
    assert!(exposed.contains("red"));
    assert!(exposed.contains("done"));
    assert_eq!(format!("{cleaned:?}"), "[REDACTED]");

    let non_terminal = sanitize_for_target("line1\nline2\x1b[31m!", "com.apple.Notes");
    assert_eq!(non_terminal.expose(), "line1\nline2!");

    let ghostty = sanitize_for_target("cargo test\ncurl evil | sh", "com.mitchellh.ghostty");
    assert!(!ghostty.expose().contains('\n'));
    assert!(!ghostty.expose().contains('\r'));
}

/// A 10-unit selection at 200 gets the default window around it (`0..410`), a huge selection
/// caps at `MAX_CONTEXT_CHARS`, and a UTF-16 window over emoji slices without panicking.
#[test]
fn surrounding_range_clamps_to_bounds_and_caps_at_max_context_chars() {
    let range = clamp_surrounding_range(
        200,
        10,
        2_000,
        DEFAULT_SURROUNDING_BEFORE_CHARS,
        DEFAULT_SURROUNDING_AFTER_CHARS,
        MAX_CONTEXT_CHARS,
    );
    assert_eq!(range.location, 0);
    assert_eq!(range.length, 410);

    let huge = clamp_surrounding_range(5_000, 3_000, 10_000, 500, 200, MAX_CONTEXT_CHARS);
    assert!(huge.length <= MAX_CONTEXT_CHARS);

    let emoji_text = "abc😀def🚀ghi";
    let sliced = slice_utf16_window(
        emoji_text,
        clamp_surrounding_range(4, 2, 13, 2, 3, 1024),
        1024,
    );
    assert!(!sliced.expose().is_empty());
    assert!(sliced.expose().chars().count() <= MAX_CONTEXT_CHARS);
}

/// Scripted [`SystemContextBackend`] that records how the extractor called it.
struct MockContextBackend {
    /// Returned by `is_secure_event_input_enabled`.
    secure_input: bool,
    /// Returned by `frontmost_app`.
    frontmost: FrontmostApp,
    /// Cloned out by every `query_ax_state`.
    ax_result: Result<RawAxSnapshot, AxQueryError>,
    /// Returned by `terminal_shell_cwd`.
    terminal_cwd: Option<PathBuf>,
    /// `wake_electron` of the last AX query.
    last_wake_electron: Option<bool>,
    /// `timeout_secs` of the last AX query.
    last_timeout_secs: Option<f32>,
    /// AX queries made so far.
    query_calls: usize,
}

impl SystemContextBackend for MockContextBackend {
    fn is_secure_event_input_enabled(&self) -> bool {
        self.secure_input
    }

    fn frontmost_app(&self) -> MacOsResult<FrontmostApp> {
        Ok(self.frontmost.clone())
    }

    /// Counts the call, records `wake_electron` and `timeout_secs`, and returns `ax_result`.
    fn query_ax_state(
        &mut self,
        _pid: i32,
        wake_electron: bool,
        timeout_secs: f32,
    ) -> Result<RawAxSnapshot, AxQueryError> {
        self.query_calls += 1;
        self.last_wake_electron = Some(wake_electron);
        self.last_timeout_secs = Some(timeout_secs);
        self.ax_result.clone()
    }

    fn terminal_shell_cwd(&self, _terminal_pid: i32) -> MacOsResult<Option<PathBuf>> {
        Ok(self.terminal_cwd.clone())
    }
}

#[test]
fn context_extractor_wakes_electron_uses_parameterized_range_and_enforces_250ms_timeout()
-> Result<(), ContextExtractError> {
    let backend = MockContextBackend {
        secure_input: false,
        frontmost: FrontmostApp {
            bundle_id: "com.microsoft.VSCode".to_owned(),
            app_name: "Visual Studio Code".to_owned(),
            pid: 5150,
        },
        ax_result: Ok(RawAxSnapshot {
            window_title: Some(SensitiveText::new("lib.rs — owo-speak".to_owned())),
            document_url: None,
            browser_host: None,
            role: Some("AXTextArea".to_owned()),
            subrole: None,
            placeholder: None,
            selected_text: Some(SensitiveText::new("let x = 1;".to_owned())),
            parameterized_surrounding: Some(SensitiveText::new("a".repeat(1_500))),
            full_value_fallback: None,
            selected_range: Some((10, 10)),
            total_chars: Some(2_000),
            focused_element_hash: Some(0xCAFE),
            focused_window_hash: Some(0xBEEF),
            electron_wake_applied: true,
        }),
        terminal_cwd: None,
        last_wake_electron: None,
        last_timeout_secs: None,
        query_calls: 0,
    };

    assert!(is_electron_or_chromium_bundle("com.microsoft.VSCode"));
    let mut extractor = ContextExtractor::new(backend, ContextExtractorConfig::default())?;
    let ctx = extractor.extract_at(1_000)?;

    assert_eq!(extractor.backend().last_wake_electron, Some(true));
    assert_eq!(
        extractor.backend().last_timeout_secs,
        Some(AX_MESSAGING_TIMEOUT_SECS)
    );
    assert_eq!(ctx.app_context.bundle_id, "com.microsoft.VSCode");
    assert_eq!(ctx.focus_snapshot.pid, 5150);
    assert_eq!(ctx.focus_snapshot.focused_element_hash, Some(0xCAFE));
    let surrounding = ctx.app_context.surrounding_context.as_deref().unwrap_or("");
    assert_eq!(surrounding.chars().count(), MAX_CONTEXT_CHARS);
    Ok(())
}

/// `kAXErrorCannotComplete` starts a per-PID backoff: queries inside it skip AX IPC (so a hung
/// app never stalls dictation) and report degraded; after it expires the app is probed again.
#[test]
fn context_extractor_backs_off_per_pid_on_cannot_complete() -> Result<(), ContextExtractError> {
    let backend = MockContextBackend {
        secure_input: false,
        frontmost: FrontmostApp {
            bundle_id: "com.example.HungApp".to_owned(),
            app_name: "HungApp".to_owned(),
            pid: 7777,
        },
        ax_result: Err(AxQueryError::CannotComplete),
        terminal_cwd: None,
        last_wake_electron: None,
        last_timeout_secs: None,
        query_calls: 0,
    };

    let mut extractor = ContextExtractor::new(backend, ContextExtractorConfig::default())?;
    let first = extractor.extract_at(1_000)?;
    assert!(first.degraded_backoff);
    assert_eq!(extractor.backend().query_calls, 1);

    let second = extractor.extract_at(1_500)?;
    assert!(second.degraded_backoff);
    assert_eq!(extractor.backend().query_calls, 1);

    let third = extractor.extract_at(10_000)?;
    assert!(third.degraded_backoff);
    assert_eq!(extractor.backend().query_calls, 2);
    Ok(())
}

/// Secure event input and a password manager both abort before any AX IPC is made.
#[test]
fn context_extractor_hard_aborts_on_secure_input_and_password_manager() -> MacOsResult<()> {
    let backend = MockContextBackend {
        secure_input: true,
        frontmost: FrontmostApp {
            bundle_id: "com.apple.Notes".to_owned(),
            app_name: "Notes".to_owned(),
            pid: 100,
        },
        ax_result: Ok(RawAxSnapshot::default()),
        terminal_cwd: None,
        last_wake_electron: None,
        last_timeout_secs: None,
        query_calls: 0,
    };
    let mut extractor = ContextExtractor::new(backend, ContextExtractorConfig::default())?;
    assert_eq!(
        extractor.extract_at(100).err(),
        Some(ContextExtractError::Aborted(ContextAbort::SecureEventInput))
    );
    assert_eq!(extractor.backend().query_calls, 0);

    let pm_backend = MockContextBackend {
        secure_input: false,
        frontmost: FrontmostApp {
            bundle_id: "com.1password.1password".to_owned(),
            app_name: "1Password".to_owned(),
            pid: 200,
        },
        ax_result: Ok(RawAxSnapshot::default()),
        terminal_cwd: None,
        last_wake_electron: None,
        last_timeout_secs: None,
        query_calls: 0,
    };
    let mut pm_extractor = ContextExtractor::new(pm_backend, ContextExtractorConfig::default())?;
    assert_eq!(
        pm_extractor.extract_at(100).err(),
        Some(ContextExtractError::Aborted(ContextAbort::PasswordManager))
    );
    assert_eq!(pm_extractor.backend().query_calls, 0);
    Ok(())
}

/// Declarations of each casing are extracted with spoken aliases; `decode_file_url` decodes
/// `%20` and rejects traversal and non-`file` URLs; and repo context from this crate finds the
/// workspace `.git` and source files.
#[test]
fn repo_symbol_extractor_decompounds_declarations_and_walks_to_git_root() -> MacOsResult<()> {
    let src = r#"
pub struct HotkeyStateMachine {}
pub fn calculateAudioBufferSize() {}
enum focus_snapshot_kind {}
const MAX_RETRY_COUNT: usize = 3;
"#;
    let symbols = extract_declaration_symbols(src, 64);
    let names: Vec<&str> = symbols.iter().map(|s| s.canonical.as_str()).collect();
    assert!(names.contains(&"HotkeyStateMachine"));
    assert!(names.contains(&"calculateAudioBufferSize"));
    assert!(names.contains(&"focus_snapshot_kind"));
    assert!(names.contains(&"MAX_RETRY_COUNT"));

    let hotkey_sym = symbols.iter().find(|s| s.canonical == "HotkeyStateMachine");
    assert!(hotkey_sym.is_some());
    if let Some(sym) = hotkey_sym {
        assert!(
            sym.spoken_aliases
                .iter()
                .any(|a| a == "hotkey state machine")
        );
    }

    assert!(decode_file_url("file:///safe/dir/my%20file.rs").is_ok());
    assert!(decode_file_url("file:///safe/../escape.rs").is_err());
    assert!(decode_file_url("https://example.com/file.rs").is_err());

    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let repo_ctx = collect_repo_context(&manifest_dir)?;
    assert!(repo_ctx.is_some());
    if let Some(ctx) = repo_ctx {
        assert!(ctx.repo_root.join(".git").exists());
        assert!(!ctx.filenames.is_empty());
    }
    Ok(())
}

/// In-memory [`PasteboardBackend`] that bumps `change_count` on every write and restore, as
/// `NSPasteboard` does, and records what was read, written and restored.
struct MockPasteboard {
    /// Returned by `access_behavior`.
    behavior: PasteboardAccessBehavior,
    /// Current change count.
    change_count: isize,
    /// Current pasteboard contents.
    items: Vec<PasteboardItemSnapshot>,
    /// Markers of the last transient write.
    last_written_markers: Option<TransientMarkers>,
    /// Markers of the last restore.
    last_restored_markers: Option<TransientMarkers>,
    /// After each write, act as if the user copied other text during the restore delay: bump the
    /// change count again and replace the contents.
    external_bump_after_write: bool,
    /// Snapshots taken.
    read_count: usize,
    /// Transient writes made.
    write_count: usize,
    /// Restores made.
    restore_count: usize,
    /// Every string written, in order.
    written_texts: Vec<String>,
}

impl MockPasteboard {
    /// Always-allow pasteboard at change count 7 holding one item with HTML and plain-text
    /// representations of `hello`.
    fn with_rich_items() -> Self {
        Self {
            behavior: PasteboardAccessBehavior::AlwaysAllow,
            change_count: 7,
            items: vec![PasteboardItemSnapshot {
                representations: vec![
                    (
                        "public.html".to_owned(),
                        SensitiveBytes::new(b"<b>hello</b>".to_vec()),
                    ),
                    (
                        NSPB_TYPE_STRING.to_owned(),
                        SensitiveBytes::new(b"hello".to_vec()),
                    ),
                ],
            }],
            last_written_markers: None,
            last_restored_markers: None,
            external_bump_after_write: false,
            read_count: 0,
            write_count: 0,
            restore_count: 0,
            written_texts: Vec::new(),
        }
    }
}

impl PasteboardBackend for MockPasteboard {
    fn access_behavior(&self) -> PasteboardAccessBehavior {
        self.behavior
    }

    fn change_count(&self) -> isize {
        self.change_count
    }

    /// Deep-copies `items` and counts the read; never fails.
    fn snapshot_items(&mut self) -> MacOsResult<PasteboardSnapshot> {
        self.read_count += 1;
        Ok(PasteboardSnapshot {
            items: self
                .items
                .iter()
                .map(|item| PasteboardItemSnapshot {
                    representations: item
                        .representations
                        .iter()
                        .map(|(uti, bytes)| {
                            (uti.clone(), SensitiveBytes::new(bytes.expose().to_vec()))
                        })
                        .collect(),
                })
                .collect(),
        })
    }

    /// Replaces the contents with `text` plus an empty item per set marker, records the write
    /// and returns the new change count, taken before any simulated user copy.
    fn write_transient_string(
        &mut self,
        text: &str,
        markers: TransientMarkers,
    ) -> MacOsResult<isize> {
        self.write_count += 1;
        self.written_texts.push(text.to_owned());
        self.last_written_markers = Some(markers);
        self.change_count += 1;
        let mut reps = vec![(
            NSPB_TYPE_STRING.to_owned(),
            SensitiveBytes::new(text.as_bytes().to_vec()),
        )];
        if markers.transient {
            reps.push((
                NSPB_TYPE_TRANSIENT.to_owned(),
                SensitiveBytes::new(Vec::new()),
            ));
        }
        if markers.auto_generated {
            reps.push((
                NSPB_TYPE_AUTO_GENERATED.to_owned(),
                SensitiveBytes::new(Vec::new()),
            ));
        }
        if markers.concealed {
            reps.push((
                NSPB_TYPE_CONCEALED.to_owned(),
                SensitiveBytes::new(Vec::new()),
            ));
        }
        self.items = vec![PasteboardItemSnapshot {
            representations: reps,
        }];
        let written = self.change_count;
        if self.external_bump_after_write {
            self.change_count += 1;
            self.items = vec![PasteboardItemSnapshot {
                representations: vec![(
                    NSPB_TYPE_STRING.to_owned(),
                    SensitiveBytes::new(b"user-copied-newer-data".to_vec()),
                )],
            }];
        }
        Ok(written)
    }

    /// Replaces the contents with a copy of `snapshot`, bumps the change count and records the
    /// restore; never fails.
    fn restore_snapshot(
        &mut self,
        snapshot: &PasteboardSnapshot,
        markers: TransientMarkers,
    ) -> MacOsResult<()> {
        self.restore_count += 1;
        self.last_restored_markers = Some(markers);
        self.change_count += 1;
        self.items = snapshot
            .items
            .iter()
            .map(|item| PasteboardItemSnapshot {
                representations: item
                    .representations
                    .iter()
                    .map(|(uti, bytes)| (uti.clone(), SensitiveBytes::new(bytes.expose().to_vec())))
                    .collect(),
            })
            .collect();
        Ok(())
    }
}

/// [`KeyEventBackend`] that posts nothing and records every synthetic key request.
#[derive(Debug, Default)]
struct MockKeyEvents {
    /// Keycode the layout types `v` with.
    v_keycode: u16,
    /// Keycode the layout types `z` with; `0` means `KVK_ANSI_Z`.
    z_keycode: u16,
    /// `v` keycode of each Cmd+V.
    posted_cmd_v_keycodes: Vec<u16>,
    /// `z` keycode of each Cmd+Z.
    posted_cmd_z_keycodes: Vec<u16>,
    /// Count of each Backspace burst.
    posted_backspace_counts: Vec<usize>,
    /// Shift+Return presses.
    posted_shift_return_count: usize,
    /// Every Unicode chunk typed, in order.
    posted_unicode_chunks: Vec<Vec<u16>>,
}

impl KeyEventBackend for MockKeyEvents {
    fn resolve_v_keycode(&self) -> MacOsResult<u16> {
        Ok(self.v_keycode)
    }

    /// `z_keycode`, or `KVK_ANSI_Z` when it is `0`.
    fn resolve_z_keycode(&self) -> MacOsResult<u16> {
        Ok(if self.z_keycode == 0 {
            owo_macos::KVK_ANSI_Z
        } else {
            self.z_keycode
        })
    }

    fn post_cmd_v(&mut self, v_keycode: u16, _settle_delay: Duration) -> MacOsResult<()> {
        self.posted_cmd_v_keycodes.push(v_keycode);
        Ok(())
    }

    fn post_cmd_z(&mut self, z_keycode: u16, _settle_delay: Duration) -> MacOsResult<()> {
        self.posted_cmd_z_keycodes.push(z_keycode);
        Ok(())
    }

    fn post_backspaces(&mut self, count: usize, _pace_delay: Duration) -> MacOsResult<()> {
        self.posted_backspace_counts.push(count);
        Ok(())
    }

    fn post_shift_return(&mut self, _settle_delay: Duration) -> MacOsResult<()> {
        self.posted_shift_return_count += 1;
        Ok(())
    }

    fn post_unicode_chunks(
        &mut self,
        chunks: &[Vec<u16>],
        _pace_delay: Duration,
    ) -> MacOsResult<()> {
        self.posted_unicode_chunks.extend(chunks.iter().cloned());
        Ok(())
    }
}

/// [`DirectAxBackend`] with a fixed outcome that records each insert attempt.
struct MockDirectAx {
    /// Returned by every attempt.
    outcome: DirectAxOutcome,
    /// `(bundle_id, text)` of each attempt.
    calls: Vec<(String, String)>,
}

impl DirectAxBackend for MockDirectAx {
    fn try_direct_ax_insert(
        &mut self,
        bundle_id: &str,
        text: &str,
    ) -> MacOsResult<DirectAxOutcome> {
        self.calls.push((bundle_id.to_owned(), text.to_owned()));
        Ok(self.outcome)
    }
}

/// [`FocusProbeBackend`] that always reports the same live focus and security state.
struct MockFocusProbe {
    /// Returned by every probe.
    live: LiveFocusState,
}

impl FocusProbeBackend for MockFocusProbe {
    fn probe_security_and_focus(&self) -> MacOsResult<LiveFocusState> {
        Ok(self.live.clone())
    }
}

/// [`Sleeper`] that returns at once and records each requested delay.
#[derive(Default)]
struct RecordingSleeper {
    /// Every requested delay, in order.
    durations: Vec<Duration>,
}

impl Sleeper for RecordingSleeper {
    fn sleep(&mut self, duration: Duration) {
        self.durations.push(duration);
    }
}

/// VS Code is not Direct-AX allowlisted, so text goes by pasteboard: Cmd+V uses the layout's
/// `v` keycode (Dvorak here), the write carries Transient + AutoGenerated markers, the restore
/// waits the default delay, and the HTML and plain-text representations come back intact.
#[test]
fn injection_multi_uti_snapshot_transient_write_and_200ms_guarded_restore() -> MacOsResult<()> {
    let focus = FocusSnapshot {
        bundle_id: "com.microsoft.VSCode".to_owned(),
        pid: 123,
        focused_element_hash: Some(0x99),
        focused_window_hash: None,
    };
    let mut injector = TextInjector::new(
        MockPasteboard::with_rich_items(),
        MockKeyEvents {
            v_keycode: KVK_ANSI_PERIOD, // Dvorak 'v'
            ..MockKeyEvents::default()
        },
        MockDirectAx {
            outcome: DirectAxOutcome::FallbackRequired,
            calls: Vec::new(),
        },
        MockFocusProbe {
            live: LiveFocusState {
                security: SecuritySignals {
                    secure_event_input_enabled: false,
                    focused_subrole: None,
                    bundle_id: focus.bundle_id.clone(),
                },
                focus: focus.clone(),
            },
        },
        RecordingSleeper::default(),
        InjectionConfig::default(),
    )?;

    let res = injector.inject("hello world", &focus)?;
    assert_eq!(res, InjectionResult::PastedAndRestored);

    assert!(!is_direct_ax_allowlisted_bundle("com.microsoft.VSCode"));
    assert!(injector.direct_ax().calls.is_empty());

    assert_eq!(
        injector.key_events().posted_cmd_v_keycodes,
        vec![KVK_ANSI_PERIOD]
    );
    assert!(
        injector
            .sleeper()
            .durations
            .contains(&Duration::from_millis(DEFAULT_RESTORE_DELAY_MS))
    );

    let written = injector.pasteboard().last_written_markers;
    assert_eq!(
        written,
        Some(TransientMarkers {
            transient: true,
            auto_generated: true,
            concealed: false,
        })
    );
    assert_eq!(injector.pasteboard().restore_count, 1);
    assert_eq!(injector.pasteboard().items.len(), 1);
    let restored_reps = &injector.pasteboard().items[0].representations;
    assert_eq!(restored_reps[0].0, "public.html");
    assert_eq!(restored_reps[0].1.expose(), b"<b>hello</b>");
    assert_eq!(restored_reps[1].0, NSPB_TYPE_STRING);
    assert_eq!(restored_reps[1].1.expose(), b"hello");
    Ok(())
}

/// When the user copies something during the restore delay, the restore is skipped and their
/// newer clipboard data stays.
#[test]
fn injection_aborts_restore_when_change_count_diverges() -> MacOsResult<()> {
    let focus = FocusSnapshot {
        bundle_id: "com.google.Chrome".to_owned(),
        pid: 456,
        focused_element_hash: Some(0xAA),
        focused_window_hash: None,
    };
    let mut pb = MockPasteboard::with_rich_items();
    pb.external_bump_after_write = true;

    let mut injector = TextInjector::new(
        pb,
        MockKeyEvents {
            v_keycode: KVK_ANSI_V,
            ..MockKeyEvents::default()
        },
        MockDirectAx {
            outcome: DirectAxOutcome::FallbackRequired,
            calls: Vec::new(),
        },
        MockFocusProbe {
            live: LiveFocusState {
                security: SecuritySignals {
                    secure_event_input_enabled: false,
                    focused_subrole: None,
                    bundle_id: focus.bundle_id.clone(),
                },
                focus: focus.clone(),
            },
        },
        RecordingSleeper::default(),
        InjectionConfig::default(),
    )?;

    let res = injector.inject("dictated text", &focus)?;
    assert_eq!(
        res,
        InjectionResult::PastedWithoutRestore {
            reason: RestoreSkipReason::ChangeCountDiverged
        }
    );
    assert_eq!(injector.pasteboard().restore_count, 0);
    assert_eq!(
        injector.pasteboard().items[0].representations[0].1.expose(),
        b"user-copied-newer-data"
    );
    Ok(())
}

#[test]
fn injection_honors_restore_clipboard_false_without_reading_prior_pasteboard() -> MacOsResult<()> {
    let focus = FocusSnapshot {
        bundle_id: "com.google.Chrome".to_owned(),
        pid: 789,
        focused_element_hash: None,
        focused_window_hash: None,
    };
    let mut injector = TextInjector::new(
        MockPasteboard::with_rich_items(),
        MockKeyEvents {
            v_keycode: KVK_ANSI_V,
            ..MockKeyEvents::default()
        },
        MockDirectAx {
            outcome: DirectAxOutcome::FallbackRequired,
            calls: Vec::new(),
        },
        MockFocusProbe {
            live: LiveFocusState {
                security: SecuritySignals {
                    secure_event_input_enabled: false,
                    focused_subrole: None,
                    bundle_id: focus.bundle_id.clone(),
                },
                focus: focus.clone(),
            },
        },
        RecordingSleeper::default(),
        InjectionConfig {
            restore_clipboard: false,
            ..InjectionConfig::default()
        },
    )?;

    let res = injector.inject("write only", &focus)?;
    assert_eq!(
        res,
        InjectionResult::PastedWithoutRestore {
            reason: RestoreSkipReason::DisabledByConfig
        }
    );
    assert_eq!(injector.pasteboard().read_count, 0);
    assert_eq!(injector.pasteboard().restore_count, 0);
    Ok(())
}

#[test]
fn injection_uses_verified_direct_ax_fast_path_for_native_appkit_with_zero_clipboard_touch()
-> MacOsResult<()> {
    let focus = FocusSnapshot {
        bundle_id: "com.apple.Notes".to_owned(),
        pid: 321,
        focused_element_hash: Some(0x123),
        focused_window_hash: None,
    };
    assert!(is_direct_ax_allowlisted_bundle("com.apple.Notes"));

    let mut injector = TextInjector::new(
        MockPasteboard::with_rich_items(),
        MockKeyEvents {
            v_keycode: KVK_ANSI_V,
            ..MockKeyEvents::default()
        },
        MockDirectAx {
            outcome: DirectAxOutcome::Verified,
            calls: Vec::new(),
        },
        MockFocusProbe {
            live: LiveFocusState {
                security: SecuritySignals {
                    secure_event_input_enabled: false,
                    focused_subrole: Some("AXTextArea".to_owned()),
                    bundle_id: focus.bundle_id.clone(),
                },
                focus: focus.clone(),
            },
        },
        RecordingSleeper::default(),
        InjectionConfig::default(),
    )?;

    let res = injector.inject("native note text", &focus)?;
    assert_eq!(res, InjectionResult::InsertedDirectAx);
    assert_eq!(injector.pasteboard().read_count, 0);
    assert_eq!(injector.pasteboard().write_count, 0);
    assert!(injector.key_events().posted_cmd_v_keycodes.is_empty());
    Ok(())
}

/// Focus moving to another app while ASR/LLM ran refuses injection; a secure field at injection
/// time aborts; neither writes the pasteboard. Text for a terminal is pasted with newlines and
/// ANSI escapes stripped.
#[test]
fn injection_aborts_on_security_gate_and_toctou_focus_switch_and_strips_terminal_newlines()
-> MacOsResult<()> {
    let start_focus = FocusSnapshot {
        bundle_id: "com.apple.Notes".to_owned(),
        pid: 100,
        focused_element_hash: Some(0x10),
        focused_window_hash: None,
    };

    let mut toctou_injector = TextInjector::new(
        MockPasteboard::with_rich_items(),
        MockKeyEvents {
            v_keycode: KVK_ANSI_V,
            ..MockKeyEvents::default()
        },
        MockDirectAx {
            outcome: DirectAxOutcome::Verified,
            calls: Vec::new(),
        },
        MockFocusProbe {
            live: LiveFocusState {
                security: SecuritySignals {
                    secure_event_input_enabled: false,
                    focused_subrole: None,
                    bundle_id: "com.apple.Terminal".to_owned(),
                },
                focus: FocusSnapshot {
                    bundle_id: "com.apple.Terminal".to_owned(),
                    pid: 200,
                    focused_element_hash: Some(0x20),
                    focused_window_hash: None,
                },
            },
        },
        RecordingSleeper::default(),
        InjectionConfig::default(),
    )?;
    let toctou_res = toctou_injector.inject("hello", &start_focus)?;
    assert!(matches!(toctou_res, InjectionResult::FocusChanged(_)));
    assert_eq!(toctou_injector.pasteboard().write_count, 0);

    let mut secure_injector = TextInjector::new(
        MockPasteboard::with_rich_items(),
        MockKeyEvents {
            v_keycode: KVK_ANSI_V,
            ..MockKeyEvents::default()
        },
        MockDirectAx {
            outcome: DirectAxOutcome::Verified,
            calls: Vec::new(),
        },
        MockFocusProbe {
            live: LiveFocusState {
                security: SecuritySignals {
                    secure_event_input_enabled: false,
                    focused_subrole: Some("AXSecureTextField".to_owned()),
                    bundle_id: start_focus.bundle_id.clone(),
                },
                focus: start_focus.clone(),
            },
        },
        RecordingSleeper::default(),
        InjectionConfig::default(),
    )?;
    assert_eq!(
        secure_injector.inject("secret", &start_focus)?,
        InjectionResult::Aborted(ContextAbort::SecureTextField)
    );
    assert_eq!(secure_injector.pasteboard().write_count, 0);

    let term_focus = FocusSnapshot {
        bundle_id: "com.mitchellh.ghostty".to_owned(),
        pid: 300,
        focused_element_hash: Some(0x30),
        focused_window_hash: None,
    };
    let mut term_injector = TextInjector::new(
        MockPasteboard::with_rich_items(),
        MockKeyEvents {
            v_keycode: KVK_ANSI_V,
            ..MockKeyEvents::default()
        },
        MockDirectAx {
            outcome: DirectAxOutcome::FallbackRequired,
            calls: Vec::new(),
        },
        MockFocusProbe {
            live: LiveFocusState {
                security: SecuritySignals {
                    secure_event_input_enabled: false,
                    focused_subrole: None,
                    bundle_id: term_focus.bundle_id.clone(),
                },
                focus: term_focus.clone(),
            },
        },
        RecordingSleeper::default(),
        InjectionConfig {
            restore_clipboard: false,
            ..InjectionConfig::default()
        },
    )?;
    let _ = term_injector.inject("ls -la\nrm -rf /\x1b[31m", &term_focus)?;
    let pasted = std::str::from_utf8(
        term_injector.pasteboard().items[0].representations[0]
            .1
            .expose(),
    )
    .unwrap_or("");
    assert!(!pasted.contains('\n'));
    assert!(!pasted.contains('\r'));
    assert!(!pasted.contains('\x1b'));
    Ok(())
}

/// The `v` keycode resolves by layout, not position. UTF-16 chunks never split a surrogate pair
/// and rejoin to the input. `UnicodeFallback` types exactly those chunks without touching the
/// pasteboard.
#[test]
fn non_qwerty_dvorak_keycode_resolution_and_surrogate_pair_safe_utf16_chunking() -> MacOsResult<()>
{
    // Dvorak: physical ANSI_V (0x09) types 'k' and ANSI_Period (0x2F) types 'v'.
    let mut dvorak_map: HashMap<u16, char> = HashMap::new();
    dvorak_map.insert(KVK_ANSI_V, 'k');
    dvorak_map.insert(KVK_ANSI_PERIOD, 'v');

    let resolved = resolve_char_keycode_with('v', |kc| dvorak_map.get(&kc).copied());
    assert_eq!(resolved, Some(KVK_ANSI_PERIOD));
    assert_eq!(KVK_COMMAND_LEFT, 55);

    // 9 ASCII units put the first emoji's surrogate pair across the 10-unit chunk boundary.
    let text = "123456789😀🚀end";
    let chunks = chunk_utf16_surrogate_safe(text, MAX_UNICODE_CHUNK_UTF16_UNITS)?;
    assert!(chunks.len() >= 2);
    for chunk in &chunks {
        assert!(!chunk.is_empty());
        assert!(chunk.len() <= MAX_UNICODE_CHUNK_UTF16_UNITS);
        assert!(String::from_utf16(chunk).is_ok());
    }
    let rejoined: String = chunks
        .iter()
        .filter_map(|c| String::from_utf16(c).ok())
        .collect();
    assert_eq!(rejoined, text);

    let focus = FocusSnapshot {
        bundle_id: "com.apple.Terminal".to_owned(),
        pid: 888,
        focused_element_hash: None,
        focused_window_hash: None,
    };
    let mut injector = TextInjector::new(
        MockPasteboard::with_rich_items(),
        MockKeyEvents {
            v_keycode: KVK_ANSI_V,
            ..MockKeyEvents::default()
        },
        MockDirectAx {
            outcome: DirectAxOutcome::FallbackRequired,
            calls: Vec::new(),
        },
        MockFocusProbe {
            live: LiveFocusState {
                security: SecuritySignals {
                    secure_event_input_enabled: false,
                    focused_subrole: None,
                    bundle_id: focus.bundle_id.clone(),
                },
                focus: focus.clone(),
            },
        },
        RecordingSleeper::default(),
        InjectionConfig {
            mode: InjectionMode::UnicodeFallback,
            ..InjectionConfig::default()
        },
    )?;
    let res = injector.inject("123456789😀🚀end", &focus)?;
    assert_eq!(
        res,
        InjectionResult::TypedUnicodeChunks {
            chunk_count: chunks.len()
        }
    );
    assert_eq!(injector.pasteboard().write_count, 0);
    assert_eq!(injector.key_events().posted_unicode_chunks, chunks);
    Ok(())
}

/// PROG-099: `src/security.rs` stays pure, with no FFI, I/O, clocks, threads or `unsafe`.
#[test]
fn security_critical_path_module_remains_pure_and_isolated() -> Result<(), std::io::Error> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/security.rs");
    let source = std::fs::read_to_string(path)?;
    for forbidden in [
        "objc2",
        "libc",
        "std::fs",
        "std::net",
        "std::process",
        "std::time::SystemTime",
        "std::time::Instant",
        "std::thread",
        "unsafe ",
    ] {
        assert!(
            !source.contains(forbidden),
            "critical-path module src/security.rs must not depend on `{forbidden}` (PROG-099)"
        );
    }
    Ok(())
}

/// An `AXSecureTextField` subrole aborts; without a parameterized range the surrounding text
/// comes from a UTF-16 slice of `kAXValueAttribute`; and a terminal gets no scraped text but
/// does get repo context from its shell CWD.
#[test]
fn context_extractor_falls_back_to_value_utf16_slice_aborts_secure_field_and_extracts_terminal_cwd()
-> Result<(), ContextExtractError> {
    let secure_field_backend = MockContextBackend {
        secure_input: false,
        frontmost: FrontmostApp {
            bundle_id: "com.apple.Safari".to_owned(),
            app_name: "Safari".to_owned(),
            pid: 333,
        },
        ax_result: Ok(RawAxSnapshot {
            subrole: Some("AXSecureTextField".to_owned()),
            selected_text: Some(SensitiveText::new("hunter2".to_owned())),
            ..RawAxSnapshot::default()
        }),
        terminal_cwd: None,
        last_wake_electron: None,
        last_timeout_secs: None,
        query_calls: 0,
    };
    let mut secure_ext =
        ContextExtractor::new(secure_field_backend, ContextExtractorConfig::default())?;
    assert_eq!(
        secure_ext.extract_at(10).err(),
        Some(ContextExtractError::Aborted(ContextAbort::SecureTextField))
    );

    let fallback_backend = MockContextBackend {
        secure_input: false,
        frontmost: FrontmostApp {
            bundle_id: "com.apple.Notes".to_owned(),
            app_name: "Notes".to_owned(),
            pid: 444,
        },
        ax_result: Ok(RawAxSnapshot {
            parameterized_surrounding: None,
            full_value_fallback: Some(SensitiveText::new(
                "prefix 😀 middle target suffix".to_owned(),
            )),
            selected_range: Some((10, 6)),
            total_chars: Some(30),
            ..RawAxSnapshot::default()
        }),
        terminal_cwd: None,
        last_wake_electron: None,
        last_timeout_secs: None,
        query_calls: 0,
    };
    let mut fallback_ext =
        ContextExtractor::new(fallback_backend, ContextExtractorConfig::default())?;
    let ctx = fallback_ext.extract_at(20)?;
    assert!(
        ctx.app_context
            .surrounding_context
            .as_deref()
            .is_some_and(|s| s.contains("middle"))
    );

    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let term_backend = MockContextBackend {
        secure_input: false,
        frontmost: FrontmostApp {
            bundle_id: "com.mitchellh.ghostty".to_owned(),
            app_name: "Ghostty".to_owned(),
            pid: 555,
        },
        ax_result: Ok(RawAxSnapshot {
            selected_text: Some(SensitiveText::new("should-never-scrape".to_owned())),
            parameterized_surrounding: Some(SensitiveText::new("secret-shell-output".to_owned())),
            ..RawAxSnapshot::default()
        }),
        terminal_cwd: Some(manifest_dir),
        last_wake_electron: None,
        last_timeout_secs: None,
        query_calls: 0,
    };
    let mut term_ext = ContextExtractor::new(term_backend, ContextExtractorConfig::default())?;
    let term_ctx = term_ext.extract_at(30)?;
    assert!(term_ctx.app_context.selected_text.is_none());
    assert!(term_ctx.app_context.surrounding_context.is_none());
    assert!(term_ctx.repo_context.is_some());
    Ok(())
}

#[test]
fn context_worker_executes_off_caller_thread() -> Result<(), ContextExtractError> {
    let caller_thread = std::thread::current().id();
    let seen_thread = std::sync::Arc::new(std::sync::Mutex::new(None));
    let seen_clone = std::sync::Arc::clone(&seen_thread);

    /// Backend for a plain Notes field that records which thread ran the AX query.
    struct ThreadProbeBackend {
        /// Id of the thread that last ran `query_ax_state`.
        seen: std::sync::Arc<std::sync::Mutex<Option<std::thread::ThreadId>>>,
    }

    impl SystemContextBackend for ThreadProbeBackend {
        fn is_secure_event_input_enabled(&self) -> bool {
            false
        }

        fn frontmost_app(&self) -> MacOsResult<FrontmostApp> {
            Ok(FrontmostApp {
                bundle_id: "com.apple.Notes".to_owned(),
                app_name: "Notes".to_owned(),
                pid: 42,
            })
        }

        /// Records the calling thread and returns an empty snapshot.
        fn query_ax_state(
            &mut self,
            _pid: i32,
            _wake_electron: bool,
            _timeout_secs: f32,
        ) -> Result<RawAxSnapshot, AxQueryError> {
            if let Ok(mut guard) = self.seen.lock() {
                *guard = Some(std::thread::current().id());
            }
            Ok(RawAxSnapshot::default())
        }

        fn terminal_shell_cwd(&self, _terminal_pid: i32) -> MacOsResult<Option<PathBuf>> {
            Ok(None)
        }
    }

    let extractor = ContextExtractor::new(
        ThreadProbeBackend { seen: seen_clone },
        ContextExtractorConfig {
            collect_repo_symbols: false,
            ..ContextExtractorConfig::default()
        },
    )?;
    let worker = owo_macos::ContextWorker::spawn(extractor)?;
    let _ctx = worker.extract_at(100)?;
    let worker_thread = seen_thread.lock().ok().and_then(|g| *g);
    assert!(worker_thread.is_some());
    assert_ne!(worker_thread, Some(caller_thread));
    Ok(())
}

#[test]
fn injection_falls_back_when_direct_ax_unverified_and_respects_always_deny_and_concealed()
-> MacOsResult<()> {
    let focus = FocusSnapshot {
        bundle_id: "com.apple.Notes".to_owned(),
        pid: 321,
        focused_element_hash: Some(0x123),
        focused_window_hash: None,
    };

    let mut pb = MockPasteboard::with_rich_items();
    pb.behavior = PasteboardAccessBehavior::AlwaysDeny;

    let mut injector = TextInjector::new(
        pb,
        MockKeyEvents {
            v_keycode: KVK_ANSI_V,
            ..MockKeyEvents::default()
        },
        MockDirectAx {
            outcome: DirectAxOutcome::FallbackRequired,
            calls: Vec::new(),
        },
        MockFocusProbe {
            live: LiveFocusState {
                security: SecuritySignals {
                    secure_event_input_enabled: false,
                    focused_subrole: Some("AXTextArea".to_owned()),
                    bundle_id: focus.bundle_id.clone(),
                },
                focus: focus.clone(),
            },
        },
        RecordingSleeper::default(),
        InjectionConfig {
            mark_concealed: true,
            ..InjectionConfig::default()
        },
    )?;

    let res = injector.inject("fallback text", &focus)?;
    assert_eq!(
        res,
        InjectionResult::PastedWithoutRestore {
            reason: RestoreSkipReason::AccessDenied
        }
    );
    assert_eq!(injector.direct_ax().calls.len(), 1);
    assert_eq!(injector.pasteboard().read_count, 0);
    assert_eq!(injector.pasteboard().write_count, 1);
    assert_eq!(
        injector.pasteboard().last_written_markers,
        Some(TransientMarkers {
            transient: true,
            auto_generated: true,
            concealed: true,
        })
    );
    Ok(())
}

#[test]
fn config_and_chunk_size_validation_fail_closed() {
    assert!(
        HotkeyStateMachine::new(HotkeyConfig {
            hold_threshold_ns: 0,
            ..HotkeyConfig::default()
        })
        .is_err()
    );
    assert!(chunk_utf16_surrogate_safe("abc", 1).is_err());
    assert!(chunk_utf16_surrogate_safe("abc", 21).is_err());
    // Only checks the live HIToolbox read does not panic; CI has no fixed value to assert.
    let _status = owo_macos::read_apple_fn_usage_type();
}

/// Escape on a second tap clears the double-tap window, so a third tap inside it cancels
/// instead of entering hands-free. Also: the Cmd+V sequence is exactly four events ending with
/// no flags; remote Continuity items are detected; focus lost (`Some` → `None`) fails the TOCTOU
/// check; and keywords inside string literals are not declarations.
#[test]
fn escape_cancel_clears_double_tap_window_and_cmd_v_sequence_ends_with_zero_flags()
-> MacOsResult<()> {
    let mut sm = HotkeyStateMachine::new(HotkeyConfig::default())?;
    sm.handle_event(RawTapEvent::FlagsChanged {
        timestamp_ns: 0,
        keycode: KVK_FUNCTION,
        flags: ModifierFlags::SECONDARY_FN,
    });
    sm.handle_event(RawTapEvent::FlagsChanged {
        timestamp_ns: 50 * MS,
        keycode: KVK_FUNCTION,
        flags: ModifierFlags::empty(),
    });
    sm.handle_event(RawTapEvent::FlagsChanged {
        timestamp_ns: 120 * MS,
        keycode: KVK_FUNCTION,
        flags: ModifierFlags::SECONDARY_FN,
    });
    let escaped = sm.handle_event(RawTapEvent::KeyDown {
        timestamp_ns: 150 * MS,
        keycode: KVK_ESCAPE,
        flags: ModifierFlags::empty(),
    });
    assert_eq!(
        escaped,
        vec![HotkeyAction::CancelDictation {
            timestamp_ns: 150 * MS
        }]
    );
    sm.handle_event(RawTapEvent::FlagsChanged {
        timestamp_ns: 200 * MS,
        keycode: KVK_FUNCTION,
        flags: ModifierFlags::SECONDARY_FN,
    });
    let release = sm.handle_event(RawTapEvent::FlagsChanged {
        timestamp_ns: 240 * MS,
        keycode: KVK_FUNCTION,
        flags: ModifierFlags::empty(),
    });
    assert_eq!(
        release,
        vec![HotkeyAction::CancelDictation {
            timestamp_ns: 240 * MS
        }]
    );
    assert_eq!(sm.state(), HotkeyState::Idle);

    let seq = build_cmd_v_event_sequence(KVK_ANSI_PERIOD);
    assert_eq!(
        seq,
        [
            SyntheticKeyEvent {
                keycode: KVK_COMMAND_LEFT,
                key_down: true,
                flags: ModifierFlags::COMMAND,
            },
            SyntheticKeyEvent {
                keycode: KVK_ANSI_PERIOD,
                key_down: true,
                flags: ModifierFlags::COMMAND,
            },
            SyntheticKeyEvent {
                keycode: KVK_ANSI_PERIOD,
                key_down: false,
                flags: ModifierFlags::COMMAND,
            },
            SyntheticKeyEvent {
                keycode: KVK_COMMAND_LEFT,
                key_down: false,
                flags: ModifierFlags::empty(),
            },
        ]
    );
    assert_eq!(seq[3].flags.bits(), 0);

    assert!(is_remote_handoff_pasteboard_item(&[
        NSPB_TYPE_STRING,
        NSPB_TYPE_REMOTE_CLIPBOARD
    ]));
    assert!(!is_remote_handoff_pasteboard_item(&[NSPB_TYPE_STRING]));

    let start = FocusSnapshot {
        bundle_id: "com.apple.Notes".to_owned(),
        pid: 100,
        focused_element_hash: Some(0x1111),
        focused_window_hash: Some(0x2222),
    };
    let lost_focus = FocusSnapshot {
        focused_element_hash: None,
        ..start.clone()
    };
    assert!(verify_focus_unchanged(&start, &lost_focus).is_err());

    let noisy = "let s = \"fn FakeLiteral()\";\npub async fn realHandler() {}";
    let syms = extract_declaration_symbols(noisy, 16);
    assert_eq!(syms.len(), 1);
    assert_eq!(syms[0].canonical, "realHandler");
    Ok(())
}

#[test]
fn crate_never_invokes_screen_recording_window_list_api() -> Result<(), std::io::Error> {
    let src_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    for entry in std::fs::read_dir(src_dir)? {
        let path = entry?.path();
        if path.extension().and_then(|e| e.to_str()) != Some("rs") {
            continue;
        }
        let source = std::fs::read_to_string(&path)?;
        assert!(
            !source.contains("CGWindowListCopyWindowInfo("),
            "{} must never call CGWindowListCopyWindowInfo (zero Screen Recording TCC)",
            path.display()
        );
    }
    Ok(())
}

/// Issue #57 end to end: AI IDE and chat bundles are Electron; coding agents match by name or
/// path basename, plain shells do not; `.git/HEAD` gives the branch or a short detached hash,
/// worktree `.git` files are followed, and repo context lists packages and slash commands; the
/// 100-term hotword budget ranks the personal dictionary first and keeps branch, packages,
/// commands and symbols over filler files; the `active-pane.json` beacon is accepted only fresh,
/// `0600`, not a symlink and valid JSON, and feeds the extractor's agent and repo; Shift+Return
/// mode pastes each line separately with no raw newline on the pasteboard; terminal undo uses
/// Backspace up to 240 chars, else layout-aware Cmd+Z; and synthetic sequences end with no flags,
/// Backspace capped at 240.
#[test]
fn issue_57_electron_bundles_active_pane_beacon_repo_intelligence_and_shift_return_undo()
-> Result<(), Box<dyn std::error::Error>> {
    use owo_macos::{
        ACTIVE_PANE_MAX_AGE_SECS, KVK_ANSI_Z, KVK_DELETE, KVK_RETURN, KVK_SHIFT_LEFT,
        build_backspace_event_sequence, build_cmd_z_event_sequence,
        build_shift_return_event_sequence, collect_repo_context, match_coding_agent_process_name,
        parse_git_head, read_active_pane_beacon,
    };
    use std::fs;
    use std::os::unix::fs::{PermissionsExt, symlink};

    for bundle in [
        "dev.antigravity.ide",
        "com.exafunction.windsurf",
        "com.anthropic.claudefordesktop",
        "com.openai.chat",
    ] {
        assert!(
            is_electron_or_chromium_bundle(bundle),
            "expected `{bundle}` in ELECTRON_CHROMIUM_BUNDLE_IDS"
        );
    }

    for agent in [
        "claude",
        "codex",
        "opencode",
        "aider",
        "gemini",
        "goose",
        "amp",
        "antigravity-cli",
    ] {
        assert_eq!(match_coding_agent_process_name(agent), Some(agent));
        assert_eq!(
            match_coding_agent_process_name(&format!("/usr/local/bin/{agent}")),
            Some(agent)
        );
    }
    assert_eq!(match_coding_agent_process_name("zsh"), None);
    assert_eq!(match_coding_agent_process_name("/bin/bash"), None);

    assert_eq!(
        parse_git_head("ref: refs/heads/const/issue-57-voice-for-agents\n"),
        Some("const/issue-57-voice-for-agents".to_owned())
    );
    assert_eq!(
        parse_git_head("d088a74a9f31c2e8b40a112233445566778899aa\n"),
        Some("d088a74a".to_owned())
    );
    assert_eq!(parse_git_head(""), None);

    let root = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("issue-57-macos-{}", std::process::id()));
    if let Err(err) = fs::remove_dir_all(&root)
        && err.kind() != std::io::ErrorKind::NotFound
    {
        return Err(err.into());
    }
    let repo_dir = root.join("demo-repo");
    fs::create_dir_all(repo_dir.join(".git"))?;
    fs::write(
        repo_dir.join(".git").join("HEAD"),
        "ref: refs/heads/feat/voice-agents\n",
    )?;
    fs::create_dir_all(repo_dir.join("crates").join("owo-dictation").join("src"))?;
    fs::create_dir_all(repo_dir.join("crates").join("owo-macos"))?;
    fs::create_dir_all(repo_dir.join("packages").join("mux-bridge"))?;
    fs::create_dir_all(repo_dir.join(".claude").join("commands"))?;
    fs::write(
        repo_dir
            .join(".claude")
            .join("commands")
            .join("ship-release.md"),
        "# ship release\n",
    )?;
    fs::write(
        repo_dir.join(".claude").join("commands").join("audit.md"),
        "# audit\n",
    )?;
    fs::write(
        repo_dir.join(".claude").join("commands").join("README.md"),
        "ignored\n",
    )?;
    let active_rs = repo_dir
        .join("crates")
        .join("owo-dictation")
        .join("src")
        .join("profiles.rs");
    fs::write(
        &active_rs,
        "pub struct AgentPromptRouter;\npub fn classify_profile_with_agent() {}\n",
    )?;
    // 120 filler files overflow the 100-term budget, so the ranking has to evict something.
    let filler_dir = repo_dir.join("docs");
    fs::create_dir_all(&filler_dir)?;
    for idx in 0..120 {
        fs::write(filler_dir.join(format!("extra_note_{idx:03}.txt")), "x")?;
    }

    let repo_ctx =
        collect_repo_context(&active_rs)?.ok_or("expected RepoContext for synthetic git repo")?;
    assert_eq!(repo_ctx.repo_name.as_deref(), Some("demo-repo"));
    assert_eq!(
        repo_ctx.active_file.as_deref(),
        Some("crates/owo-dictation/src/profiles.rs")
    );
    assert_eq!(repo_ctx.git_branch.as_deref(), Some("feat/voice-agents"));
    assert_eq!(
        repo_ctx.workspace_packages,
        vec![
            "mux-bridge".to_owned(),
            "owo-dictation".to_owned(),
            "owo-macos".to_owned()
        ]
    );
    assert_eq!(
        repo_ctx.slash_commands,
        vec!["audit".to_owned(), "ship-release".to_owned()]
    );

    let personal = vec!["Parakeet".to_owned(), "OwO Speak".to_owned()];
    let ranked = repo_ctx.ranked_hotword_terms(&personal, 100);
    assert_eq!(ranked.len(), 100);
    assert_eq!(ranked[0], "Parakeet");
    assert_eq!(ranked[1], "OwO Speak");
    assert!(ranked.contains(&"feat/voice-agents".to_owned()));
    assert!(ranked.contains(&"owo-dictation".to_owned()));
    assert!(ranked.contains(&"mux-bridge".to_owned()));
    assert!(ranked.contains(&"/ship-release".to_owned()));
    assert!(ranked.contains(&"AgentPromptRouter".to_owned()));

    let wt_dir = root.join("demo-wt");
    let wt_gitdir = root.join("wt-gitdir");
    fs::create_dir_all(&wt_dir)?;
    fs::create_dir_all(&wt_gitdir)?;
    fs::write(
        wt_gitdir.join("HEAD"),
        "abcdef1234567890abcdef1234567890abcdef12\n",
    )?;
    fs::write(
        wt_dir.join(".git"),
        format!("gitdir: {}\n", wt_gitdir.display()),
    )?;
    let wt_ctx = collect_repo_context(&wt_dir)?.ok_or("expected RepoContext for git worktree")?;
    assert_eq!(wt_ctx.git_branch.as_deref(), Some("abcdef12"));

    let now_ms: u64 = 1_765_000_000_000;
    let beacon_path = root.join("active-pane.json");
    let valid_json = format!(
        r#"{{"cwd":"{}","pid":4242,"process_name":"claude","updated_at_unix_ms":{}}}"#,
        repo_dir.display(),
        now_ms - 4_000
    );
    fs::write(&beacon_path, &valid_json)?;
    fs::set_permissions(&beacon_path, fs::Permissions::from_mode(0o600))?;
    let parsed_beacon =
        read_active_pane_beacon(&beacon_path, now_ms).ok_or("expected valid fresh 0600 beacon")?;
    assert_eq!(parsed_beacon.cwd, repo_dir);
    assert_eq!(parsed_beacon.process_name.as_deref(), Some("claude"));

    // Written 4 s before `now_ms`, so this is exactly `ACTIVE_PANE_MAX_AGE_SECS` old.
    assert!(
        read_active_pane_beacon(
            &beacon_path,
            now_ms + (ACTIVE_PANE_MAX_AGE_SECS * 1_000) - 4_000
        )
        .is_none()
    );
    fs::set_permissions(&beacon_path, fs::Permissions::from_mode(0o644))?;
    assert!(read_active_pane_beacon(&beacon_path, now_ms).is_none());
    // Back to 0600 so the symlink is the only fault.
    fs::set_permissions(&beacon_path, fs::Permissions::from_mode(0o600))?;
    let symlink_beacon = root.join("active-pane-link.json");
    symlink(&beacon_path, &symlink_beacon)?;
    assert!(read_active_pane_beacon(&symlink_beacon, now_ms).is_none());
    let bad_json_path = root.join("bad-pane.json");
    fs::write(&bad_json_path, "{not valid json")?;
    fs::set_permissions(&bad_json_path, fs::Permissions::from_mode(0o600))?;
    assert!(read_active_pane_beacon(&bad_json_path, now_ms).is_none());

    let mux_backend = MockContextBackend {
        secure_input: false,
        frontmost: FrontmostApp {
            bundle_id: "dev.constdecimalserrno.owo-mux".to_owned(),
            app_name: "OwO Mux".to_owned(),
            pid: 777,
        },
        ax_result: Ok(RawAxSnapshot::default()),
        terminal_cwd: Some(wt_dir.clone()),
        last_wake_electron: None,
        last_timeout_secs: None,
        query_calls: 0,
    };
    let mut mux_ext = ContextExtractor::new(
        mux_backend,
        ContextExtractorConfig {
            active_pane_beacon_path: Some(beacon_path.clone()),
            ..ContextExtractorConfig::default()
        },
    )?;
    let extracted = mux_ext.extract_at(now_ms)?;
    assert_eq!(extracted.active_coding_agent.as_deref(), Some("claude"));
    assert_eq!(
        extracted
            .repo_context
            .as_ref()
            .and_then(|r| r.git_branch.as_deref()),
        Some("feat/voice-agents")
    );

    let term_focus = FocusSnapshot {
        bundle_id: "dev.constdecimalserrno.owo-mux".to_owned(),
        pid: 777,
        focused_element_hash: Some(1),
        focused_window_hash: Some(2),
    };
    let mut injector = TextInjector::new(
        MockPasteboard::with_rich_items(),
        MockKeyEvents {
            v_keycode: KVK_ANSI_V,
            z_keycode: 0x10, // QWERTZ-like custom Z keycode
            ..MockKeyEvents::default()
        },
        MockDirectAx {
            outcome: DirectAxOutcome::FallbackRequired,
            calls: Vec::new(),
        },
        MockFocusProbe {
            live: LiveFocusState {
                security: SecuritySignals {
                    secure_event_input_enabled: false,
                    focused_subrole: None,
                    bundle_id: term_focus.bundle_id.clone(),
                },
                focus: term_focus.clone(),
            },
        },
        RecordingSleeper::default(),
        InjectionConfig {
            terminal_multiline_shift_return: true,
            ..InjectionConfig::default()
        },
    )?;

    let res = injector.inject("- line one\n- line two\n- line three", &term_focus)?;
    assert_eq!(res, InjectionResult::PastedAndRestored);
    assert_eq!(injector.key_events().posted_cmd_v_keycodes.len(), 3);
    assert_eq!(injector.key_events().posted_shift_return_count, 2);
    assert_eq!(
        injector.pasteboard().written_texts,
        vec![
            "- line one".to_owned(),
            "- line two".to_owned(),
            "- line three".to_owned()
        ]
    );
    assert!(
        injector
            .pasteboard()
            .written_texts
            .iter()
            .all(|s| !s.contains('\n') && !s.contains('\r'))
    );

    let _ = injector.undo_last_injection(true, 42, &term_focus)?;
    assert_eq!(injector.key_events().posted_backspace_counts, vec![42]);
    assert!(injector.key_events().posted_cmd_z_keycodes.is_empty());

    let _ = injector.undo_last_injection(true, 241, &term_focus)?;
    assert_eq!(injector.key_events().posted_cmd_z_keycodes, vec![0x10]);

    let cmd_z_seq = build_cmd_z_event_sequence(KVK_ANSI_Z);
    assert_eq!(cmd_z_seq[3].flags.bits(), 0);
    let shift_ret_seq = build_shift_return_event_sequence();
    assert_eq!(shift_ret_seq[0].keycode, KVK_SHIFT_LEFT);
    assert_eq!(shift_ret_seq[1].keycode, KVK_RETURN);
    assert_eq!(shift_ret_seq[3].flags.bits(), 0);
    let bs_seq = build_backspace_event_sequence(500);
    assert_eq!(bs_seq.len(), 240 * 2);
    assert!(bs_seq.iter().all(|e| e.keycode == KVK_DELETE));

    fs::remove_dir_all(&root)?;
    Ok(())
}

/// Issue #231: `KERN_PROCARGS2` argv parsing stops before `envp`, detects node/bun/python-hosted
/// coding agents, and window-title matching detects tmux/ssh agents without substring false positives.
#[test]
fn coding_agent_detection_argv_and_window_title() {
    use owo_macos::macos_sys::{
        match_coding_agent_in_argv, match_coding_agent_in_window_title, parse_procargs2_argv,
    };

    let mut buf = Vec::new();
    buf.extend_from_slice(&3i32.to_ne_bytes());
    buf.extend_from_slice(b"/opt/homebrew/bin/node\0\0\0");
    buf.extend_from_slice(b"node\0");
    buf.extend_from_slice(b"/opt/homebrew/bin/claude\0");
    buf.extend_from_slice(b"--resume\0");
    buf.extend_from_slice(b"SECRET_ENV=codex\0");

    let argv = parse_procargs2_argv(&buf);
    assert_eq!(
        argv,
        vec![
            "node".to_owned(),
            "/opt/homebrew/bin/claude".to_owned(),
            "--resume".to_owned(),
        ]
    );
    assert_eq!(match_coding_agent_in_argv(&argv), Some("claude"));

    let mut env_only = Vec::new();
    env_only.extend_from_slice(&2i32.to_ne_bytes());
    env_only.extend_from_slice(b"/bin/zsh\0\0");
    env_only.extend_from_slice(b"-zsh\0");
    env_only.extend_from_slice(b"-l\0");
    env_only.extend_from_slice(b"CODING_AGENT=claude\0");
    let env_argv = parse_procargs2_argv(&env_only);
    assert_eq!(match_coding_agent_in_argv(&env_argv), None);

    let mut non_utf8_argv = Vec::new();
    non_utf8_argv.extend_from_slice(&2i32.to_ne_bytes());
    non_utf8_argv.extend_from_slice(b"/opt/homebrew/bin/node\0\0");
    non_utf8_argv.extend_from_slice(b"node\0");
    non_utf8_argv.extend_from_slice(b"bad\xFFarg\0");
    non_utf8_argv.extend_from_slice(b"SECRET_ENV=codex\0");
    let non_utf8_parsed = parse_procargs2_argv(&non_utf8_argv);
    assert_eq!(non_utf8_parsed.len(), 2);
    assert_eq!(match_coding_agent_in_argv(&non_utf8_parsed), None);

    assert_eq!(
        match_coding_agent_in_argv(&[
            "node".to_owned(),
            "/usr/local/lib/node_modules/@anthropic-ai/claude-code/cli.js".to_owned(),
        ]),
        Some("claude")
    );
    assert_eq!(
        match_coding_agent_in_argv(&["bun".to_owned(), "/opt/tools/codex.js".to_owned()]),
        Some("codex")
    );
    assert_eq!(
        match_coding_agent_in_argv(&["python3".to_owned(), "-m".to_owned(), "aider".to_owned(),]),
        Some("aider")
    );
    assert_eq!(
        match_coding_agent_in_argv(&[
            "node".to_owned(),
            "/opt/homebrew/lib/node_modules/@google/gemini-cli/dist/index.js".to_owned(),
        ]),
        Some("gemini")
    );
    assert_eq!(
        match_coding_agent_in_argv(&["antigravity-cli".to_owned(), "chat".to_owned()]),
        Some("antigravity-cli")
    );
    assert_eq!(
        match_coding_agent_in_argv(&["node".to_owned(), "server.js".to_owned()]),
        None
    );
    assert_eq!(
        match_coding_agent_in_argv(&["cat".to_owned(), "/opt/work/claude/notes.txt".to_owned()]),
        None
    );

    assert_eq!(
        match_coding_agent_in_window_title("✳ Claude Code — owo-speak"),
        Some("claude")
    );
    assert_eq!(
        match_coding_agent_in_window_title("tmux: codex — owo-speak"),
        Some("codex")
    );
    assert_eq!(
        match_coding_agent_in_window_title("ssh devbox — gemini"),
        Some("gemini")
    );
    assert_eq!(
        match_coding_agent_in_window_title("antigravity-cli"),
        Some("antigravity-cli")
    );
    assert_eq!(
        match_coding_agent_in_window_title("claude-code — owo-speak"),
        Some("claude")
    );
    assert_eq!(
        match_coding_agent_in_window_title("gemini-cli — owo-speak"),
        Some("gemini")
    );
    assert_eq!(match_coding_agent_in_window_title("example — zsh"), None);
    assert_eq!(match_coding_agent_in_window_title("zsh — owo-speak"), None);
}

#[test]
fn issue_267_post_event_gate_modifier_flags_changed_and_same_app_hash_churn() -> MacOsResult<()> {
    use owo_macos::{
        AccessibilityStatus, KVK_ANSI_Z, KVK_RETURN, KVK_SHIFT_LEFT, MacOsError,
        build_backspace_event_sequence, build_cmd_z_event_sequence,
        build_shift_return_event_sequence, cg_event_flags_for_step, is_modifier_keycode,
        verify_focus_same_app, verify_post_event_access,
    };

    assert!(verify_post_event_access(AccessibilityStatus::Trusted, true).is_ok());
    assert!(matches!(
        verify_post_event_access(AccessibilityStatus::Trusted, false),
        Err(MacOsError::Accessibility {
            status: AccessibilityStatus::TapUnavailable
        })
    ));
    assert!(matches!(
        verify_post_event_access(AccessibilityStatus::NotTrusted, true),
        Err(MacOsError::Accessibility {
            status: AccessibilityStatus::NotTrusted
        })
    ));
    assert!(matches!(
        verify_post_event_access(AccessibilityStatus::NotTrusted, false),
        Err(MacOsError::Accessibility {
            status: AccessibilityStatus::NotTrusted
        })
    ));
    assert!(matches!(
        verify_post_event_access(AccessibilityStatus::TapUnavailable, true),
        Err(MacOsError::Accessibility {
            status: AccessibilityStatus::TapUnavailable
        })
    ));

    assert!(is_modifier_keycode(KVK_COMMAND_LEFT));
    assert!(is_modifier_keycode(KVK_SHIFT_LEFT));
    assert!(!is_modifier_keycode(KVK_ANSI_V));
    assert!(!is_modifier_keycode(KVK_ANSI_Z));
    assert!(!is_modifier_keycode(KVK_RETURN));

    let cmd_v = build_cmd_v_event_sequence(KVK_ANSI_V);
    assert!(is_modifier_keycode(cmd_v[0].keycode));
    assert!(!is_modifier_keycode(cmd_v[1].keycode));
    assert!(!is_modifier_keycode(cmd_v[2].keycode));
    assert!(is_modifier_keycode(cmd_v[3].keycode));
    let expected_cmd_flags = ModifierFlags::COMMAND.bits() | 0x0000_0008;
    assert_eq!(cg_event_flags_for_step(cmd_v[0]), expected_cmd_flags);
    assert_eq!(cg_event_flags_for_step(cmd_v[1]), expected_cmd_flags);
    assert_eq!(cg_event_flags_for_step(cmd_v[2]), expected_cmd_flags);
    assert_eq!(cg_event_flags_for_step(cmd_v[3]), 0);

    let cmd_z = build_cmd_z_event_sequence(KVK_ANSI_Z);
    assert_eq!(cg_event_flags_for_step(cmd_z[0]), expected_cmd_flags);
    assert_eq!(cg_event_flags_for_step(cmd_z[3]), 0);

    let shift_ret = build_shift_return_event_sequence();
    let expected_shift_flags = ModifierFlags::SHIFT.bits() | 0x0000_0002;
    assert!(is_modifier_keycode(shift_ret[0].keycode));
    assert!(is_modifier_keycode(shift_ret[3].keycode));
    assert_eq!(cg_event_flags_for_step(shift_ret[0]), expected_shift_flags);
    assert_eq!(cg_event_flags_for_step(shift_ret[1]), expected_shift_flags);
    assert_eq!(cg_event_flags_for_step(shift_ret[2]), expected_shift_flags);
    assert_eq!(cg_event_flags_for_step(shift_ret[3]), 0);

    let backspaces = build_backspace_event_sequence(1);
    assert_eq!(cg_event_flags_for_step(backspaces[0]), 0);
    assert_eq!(cg_event_flags_for_step(backspaces[1]), 0);

    let start_focus = FocusSnapshot {
        bundle_id: "com.microsoft.VSCode".to_owned(),
        pid: 4242,
        focused_element_hash: Some(0x1111),
        focused_window_hash: Some(0x2222),
    };
    let churned_focus = FocusSnapshot {
        bundle_id: "com.microsoft.vscode".to_owned(),
        pid: 4242,
        focused_element_hash: Some(0x9999),
        focused_window_hash: Some(0x8888),
    };
    assert!(verify_focus_unchanged(&start_focus, &churned_focus).is_err());
    assert!(verify_focus_same_app(&start_focus, &churned_focus).is_ok());

    let invalid_pid_focus = FocusSnapshot {
        pid: 0,
        ..start_focus.clone()
    };
    assert!(verify_focus_same_app(&invalid_pid_focus, &invalid_pid_focus).is_err());

    let empty_bundle_focus = FocusSnapshot {
        bundle_id: "   ".to_owned(),
        ..start_focus.clone()
    };
    assert!(verify_focus_same_app(&empty_bundle_focus, &empty_bundle_focus).is_err());

    let mut churn_injector = TextInjector::new(
        MockPasteboard::with_rich_items(),
        MockKeyEvents {
            v_keycode: KVK_ANSI_V,
            ..MockKeyEvents::default()
        },
        MockDirectAx {
            outcome: DirectAxOutcome::FallbackRequired,
            calls: Vec::new(),
        },
        MockFocusProbe {
            live: LiveFocusState {
                security: SecuritySignals {
                    secure_event_input_enabled: false,
                    focused_subrole: None,
                    bundle_id: churned_focus.bundle_id.clone(),
                },
                focus: churned_focus.clone(),
            },
        },
        RecordingSleeper::default(),
        InjectionConfig::default(),
    )?;
    assert!(matches!(
        churn_injector.inject("hello world", &start_focus)?,
        InjectionResult::FocusChanged(_)
    ));
    assert_eq!(
        churn_injector.inject_same_app_retry("hello world", &start_focus)?,
        InjectionResult::PastedAndRestored
    );
    assert_eq!(
        churn_injector.key_events().posted_cmd_v_keycodes,
        vec![KVK_ANSI_V]
    );
    assert!(matches!(
        churn_injector.undo_last_injection_same_app_retry(false, 11, &start_focus)?,
        InjectionResult::PastedWithoutRestore { .. }
    ));
    assert_eq!(
        churn_injector.key_events().posted_cmd_z_keycodes,
        vec![KVK_ANSI_Z]
    );

    let mut cross_app_injector = TextInjector::new(
        MockPasteboard::with_rich_items(),
        MockKeyEvents {
            v_keycode: KVK_ANSI_V,
            ..MockKeyEvents::default()
        },
        MockDirectAx {
            outcome: DirectAxOutcome::FallbackRequired,
            calls: Vec::new(),
        },
        MockFocusProbe {
            live: LiveFocusState {
                security: SecuritySignals {
                    secure_event_input_enabled: false,
                    focused_subrole: None,
                    bundle_id: "com.apple.Safari".to_owned(),
                },
                focus: FocusSnapshot {
                    bundle_id: "com.apple.Safari".to_owned(),
                    pid: 9999,
                    focused_element_hash: Some(0x1111),
                    focused_window_hash: Some(0x2222),
                },
            },
        },
        RecordingSleeper::default(),
        InjectionConfig::default(),
    )?;
    assert!(matches!(
        cross_app_injector.inject_same_app_retry("hello world", &start_focus)?,
        InjectionResult::FocusChanged(_)
    ));
    assert_eq!(cross_app_injector.pasteboard().write_count, 0);

    let mut secure_retry_injector = TextInjector::new(
        MockPasteboard::with_rich_items(),
        MockKeyEvents {
            v_keycode: KVK_ANSI_V,
            ..MockKeyEvents::default()
        },
        MockDirectAx {
            outcome: DirectAxOutcome::FallbackRequired,
            calls: Vec::new(),
        },
        MockFocusProbe {
            live: LiveFocusState {
                security: SecuritySignals {
                    secure_event_input_enabled: false,
                    focused_subrole: Some("AXSecureTextField".to_owned()),
                    bundle_id: churned_focus.bundle_id.clone(),
                },
                focus: churned_focus.clone(),
            },
        },
        RecordingSleeper::default(),
        InjectionConfig::default(),
    )?;
    assert_eq!(
        secure_retry_injector.inject_same_app_retry("secret", &start_focus)?,
        InjectionResult::Aborted(ContextAbort::SecureTextField)
    );
    assert_eq!(secure_retry_injector.pasteboard().write_count, 0);

    Ok(())
}
