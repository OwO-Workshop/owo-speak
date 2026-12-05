//! Public-API headless integration tests for the OwO Pill floating HUD (`hud`),
//! 120 Hz Metal procedural SDF waveform (`metal_waveform`), and native `NSStatusItem`
//! Menu Bar (`menubar`).

use std::path::Path;

use owo_audio::meter::{MeterFrame, MeterRing};
use owo_macos::error::{AccessibilityStatus, FnConflictStatus, MacOsResult};
use owo_macos::hotkey::TriggerKey;
use owo_macos::hud::{
    BackdropKind, DEFAULT_ERROR_DISPLAY_NS, DisplayLinkBackend, DisplayRefreshProfile, HudAction,
    HudConfig, HudDisplayLinkController, HudEvent, HudState, HudStateMachine, OwOTokens,
    PillLayout, Point, Rect, ScreenCandidate, ScreenGeometry, SharedMeterBuffer, WaveformSmoother,
    anchor_pill_frame, detect_preferred_backdrop, pixel_align, select_active_screen,
};
use owo_macos::menubar::{
    AudioCaptureTccStatus, DictationDisplayState, HotkeySummary, MeetingTimerState, MenuBarAction,
    MenuBarItem, MenuBarPaths, MenuBarState, MicrophoneTccStatus, SystemSettingsPane,
    TccPermissionsState, build_menu_model, format_elapsed_timer, status_bar_title,
};
use owo_macos::metal_waveform::{
    OWO_PILL_FRAGMENT_FN, OWO_PILL_MSL_SOURCE, OWO_PILL_VERTEX_FN, OwoPillUniforms,
    ShaderCompileOutcome, SharedHudRenderState, verify_shader_runtime_compilation,
};

#[derive(Debug, Default)]
struct RecordingDisplayLink {
    paused: bool,
    pause_history: Vec<bool>,
    profile_history: Vec<DisplayRefreshProfile>,
}

impl DisplayLinkBackend for RecordingDisplayLink {
    fn set_paused(&mut self, paused: bool) {
        self.paused = paused;
        self.pause_history.push(paused);
    }

    fn is_paused(&self) -> bool {
        self.paused
    }

    fn set_refresh_profile(&mut self, profile: DisplayRefreshProfile) {
        self.profile_history.push(profile);
    }
}

#[test]
fn hud_config_and_smoother_validation_fail_closed() {
    let too_narrow = HudConfig {
        width_pt: 80.0,
        ..HudConfig::default()
    };
    assert!(too_narrow.validate().is_err());

    let bad_aspect = HudConfig {
        width_pt: 130.0,
        height_pt: 60.0,
        ..HudConfig::default()
    };
    assert!(bad_aspect.validate().is_err());

    let nan_margin = HudConfig {
        bottom_margin_pt: f64::NAN,
        ..HudConfig::default()
    };
    assert!(nan_margin.validate().is_err());

    assert!(WaveformSmoother::new(0.0, 0.2).is_err());
    assert!(WaveformSmoother::new(1.5, 0.2).is_err());
    assert!(WaveformSmoother::new(0.5, f32::NAN).is_err());
}

#[test]
fn hud_state_machine_handles_error_timeout_zero_flash_and_sleep() -> MacOsResult<()> {
    // 1. Error auto-dismisses after DEFAULT_ERROR_DISPLAY_NS and returns to 0 Hz paused Resting.
    let mut ctrl =
        HudDisplayLinkController::new(HudConfig::default(), RecordingDisplayLink::default())?;
    assert_eq!(ctrl.state(), HudState::Resting);
    assert!(ctrl.backend().is_paused());

    ctrl.handle_event(HudEvent::ShowError {
        timestamp_ns: 1_000,
    });
    assert_eq!(ctrl.state(), HudState::Error);
    assert!(!ctrl.backend().is_paused());

    ctrl.tick(1_000 + DEFAULT_ERROR_DISPLAY_NS - 1);
    assert_eq!(ctrl.state(), HudState::Error);

    let expired = ctrl.tick(1_000 + DEFAULT_ERROR_DISPLAY_NS);
    assert_eq!(expired.current, HudState::Resting);
    assert!(expired.display_link_paused);
    assert!(ctrl.backend().is_paused());

    // 2. Sleeping state keeps pill visible in Sleeping Indigo until Hide pauses it to 0 Hz Hidden.
    ctrl.handle_event(HudEvent::EnterSleep {
        timestamp_ns: 5_000_000_000,
    });
    assert_eq!(ctrl.state(), HudState::Sleeping);
    assert_eq!(ctrl.state().theme().accent, OwOTokens::SLEEPING_INDIGO);
    assert!(!ctrl.backend().is_paused());

    ctrl.handle_event(HudEvent::Hide);
    assert_eq!(ctrl.state(), HudState::Hidden);
    assert!(ctrl.backend().is_paused());

    // 3. Zero commit flash with resting_pill_enabled = false hides immediately on CommitSuccess.
    let no_flash_hidden = HudConfig {
        commit_flash_ns: 0,
        resting_pill_enabled: false,
        ..HudConfig::default()
    };
    let mut sm = HudStateMachine::new(no_flash_hidden)?;
    assert_eq!(sm.state(), HudState::Hidden);
    sm.handle_event(HudEvent::StartListening { timestamp_ns: 10 });
    let commit = sm.handle_event(HudEvent::CommitSuccess { timestamp_ns: 20 });
    assert_eq!(commit.current, HudState::Hidden);
    assert!(commit.display_link_paused);

    // 4. Clicking Commit while Hidden is a no-op and never wakes the display link.
    let noop = sm.handle_event(HudEvent::ButtonClicked {
        action: HudAction::Commit,
        timestamp_ns: 30,
    });
    assert_eq!(noop.action, None);
    assert_eq!(noop.current, HudState::Hidden);
    assert!(noop.display_link_paused);
    Ok(())
}

#[test]
fn multi_monitor_active_screen_selection_handles_negative_left_display() -> MacOsResult<()> {
    let left_external = ScreenCandidate {
        frame: Rect::new(-1920.0, 0.0, 1920.0, 1080.0),
        geometry: ScreenGeometry {
            visible_frame: Rect::new(-1920.0, 0.0, 1920.0, 1055.0),
            scale_factor: 1.0,
        },
    };
    let main_retina = ScreenCandidate {
        frame: Rect::new(0.0, 0.0, 1512.0, 982.0),
        geometry: ScreenGeometry {
            visible_frame: Rect::new(0.0, 74.0, 1512.0, 884.0),
            scale_factor: 2.0,
        },
    };
    let screens = [main_retina, left_external];

    // Cursor on left external monitor selects left monitor.
    let chosen_left = select_active_screen(
        &screens,
        Point {
            x: -420.0,
            y: 500.0,
        },
    );
    assert_eq!(chosen_left, Some(left_external.geometry));

    let cfg = HudConfig::default();
    let anchored = anchor_pill_frame(cfg, left_external.geometry)?;
    assert_eq!(anchored.origin.x, -1920.0 + (1920.0 - cfg.width_pt) * 0.5);
    assert_eq!(anchored.origin.y, cfg.bottom_margin_pt);

    // Cursor on main Retina display selects Retina display with Dock offset.
    let chosen_main = select_active_screen(&screens, Point { x: 800.0, y: 400.0 });
    assert_eq!(chosen_main, Some(main_retina.geometry));

    // Pixel alignment snaps to half-point on 2x Retina and whole point on 1x external.
    assert_eq!(pixel_align(10.26, 2.0), 10.5);
    assert_eq!(pixel_align(10.26, 1.0), 10.0);
    assert_eq!(pixel_align(f64::NAN, 2.0), 0.0);
    Ok(())
}

#[test]
fn shared_hud_render_state_and_meter_bridge_handle_all_modes_and_decay() -> MacOsResult<()> {
    let render_state = SharedHudRenderState::new(2.0);
    assert_eq!(render_state.state(), HudState::Hidden);
    assert_eq!(render_state.scale_factor(), 2.0);

    for state in [
        HudState::Hidden,
        HudState::Resting,
        HudState::Listening,
        HudState::CommandListening,
        HudState::Processing,
        HudState::MeetingRecording,
        HudState::Committed,
        HudState::Error,
        HudState::Sleeping,
    ] {
        render_state.set_state(state);
        assert_eq!(render_state.state(), state);
    }

    // Invalid scale values are ignored safely.
    render_state.set_scale_factor(f32::NAN);
    assert_eq!(render_state.scale_factor(), 2.0);
    render_state.set_scale_factor(0.0);
    assert_eq!(render_state.scale_factor(), 2.0);

    // Meter ring -> SharedMeterBuffer -> WaveformSmoother -> OwoPillUniforms pipeline.
    let (mut tx, mut rx) = MeterRing::channel(4);
    let shared = SharedMeterBuffer::new();
    let mut smoother = WaveformSmoother::standard();
    assert!(tx.publish(MeterFrame {
        host_time: 500,
        rms: 0.6,
        peak: 0.9,
        bands: [0.2, 0.4, 0.6, 0.8, 0.7, 0.5, 0.3, 0.1],
        is_speech: true,
    }));
    assert!(shared.publish_latest_from_consumer(&mut rx));
    let (_, snap) = shared.load();
    let active = smoother.step(snap);
    assert!(active.rms > 0.3);

    let mut decayed = active;
    for _ in 0..30 {
        decayed = smoother.decay_step();
    }
    assert!(decayed.rms < 0.01);

    let uniforms =
        OwoPillUniforms::from_frame(HudState::MeetingRecording, active, [220.0, 72.0], 1.5, 2.0);
    assert_eq!(uniforms.mode, HudState::MeetingRecording.shader_mode());
    assert_eq!(uniforms.tint_color, OwOTokens::TELEMETRY_CYAN.to_rgba_f32());
    assert!(uniforms.bands_lo[3] > uniforms.bands_lo[0]);

    let cmd_uniforms =
        OwoPillUniforms::from_frame(HudState::CommandListening, active, [220.0, 72.0], 1.5, 2.0);
    assert_eq!(cmd_uniforms.mode, HudState::CommandListening.shader_mode());
    assert_eq!(
        cmd_uniforms.tint_color,
        OwOTokens::SATIN_BRASS.to_rgba_f32()
    );
    assert!(cmd_uniforms.pulse > 0.0);

    let rest_uniforms =
        OwoPillUniforms::from_frame(HudState::Resting, active, [112.0, 24.0], 1.5, 2.0);
    assert_eq!(rest_uniforms.mode, HudState::Resting.shader_mode());
    assert_eq!(rest_uniforms.pulse, 0.0);

    // Backdrop detection returns a valid enum variant without crashing headlessly.
    let backdrop = detect_preferred_backdrop();
    assert!(matches!(
        backdrop,
        BackdropKind::LiquidGlass | BackdropKind::VisualEffect
    ));
    Ok(())
}

#[test]
fn msl_shader_contains_required_entry_points_and_compiles_cleanly() -> MacOsResult<()> {
    assert!(OWO_PILL_MSL_SOURCE.contains(OWO_PILL_VERTEX_FN));
    assert!(OWO_PILL_MSL_SOURCE.contains(OWO_PILL_FRAGMENT_FN));

    let outcome = verify_shader_runtime_compilation()?;
    match outcome {
        ShaderCompileOutcome::CompiledRuntime { device_name } => {
            assert!(!device_name.is_empty());
        }
        ShaderCompileOutcome::SkippedUnavailable { reason } => {
            assert!(!reason.is_empty());
        }
        ShaderCompileOutcome::CompiledOfflineToolchain => {}
    }
    Ok(())
}

#[test]
fn pill_layout_and_menu_bar_end_to_end_dispatch_contract() -> MacOsResult<()> {
    let layout = PillLayout::from_config(HudConfig::default())?;
    assert!(layout.cancel_button.origin.x < layout.waveform_canvas.origin.x);
    assert!(
        layout.waveform_canvas.origin.x + layout.waveform_canvas.size.width
            < layout.commit_button.origin.x
    );
    assert_eq!(
        layout.hit_test(layout.cancel_button.center()),
        Some(HudAction::Cancel)
    );
    assert_eq!(
        layout.hit_test(layout.commit_button.center()),
        Some(HudAction::Commit)
    );

    let state = MenuBarState {
        dictation: DictationDisplayState::CommandMode,
        hotkey: HotkeySummary::from_trigger(TriggerKey::Fn, true),
        fn_conflict: FnConflictStatus::StartDictation,
        meeting: MeetingTimerState {
            active: true,
            elapsed_secs: 3_723,
        },
        has_last_transcript: true,
        control_socket_enabled: false,
        feedback_enabled: true,
        permissions: TccPermissionsState {
            microphone: MicrophoneTccStatus::Granted,
            accessibility: AccessibilityStatus::Trusted,
            audio_capture: AudioCaptureTccStatus::ActiveAudioDetected,
        },
        notice: None,
    };

    assert_eq!(format_elapsed_timer(3_723), "01:02:03");
    assert_eq!(status_bar_title(&state), " ● 01:02:03");

    let model = build_menu_model(&state);
    assert!(model.iter().any(|item| matches!(
        item,
        MenuBarItem::Info(text) if text.contains("Command Mode") && text.contains("Double-tap Fn")
    )));
    assert!(model.iter().any(|item| matches!(
        item,
        MenuBarItem::Action {
            action: MenuBarAction::StopDictation,
            enabled: true,
            ..
        }
    )));
    assert!(model.iter().any(|item| matches!(
        item,
        MenuBarItem::Action {
            action: MenuBarAction::CopyLastTranscript,
            enabled: true,
            ..
        }
    )));
    assert!(model.iter().any(|item| matches!(
        item,
        MenuBarItem::Action {
            action: MenuBarAction::ToggleControlSocket,
            checked: Some(false),
            ..
        }
    )));
    assert!(model.iter().any(|item| matches!(
        item,
        MenuBarItem::Action {
            action: MenuBarAction::FlagLastDictation,
            enabled: true,
            ..
        }
    )));
    // Flag Last Dictation is hidden when feedback_enabled is false (default fail-closed).
    let default_model = build_menu_model(&MenuBarState::default());
    assert!(!default_model.iter().any(|item| matches!(
        item,
        MenuBarItem::Action {
            action: MenuBarAction::FlagLastDictation,
            ..
        }
    )));
    assert_eq!(
        MenuBarAction::from_tag(
            MenuBarAction::OpenSystemSettings(SystemSettingsPane::AudioCapture).tag()
        ),
        Some(MenuBarAction::OpenSystemSettings(
            SystemSettingsPane::AudioCapture
        ))
    );

    let paths = MenuBarPaths::from_home(Path::new("/var/empty/home"));
    assert!(paths.snippets_path.ends_with("snippets.toml"));
    assert!(paths.dictionary_path.ends_with("dictionary.toml"));

    // Verify zero forbidden private/WindowServer Screen Recording APIs in new modules.
    let hud_src = include_str!("../src/hud.rs");
    let metal_src = include_str!("../src/metal_waveform.rs");
    let menu_src = include_str!("../src/menubar.rs");
    for src in [hud_src, metal_src, menu_src] {
        assert!(!src.contains("CGWindowListCopyWindowInfo"));
    }
    Ok(())
}
