//! Unit tests for the pure, clock-injected [`MeetingDetector`] state machine.

use std::time::{Duration, Instant};

use owo_core::{MeetingAutoDetectMode, MeetingDetectionSettings};
use owo_meeting::{
    AudioProcessInfo, DetectedMeetingApp, DetectorEvent, DetectorState, MeetingDetector,
    normalize_meeting_bundle_id,
};

fn proc_info(
    object_id: u32,
    pid: i32,
    bundle_id: Option<&str>,
    is_running_input: bool,
    is_running_output: bool,
) -> AudioProcessInfo {
    AudioProcessInfo {
        object_id,
        pid,
        bundle_id: bundle_id.map(str::to_owned),
        is_running_input,
        is_running_output,
    }
}

fn settings_with_mode(mode: MeetingAutoDetectMode) -> MeetingDetectionSettings {
    MeetingDetectionSettings {
        mode,
        ..MeetingDetectionSettings::default()
    }
}

#[test]
fn off_mode_never_triggers_even_for_active_zoom_call() {
    let mut detector =
        MeetingDetector::new(settings_with_mode(MeetingAutoDetectMode::Off)).with_self_pid(9999);
    let t0 = Instant::now();
    let zoom = vec![proc_info(1, 1001, Some("us.zoom.xos"), true, true)];

    assert_eq!(detector.poll(&zoom, t0), None);
    assert_eq!(detector.poll(&zoom, t0 + Duration::from_secs(30)), None);
    assert_eq!(detector.state(), DetectorState::Idle);
}

#[test]
fn dedicated_conferencing_app_triggers_on_sustained_input_only() {
    let mut detector =
        MeetingDetector::new(settings_with_mode(MeetingAutoDetectMode::Prompt)).with_self_pid(9999);
    let t0 = Instant::now();
    let zoom_input_only = vec![proc_info(1, 1001, Some("us.zoom.xos"), true, false)];

    assert_eq!(detector.poll(&zoom_input_only, t0), None);
    assert_eq!(detector.state(), DetectorState::DebouncingStart);

    assert_eq!(
        detector.poll(&zoom_input_only, t0 + Duration::from_secs(4)),
        None
    );
    assert_eq!(detector.state(), DetectorState::DebouncingStart);

    let event = detector.poll(&zoom_input_only, t0 + Duration::from_secs(5));
    assert_eq!(
        event,
        Some(DetectorEvent::PromptMeeting(DetectedMeetingApp {
            bundle_id: "us.zoom.xos".to_owned(),
            display_name: "Zoom".to_owned(),
            pid: 1001,
        }))
    );
    assert_eq!(detector.state(), DetectorState::Prompting);
}

#[test]
fn browser_requires_full_duplex_to_avoid_youtube_and_voice_note_false_positives() {
    let mut detector = MeetingDetector::new(settings_with_mode(MeetingAutoDetectMode::AutoRecord))
        .with_self_pid(9999);
    let t0 = Instant::now();

    let youtube_output_only = vec![proc_info(1, 2001, Some("com.google.Chrome"), false, true)];
    assert_eq!(detector.poll(&youtube_output_only, t0), None);
    assert_eq!(
        detector.poll(&youtube_output_only, t0 + Duration::from_secs(30)),
        None
    );
    assert_eq!(detector.state(), DetectorState::Idle);

    let voice_note_input_only = vec![proc_info(1, 2001, Some("com.google.Chrome"), true, false)];
    assert_eq!(
        detector.poll(&voice_note_input_only, t0 + Duration::from_secs(31)),
        None
    );
    assert_eq!(
        detector.poll(&voice_note_input_only, t0 + Duration::from_secs(60)),
        None
    );
    assert_eq!(detector.state(), DetectorState::Idle);

    let chrome_meet_split_helpers = vec![
        proc_info(1, 2002, Some("com.google.Chrome.helper"), true, false),
        proc_info(2, 2003, Some("com.google.Chrome.helper.GPU"), false, true),
    ];
    let t1 = t0 + Duration::from_secs(61);
    assert_eq!(detector.poll(&chrome_meet_split_helpers, t1), None);
    assert_eq!(detector.state(), DetectorState::DebouncingStart);

    let started = detector.poll(&chrome_meet_split_helpers, t1 + Duration::from_secs(5));
    assert_eq!(
        started,
        Some(DetectorEvent::AutoStartMeeting(DetectedMeetingApp {
            bundle_id: "com.google.Chrome".to_owned(),
            display_name: "Google Chrome".to_owned(),
            pid: 2002,
        }))
    );
    assert_eq!(detector.state(), DetectorState::Active);
}

#[test]
fn helper_bundle_normalization_maps_webkit_facetime_and_electron_helpers() {
    let facetime_running = vec![
        proc_info(1, 3001, Some("com.apple.FaceTime"), false, false),
        proc_info(2, 3002, Some("com.apple.avconferenced"), true, true),
    ];
    assert_eq!(
        normalize_meeting_bundle_id("com.apple.avconferenced", &facetime_running),
        Some("com.apple.FaceTime".to_owned())
    );
    assert_eq!(
        normalize_meeting_bundle_id("com.apple.avconferenced", &[]),
        None
    );
    assert_eq!(
        normalize_meeting_bundle_id("com.apple.WebKit.GPU", &[]),
        Some("com.apple.Safari".to_owned())
    );
    assert_eq!(
        normalize_meeting_bundle_id("com.apple.WebKit.WebContent", &[]),
        Some("com.apple.Safari".to_owned())
    );
    assert_eq!(
        normalize_meeting_bundle_id("com.microsoft.teams2.helper.renderer", &[]),
        Some("com.microsoft.teams2".to_owned())
    );
    assert_eq!(
        normalize_meeting_bundle_id("com.tinyspeck.slackmacgap.Helper", &[]),
        Some("com.tinyspeck.slackmacgap".to_owned())
    );
    assert_eq!(
        normalize_meeting_bundle_id("us.zoom.caphost", &[]),
        Some("us.zoom.xos".to_owned())
    );

    let mut detector = MeetingDetector::new(settings_with_mode(MeetingAutoDetectMode::AutoRecord))
        .with_self_pid(9999);
    let t0 = Instant::now();
    assert_eq!(detector.poll(&facetime_running, t0), None);
    let event = detector.poll(&facetime_running, t0 + Duration::from_secs(5));
    assert_eq!(
        event,
        Some(DetectorEvent::AutoStartMeeting(DetectedMeetingApp {
            bundle_id: "com.apple.FaceTime".to_owned(),
            display_name: "FaceTime".to_owned(),
            pid: 3002,
        }))
    );
}

#[test]
fn safari_webkit_full_duplex_triggers_safari_and_respects_debounce_reset() {
    let mut detector =
        MeetingDetector::new(settings_with_mode(MeetingAutoDetectMode::Prompt)).with_self_pid(9999);
    let t0 = Instant::now();
    let safari = vec![
        proc_info(1, 4001, Some("com.apple.WebKit.GPU"), true, true),
        proc_info(2, 4002, Some("com.apple.WebKit.WebContent"), false, true),
    ];

    assert_eq!(detector.poll(&safari, t0), None);
    assert_eq!(detector.poll(&safari, t0 + Duration::from_secs(3)), None);
    assert_eq!(detector.poll(&[], t0 + Duration::from_secs(4)), None);
    assert_eq!(detector.state(), DetectorState::Idle);

    let t1 = t0 + Duration::from_secs(10);
    assert_eq!(detector.poll(&safari, t1), None);
    assert_eq!(detector.poll(&safari, t1 + Duration::from_secs(4)), None);
    assert_eq!(
        detector.poll(&safari, t1 + Duration::from_secs(5)),
        Some(DetectorEvent::PromptMeeting(DetectedMeetingApp {
            bundle_id: "com.apple.Safari".to_owned(),
            display_name: "Safari".to_owned(),
            pid: 4001,
        }))
    );
}

#[test]
fn self_pid_and_excluded_bundle_ids_are_never_detected() {
    let settings = MeetingDetectionSettings {
        mode: MeetingAutoDetectMode::AutoRecord,
        excluded_bundle_ids: vec!["com.tinyspeck.slackmacgap".to_owned()],
        extra_bundle_ids: vec!["com.example.custommeet".to_owned()],
        ..MeetingDetectionSettings::default()
    };
    let mut detector = MeetingDetector::new(settings).with_self_pid(4242);
    let t0 = Instant::now();

    let ignored = vec![
        proc_info(1, 4242, Some("us.zoom.xos"), true, true),
        proc_info(
            2,
            5001,
            Some("dev.constdecimalserrno.owo-speak"),
            true,
            true,
        ),
        proc_info(
            3,
            5002,
            Some("com.tinyspeck.slackmacgap.helper"),
            true,
            true,
        ),
    ];
    assert_eq!(detector.poll(&ignored, t0), None);
    assert_eq!(detector.poll(&ignored, t0 + Duration::from_secs(15)), None);
    assert_eq!(detector.state(), DetectorState::Idle);

    let custom = vec![proc_info(
        4,
        5003,
        Some("com.example.custommeet"),
        true,
        false,
    )];
    let t1 = t0 + Duration::from_secs(20);
    assert_eq!(detector.poll(&custom, t1), None);
    assert_eq!(
        detector.poll(&custom, t1 + Duration::from_secs(5)),
        Some(DetectorEvent::AutoStartMeeting(DetectedMeetingApp {
            bundle_id: "com.example.custommeet".to_owned(),
            display_name: "custommeet".to_owned(),
            pid: 5003,
        }))
    );
}

#[test]
fn stop_grace_survives_brief_mute_or_airpods_reconnect_and_stops_when_expired() {
    let mut detector = MeetingDetector::new(settings_with_mode(MeetingAutoDetectMode::AutoRecord))
        .with_self_pid(9999);
    let t0 = Instant::now();
    let teams = vec![proc_info(1, 6001, Some("com.microsoft.teams2"), true, true)];

    assert_eq!(detector.poll(&teams, t0), None);
    assert!(matches!(
        detector.poll(&teams, t0 + Duration::from_secs(5)),
        Some(DetectorEvent::AutoStartMeeting(_))
    ));
    assert_eq!(detector.state(), DetectorState::Active);

    let t_mute = t0 + Duration::from_secs(10);
    assert_eq!(detector.poll(&[], t_mute), None);
    assert_eq!(detector.state(), DetectorState::GraceStopping);

    assert_eq!(detector.poll(&[], t_mute + Duration::from_secs(19)), None);
    assert_eq!(detector.state(), DetectorState::GraceStopping);

    assert_eq!(
        detector.poll(&teams, t_mute + Duration::from_secs(19)),
        None
    );
    assert_eq!(detector.state(), DetectorState::Active);

    let t_end = t_mute + Duration::from_secs(30);
    assert_eq!(detector.poll(&[], t_end), None);
    assert_eq!(detector.state(), DetectorState::GraceStopping);
    assert_eq!(
        detector.poll(&[], t_end + Duration::from_secs(20)),
        Some(DetectorEvent::AutoStopMeeting(DetectedMeetingApp {
            bundle_id: "com.microsoft.teams2".to_owned(),
            display_name: "Microsoft Teams".to_owned(),
            pid: 6001,
        }))
    );
    assert_eq!(detector.state(), DetectorState::Idle);
}

#[test]
fn prompt_accept_dismiss_snooze_and_timeout_behave_deterministically() {
    let mut detector =
        MeetingDetector::new(settings_with_mode(MeetingAutoDetectMode::Prompt)).with_self_pid(9999);
    let t0 = Instant::now();
    let zoom_pid1 = vec![proc_info(1, 7001, Some("us.zoom.xos"), true, true)];

    assert_eq!(detector.poll(&zoom_pid1, t0), None);
    assert!(matches!(
        detector.poll(&zoom_pid1, t0 + Duration::from_secs(5)),
        Some(DetectorEvent::PromptMeeting(_))
    ));

    let t_dismiss = t0 + Duration::from_secs(6);
    detector.dismiss_prompt(t_dismiss);
    assert_eq!(detector.state(), DetectorState::Idle);

    assert_eq!(
        detector.poll(&zoom_pid1, t_dismiss + Duration::from_secs(100)),
        None
    );
    assert_eq!(detector.state(), DetectorState::Idle);

    let zoom_pid2 = vec![proc_info(2, 7002, Some("us.zoom.xos"), true, true)];
    let t_new_pid = t_dismiss + Duration::from_secs(10);
    assert_eq!(detector.poll(&zoom_pid2, t_new_pid), None);
    assert!(matches!(
        detector.poll(&zoom_pid2, t_new_pid + Duration::from_secs(5)),
        Some(DetectorEvent::PromptMeeting(app)) if app.pid == 7002
    ));

    let t_timeout = t_new_pid + Duration::from_secs(5 + 30);
    assert_eq!(
        detector.poll(&zoom_pid2, t_timeout),
        Some(DetectorEvent::PromptExpired(DetectedMeetingApp {
            bundle_id: "us.zoom.xos".to_owned(),
            display_name: "Zoom".to_owned(),
            pid: 7002,
        }))
    );
    assert_eq!(detector.state(), DetectorState::Idle);

    let t_after_snooze = t_dismiss + Duration::from_secs(181);
    assert_eq!(detector.poll(&zoom_pid1, t_after_snooze), None);
    assert!(matches!(
        detector.poll(&zoom_pid1, t_after_snooze + Duration::from_secs(5)),
        Some(DetectorEvent::PromptMeeting(app)) if app.pid == 7001
    ));

    assert!(detector.accept_prompt());
    assert_eq!(detector.state(), DetectorState::Active);
}

#[test]
fn manual_stop_snoozes_same_process_while_back_to_back_calls_work() {
    let mut detector = MeetingDetector::new(settings_with_mode(MeetingAutoDetectMode::AutoRecord))
        .with_self_pid(9999);
    let t0 = Instant::now();
    let zoom = vec![proc_info(1, 8001, Some("us.zoom.xos"), true, true)];

    assert_eq!(detector.poll(&zoom, t0), None);
    assert!(matches!(
        detector.poll(&zoom, t0 + Duration::from_secs(5)),
        Some(DetectorEvent::AutoStartMeeting(_))
    ));

    let t_manual_stop = t0 + Duration::from_secs(20);
    detector.notify_manual_stop(t_manual_stop);
    assert_eq!(detector.state(), DetectorState::Idle);

    assert_eq!(
        detector.poll(&zoom, t_manual_stop + Duration::from_secs(60)),
        None
    );
    assert_eq!(detector.state(), DetectorState::Idle);

    let discord = vec![proc_info(2, 8002, Some("com.hnc.Discord"), true, true)];
    let t_discord = t_manual_stop + Duration::from_secs(61);
    assert_eq!(detector.poll(&discord, t_discord), None);
    assert!(matches!(
        detector.poll(&discord, t_discord + Duration::from_secs(5)),
        Some(DetectorEvent::AutoStartMeeting(app)) if app.bundle_id == "com.hnc.Discord"
    ));

    let t_discord_end = t_discord + Duration::from_secs(10);
    assert_eq!(detector.poll(&[], t_discord_end), None);
    assert!(matches!(
        detector.poll(&[], t_discord_end + Duration::from_secs(20)),
        Some(DetectorEvent::AutoStopMeeting(app)) if app.bundle_id == "com.hnc.Discord"
    ));

    let t_back_to_back = t_discord_end + Duration::from_secs(21);
    assert_eq!(detector.poll(&discord, t_back_to_back), None);
    assert!(matches!(
        detector.poll(&discord, t_back_to_back + Duration::from_secs(5)),
        Some(DetectorEvent::AutoStartMeeting(app)) if app.bundle_id == "com.hnc.Discord"
    ));
}

#[test]
fn auto_stop_false_keeps_active_state_until_manual_stop() {
    let settings = MeetingDetectionSettings {
        mode: MeetingAutoDetectMode::AutoRecord,
        auto_stop: false,
        ..MeetingDetectionSettings::default()
    };
    let mut detector = MeetingDetector::new(settings).with_self_pid(9999);
    let t0 = Instant::now();
    let loom = vec![proc_info(1, 9001, Some("com.loom.desktop"), true, false)];

    assert_eq!(detector.poll(&loom, t0), None);
    assert!(matches!(
        detector.poll(&loom, t0 + Duration::from_secs(5)),
        Some(DetectorEvent::AutoStartMeeting(_))
    ));
    assert_eq!(detector.poll(&[], t0 + Duration::from_secs(60)), None);
    assert_eq!(detector.state(), DetectorState::Active);

    detector.notify_manual_stop(t0 + Duration::from_secs(61));
    assert_eq!(detector.state(), DetectorState::Idle);
}

#[test]
fn review_edge_cases_helper_segment_zero_pid_and_prompt_end_without_snooze() {
    assert_eq!(
        normalize_meeting_bundle_id("com.helperapp.meeting", &[]),
        Some("com.helperapp.meeting".to_owned())
    );
    assert_eq!(
        normalize_meeting_bundle_id("com.example.helpers", &[]),
        Some("com.example.helpers".to_owned())
    );

    let mut detector =
        MeetingDetector::new(settings_with_mode(MeetingAutoDetectMode::Prompt)).with_self_pid(9999);
    let t0 = Instant::now();
    let zoom_with_zero_pid_sibling = vec![
        proc_info(1, 0, Some("us.zoom.xos.helper"), true, false),
        proc_info(2, 5555, Some("us.zoom.xos"), true, true),
    ];
    assert_eq!(detector.poll(&zoom_with_zero_pid_sibling, t0), None);
    assert_eq!(
        detector.poll(&zoom_with_zero_pid_sibling, t0 + Duration::from_secs(5)),
        Some(DetectorEvent::PromptMeeting(DetectedMeetingApp {
            bundle_id: "us.zoom.xos".to_owned(),
            display_name: "Zoom".to_owned(),
            pid: 5555,
        }))
    );

    let t_gone_late = t0 + Duration::from_secs(60);
    assert_eq!(
        detector.poll(&[], t_gone_late),
        Some(DetectorEvent::PromptExpired(DetectedMeetingApp {
            bundle_id: "us.zoom.xos".to_owned(),
            display_name: "Zoom".to_owned(),
            pid: 5555,
        }))
    );

    let t_rejoin = t_gone_late + Duration::from_secs(1);
    assert_eq!(detector.poll(&zoom_with_zero_pid_sibling, t_rejoin), None);
    assert_eq!(detector.state(), DetectorState::DebouncingStart);
}
