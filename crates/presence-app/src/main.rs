use gpui::*;
use image::{Frame, RgbaImage};
use presence_ai::{BoundingBox, FaceTrackingResult, Point2D, ProcessTelemetry, StudioProcessor};
use presence_capture::{CameraDevice, CameraPermission, MacCaptureSession, RawFaceData};
use presence_pipeline::{
    EyeContactEngine, FramingPreset, LatencyMetrics, ProfileStore, StudioConfig,
};
use smallvec::smallvec;
use std::sync::Arc;
use std::time::{Duration, Instant};

struct PresenceApp {
    profiles: ProfileStore,
    config: StudioConfig,
    metrics: LatencyMetrics,
    telemetry: ProcessTelemetry,
    devices: Vec<CameraDevice>,
    active_device_idx: usize,
    capture: MacCaptureSession,
    processor: StudioProcessor,
    current_image: Option<Arc<RenderImage>>,
    last_face: FaceTrackingResult,
    last_frame_instant: Option<Instant>,
    calibrated: bool,
    // Collapsible dropdown states
    profiles_open: bool,
    eye_contact_open: bool,
    face_tracking_open: bool,
    camera_output_open: bool,
    status_toast: Option<(String, Instant)>,
}

impl PresenceApp {
    fn new(cx: &mut Context<Self>) -> Self {
        let devices = MacCaptureSession::list_devices();
        let mut capture = MacCaptureSession::new();
        let first_id = devices.first().map(|d| d.id.as_str());
        capture.start(first_id);

        let processor = StudioProcessor::new();
        let profiles = ProfileStore::load();
        let mut config = profiles.active_profile().config.clone();
        if !processor.has_neural_model() {
            config.eye_contact_engine = EyeContactEngine::RigidIris;
        }
        let neural_backend = processor.neural_backend.clone();

        cx.spawn(async |this, cx| {
            loop {
                cx.background_executor()
                    .timer(Duration::from_millis(16))
                    .await;
                let alive = this
                    .update(cx, |_this, cx| {
                        cx.notify();
                    })
                    .is_ok();
                if !alive {
                    break;
                }
            }
        })
        .detach();

        Self {
            profiles,
            config,
            metrics: LatencyMetrics::default(),
            telemetry: ProcessTelemetry {
                neural_backend,
                gimbal_zoom: 1.0,
                ..Default::default()
            },
            devices,
            active_device_idx: 0,
            capture,
            processor,
            current_image: None,
            last_face: FaceTrackingResult::default(),
            last_frame_instant: None,
            calibrated: false,
            profiles_open: false,
            eye_contact_open: true,
            face_tracking_open: false,
            camera_output_open: false,
            status_toast: None,
        }
    }

    fn set_toast(&mut self, msg: impl Into<String>) {
        self.status_toast = Some((msg.into(), Instant::now()));
    }

    fn is_dirty(&self) -> bool {
        self.profiles.active_profile().config != self.config
    }

    fn select_profile(&mut self, index: usize) {
        if index < self.profiles.profiles.len() {
            self.profiles.active_index = index;
            self.config = self.profiles.profiles[index].config.clone();
            if !self.processor.has_neural_model() {
                self.config.eye_contact_engine = EyeContactEngine::RigidIris;
            }
            self.profiles.save();
            self.profiles_open = false;
            let name = self.profiles.active_profile().name.clone();
            self.set_toast(format!("Loaded \"{}\"", name));
        }
    }

    fn save_active_profile(&mut self) {
        self.profiles.update_active_config(self.config.clone());
        let name = self.profiles.active_profile().name.clone();
        self.set_toast(format!("Saved \"{}\"", name));
    }

    fn save_new_profile(&mut self) {
        let idx = self.profiles.save_as_new(self.config.clone());
        let name = self.profiles.profiles[idx].name.clone();
        self.set_toast(format!("Created \"{}\"", name));
    }

    fn delete_active_profile(&mut self) {
        let old_name = self.profiles.active_profile().name.clone();
        if self.profiles.delete_active() {
            self.config = self.profiles.active_profile().config.clone();
            self.set_toast(format!("Deleted \"{}\"", old_name));
        }
    }

    fn cycle_camera(&mut self) {
        self.devices = MacCaptureSession::list_devices();
        if self.devices.is_empty() {
            return;
        }
        self.active_device_idx = (self.active_device_idx + 1) % self.devices.len();
        let id = self.devices[self.active_device_idx].id.clone();
        self.capture.start(Some(&id));
    }

    fn calibrate_camera_gaze(&mut self) {
        if let Some([ox, oy]) = self.processor.current_eye_offset_norm() {
            self.config.eye_horizontal_bias = ox.clamp(-0.30, 0.30);
            self.config.eye_vertical_lift = (-oy).clamp(-0.20, 0.32);
            self.calibrated = true;
            self.set_toast("Calibrated to camera lens");
        }
    }

    fn reset_calibration(&mut self) {
        self.config.eye_horizontal_bias = 0.0;
        self.config.eye_vertical_lift = 0.14;
        self.calibrated = false;
        self.set_toast("Reset eye calibration");
    }

    fn poll_and_process(&mut self, window: &mut Window) {
        if let Some((_, ts)) = &self.status_toast
            && ts.elapsed() > Duration::from_secs(3)
        {
            self.status_toast = None;
        }

        if let Some(captured) = self.capture.poll_frame() {
            let now = Instant::now();
            if let Some(prev) = self.last_frame_instant {
                let dt = now.duration_since(prev).as_secs_f32();
                if dt > 0.001 {
                    let inst_fps = 1.0 / dt;
                    self.metrics.fps = if self.metrics.fps == 0.0 {
                        inst_fps
                    } else {
                        self.metrics.fps * 0.85 + inst_fps * 0.15
                    };
                }
            }
            self.last_frame_instant = Some(now);

            let face = convert_face(&captured.face);
            self.last_face = face.clone();

            let (processed_bgra, telemetry) =
                self.processor
                    .process_frame(&captured.frame, &face, &self.config);

            self.metrics.capture_ms = captured.capture_ms;
            self.metrics.vision_ms = captured.face.ai_ms;
            self.metrics.gaze_ms = telemetry.gaze_ms;
            self.metrics.render_ms = telemetry.render_ms;
            self.metrics.total_ms =
                captured.capture_ms + telemetry.gaze_ms + telemetry.render_ms;
            self.telemetry = telemetry;

            if let Some(rgba) =
                RgbaImage::from_raw(captured.frame.width, captured.frame.height, processed_bgra)
            {
                let render_img = Arc::new(RenderImage::new(smallvec![Frame::new(rgba)]));
                if let Some(old) = self.current_image.replace(render_img) {
                    let _ = window.drop_image(old);
                }
            }
        }
    }
}

fn convert_face(raw: &RawFaceData) -> FaceTrackingResult {
    let left_eye_contour = raw.left_eye_pts[..raw.left_eye_count]
        .iter()
        .map(|p| Point2D { x: p.x, y: p.y })
        .collect();
    let right_eye_contour = raw.right_eye_pts[..raw.right_eye_count]
        .iter()
        .map(|p| Point2D { x: p.x, y: p.y })
        .collect();

    FaceTrackingResult {
        face_detected: raw.face_detected,
        face_bounds: BoundingBox {
            x: raw.face_x,
            y: raw.face_y,
            width: raw.face_w,
            height: raw.face_h,
        },
        left_eye_contour,
        right_eye_contour,
        left_pupil: raw.has_left_pupil.then_some(Point2D {
            x: raw.left_pupil.x,
            y: raw.left_pupil.y,
        }),
        right_pupil: raw.has_right_pupil.then_some(Point2D {
            x: raw.right_pupil.x,
            y: raw.right_pupil.y,
        }),
        yaw_deg: raw.yaw_deg,
        pitch_deg: raw.pitch_deg,
        roll_deg: raw.roll_deg,
    }
}

impl Render for PresenceApp {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        self.poll_and_process(window);

        let eye_on = self.config.eye_contact_enabled;
        let engine = self.config.eye_contact_engine;
        let strength = self.config.eye_contact_strength;
        let lift = self.config.eye_vertical_lift;
        let h_bias = self.config.eye_horizontal_bias;
        let track_on = self.config.face_tracking_enabled;
        let framing = self.config.framing_preset;
        let smoothing = self.config.auto_frame_smoothing;
        let horizon_on = self.config.auto_level_horizon;
        let mirror_cam = self.config.mirror_camera;
        let compare_on = self.config.show_before_after;
        let hud_on = self.config.show_tracking_hud;
        let budget_ok = self.metrics.within_live_budget();
        let dirty = self.is_dirty();
        let active_profile_name = self.profiles.active_profile().name.clone();
        let active_is_builtin = self.profiles.active_profile().builtin;
        let profile_names: Vec<(usize, String, bool)> = self
            .profiles
            .profiles
            .iter()
            .enumerate()
            .map(|(i, p)| (i, p.name.clone(), i == self.profiles.active_index))
            .collect();

        let camera_label = self
            .devices
            .get(self.active_device_idx)
            .map(|d| d.name.clone())
            .unwrap_or_else(|| "Default Camera".to_string());

        let stage_content = if let Some(image) = self.current_image.clone() {
            let mut stage = div()
                .relative()
                .size_full()
                .flex()
                .items_center()
                .justify_center()
                .overflow_hidden()
                .child(
                    img(image)
                        .size_full()
                        .object_fit(ObjectFit::Contain)
                        .rounded_xl(),
                );

            // Split-screen side labels so user clearly knows which side is Original vs Presence
            if compare_on {
                stage = stage
                    .child(
                        div()
                            .absolute()
                            .top_4()
                            .left_4()
                            .px_3()
                            .py_1()
                            .rounded_full()
                            .bg(rgba(0x111216cc))
                            .border_1()
                            .border_color(rgb(0x3a3e4d))
                            .text_xs()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(rgb(0xdbe0e8))
                            .child("ORIGINAL"),
                    )
                    .child(
                        div()
                            .absolute()
                            .top_4()
                            .right_4()
                            .px_3()
                            .py_1()
                            .rounded_full()
                            .bg(rgba(0x5865f2dd))
                            .border_1()
                            .border_color(rgb(0x7983f5))
                            .text_xs()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(rgb(0xffffff))
                            .child("PRESENCE"),
                    );
            }

            // Broadcast parity indicator badge at bottom-left
            stage = stage.child(
                div()
                    .absolute()
                    .bottom_4()
                    .left_4()
                    .px_2p5()
                    .py_1()
                    .rounded_md()
                    .bg(rgba(0x111216bf))
                    .text_xs()
                    .text_color(rgb(0xb5bac1))
                    .child(if mirror_cam {
                        "Broadcast Output • Mirrored"
                    } else {
                        "Broadcast Output • True Orientation"
                    }),
            );

            if let Some((msg, _)) = &self.status_toast {
                stage = stage.child(
                    div()
                        .absolute()
                        .bottom_4()
                        .right_4()
                        .px_3()
                        .py_1()
                        .rounded_md()
                        .bg(rgba(0x2a5438ee))
                        .text_xs()
                        .text_color(rgb(0xffffff))
                        .child(msg.clone()),
                );
            }

            stage
        } else {
            let status_msg = match self.capture.permission {
                CameraPermission::Denied => {
                    "Camera access denied. Enable camera permission for Presence in System Settings → Privacy & Security → Camera."
                }
                CameraPermission::NotDetermined => "Requesting macOS camera permission…",
                CameraPermission::Authorized => "Starting AVFoundation camera stream…",
            };
            div()
                .size_full()
                .flex()
                .flex_col()
                .items_center()
                .justify_center()
                .px_8()
                .child(
                    div()
                        .text_base()
                        .text_color(rgb(0xb5bac1))
                        .child(status_msg),
                )
        };

        // Build Profiles Dropdown Card
        let mut profiles_card = div()
            .flex()
            .flex_col()
            .p_3()
            .gap_2()
            .rounded_lg()
            .bg(rgb(0x13151a))
            .border_1()
            .border_color(rgb(0x262933))
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_2()
                    .child(
                        div()
                            .id("profiles-dropdown-btn")
                            .flex_1()
                            .flex()
                            .items_center()
                            .gap_2()
                            .cursor_pointer()
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.profiles_open = !this.profiles_open;
                                cx.notify();
                            }))
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(0x949ba4))
                                    .child(if self.profiles_open { "▾" } else { "▸" }),
                            )
                            .child(
                                div()
                                    .text_sm()
                                    .font_weight(FontWeight::MEDIUM)
                                    .child(format!(
                                        "{}{}",
                                        active_profile_name,
                                        if dirty { " •" } else { "" }
                                    )),
                            ),
                    )
                    .child(
                        div()
                            .id("profile-save-btn")
                            .px_2()
                            .py_0p5()
                            .rounded_md()
                            .text_xs()
                            .cursor_pointer()
                            .bg(if dirty { rgb(0x3ba55c) } else { rgb(0x232632) })
                            .text_color(if dirty { rgb(0xffffff) } else { rgb(0x949ba4) })
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.save_active_profile();
                                cx.notify();
                            }))
                            .child("Save"),
                    ),
            );

        if self.profiles_open {
            let mut list = div().flex().flex_col().gap_1().pt_1();
            for (idx, name, is_active) in profile_names {
                list = list.child(
                    div()
                        .id(("profile-item", idx))
                        .px_2p5()
                        .py_1p5()
                        .rounded_md()
                        .text_xs()
                        .cursor_pointer()
                        .bg(if is_active { rgb(0x3c4373) } else { rgb(0x1d2029) })
                        .hover(|s| s.bg(rgb(0x2a2e3d)))
                        .text_color(if is_active { rgb(0xffffff) } else { rgb(0xdbe0e8) })
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.select_profile(idx);
                            cx.notify();
                        }))
                        .child(name),
                );
            }
            let mut actions = div().flex().gap_2().pt_1().text_xs().child(
                div()
                    .id("profile-new-btn")
                    .flex_1()
                    .py_1()
                    .flex()
                    .justify_center()
                    .rounded_md()
                    .bg(rgb(0x232632))
                    .hover(|s| s.bg(rgb(0x2c3040)))
                    .cursor_pointer()
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.save_new_profile();
                        cx.notify();
                    }))
                    .child("+ Save as New"),
            );
            if !active_is_builtin {
                actions = actions.child(
                    div()
                        .id("profile-delete-btn")
                        .px_2p5()
                        .py_1()
                        .rounded_md()
                        .bg(rgb(0x4a2328))
                        .hover(|s| s.bg(rgb(0x632d34)))
                        .text_color(rgb(0xffb4bc))
                        .cursor_pointer()
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.delete_active_profile();
                            cx.notify();
                        }))
                        .child("Delete"),
                );
            }
            profiles_card = profiles_card.child(list).child(actions);
        }

        // Build Eye Contact Collapsible Card
        let mut eye_card = div()
            .flex()
            .flex_col()
            .p_3()
            .gap_2p5()
            .rounded_lg()
            .bg(rgb(0x13151a))
            .border_1()
            .border_color(if eye_on { rgb(0x3c4373) } else { rgb(0x262933) })
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_2()
                    .child(
                        div()
                            .id("eye-dropdown-header")
                            .flex_1()
                            .flex()
                            .items_center()
                            .gap_2()
                            .cursor_pointer()
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.eye_contact_open = !this.eye_contact_open;
                                cx.notify();
                            }))
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(0x949ba4))
                                    .child(if self.eye_contact_open { "▾" } else { "▸" }),
                            )
                            .child(div().text_sm().font_weight(FontWeight::MEDIUM).child("Eye Contact")),
                    )
                    .child(
                        div()
                            .id("toggle-eye-contact")
                            .px_2p5()
                            .py_0p5()
                            .rounded_full()
                            .text_xs()
                            .font_weight(FontWeight::SEMIBOLD)
                            .cursor_pointer()
                            .bg(if eye_on { rgb(0x5865f2) } else { rgb(0x262933) })
                            .text_color(if eye_on { rgb(0xffffff) } else { rgb(0x949ba4) })
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.config.eye_contact_enabled = !this.config.eye_contact_enabled;
                                cx.notify();
                            }))
                            .child(if eye_on { "ON" } else { "OFF" }),
                    ),
            );

        if self.eye_contact_open {
            eye_card = eye_card
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap_1()
                        .child(div().text_xs().text_color(rgb(0x949ba4)).child("Engine"))
                        .child(
                            div()
                                .flex()
                                .gap_1p5()
                                .text_xs()
                                .child(engine_chip(
                                    "Neural CoreML",
                                    EyeContactEngine::NeuralDeepWarp,
                                    engine,
                                    cx,
                                ))
                                .child(engine_chip(
                                    "Rigid Iris",
                                    EyeContactEngine::RigidIris,
                                    engine,
                                    cx,
                                )),
                        ),
                )
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap_1()
                        .child(div().text_xs().text_color(rgb(0x949ba4)).child("Strength"))
                        .child(
                            div()
                                .flex()
                                .gap_1p5()
                                .text_xs()
                                .child(strength_chip("Subtle", 0.65, strength, cx))
                                .child(strength_chip("Natural", 1.0, strength, cx))
                                .child(strength_chip("Strong", 1.35, strength, cx)),
                        ),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap_2()
                        .text_xs()
                        .child(
                            div()
                                .id("lift-down")
                                .px_2()
                                .py_1()
                                .rounded_md()
                                .bg(rgb(0x232632))
                                .hover(|s| s.bg(rgb(0x2c3040)))
                                .cursor_pointer()
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.config.eye_vertical_lift =
                                        (this.config.eye_vertical_lift - 0.03).clamp(-0.10, 0.35);
                                    cx.notify();
                                }))
                                .child("−"),
                        )
                        .child(
                            div()
                                .text_color(rgb(0xb5bac1))
                                .child(format!("Vertical Lift {:+.0}%", lift * 100.0)),
                        )
                        .child(
                            div()
                                .id("lift-up")
                                .px_2()
                                .py_1()
                                .rounded_md()
                                .bg(rgb(0x232632))
                                .hover(|s| s.bg(rgb(0x2c3040)))
                                .cursor_pointer()
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.config.eye_vertical_lift =
                                        (this.config.eye_vertical_lift + 0.03).clamp(-0.10, 0.35);
                                    cx.notify();
                                }))
                                .child("+"),
                        ),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap_2()
                        .text_xs()
                        .child(
                            div()
                                .id("bias-left")
                                .px_2()
                                .py_1()
                                .rounded_md()
                                .bg(rgb(0x232632))
                                .hover(|s| s.bg(rgb(0x2c3040)))
                                .cursor_pointer()
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.config.eye_horizontal_bias =
                                        (this.config.eye_horizontal_bias - 0.03).clamp(-0.30, 0.30);
                                    cx.notify();
                                }))
                                .child("◀"),
                        )
                        .child(
                            div()
                                .text_color(rgb(0xb5bac1))
                                .child(format!("Horiz Bias {:+.0}%", h_bias * 100.0)),
                        )
                        .child(
                            div()
                                .id("bias-right")
                                .px_2()
                                .py_1()
                                .rounded_md()
                                .bg(rgb(0x232632))
                                .hover(|s| s.bg(rgb(0x2c3040)))
                                .cursor_pointer()
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.config.eye_horizontal_bias =
                                        (this.config.eye_horizontal_bias + 0.03).clamp(-0.30, 0.30);
                                    cx.notify();
                                }))
                                .child("▶"),
                        ),
                )
                .child(
                    div()
                        .flex()
                        .gap_1p5()
                        .text_xs()
                        .child(
                            div()
                                .id("calibrate-cam")
                                .flex_1()
                                .py_1p5()
                                .flex()
                                .justify_center()
                                .rounded_md()
                                .bg(if self.calibrated {
                                    rgb(0x2a5438)
                                } else {
                                    rgb(0x232632)
                                })
                                .hover(|s| s.bg(rgb(0x323748)))
                                .cursor_pointer()
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.calibrate_camera_gaze();
                                    cx.notify();
                                }))
                                .child(if self.calibrated {
                                    "✓ Calibrated"
                                } else {
                                    "Calibrate: Look at Lens"
                                }),
                        )
                        .child(
                            div()
                                .id("reset-cal")
                                .px_2p5()
                                .py_1p5()
                                .rounded_md()
                                .bg(rgb(0x20232d))
                                .hover(|s| s.bg(rgb(0x2c3040)))
                                .cursor_pointer()
                                .text_color(rgb(0x949ba4))
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.reset_calibration();
                                    cx.notify();
                                }))
                                .child("Reset"),
                        ),
                );
        }

        // Build Face Tracking Collapsible Card
        let mut face_card = div()
            .flex()
            .flex_col()
            .p_3()
            .gap_2p5()
            .rounded_lg()
            .bg(rgb(0x13151a))
            .border_1()
            .border_color(if track_on { rgb(0x3c4373) } else { rgb(0x262933) })
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_2()
                    .child(
                        div()
                            .id("face-dropdown-header")
                            .flex_1()
                            .flex()
                            .items_center()
                            .gap_2()
                            .cursor_pointer()
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.face_tracking_open = !this.face_tracking_open;
                                cx.notify();
                            }))
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(0x949ba4))
                                    .child(if self.face_tracking_open { "▾" } else { "▸" }),
                            )
                            .child(div().text_sm().font_weight(FontWeight::MEDIUM).child("Face Tracking")),
                    )
                    .child(
                        div()
                            .id("toggle-face-tracking")
                            .px_2p5()
                            .py_0p5()
                            .rounded_full()
                            .text_xs()
                            .font_weight(FontWeight::SEMIBOLD)
                            .cursor_pointer()
                            .bg(if track_on { rgb(0x5865f2) } else { rgb(0x262933) })
                            .text_color(if track_on { rgb(0xffffff) } else { rgb(0x949ba4) })
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.config.face_tracking_enabled =
                                    !this.config.face_tracking_enabled;
                                cx.notify();
                            }))
                            .child(if track_on { "ON" } else { "OFF" }),
                    ),
            );

        if self.face_tracking_open {
            face_card = face_card
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap_1()
                        .child(div().text_xs().text_color(rgb(0x949ba4)).child("Framing"))
                        .child(
                            div()
                                .flex()
                                .gap_1p5()
                                .text_xs()
                                .child(framing_chip("Tight", FramingPreset::Tight, framing, cx))
                                .child(framing_chip("Studio", FramingPreset::Studio, framing, cx))
                                .child(framing_chip("Wide", FramingPreset::Wide, framing, cx)),
                        ),
                )
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap_1()
                        .child(div().text_xs().text_color(rgb(0x949ba4)).child("Gimbal Speed"))
                        .child(
                            div()
                                .flex()
                                .gap_1p5()
                                .text_xs()
                                .child(speed_chip("Snappy", 0.42, smoothing, cx))
                                .child(speed_chip("Balanced", 0.72, smoothing, cx))
                                .child(speed_chip("Smooth", 0.88, smoothing, cx)),
                        ),
                )
                .child(
                    div()
                        .id("toggle-horizon")
                        .flex()
                        .items_center()
                        .justify_between()
                        .px_2p5()
                        .py_1p5()
                        .rounded_md()
                        .text_xs()
                        .bg(if horizon_on { rgb(0x2c3040) } else { rgb(0x20232d) })
                        .cursor_pointer()
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.config.auto_level_horizon = !this.config.auto_level_horizon;
                            cx.notify();
                        }))
                        .child("Auto-Level Horizon")
                        .child(if horizon_on { "ON" } else { "OFF" }),
                );
        }

        // Build Camera & Output Collapsible Card
        let mut output_card = div()
            .flex()
            .flex_col()
            .p_3()
            .gap_2()
            .rounded_lg()
            .bg(rgb(0x13151a))
            .border_1()
            .border_color(rgb(0x262933))
            .child(
                div()
                    .id("output-dropdown-header")
                    .flex()
                    .items_center()
                    .justify_between()
                    .cursor_pointer()
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.camera_output_open = !this.camera_output_open;
                        cx.notify();
                    }))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_2()
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(0x949ba4))
                                    .child(if self.camera_output_open { "▾" } else { "▸" }),
                            )
                            .child(
                                div()
                                    .text_sm()
                                    .font_weight(FontWeight::MEDIUM)
                                    .child("Camera & Output"),
                            ),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(0x6d7480))
                            .child(if mirror_cam { "Mirrored" } else { "Normal" }),
                    ),
            );

        if self.camera_output_open {
            output_card = output_card
                .child(
                    div()
                        .id("toggle-mirror-camera")
                        .flex()
                        .items_center()
                        .justify_between()
                        .px_2p5()
                        .py_1p5()
                        .rounded_md()
                        .text_xs()
                        .bg(if mirror_cam { rgb(0x5865f2) } else { rgb(0x20232d) })
                        .cursor_pointer()
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.config.mirror_camera = !this.config.mirror_camera;
                            cx.notify();
                        }))
                        .child("Mirror Camera Output")
                        .child(if mirror_cam { "ON" } else { "OFF" }),
                )
                .child(
                    div()
                        .text_xs()
                        .text_color(rgb(0x6d7480))
                        .child("Mirrors the outgoing camera feed for Zoom/Discord/OBS so preview matches broadcast."),
                )
                .child(
                    div()
                        .flex()
                        .gap_1p5()
                        .pt_1()
                        .text_xs()
                        .child(
                            div()
                                .id("toggle-before-after")
                                .flex_1()
                                .py_1p5()
                                .flex()
                                .justify_center()
                                .rounded_md()
                                .bg(if compare_on { rgb(0x3ba55c) } else { rgb(0x232632) })
                                .cursor_pointer()
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.config.show_before_after = !this.config.show_before_after;
                                    cx.notify();
                                }))
                                .child("Split Screen"),
                        )
                        .child(
                            div()
                                .id("toggle-hud")
                                .flex_1()
                                .py_1p5()
                                .flex()
                                .justify_center()
                                .rounded_md()
                                .bg(if hud_on { rgb(0x3c4373) } else { rgb(0x232632) })
                                .cursor_pointer()
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.config.show_tracking_hud = !this.config.show_tracking_hud;
                                    cx.notify();
                                }))
                                .child("Tracking HUD"),
                        ),
                );
        }

        div()
            .flex()
            .flex_col()
            .size_full()
            .bg(rgb(0x111216))
            .text_color(rgb(0xf2f3f5))
            // Top bar
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .px_5()
                    .py_3()
                    .bg(rgb(0x181a20))
                    .border_b_1()
                    .border_color(rgb(0x262933))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_3()
                            .child(
                                div()
                                    .text_lg()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .child("Presence"),
                            )
                            .child(
                                div()
                                    .id("camera-picker")
                                    .px_3()
                                    .py_1()
                                    .rounded_md()
                                    .bg(rgb(0x232632))
                                    .hover(|s| s.bg(rgb(0x2c3040)))
                                    .cursor_pointer()
                                    .text_xs()
                                    .text_color(rgb(0xdbe0e8))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.cycle_camera();
                                        cx.notify();
                                    }))
                                    .child(format!("Camera: {}", camera_label)),
                            ),
                    )
                    // Live Latency Monitor HUD
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_3()
                            .px_3()
                            .py_1()
                            .rounded_full()
                            .bg(rgb(0x20232d))
                            .text_xs()
                            .child(
                                div()
                                    .text_color(if budget_ok {
                                        rgb(0x3ba55c)
                                    } else {
                                        rgb(0xfaa61a)
                                    })
                                    .child(format!(
                                        "{:.0} FPS • {:.1} ms",
                                        self.metrics.fps, self.metrics.total_ms
                                    )),
                            )
                            .child(div().text_color(rgb(0x949ba4)).child(format!(
                                "Vision {:.1}ms | Gaze {:.1}ms | Gimbal {:.1}ms",
                                self.metrics.vision_ms,
                                self.metrics.gaze_ms,
                                self.metrics.render_ms
                            ))),
                    ),
            )
            // Main workspace
            .child(
                div()
                    .flex()
                    .flex_1()
                    .p_5()
                    .gap_5()
                    .overflow_hidden()
                    // Live video preview stage (exact broadcast output)
                    .child(
                        div()
                            .flex()
                            .flex_1()
                            .rounded_xl()
                            .bg(rgb(0x0b0c0f))
                            .border_1()
                            .border_color(rgb(0x262933))
                            .overflow_hidden()
                            .child(stage_content),
                    )
                    // Right collapsible studio rail
                    .child(
                        div()
                            .id("control-rail")
                            .flex()
                            .flex_col()
                            .w(px(308.0))
                            .p_3p5()
                            .gap_2p5()
                            .overflow_y_scroll()
                            .rounded_xl()
                            .bg(rgb(0x181a20))
                            .border_1()
                            .border_color(rgb(0x262933))
                            .child(
                                div()
                                    .text_xs()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(rgb(0x949ba4))
                                    .child("PROFILES"),
                            )
                            .child(profiles_card)
                            .child(
                                div()
                                    .mt_1()
                                    .text_xs()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(rgb(0x949ba4))
                                    .child("STUDIO EFFECTS"),
                            )
                            .child(eye_card)
                            .child(face_card)
                            .child(output_card)
                            // Telemetry Footer
                            .child(
                                div()
                                    .mt_auto()
                                    .p_2p5()
                                    .rounded_lg()
                                    .bg(rgb(0x13151a))
                                    .border_1()
                                    .border_color(rgb(0x262933))
                                    .flex()
                                    .flex_col()
                                    .gap_1()
                                    .text_xs()
                                    .child(
                                        div()
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(if self.last_face.face_detected {
                                                rgb(0x3ba55c)
                                            } else {
                                                rgb(0x949ba4)
                                            })
                                            .child(if self.last_face.face_detected {
                                                format!(
                                                    "● Locked • {}",
                                                    self.telemetry.neural_backend
                                                )
                                            } else {
                                                "○ Searching for face…".to_string()
                                            }),
                                    )
                                    .child(div().text_color(rgb(0x949ba4)).child(format!(
                                        "Gaze V {:+.1}° H {:+.1}° • Zoom {:.2}x",
                                        self.telemetry.active_gaze_ang.0,
                                        self.telemetry.active_gaze_ang.1,
                                        self.telemetry.gimbal_zoom
                                    ))),
                            ),
                    ),
            )
    }
}

fn engine_chip(
    label: &'static str,
    target: EyeContactEngine,
    current: EyeContactEngine,
    cx: &mut Context<PresenceApp>,
) -> impl IntoElement {
    let active = target == current;
    div()
        .id(label)
        .flex_1()
        .py_1()
        .flex()
        .justify_center()
        .rounded_md()
        .bg(if active { rgb(0x3c4373) } else { rgb(0x20232d) })
        .text_color(if active { rgb(0xffffff) } else { rgb(0x949ba4) })
        .cursor_pointer()
        .on_click(cx.listener(move |this, _, _, cx| {
            this.config.eye_contact_engine = target;
            cx.notify();
        }))
        .child(label)
}

fn strength_chip(
    label: &'static str,
    val: f32,
    current: f32,
    cx: &mut Context<PresenceApp>,
) -> impl IntoElement {
    let active = (current - val).abs() < 0.05;
    div()
        .id(label)
        .flex_1()
        .py_1()
        .flex()
        .justify_center()
        .rounded_md()
        .bg(if active { rgb(0x3c4373) } else { rgb(0x20232d) })
        .text_color(if active { rgb(0xffffff) } else { rgb(0x949ba4) })
        .cursor_pointer()
        .on_click(cx.listener(move |this, _, _, cx| {
            this.config.eye_contact_strength = val;
            cx.notify();
        }))
        .child(label)
}

fn framing_chip(
    label: &'static str,
    target: FramingPreset,
    current: FramingPreset,
    cx: &mut Context<PresenceApp>,
) -> impl IntoElement {
    let active = target == current;
    div()
        .id(label)
        .flex_1()
        .py_1()
        .flex()
        .justify_center()
        .rounded_md()
        .bg(if active { rgb(0x3c4373) } else { rgb(0x20232d) })
        .text_color(if active { rgb(0xffffff) } else { rgb(0x949ba4) })
        .cursor_pointer()
        .on_click(cx.listener(move |this, _, _, cx| {
            this.config.framing_preset = target;
            cx.notify();
        }))
        .child(label)
}

fn speed_chip(
    label: &'static str,
    val: f32,
    current: f32,
    cx: &mut Context<PresenceApp>,
) -> impl IntoElement {
    let active = (current - val).abs() < 0.08;
    div()
        .id(label)
        .flex_1()
        .py_1()
        .flex()
        .justify_center()
        .rounded_md()
        .bg(if active { rgb(0x3c4373) } else { rgb(0x20232d) })
        .text_color(if active { rgb(0xffffff) } else { rgb(0x949ba4) })
        .cursor_pointer()
        .on_click(cx.listener(move |this, _, _, cx| {
            this.config.auto_frame_smoothing = val;
            cx.notify();
        }))
        .child(label)
}

fn main() {
    tracing_subscriber::fmt::init();

    Application::new().run(|cx: &mut App| {
        let bounds = Bounds::centered(None, size(px(1240.0), px(780.0)), cx);
        cx.open_window(
            WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                ..Default::default()
            },
            |_, cx| cx.new(PresenceApp::new),
        )
        .expect("failed to open Presence window");
    });
}
