use gpui::*;
use image::{Frame, RgbaImage};
use presence_ai::{BoundingBox, FaceTrackingResult, Point2D, ProcessTelemetry, StudioProcessor};
use presence_capture::{CameraDevice, CameraPermission, MacCaptureSession, RawFaceData};
use presence_pipeline::{EyeContactEngine, FramingPreset, LatencyMetrics, StudioConfig};
use smallvec::smallvec;
use std::sync::Arc;
use std::time::{Duration, Instant};

struct PresenceApp {
    config: StudioConfig,
    mirror_preview: bool,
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
}

impl PresenceApp {
    fn new(cx: &mut Context<Self>) -> Self {
        let devices = MacCaptureSession::list_devices();
        let mut capture = MacCaptureSession::new();
        let first_id = devices.first().map(|d| d.id.as_str());
        capture.start(first_id);

        let processor = StudioProcessor::new();
        let mut config = StudioConfig::default();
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
            config,
            mirror_preview: true,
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
        }
    }

    fn reset_calibration(&mut self) {
        self.config.eye_horizontal_bias = 0.0;
        self.config.eye_vertical_lift = 0.14;
        self.calibrated = false;
    }

    fn poll_and_process(&mut self, window: &mut Window) {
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

            let (processed_bgra, telemetry) = self.processor.process_frame(
                &captured.frame,
                &face,
                &self.config,
                self.mirror_preview,
            );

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
        let track_on = self.config.face_tracking_enabled;
        let framing = self.config.framing_preset;
        let horizon_on = self.config.auto_level_horizon;
        let compare_on = self.config.show_before_after;
        let hud_on = self.config.show_tracking_hud;
        let mirror_on = self.mirror_preview;
        let budget_ok = self.metrics.within_live_budget();
        let camera_label = self
            .devices
            .get(self.active_device_idx)
            .map(|d| d.name.clone())
            .unwrap_or_else(|| "Default Camera".to_string());

        let stage_content = if let Some(image) = self.current_image.clone() {
            div()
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
                )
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
                    // Live video preview stage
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
                    // Right studio control rail
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .w(px(300.0))
                            .p_4()
                            .gap_2p5()
                            .rounded_xl()
                            .bg(rgb(0x181a20))
                            .border_1()
                            .border_color(rgb(0x262933))
                            // Section 1: Eye Contact
                            .child(
                                div()
                                    .text_xs()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(rgb(0x949ba4))
                                    .child("EYE CONTACT"),
                            )
                            .child(
                                div()
                                    .id("toggle-eye-contact")
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .px_3()
                                    .py_2()
                                    .rounded_lg()
                                    .bg(if eye_on { rgb(0x5865f2) } else { rgb(0x232632) })
                                    .cursor_pointer()
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.config.eye_contact_enabled =
                                            !this.config.eye_contact_enabled;
                                        cx.notify();
                                    }))
                                    .child("Eye Contact")
                                    .child(if eye_on { "ON" } else { "OFF" }),
                            )
                            // Engine switcher
                            .child(
                                div()
                                    .flex()
                                    .gap_2()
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
                            )
                            // Strength selector
                            .child(
                                div()
                                    .flex()
                                    .gap_2()
                                    .text_xs()
                                    .child(strength_chip("Subtle", 0.65, strength, cx))
                                    .child(strength_chip("Natural", 1.0, strength, cx))
                                    .child(strength_chip("Strong", 1.35, strength, cx)),
                            )
                            // Lens Lift & 1-click Calibration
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
                                            .px_2p5()
                                            .py_1()
                                            .rounded_md()
                                            .bg(rgb(0x232632))
                                            .hover(|s| s.bg(rgb(0x2c3040)))
                                            .cursor_pointer()
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.config.eye_vertical_lift =
                                                    (this.config.eye_vertical_lift - 0.03)
                                                        .clamp(-0.10, 0.35);
                                                cx.notify();
                                            }))
                                            .child("Lift -"),
                                    )
                                    .child(
                                        div()
                                            .text_color(rgb(0xb5bac1))
                                            .child(format!("Lift {:+.0}%", lift * 100.0)),
                                    )
                                    .child(
                                        div()
                                            .id("lift-up")
                                            .px_2p5()
                                            .py_1()
                                            .rounded_md()
                                            .bg(rgb(0x232632))
                                            .hover(|s| s.bg(rgb(0x2c3040)))
                                            .cursor_pointer()
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.config.eye_vertical_lift =
                                                    (this.config.eye_vertical_lift + 0.03)
                                                        .clamp(-0.10, 0.35);
                                                cx.notify();
                                            }))
                                            .child("Lift +"),
                                    ),
                            )
                            .child(
                                div()
                                    .flex()
                                    .gap_2()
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
                                                "✓ Calibrated (Recalibrate)"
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
                            )
                            // Section 2: Studio Gimbal Face Tracking
                            .child(
                                div()
                                    .mt_2()
                                    .text_xs()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(rgb(0x949ba4))
                                    .child("STUDIO GIMBAL"),
                            )
                            .child(
                                div()
                                    .id("toggle-face-tracking")
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .px_3()
                                    .py_2()
                                    .rounded_lg()
                                    .bg(if track_on {
                                        rgb(0x5865f2)
                                    } else {
                                        rgb(0x232632)
                                    })
                                    .cursor_pointer()
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.config.face_tracking_enabled =
                                            !this.config.face_tracking_enabled;
                                        cx.notify();
                                    }))
                                    .child("Face Tracking")
                                    .child(if track_on { "ON" } else { "OFF" }),
                            )
                            .child(
                                div()
                                    .flex()
                                    .gap_2()
                                    .text_xs()
                                    .child(framing_chip("Tight", FramingPreset::Tight, framing, cx))
                                    .child(framing_chip(
                                        "Studio",
                                        FramingPreset::Studio,
                                        framing,
                                        cx,
                                    ))
                                    .child(framing_chip("Wide", FramingPreset::Wide, framing, cx)),
                            )
                            .child(
                                div()
                                    .id("toggle-horizon")
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .px_3()
                                    .py_1p5()
                                    .rounded_lg()
                                    .text_xs()
                                    .bg(if horizon_on {
                                        rgb(0x2c3040)
                                    } else {
                                        rgb(0x20232d)
                                    })
                                    .cursor_pointer()
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.config.auto_level_horizon =
                                            !this.config.auto_level_horizon;
                                        cx.notify();
                                    }))
                                    .child("Auto-Level Horizon")
                                    .child(if horizon_on { "ON" } else { "OFF" }),
                            )
                            // Section 3: View Helpers
                            .child(
                                div()
                                    .mt_2()
                                    .text_xs()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(rgb(0x949ba4))
                                    .child("VIEW"),
                            )
                            .child(
                                div()
                                    .flex()
                                    .gap_2()
                                    .text_xs()
                                    .child(
                                        div()
                                            .id("toggle-before-after")
                                            .flex_1()
                                            .py_2()
                                            .flex()
                                            .justify_center()
                                            .rounded_lg()
                                            .bg(if compare_on {
                                                rgb(0x3ba55c)
                                            } else {
                                                rgb(0x232632)
                                            })
                                            .cursor_pointer()
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.config.show_before_after =
                                                    !this.config.show_before_after;
                                                cx.notify();
                                            }))
                                            .child("Before / After"),
                                    )
                                    .child(
                                        div()
                                            .id("toggle-hud")
                                            .flex_1()
                                            .py_2()
                                            .flex()
                                            .justify_center()
                                            .rounded_lg()
                                            .bg(if hud_on {
                                                rgb(0x3c4373)
                                            } else {
                                                rgb(0x232632)
                                            })
                                            .cursor_pointer()
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.config.show_tracking_hud =
                                                    !this.config.show_tracking_hud;
                                                cx.notify();
                                            }))
                                            .child("Tracking HUD"),
                                    ),
                            )
                            .child(
                                div()
                                    .id("toggle-mirror")
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .px_3()
                                    .py_1p5()
                                    .rounded_lg()
                                    .text_xs()
                                    .bg(if mirror_on {
                                        rgb(0x2c3040)
                                    } else {
                                        rgb(0x20232d)
                                    })
                                    .cursor_pointer()
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.mirror_preview = !this.mirror_preview;
                                        cx.notify();
                                    }))
                                    .child("Mirror Preview")
                                    .child(if mirror_on { "ON" } else { "OFF" }),
                            )
                            // Neural Engine Telemetry Card
                            .child(
                                div()
                                    .mt_auto()
                                    .p_3()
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
                                    )))
                                    .child(div().text_color(rgb(0x6d7480)).child(format!(
                                        "Head Yaw {:.0}° • Roll {:.0}°",
                                        self.last_face.yaw_deg, self.last_face.roll_deg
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

fn main() {
    tracing_subscriber::fmt::init();

    Application::new().run(|cx: &mut App| {
        let bounds = Bounds::centered(None, size(px(1220.0), px(760.0)), cx);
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
