use crate::icons::icon;
use crate::media::MediaKind;
use crate::ui::{
    color_swatch, group_label, hairline_divider, option_tile, section_header, segmented_item,
    segmented_track, studio_slider, subtle_button, theme, toggle_row, toggle_switch,
};
use crate::PresenceApp;
use gpui::prelude::FluentBuilder;
use gpui::*;
use presence_pipeline::{
    AvatarMode, BackgroundMode, BackgroundRemovalStyle, ColorPreset, CreativeFilter,
    FramingPreset, HairColorPreset, PipCorner, UpscaleResolution, WardrobePreset,
};
use std::path::PathBuf;

impl PresenceApp {
    /// Clean helper for 120 Hz continuous draggable sliders that mutate studio config.
    pub(crate) fn on_slider<F>(
        &self,
        cx: &mut Context<Self>,
        f: F,
    ) -> impl Fn(f32, &mut Window, &mut App) + 'static
    where
        F: Fn(&mut Self, f32) + 'static,
    {
        let entity = cx.entity();
        move |val, _window, cx| {
            entity.update(cx, |this, cx| {
                f(this, val);
                this.mark_changed();
                cx.notify();
            });
        }
    }

    /// Variant for UI-only sliders (e.g., teleprompter speed/size) that don't require worker updates.
    pub(crate) fn on_slider_ui<F>(
        &self,
        cx: &mut Context<Self>,
        f: F,
    ) -> impl Fn(f32, &mut Window, &mut App) + 'static
    where
        F: Fn(&mut Self, f32) + 'static,
    {
        let entity = cx.entity();
        move |val, _window, cx| {
            entity.update(cx, |this, cx| {
                f(this, val);
                cx.notify();
            });
        }
    }

    /// Tab 1: Scene — Backdrop (Blur / Remove / Replace visual gallery) + Overlays & PiP.
    pub(crate) fn render_scene_tab(&self, cx: &mut Context<Self>) -> Div {
        let cfg = &self.config;
        let bg_on = cfg.bg_mode != BackgroundMode::Off;
        let bg_sub = match cfg.bg_mode {
            BackgroundMode::Off => None,
            BackgroundMode::Blur => Some(format!("Aperture {:.0}%", cfg.bg_blur_strength * 100.0)),
            BackgroundMode::Remove => Some(cfg.bg_removal_style.label().to_string()),
            BackgroundMode::Replace => Some(self.bg_media.active_label()),
        };

        let bg_assets: Vec<(usize, String, MediaKind, PathBuf, bool)> = self
            .bg_media
            .assets
            .iter()
            .enumerate()
            .map(|(i, a)| {
                let is_active = self.bg_media.active_path.as_ref() == Some(&a.path);
                (i, a.name.clone(), a.kind, a.path.clone(), is_active)
            })
            .collect();

        let mut root = div()
            .flex()
            .flex_col()
            .gap(px(14.0))
            .child(section_header(
                "Backdrop",
                bg_sub,
                toggle_switch(
                    "sw-background",
                    bg_on,
                    cx.listener(|this, _, _, cx| {
                        if this.config.bg_mode == BackgroundMode::Off {
                            let prev = this.last_nonzero_bg_mode;
                            this.set_bg_mode(prev);
                        } else {
                            this.set_bg_mode(BackgroundMode::Off);
                        }
                        cx.notify();
                    }),
                ),
            ))
            .child(
                segmented_track()
                    .child(segmented_item(
                        "bg-off",
                        "Off",
                        cfg.bg_mode == BackgroundMode::Off,
                        cx.listener(|this, _, _, cx| {
                            this.set_bg_mode(BackgroundMode::Off);
                            cx.notify();
                        }),
                    ))
                    .child(segmented_item(
                        "bg-blur",
                        "Blur",
                        cfg.bg_mode == BackgroundMode::Blur,
                        cx.listener(|this, _, _, cx| {
                            this.set_bg_mode(BackgroundMode::Blur);
                            cx.notify();
                        }),
                    ))
                    .child(segmented_item(
                        "bg-rem",
                        "Remove",
                        cfg.bg_mode == BackgroundMode::Remove,
                        cx.listener(|this, _, _, cx| {
                            this.set_bg_mode(BackgroundMode::Remove);
                            cx.notify();
                        }),
                    ))
                    .child(segmented_item(
                        "bg-rep",
                        "Replace",
                        cfg.bg_mode == BackgroundMode::Replace,
                        cx.listener(|this, _, _, cx| {
                            this.set_bg_mode(BackgroundMode::Replace);
                            cx.notify();
                        }),
                    )),
            );

        match cfg.bg_mode {
            BackgroundMode::Blur => {
                root = root.child(studio_slider(
                    "sl-bokeh",
                    "Aperture Blur",
                    format!("{:.0}%", cfg.bg_blur_strength * 100.0),
                    cfg.bg_blur_strength,
                    0.05,
                    1.0,
                    false,
                    self.on_slider(cx, |this, v| {
                        this.config.bg_blur_strength = v;
                    }),
                ));
            }
            BackgroundMode::Remove => {
                root = root.child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(8.0))
                        .child(group_label("Backdrop Finish"))
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .child(div().flex_1().flex().justify_center().child(color_swatch(
                                    "rem-dark",
                                    rgb(0x1f222a),
                                    "Dark",
                                    false,
                                    cfg.bg_removal_style == BackgroundRemovalStyle::StudioDark,
                                    cx.listener(|this, _, _, cx| {
                                        this.config.bg_removal_style =
                                            BackgroundRemovalStyle::StudioDark;
                                        this.mark_changed();
                                        cx.notify();
                                    }),
                                )))
                                .child(div().flex_1().flex().justify_center().child(color_swatch(
                                    "rem-black",
                                    rgb(0x060608),
                                    "Black",
                                    false,
                                    cfg.bg_removal_style == BackgroundRemovalStyle::PureBlack,
                                    cx.listener(|this, _, _, cx| {
                                        this.config.bg_removal_style =
                                            BackgroundRemovalStyle::PureBlack;
                                        this.mark_changed();
                                        cx.notify();
                                    }),
                                )))
                                .child(div().flex_1().flex().justify_center().child(color_swatch(
                                    "rem-green",
                                    rgb(0x18a34a),
                                    "Green",
                                    false,
                                    cfg.bg_removal_style == BackgroundRemovalStyle::ChromaGreen,
                                    cx.listener(|this, _, _, cx| {
                                        this.config.bg_removal_style =
                                            BackgroundRemovalStyle::ChromaGreen;
                                        this.mark_changed();
                                        cx.notify();
                                    }),
                                )))
                                .child(div().flex_1().flex().justify_center().child(color_swatch(
                                    "rem-light",
                                    rgb(0xd8dae0),
                                    "Light",
                                    false,
                                    cfg.bg_removal_style == BackgroundRemovalStyle::StudioLight,
                                    cx.listener(|this, _, _, cx| {
                                        this.config.bg_removal_style =
                                            BackgroundRemovalStyle::StudioLight;
                                        this.mark_changed();
                                        cx.notify();
                                    }),
                                ))),
                        ),
                );
            }
            BackgroundMode::Replace => {
                // Visual 2-column 16:9 backdrop thumbnail gallery
                let mut gallery = div().flex().flex_col().gap(px(8.0));
                for pair in bg_assets.chunks(2) {
                    let mut row = div().flex().gap(px(8.0));
                    for (idx, name, kind, path, is_active) in pair {
                        let idx = *idx;
                        let is_active = *is_active;
                        let kind = *kind;
                        let path_click = path.clone();
                        let path_img = path.clone();
                        let short_name = truncate_label(name, 19);

                        let mut card = div()
                            .id(("bg-thumb", idx))
                            .relative()
                            .flex_1()
                            .h(px(76.0))
                            .rounded(px(9.0))
                            .overflow_hidden()
                            .cursor_pointer()
                            .bg(rgb(0x111115))
                            .border_1()
                            .border_color(if is_active {
                                theme::primary_fill()
                            } else {
                                theme::hairline()
                            })
                            .hover(move |s| {
                                if is_active {
                                    s
                                } else {
                                    s.border_color(theme::hairline_strong())
                                }
                            })
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.select_bg_media(&path_click);
                                cx.notify();
                            }));

                        if kind == MediaKind::Video {
                            card = card.child(
                                div()
                                    .size_full()
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .pb(px(14.0))
                                    .bg(rgb(0x16161c))
                                    .child(icon("film", 18.0).text_color(theme::text_secondary())),
                            );
                        } else {
                            card = card.child(
                                img(path_img)
                                    .size_full()
                                    .object_fit(ObjectFit::Cover),
                            );
                        }

                        // Subtle bottom glass caption strip
                        card = card.child(
                            div()
                                .absolute()
                                .bottom_0()
                                .left_0()
                                .right_0()
                                .px(px(7.0))
                                .py(px(4.0))
                                .bg(rgba(0x09090bc8))
                                .flex()
                                .items_center()
                                .justify_between()
                                .gap(px(4.0))
                                .child(
                                    div()
                                        .text_size(px(9.5))
                                        .font_weight(if is_active {
                                            FontWeight::SEMIBOLD
                                        } else {
                                            FontWeight::MEDIUM
                                        })
                                        .text_color(theme::text_primary())
                                        .child(short_name),
                                )
                                .when(kind != MediaKind::Image, |d| {
                                    d.child(
                                        div()
                                            .text_size(px(9.0))
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(theme::text_secondary())
                                            .child(kind.badge()),
                                    )
                                }),
                        );

                        if is_active {
                            card = card.child(
                                div()
                                    .absolute()
                                    .top(px(5.0))
                                    .right(px(5.0))
                                    .w(px(16.0))
                                    .h(px(16.0))
                                    .rounded_full()
                                    .bg(theme::primary_fill())
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .child(icon("check", 10.0).text_color(theme::primary_ink())),
                            );
                        }

                        row = row.child(card);
                    }
                    if pair.len() == 1 {
                        row = row.child(div().flex_1());
                    }
                    gallery = gallery.child(row);
                }

                root = root
                    .child(gallery)
                    .child(
                        subtle_button(
                            "import-bg-media-btn",
                            Some("upload"),
                            "Import Image, GIF, or Video…",
                            false,
                            cx.listener(|this, _, _, cx| {
                                this.import_bg_media();
                                cx.notify();
                            }),
                        )
                        .w_full(),
                    )
                    .child(studio_slider(
                        "sl-rep-blur",
                        "Backdrop Softness",
                        format!("{:.0}%", cfg.bg_blur_strength * 100.0),
                        cfg.bg_blur_strength,
                        0.0,
                        1.0,
                        false,
                        self.on_slider(cx, |this, v| {
                            this.config.bg_blur_strength = v;
                        }),
                    ));
            }
            BackgroundMode::Off => {}
        }

        if bg_on {
            root = root
                .child(studio_slider(
                    "sl-edge",
                    "Hair Edge Refine",
                    format!("{:.0}%", cfg.bg_edge_refine * 100.0),
                    cfg.bg_edge_refine,
                    0.0,
                    1.0,
                    false,
                    self.on_slider(cx, |this, v| {
                        this.config.bg_edge_refine = v;
                    }),
                ))
                .child(studio_slider(
                    "sl-wrap",
                    "Ambient Light Wrap",
                    format!("{:.0}%", cfg.bg_light_wrap * 100.0),
                    cfg.bg_light_wrap,
                    0.0,
                    1.0,
                    false,
                    self.on_slider(cx, |this, v| {
                        this.config.bg_light_wrap = v;
                    }),
                ));
        }

        // ================= OVERLAYS & PIP =================
        root = root
            .child(hairline_divider())
            .child(section_header("Overlays", None, div()))
            .child(toggle_row(
                "sw-lt",
                "Lower-Third Title",
                cfg.lower_third_enabled,
                cx.listener(|this, _, _, cx| {
                    this.config.lower_third_enabled = !this.config.lower_third_enabled;
                    this.sync_lower_third_texture();
                    this.mark_changed();
                    cx.notify();
                }),
            ));

        if cfg.lower_third_enabled {
            root = root.child(
                segmented_track()
                    .child(segmented_item(
                        "lt-p1",
                        "Studio",
                        cfg.lower_third_name == "Presence Studio",
                        cx.listener(|this, _, _, cx| {
                            this.config.lower_third_name = "Presence Studio".to_string();
                            this.config.lower_third_title = "Live 4K · 60 FPS".to_string();
                            this.sync_lower_third_texture();
                            this.mark_changed();
                            cx.notify();
                        }),
                    ))
                    .child(segmented_item(
                        "lt-p2",
                        "Creator",
                        cfg.lower_third_name == "Creator Live",
                        cx.listener(|this, _, _, cx| {
                            this.config.lower_third_name = "Creator Live".to_string();
                            this.config.lower_third_title = "Broadcast Studio".to_string();
                            this.sync_lower_third_texture();
                            this.mark_changed();
                            cx.notify();
                        }),
                    ))
                    .child(segmented_item(
                        "lt-p3",
                        "Podcast",
                        cfg.lower_third_name == "Studio Host",
                        cx.listener(|this, _, _, cx| {
                            this.config.lower_third_name = "Studio Host".to_string();
                            this.config.lower_third_title = "Live Episode".to_string();
                            this.sync_lower_third_texture();
                            this.mark_changed();
                            cx.notify();
                        }),
                    )),
            );
        }

        root = root.child(toggle_row(
            "sw-pip",
            if self.devices.len() > 1 {
                format!("Dual-Cam PiP ({} cameras)", self.devices.len())
            } else {
                "Dual-Cam PiP".to_string()
            },
            cfg.pip_enabled,
            cx.listener(|this, _, _, cx| {
                this.config.pip_enabled = !this.config.pip_enabled;
                this.mark_changed();
                cx.notify();
            }),
        ));

        if cfg.pip_enabled {
            root = root
                .child(
                    segmented_track()
                        .child(segmented_item(
                            "pip-br",
                            "Bottom R",
                            cfg.pip_corner == PipCorner::BottomRight,
                            cx.listener(|this, _, _, cx| {
                                this.config.pip_corner = PipCorner::BottomRight;
                                this.mark_changed();
                                cx.notify();
                            }),
                        ))
                        .child(segmented_item(
                            "pip-bl",
                            "Bottom L",
                            cfg.pip_corner == PipCorner::BottomLeft,
                            cx.listener(|this, _, _, cx| {
                                this.config.pip_corner = PipCorner::BottomLeft;
                                this.mark_changed();
                                cx.notify();
                            }),
                        ))
                        .child(segmented_item(
                            "pip-tr",
                            "Top R",
                            cfg.pip_corner == PipCorner::TopRight,
                            cx.listener(|this, _, _, cx| {
                                this.config.pip_corner = PipCorner::TopRight;
                                this.mark_changed();
                                cx.notify();
                            }),
                        )),
                )
                .child(studio_slider(
                    "sl-pip-scale",
                    "PiP Size",
                    format!("{:.0}%", cfg.pip_scale * 100.0),
                    cfg.pip_scale,
                    0.18,
                    0.38,
                    false,
                    self.on_slider(cx, |this, v| {
                        this.config.pip_scale = v;
                    }),
                ));
        }

        root = root.child(toggle_row(
            "sw-prompter",
            "Teleprompter",
            cfg.teleprompter_enabled,
            cx.listener(|this, _, _, cx| {
                this.config.teleprompter_enabled = !this.config.teleprompter_enabled;
                cx.notify();
            }),
        ));

        if cfg.teleprompter_enabled {
            root = root
                .child(studio_slider(
                    "sl-tp-spd",
                    "Scroll Speed",
                    format!("{:.0}%", cfg.teleprompter_speed * 100.0),
                    cfg.teleprompter_speed,
                    0.10,
                    1.0,
                    false,
                    self.on_slider_ui(cx, |this, v| {
                        this.config.teleprompter_speed = v;
                    }),
                ))
                .child(studio_slider(
                    "sl-tp-font",
                    "Script Size",
                    format!("{:.0}pt", cfg.teleprompter_font_size),
                    cfg.teleprompter_font_size,
                    14.0,
                    28.0,
                    false,
                    self.on_slider_ui(cx, |this, v| {
                        this.config.teleprompter_font_size = v;
                    }),
                ));
        }

        root
    }

    /// Tab 2: Light — Virtual Studio Lighting + Color Grading + 3D LUTs & Camera Lock.
    pub(crate) fn render_light_tab(&self, cx: &mut Context<Self>) -> Div {
        let cfg = &self.config;
        let lut_label = self
            .gpu
            .as_ref()
            .and_then(|g| g.active_lut_name.clone())
            .unwrap_or_else(|| "None".to_string());

        let mut root = div()
            .flex()
            .flex_col()
            .gap(px(14.0))
            .child(section_header(
                "Studio Lighting",
                if cfg.relight_enabled {
                    Some(format!(
                        "Key {:.0}% · Rim {:.0}%",
                        cfg.relight_key_intensity * 100.0,
                        cfg.relight_rim_intensity * 100.0
                    ))
                } else {
                    None
                },
                toggle_switch(
                    "sw-relight",
                    cfg.relight_enabled,
                    cx.listener(|this, _, _, cx| {
                        this.config.relight_enabled = !this.config.relight_enabled;
                        this.mark_changed();
                        cx.notify();
                    }),
                ),
            ));

        if cfg.relight_enabled {
            root = root
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(6.0))
                        .child(group_label("Key Position"))
                        .child(
                            segmented_track()
                                .child(segmented_item(
                                    "key-left",
                                    "Left",
                                    cfg.relight_key_azimuth < -0.25,
                                    cx.listener(|this, _, _, cx| {
                                        this.config.relight_enabled = true;
                                        this.config.relight_key_azimuth = -0.58;
                                        this.mark_changed();
                                        cx.notify();
                                    }),
                                ))
                                .child(segmented_item(
                                    "key-front",
                                    "Front",
                                    cfg.relight_key_azimuth.abs() <= 0.25,
                                    cx.listener(|this, _, _, cx| {
                                        this.config.relight_enabled = true;
                                        this.config.relight_key_azimuth = 0.0;
                                        this.mark_changed();
                                        cx.notify();
                                    }),
                                ))
                                .child(segmented_item(
                                    "key-right",
                                    "Right",
                                    cfg.relight_key_azimuth > 0.25,
                                    cx.listener(|this, _, _, cx| {
                                        this.config.relight_enabled = true;
                                        this.config.relight_key_azimuth = 0.58;
                                        this.mark_changed();
                                        cx.notify();
                                    }),
                                )),
                        ),
                )
                .child(studio_slider(
                    "sl-key-int",
                    "Key Intensity",
                    format!("{:.0}%", cfg.relight_key_intensity * 100.0),
                    cfg.relight_key_intensity,
                    0.0,
                    1.0,
                    false,
                    self.on_slider(cx, |this, v| {
                        this.config.relight_enabled = true;
                        this.config.relight_key_intensity = v;
                    }),
                ))
                .child(studio_slider(
                    "sl-key-az",
                    "Key Angle",
                    format!("{:+.0}°", cfg.relight_key_azimuth * 60.0),
                    cfg.relight_key_azimuth,
                    -1.0,
                    1.0,
                    true,
                    self.on_slider(cx, |this, v| {
                        this.config.relight_enabled = true;
                        this.config.relight_key_azimuth = v;
                    }),
                ))
                .child(studio_slider(
                    "sl-key-warm",
                    "Key Warmth",
                    format!("{:+.0}", cfg.relight_key_warmth * 100.0),
                    cfg.relight_key_warmth,
                    -1.0,
                    1.0,
                    true,
                    self.on_slider(cx, |this, v| {
                        this.config.relight_enabled = true;
                        this.config.relight_key_warmth = v;
                    }),
                ))
                .child(studio_slider(
                    "sl-rim",
                    "Rim Light",
                    format!("{:.0}%", cfg.relight_rim_intensity * 100.0),
                    cfg.relight_rim_intensity,
                    0.0,
                    1.0,
                    false,
                    self.on_slider(cx, |this, v| {
                        this.config.relight_enabled = true;
                        this.config.relight_rim_intensity = v;
                    }),
                ))
                .child(studio_slider(
                    "sl-catch",
                    "Eye Catchlights",
                    format!("{:.0}%", cfg.relight_catchlights * 100.0),
                    cfg.relight_catchlights,
                    0.0,
                    1.0,
                    false,
                    self.on_slider(cx, |this, v| {
                        this.config.relight_enabled = true;
                        this.config.relight_catchlights = v;
                    }),
                ))
                .child(studio_slider(
                    "sl-fill",
                    "Shadow Fill",
                    format!("{:.0}%", cfg.relight_fill_shadows * 100.0),
                    cfg.relight_fill_shadows,
                    0.0,
                    1.0,
                    false,
                    self.on_slider(cx, |this, v| {
                        this.config.relight_enabled = true;
                        this.config.relight_fill_shadows = v;
                    }),
                ));
        }

        // ================= COLOR & EXPOSURE =================
        root = root.child(hairline_divider()).child(section_header(
            "Color & Exposure",
            if cfg.color_grading_enabled {
                Some(format!("{} · {:+.1} EV", cfg.color_preset.label(), cfg.exposure_ev))
            } else {
                None
            },
            toggle_switch(
                "sw-color",
                cfg.color_grading_enabled,
                cx.listener(|this, _, _, cx| {
                    this.config.color_grading_enabled = !this.config.color_grading_enabled;
                    this.mark_changed();
                    cx.notify();
                }),
            ),
        ));

        if cfg.color_grading_enabled {
            root = root
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(6.0))
                        .child(
                            segmented_track()
                                .child(segmented_item(
                                    "cp-red",
                                    "RED",
                                    cfg.color_preset == ColorPreset::RedCinema,
                                    cx.listener(|this, _, _, cx| {
                                        this.config.color_preset = ColorPreset::RedCinema;
                                        this.mark_changed();
                                        cx.notify();
                                    }),
                                ))
                                .child(segmented_item(
                                    "cp-cin",
                                    "Cinema",
                                    cfg.color_preset == ColorPreset::CinemaTeal,
                                    cx.listener(|this, _, _, cx| {
                                        this.config.color_preset = ColorPreset::CinemaTeal;
                                        this.mark_changed();
                                        cx.notify();
                                    }),
                                ))
                                .child(segmented_item(
                                    "cp-nat",
                                    "Natural",
                                    cfg.color_preset == ColorPreset::Natural,
                                    cx.listener(|this, _, _, cx| {
                                        this.config.color_preset = ColorPreset::Natural;
                                        this.mark_changed();
                                        cx.notify();
                                    }),
                                )),
                        )
                        .child(
                            segmented_track()
                                .child(segmented_item(
                                    "cp-warm",
                                    "Warm",
                                    cfg.color_preset == ColorPreset::StudioWarm,
                                    cx.listener(|this, _, _, cx| {
                                        this.config.color_preset = ColorPreset::StudioWarm;
                                        this.mark_changed();
                                        cx.notify();
                                    }),
                                ))
                                .child(segmented_item(
                                    "cp-crisp",
                                    "Crisp",
                                    cfg.color_preset == ColorPreset::CrispClean,
                                    cx.listener(|this, _, _, cx| {
                                        this.config.color_preset = ColorPreset::CrispClean;
                                        this.mark_changed();
                                        cx.notify();
                                    }),
                                ))
                                .child(segmented_item(
                                    "cp-noir",
                                    "Noir",
                                    cfg.color_preset == ColorPreset::MoodyNoir,
                                    cx.listener(|this, _, _, cx| {
                                        this.config.color_preset = ColorPreset::MoodyNoir;
                                        this.mark_changed();
                                        cx.notify();
                                    }),
                                )),
                        ),
                )
                .child(studio_slider(
                    "sl-ev",
                    "Exposure",
                    format!("{:+.2} EV", cfg.exposure_ev),
                    cfg.exposure_ev,
                    -1.5,
                    1.5,
                    true,
                    self.on_slider(cx, |this, v| {
                        this.config.exposure_ev = v;
                    }),
                ))
                .child(studio_slider(
                    "sl-con",
                    "Contrast",
                    format!("{:+.0}%", cfg.contrast * 100.0),
                    cfg.contrast,
                    -0.5,
                    0.5,
                    true,
                    self.on_slider(cx, |this, v| {
                        this.config.contrast = v;
                    }),
                ))
                .child(studio_slider(
                    "sl-hi",
                    "Highlights",
                    format!("{:+.0}%", cfg.highlights * 100.0),
                    cfg.highlights,
                    -0.8,
                    0.8,
                    true,
                    self.on_slider(cx, |this, v| {
                        this.config.highlights = v;
                    }),
                ))
                .child(studio_slider(
                    "sl-sh",
                    "Shadows",
                    format!("{:+.0}%", cfg.shadows * 100.0),
                    cfg.shadows,
                    -0.8,
                    0.8,
                    true,
                    self.on_slider(cx, |this, v| {
                        this.config.shadows = v;
                    }),
                ))
                .child(studio_slider(
                    "sl-temp",
                    "Temperature",
                    format!("{:+.0}", cfg.temperature * 100.0),
                    cfg.temperature,
                    -1.0,
                    1.0,
                    true,
                    self.on_slider(cx, |this, v| {
                        this.config.temperature = v;
                    }),
                ))
                .child(studio_slider(
                    "sl-tint",
                    "Tint",
                    format!("{:+.0}", cfg.tint * 100.0),
                    cfg.tint,
                    -1.0,
                    1.0,
                    true,
                    self.on_slider(cx, |this, v| {
                        this.config.tint = v;
                    }),
                ))
                .child(studio_slider(
                    "sl-sat",
                    "Saturation",
                    format!("{:+.0}%", cfg.saturation * 100.0),
                    cfg.saturation,
                    -0.8,
                    0.8,
                    true,
                    self.on_slider(cx, |this, v| {
                        this.config.saturation = v;
                    }),
                ))
                .child(studio_slider(
                    "sl-vib",
                    "Vibrance",
                    format!("{:+.0}%", cfg.vibrance * 100.0),
                    cfg.vibrance,
                    -0.8,
                    0.8,
                    true,
                    self.on_slider(cx, |this, v| {
                        this.config.vibrance = v;
                    }),
                ))
                .child(studio_slider(
                    "sl-clar",
                    "Clarity",
                    format!("{:.0}%", cfg.clarity * 100.0),
                    cfg.clarity,
                    0.0,
                    0.8,
                    false,
                    self.on_slider(cx, |this, v| {
                        this.config.clarity = v;
                    }),
                ))
                .child(
                    div()
                        .flex()
                        .gap(px(6.0))
                        .child(
                            subtle_button(
                                "cycle-lut-btn",
                                Some("sliders"),
                                format!("LUT: {}", truncate_label(&lut_label, 12)),
                                self.active_lut_idx.is_some(),
                                cx.listener(|this, _, _, cx| {
                                    this.cycle_lut();
                                    cx.notify();
                                }),
                            )
                            .flex_1(),
                        )
                        .child(subtle_button(
                            "import-lut-btn",
                            Some("plus"),
                            ".cube",
                            false,
                            cx.listener(|this, _, _, cx| {
                                this.import_custom_lut();
                                cx.notify();
                            }),
                        ))
                        .child(subtle_button(
                            "reset-color-btn",
                            Some("reset"),
                            "Reset",
                            false,
                            cx.listener(|this, _, _, cx| {
                                this.reset_color_grade();
                                cx.notify();
                            }),
                        )),
                );

            if self.active_lut_idx.is_some() {
                root = root.child(studio_slider(
                    "sl-lut-int",
                    "LUT Intensity",
                    format!("{:.0}%", cfg.lut_intensity * 100.0),
                    cfg.lut_intensity,
                    0.0,
                    1.0,
                    false,
                    self.on_slider(cx, |this, v| {
                        this.config.lut_intensity = v;
                    }),
                ));
            }
        }

        // ================= HARDWARE CAMERA LOCK =================
        root = root
            .child(hairline_divider())
            .child(section_header("Camera Sensor Lock", None, div()))
            .child(toggle_row(
                "toggle-hw-ae",
                "Lock Exposure",
                cfg.lock_hw_exposure,
                cx.listener(|this, _, _, cx| {
                    this.config.lock_hw_exposure = !this.config.lock_hw_exposure;
                    this.mark_changed();
                    cx.notify();
                }),
            ))
            .child(toggle_row(
                "toggle-hw-wb",
                "Lock White Balance",
                cfg.lock_hw_white_balance,
                cx.listener(|this, _, _, cx| {
                    this.config.lock_hw_white_balance = !this.config.lock_hw_white_balance;
                    this.mark_changed();
                    cx.notify();
                }),
            ));

        root
    }

    /// Tab 3: Camera — Eye Contact + Auto-Framing + 4K Optics & Smooth 60 fps.
    pub(crate) fn render_camera_tab(&self, cx: &mut Context<Self>) -> Div {
        let cfg = &self.config;
        let framing_label = match cfg.framing_preset {
            FramingPreset::Tight => "Tight",
            FramingPreset::Studio => "Studio",
            FramingPreset::Wide => "Wide",
        };
        let vt_ml = self.worker.vt_ml_supported();

        let mut root = div()
            .flex()
            .flex_col()
            .gap(px(14.0))
            .child(section_header(
                "Eye Contact",
                if cfg.eye_contact_enabled {
                    Some(format!("{:.0}% strength", cfg.eye_contact_strength * 100.0))
                } else {
                    None
                },
                toggle_switch(
                    "sw-eye",
                    cfg.eye_contact_enabled,
                    cx.listener(|this, _, _, cx| {
                        this.config.eye_contact_enabled = !this.config.eye_contact_enabled;
                        this.mark_changed();
                        cx.notify();
                    }),
                ),
            ));

        if cfg.eye_contact_enabled {
            root = root
                .child(studio_slider(
                    "sl-eye-str",
                    "Strength",
                    format!("{:.0}%", cfg.eye_contact_strength * 100.0),
                    cfg.eye_contact_strength,
                    0.3,
                    1.5,
                    false,
                    self.on_slider(cx, |this, v| {
                        this.config.eye_contact_strength = v;
                    }),
                ))
                .child(studio_slider(
                    "sl-eye-lift",
                    "Vertical Offset",
                    format!("{:+.0}%", cfg.eye_vertical_lift * 100.0),
                    cfg.eye_vertical_lift,
                    -0.10,
                    0.34,
                    true,
                    self.on_slider(cx, |this, v| {
                        this.config.eye_vertical_lift = v;
                    }),
                ))
                .child(studio_slider(
                    "sl-eye-bias",
                    "Horizontal Target",
                    format!("{:+.0}%", cfg.eye_horizontal_bias * 100.0),
                    cfg.eye_horizontal_bias,
                    -0.25,
                    0.25,
                    true,
                    self.on_slider(cx, |this, v| {
                        this.config.eye_horizontal_bias = v;
                    }),
                ))
                .child(
                    div()
                        .flex()
                        .gap(px(6.0))
                        .child(
                            subtle_button(
                                "calibrate-cam",
                                Some(if self.calibrated { "check" } else { "eye" }),
                                if self.calibrated {
                                    "Calibrated"
                                } else {
                                    "Calibrate Lens"
                                },
                                self.calibrated,
                                cx.listener(|this, _, _, cx| {
                                    this.calibrate_camera_gaze();
                                    cx.notify();
                                }),
                            )
                            .flex_1(),
                        )
                        .child(subtle_button(
                            "eye-hud-toggle",
                            None,
                            "Guide",
                            cfg.show_tracking_hud,
                            cx.listener(|this, _, _, cx| {
                                this.config.show_tracking_hud = !this.config.show_tracking_hud;
                                this.mark_changed();
                                cx.notify();
                            }),
                        ))
                        .child(subtle_button(
                            "reset-cal",
                            Some("reset"),
                            "Reset",
                            false,
                            cx.listener(|this, _, _, cx| {
                                this.reset_calibration();
                                cx.notify();
                            }),
                        )),
                );
        }

        // ================= AUTO-FRAMING =================
        root = root.child(hairline_divider()).child(section_header(
            "Auto-Framing",
            if cfg.face_tracking_enabled {
                Some(format!("{} · {:.2}×", framing_label, self.telemetry.gimbal_zoom))
            } else {
                None
            },
            toggle_switch(
                "sw-face",
                cfg.face_tracking_enabled,
                cx.listener(|this, _, _, cx| {
                    this.config.face_tracking_enabled = !this.config.face_tracking_enabled;
                    this.mark_changed();
                    cx.notify();
                }),
            ),
        ));

        if cfg.face_tracking_enabled {
            root = root
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(6.0))
                        .child(group_label("Framing"))
                        .child(
                            segmented_track()
                                .child(segmented_item(
                                    "fr-tight",
                                    "Tight",
                                    cfg.framing_preset == FramingPreset::Tight,
                                    cx.listener(|this, _, _, cx| {
                                        this.config.framing_preset = FramingPreset::Tight;
                                        this.mark_changed();
                                        cx.notify();
                                    }),
                                ))
                                .child(segmented_item(
                                    "fr-studio",
                                    "Studio",
                                    cfg.framing_preset == FramingPreset::Studio,
                                    cx.listener(|this, _, _, cx| {
                                        this.config.framing_preset = FramingPreset::Studio;
                                        this.mark_changed();
                                        cx.notify();
                                    }),
                                ))
                                .child(segmented_item(
                                    "fr-wide",
                                    "Wide",
                                    cfg.framing_preset == FramingPreset::Wide,
                                    cx.listener(|this, _, _, cx| {
                                        this.config.framing_preset = FramingPreset::Wide;
                                        this.mark_changed();
                                        cx.notify();
                                    }),
                                )),
                        ),
                )
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(6.0))
                        .child(group_label("Tracking Speed"))
                        .child(
                            segmented_track()
                                .child(segmented_item(
                                    "sp-snap",
                                    "Snappy",
                                    (cfg.auto_frame_smoothing - 0.42).abs() < 0.12,
                                    cx.listener(|this, _, _, cx| {
                                        this.config.auto_frame_smoothing = 0.42;
                                        this.mark_changed();
                                        cx.notify();
                                    }),
                                ))
                                .child(segmented_item(
                                    "sp-bal",
                                    "Balanced",
                                    (cfg.auto_frame_smoothing - 0.72).abs() < 0.12,
                                    cx.listener(|this, _, _, cx| {
                                        this.config.auto_frame_smoothing = 0.72;
                                        this.mark_changed();
                                        cx.notify();
                                    }),
                                ))
                                .child(segmented_item(
                                    "sp-smooth",
                                    "Cinematic",
                                    (cfg.auto_frame_smoothing - 0.88).abs() < 0.12,
                                    cx.listener(|this, _, _, cx| {
                                        this.config.auto_frame_smoothing = 0.88;
                                        this.mark_changed();
                                        cx.notify();
                                    }),
                                )),
                        ),
                )
                .child(toggle_row(
                    "sw-horizon",
                    "Auto-Level Horizon",
                    cfg.auto_level_horizon,
                    cx.listener(|this, _, _, cx| {
                        this.config.auto_level_horizon = !this.config.auto_level_horizon;
                        this.mark_changed();
                        cx.notify();
                    }),
                ));
        }

        // ================= OPTICS & MOTION =================
        root = root
            .child(hairline_divider())
            .child(section_header(
                "Optics & Motion",
                Some(cfg.upscale_resolution.label().to_string()),
                div(),
            ))
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(6.0))
                    .child(group_label("Output Resolution"))
                    .child(
                        segmented_track()
                            .child(segmented_item(
                                "res-native",
                                "Native",
                                cfg.upscale_resolution == UpscaleResolution::Native,
                                cx.listener(|this, _, _, cx| {
                                    this.config.upscale_resolution = UpscaleResolution::Native;
                                    this.mark_changed();
                                    cx.notify();
                                }),
                            ))
                            .child(segmented_item(
                                "res-2k",
                                "2K QHD",
                                cfg.upscale_resolution == UpscaleResolution::Qhd2K,
                                cx.listener(|this, _, _, cx| {
                                    this.config.upscale_resolution = UpscaleResolution::Qhd2K;
                                    this.mark_changed();
                                    cx.notify();
                                }),
                            ))
                            .child(segmented_item(
                                "res-4k",
                                "4K UHD",
                                cfg.upscale_resolution == UpscaleResolution::Uhd4K,
                                cx.listener(|this, _, _, cx| {
                                    this.config.upscale_resolution = UpscaleResolution::Uhd4K;
                                    this.mark_changed();
                                    cx.notify();
                                }),
                            )),
                    ),
            )
            .child(toggle_row(
                "sw-neural-sr",
                "Neural Portrait Detail",
                cfg.neural_sr_enabled,
                cx.listener(|this, _, _, cx| {
                    this.config.neural_sr_enabled = !this.config.neural_sr_enabled;
                    this.mark_changed();
                    cx.notify();
                }),
            ))
            .child(toggle_row(
                "sw-fg",
                "Smooth 60 fps Motion",
                cfg.frame_gen_enabled,
                cx.listener(|this, _, _, cx| {
                    this.config.frame_gen_enabled = !this.config.frame_gen_enabled;
                    this.mark_changed();
                    cx.notify();
                }),
            ));

        if cfg.frame_gen_enabled && !vt_ml {
            root = root.child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(6.0))
                    .child(group_label("Motion Protection"))
                    .child(
                        segmented_track()
                            .child(segmented_item(
                                "fg-rel",
                                "Relaxed",
                                (cfg.motion_sensitivity - 0.7).abs() < 0.15,
                                cx.listener(|this, _, _, cx| {
                                    this.config.motion_sensitivity = 0.7;
                                    this.mark_changed();
                                    cx.notify();
                                }),
                            ))
                            .child(segmented_item(
                                "fg-bal",
                                "Balanced",
                                (cfg.motion_sensitivity - 1.0).abs() < 0.15,
                                cx.listener(|this, _, _, cx| {
                                    this.config.motion_sensitivity = 1.0;
                                    this.mark_changed();
                                    cx.notify();
                                }),
                            ))
                            .child(segmented_item(
                                "fg-str",
                                "Strict",
                                (cfg.motion_sensitivity - 1.4).abs() < 0.15,
                                cx.listener(|this, _, _, cx| {
                                    this.config.motion_sensitivity = 1.4;
                                    this.mark_changed();
                                    cx.notify();
                                }),
                            )),
                    ),
            );
        }

        root = root
            .child(studio_slider(
                "sl-sharp",
                "Lens Sharpness",
                format!("{:.0}%", cfg.upscale_sharpness * 100.0),
                cfg.upscale_sharpness,
                0.0,
                1.0,
                false,
                self.on_slider(cx, |this, v| {
                    this.config.upscale_sharpness = v;
                }),
            ))
            .child(studio_slider(
                "sl-denoise",
                "Sensor Denoise",
                format!("{:.0}%", cfg.denoise_strength * 100.0),
                cfg.denoise_strength,
                0.0,
                1.0,
                false,
                self.on_slider(cx, |this, v| {
                    this.config.denoise_strength = v;
                }),
            ))
            .child(studio_slider(
                "sl-bloom",
                "Halation & Glow",
                format!("{:.0}%", cfg.cinema_bloom * 100.0),
                cfg.cinema_bloom,
                0.0,
                1.0,
                false,
                self.on_slider(cx, |this, v| {
                    this.config.cinema_bloom = v;
                }),
            ))
            .child(studio_slider(
                "sl-sep",
                "Subject Depth",
                format!("{:.0}%", cfg.subject_separation * 100.0),
                cfg.subject_separation,
                0.0,
                1.0,
                false,
                self.on_slider(cx, |this, v| {
                    this.config.subject_separation = v;
                }),
            ))
            .child(studio_slider(
                "sl-grain",
                "Film Grain",
                format!("{:.0}%", cfg.micro_grain * 100.0),
                cfg.micro_grain,
                0.0,
                0.5,
                false,
                self.on_slider(cx, |this, v| {
                    this.config.micro_grain = v;
                }),
            ))
            .child(studio_slider(
                "sl-vig",
                "Lens Vignette",
                format!("{:.0}%", cfg.lens_vignette * 100.0),
                cfg.lens_vignette,
                0.0,
                0.8,
                false,
                self.on_slider(cx, |this, v| {
                    this.config.lens_vignette = v;
                }),
            ))
            .child(toggle_row(
                "sw-skin",
                "Skin-Safe Sharpening",
                cfg.skin_protection > 0.1,
                cx.listener(|this, _, _, cx| {
                    this.config.skin_protection = if this.config.skin_protection > 0.1 {
                        0.0
                    } else {
                        0.85
                    };
                    this.mark_changed();
                    cx.notify();
                }),
            ));

        root
    }

    /// Tab 4: Look — Studio Grooming + Best-Day Reference Photo + Hair Swatches + Wardrobe Swatches.
    pub(crate) fn render_look_tab(&self, cx: &mut Context<Self>) -> Div {
        let cfg = &self.config;
        let ref_label = self
            .ref_look_name
            .clone()
            .unwrap_or_else(|| "Reference Photo".to_string());

        let mut root = div()
            .flex()
            .flex_col()
            .gap(px(14.0))
            .child(section_header(
                "Studio Grooming",
                if cfg.grooming_enabled {
                    Some(format!("Skin {:.0}%", cfg.skin_smooth * 100.0))
                } else {
                    None
                },
                toggle_switch(
                    "sw-groom",
                    cfg.grooming_enabled,
                    cx.listener(|this, _, _, cx| {
                        this.config.grooming_enabled = !this.config.grooming_enabled;
                        this.mark_changed();
                        cx.notify();
                    }),
                ),
            ));

        if cfg.grooming_enabled {
            root = root
                .child(studio_slider(
                    "sl-skin",
                    "Skin Polish",
                    format!("{:.0}%", cfg.skin_smooth * 100.0),
                    cfg.skin_smooth,
                    0.0,
                    1.0,
                    false,
                    self.on_slider(cx, |this, v| {
                        this.config.grooming_enabled = true;
                        this.config.skin_smooth = v;
                    }),
                ))
                .child(studio_slider(
                    "sl-jaw",
                    "Jawline Sculpt",
                    format!("{:.0}%", cfg.jaw_sculpt * 100.0),
                    cfg.jaw_sculpt,
                    0.0,
                    1.0,
                    false,
                    self.on_slider(cx, |this, v| {
                        this.config.grooming_enabled = true;
                        this.config.jaw_sculpt = v;
                    }),
                ))
                .child(studio_slider(
                    "sl-shave",
                    "Clean-Shaven",
                    format!("{:.0}%", cfg.clean_shaven * 100.0),
                    cfg.clean_shaven,
                    0.0,
                    1.0,
                    false,
                    self.on_slider(cx, |this, v| {
                        this.config.grooming_enabled = true;
                        this.config.clean_shaven = v;
                    }),
                ))
                .child(studio_slider(
                    "sl-smile",
                    "Resting Smile",
                    format!("{:.0}%", cfg.smile_assist * 100.0),
                    cfg.smile_assist,
                    0.0,
                    1.0,
                    false,
                    self.on_slider(cx, |this, v| {
                        this.config.grooming_enabled = true;
                        this.config.smile_assist = v;
                    }),
                ))
                .child(studio_slider(
                    "sl-teeth",
                    "Teeth & Eyes",
                    format!("{:.0}%", cfg.teeth_eye_brighten * 100.0),
                    cfg.teeth_eye_brighten,
                    0.0,
                    1.0,
                    false,
                    self.on_slider(cx, |this, v| {
                        this.config.grooming_enabled = true;
                        this.config.teeth_eye_brighten = v;
                    }),
                ));
        }

        // ================= BEST-DAY REFERENCE PHOTO =================
        root = root
            .child(hairline_divider())
            .child(section_header(
                "Best-Day Look",
                if self.ref_look_stats.active {
                    Some(truncate_label(&ref_label, 22))
                } else {
                    Some("Match tone & glow from a favorite photo".to_string())
                },
                div(),
            ))
            .child(
                div()
                    .flex()
                    .gap(px(6.0))
                    .child(
                        subtle_button(
                            "import-ref-photo-btn",
                            Some("image"),
                            if self.ref_look_stats.active {
                                "Change Photo…"
                            } else {
                                "Choose Reference Photo…"
                            },
                            self.ref_look_stats.active,
                            cx.listener(|this, _, _, cx| {
                                this.import_reference_photo();
                                cx.notify();
                            }),
                        )
                        .flex_1(),
                    )
                    .when(self.ref_look_stats.active, |d| {
                        d.child(subtle_button(
                            "clear-ref-photo-btn",
                            Some("x"),
                            "Clear",
                            false,
                            cx.listener(|this, _, _, cx| {
                                this.clear_reference_photo();
                                cx.notify();
                            }),
                        ))
                    }),
            );

        if self.ref_look_stats.active {
            root = root.child(studio_slider(
                "sl-ref-str",
                "Look Match",
                format!("{:.0}%", cfg.reference_look_strength * 100.0),
                cfg.reference_look_strength,
                0.0,
                1.0,
                false,
                self.on_slider(cx, |this, v| {
                    this.config.grooming_enabled = true;
                    this.config.reference_look_strength = v;
                }),
            ));
        }

        // ================= HAIR COLOR SWATCHES (4-col rhythm) =================
        root = root
            .child(hairline_divider())
            .child(section_header(
                "Hair Color",
                if cfg.hair_style != HairColorPreset::Original {
                    Some(cfg.hair_style.label().to_string())
                } else {
                    None
                },
                div(),
            ))
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(10.0))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .child(div().flex_1().flex().justify_center().child(color_swatch(
                                "hr-nat",
                                rgb(0x27272e),
                                "Natural",
                                true,
                                cfg.hair_style == HairColorPreset::Original,
                                cx.listener(|this, _, _, cx| {
                                    this.config.hair_style = HairColorPreset::Original;
                                    this.mark_changed();
                                    cx.notify();
                                }),
                            )))
                            .child(div().flex_1().flex().justify_center().child(color_swatch(
                                "hr-blk",
                                rgb(0x141418),
                                "Black",
                                false,
                                cfg.hair_style == HairColorPreset::JetBlack,
                                cx.listener(|this, _, _, cx| {
                                    this.config.hair_style = HairColorPreset::JetBlack;
                                    this.mark_changed();
                                    cx.notify();
                                }),
                            )))
                            .child(div().flex_1().flex().justify_center().child(color_swatch(
                                "hr-plt",
                                rgb(0xe3d4b4),
                                "Blonde",
                                false,
                                cfg.hair_style == HairColorPreset::PlatinumBlonde,
                                cx.listener(|this, _, _, cx| {
                                    this.config.hair_style = HairColorPreset::PlatinumBlonde;
                                    this.mark_changed();
                                    cx.notify();
                                }),
                            )))
                            .child(div().flex_1().flex().justify_center().child(color_swatch(
                                "hr-aub",
                                rgb(0x8e3b24),
                                "Auburn",
                                false,
                                cfg.hair_style == HairColorPreset::AuburnCopper,
                                cx.listener(|this, _, _, cx| {
                                    this.config.hair_style = HairColorPreset::AuburnCopper;
                                    this.mark_changed();
                                    cx.notify();
                                }),
                            ))),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .child(div().flex_1().flex().justify_center().child(color_swatch(
                                "hr-slv",
                                rgb(0xb8bec8),
                                "Silver",
                                false,
                                cfg.hair_style == HairColorPreset::SilverFox,
                                cx.listener(|this, _, _, cx| {
                                    this.config.hair_style = HairColorPreset::SilverFox;
                                    this.mark_changed();
                                    cx.notify();
                                }),
                            )))
                            .child(div().flex_1().flex().justify_center().child(color_swatch(
                                "hr-ind",
                                rgb(0x3b49b8),
                                "Indigo",
                                false,
                                cfg.hair_style == HairColorPreset::ElectricIndigo,
                                cx.listener(|this, _, _, cx| {
                                    this.config.hair_style = HairColorPreset::ElectricIndigo;
                                    this.mark_changed();
                                    cx.notify();
                                }),
                            )))
                            .child(div().flex_1().flex().justify_center().child(color_swatch(
                                "hr-ros",
                                rgb(0xd48e94),
                                "Rose",
                                false,
                                cfg.hair_style == HairColorPreset::RoseGold,
                                cx.listener(|this, _, _, cx| {
                                    this.config.hair_style = HairColorPreset::RoseGold;
                                    this.mark_changed();
                                    cx.notify();
                                }),
                            )))
                            .child(div().flex_1()),
                    ),
            );

        if cfg.hair_style != HairColorPreset::Original {
            root = root.child(studio_slider(
                "sl-hair-int",
                "Hair Blend",
                format!("{:.0}%", cfg.hair_intensity * 100.0),
                cfg.hair_intensity,
                0.1,
                1.0,
                false,
                self.on_slider(cx, |this, v| {
                    this.config.hair_intensity = v;
                }),
            ));
        }

        // ================= VIRTUAL WARDROBE SWATCHES (4-col rhythm) =================
        root = root
            .child(hairline_divider())
            .child(section_header(
                "Wardrobe",
                if cfg.wardrobe_style != WardrobePreset::Original {
                    Some(cfg.wardrobe_style.label().to_string())
                } else {
                    None
                },
                div(),
            ))
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(10.0))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .child(div().flex_1().flex().justify_center().child(color_swatch(
                                "wd-orig",
                                rgb(0x27272e),
                                "Original",
                                true,
                                cfg.wardrobe_style == WardrobePreset::Original,
                                cx.listener(|this, _, _, cx| {
                                    this.config.wardrobe_style = WardrobePreset::Original;
                                    this.mark_changed();
                                    cx.notify();
                                }),
                            )))
                            .child(div().flex_1().flex().justify_center().child(color_swatch(
                                "wd-char",
                                rgb(0x3a3d46),
                                "Charcoal",
                                false,
                                cfg.wardrobe_style == WardrobePreset::CharcoalSuit,
                                cx.listener(|this, _, _, cx| {
                                    this.config.wardrobe_style = WardrobePreset::CharcoalSuit;
                                    this.mark_changed();
                                    cx.notify();
                                }),
                            )))
                            .child(div().flex_1().flex().justify_center().child(color_swatch(
                                "wd-navy",
                                rgb(0x1c2b48),
                                "Navy",
                                false,
                                cfg.wardrobe_style == WardrobePreset::MidnightNavy,
                                cx.listener(|this, _, _, cx| {
                                    this.config.wardrobe_style = WardrobePreset::MidnightNavy;
                                    this.mark_changed();
                                    cx.notify();
                                }),
                            )))
                            .child(div().flex_1().flex().justify_center().child(color_swatch(
                                "wd-wht",
                                rgb(0xe8eaef),
                                "White",
                                false,
                                cfg.wardrobe_style == WardrobePreset::CrispWhite,
                                cx.listener(|this, _, _, cx| {
                                    this.config.wardrobe_style = WardrobePreset::CrispWhite;
                                    this.mark_changed();
                                    cx.notify();
                                }),
                            ))),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .child(div().flex_1().flex().justify_center().child(color_swatch(
                                "wd-blk",
                                rgb(0x111114),
                                "Black",
                                false,
                                cfg.wardrobe_style == WardrobePreset::MatteBlack,
                                cx.listener(|this, _, _, cx| {
                                    this.config.wardrobe_style = WardrobePreset::MatteBlack;
                                    this.mark_changed();
                                    cx.notify();
                                }),
                            )))
                            .child(div().flex_1().flex().justify_center().child(color_swatch(
                                "wd-olv",
                                rgb(0x47543d),
                                "Olive",
                                false,
                                cfg.wardrobe_style == WardrobePreset::OliveStudio,
                                cx.listener(|this, _, _, cx| {
                                    this.config.wardrobe_style = WardrobePreset::OliveStudio;
                                    this.mark_changed();
                                    cx.notify();
                                }),
                            )))
                            .child(div().flex_1())
                            .child(div().flex_1()),
                    ),
            );

        if cfg.wardrobe_style != WardrobePreset::Original {
            root = root.child(studio_slider(
                "sl-wd-int",
                "Wardrobe Blend",
                format!("{:.0}%", cfg.wardrobe_intensity * 100.0),
                cfg.wardrobe_intensity,
                0.15,
                1.0,
                false,
                self.on_slider(cx, |this, v| {
                    this.config.wardrobe_intensity = v;
                }),
            ));
        }

        root
    }

    /// Tab 5: Creative — 3D Tracked Filters + Live 3D VTuber Avatars.
    pub(crate) fn render_creative_tab(&self, cx: &mut Context<Self>) -> Div {
        let cfg = &self.config;
        let avatar_on = cfg.avatar_mode != AvatarMode::Off;
        let vrm_label = self
            .gpu
            .as_ref()
            .and_then(|g| g.active_vrm_name.clone())
            .unwrap_or_else(|| "Import .VRM / .GLB…".to_string());

        let filters: [(&'static str, &'static str, &'static str, CreativeFilter); 7] = [
            ("cf-none", "x", "None", CreativeFilter::None),
            ("cf-gl", "glasses", "Glasses", CreativeFilter::StudioGlasses),
            ("cf-vis", "visor", "Visor", CreativeFilter::CyberVisor),
            ("cf-halo", "halo", "Neon Halo", CreativeFilter::NeonHalo),
            ("cf-ink", "pen", "Anime Ink", CreativeFilter::AnimeInk),
            ("cf-holo", "hologram", "Hologram", CreativeFilter::Hologram),
            ("cf-spk", "star", "Sparkles", CreativeFilter::GoldenSparkle),
        ];

        let mut filter_grid = div().flex().flex_col().gap(px(7.0));
        for pair in filters.chunks(2) {
            let mut row = div().flex().gap(px(7.0));
            for (id, ic, label, mode) in pair {
                let mode = *mode;
                row = row.child(option_tile(
                    *id,
                    ic,
                    label,
                    cfg.creative_filter == mode,
                    cx.listener(move |this, _, _, cx| {
                        this.config.creative_filter = mode;
                        this.mark_changed();
                        cx.notify();
                    }),
                ));
            }
            if pair.len() == 1 {
                row = row.child(div().flex_1());
            }
            filter_grid = filter_grid.child(row);
        }

        let avatars: [(&'static str, &'static str, &'static str, AvatarMode); 4] = [
            ("av-off", "x", "Off", AvatarMode::Off),
            ("av-ani", "sparkles", "Anime", AvatarMode::AnimeCel),
            ("av-3d", "user", "Sculpt", AvatarMode::StudioSculpt),
            ("av-bot", "cube", "Cyber", AvatarMode::CyberDroid),
        ];

        let mut avatar_grid = div().flex().flex_col().gap(px(7.0));
        for pair in avatars.chunks(2) {
            let mut row = div().flex().gap(px(7.0));
            for (id, ic, label, mode) in pair {
                let mode = *mode;
                row = row.child(option_tile(
                    *id,
                    ic,
                    label,
                    cfg.avatar_mode == mode,
                    cx.listener(move |this, _, _, cx| {
                        this.config.avatar_mode = mode;
                        this.mark_changed();
                        cx.notify();
                    }),
                ));
            }
            avatar_grid = avatar_grid.child(row);
        }

        div()
            .flex()
            .flex_col()
            .gap(px(14.0))
            .child(section_header(
                "Filters",
                if cfg.creative_filter != CreativeFilter::None {
                    Some(cfg.creative_filter.label().to_string())
                } else {
                    None
                },
                div(),
            ))
            .child(filter_grid)
            .child(hairline_divider())
            .child(section_header(
                "3D Avatar",
                if avatar_on {
                    Some(cfg.avatar_mode.label().to_string())
                } else {
                    Some("Live gaze, blink & lip-sync".to_string())
                },
                toggle_switch(
                    "sw-vtuber",
                    avatar_on,
                    cx.listener(|this, _, _, cx| {
                        this.config.avatar_mode = if this.config.avatar_mode == AvatarMode::Off {
                            AvatarMode::AnimeCel
                        } else {
                            AvatarMode::Off
                        };
                        this.mark_changed();
                        cx.notify();
                    }),
                ),
            ))
            .child(avatar_grid)
            .child(
                subtle_button(
                    "import-vrm-btn",
                    Some("upload"),
                    vrm_label,
                    cfg.avatar_mode == AvatarMode::CustomVrm,
                    cx.listener(|this, _, _, cx| {
                        this.import_custom_vrm();
                        cx.notify();
                    }),
                )
                .w_full(),
            )
    }
}

fn truncate_label(s: &str, max_chars: usize) -> String {
    let mut chars = s.chars();
    let head: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{head}…")
    } else {
        head
    }
}
