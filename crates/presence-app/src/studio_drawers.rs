use crate::{OpenSection, PresenceApp};
use gpui::*;
use presence_pipeline::{
    AvatarMode, CreativeFilter, HairColorPreset, PipCorner, WardrobePreset,
};
use crate::ui::{
    feature_body, feature_card, feature_header, segmented_item, segmented_track, studio_slider,
    theme, toggle_switch,
};

impl PresenceApp {
    pub(crate) fn render_lighting_card(&self, cx: &mut Context<Self>) -> Div {
        let cfg = &self.config;
        let open = self.open_section == OpenSection::Lighting;
        let on = cfg.relight_enabled;
        let mut card = feature_card(open, on).child(feature_header(
            "hdr-relight",
            "Studio Lighting (AI)",
            if on {
                format!(
                    "3D Depth PBR · Key {:.0}% · Rim {:.0}%",
                    cfg.relight_key_intensity * 100.0,
                    cfg.relight_rim_intensity * 100.0
                )
            } else {
                "Off".to_string()
            },
            open,
            on,
            cx.listener(|this, _, _, cx| {
                this.toggle_section(OpenSection::Lighting);
                cx.notify();
            }),
            toggle_switch(
                "sw-relight",
                on,
                cx.listener(|this, _, _, cx| {
                    this.config.relight_enabled = !this.config.relight_enabled;
                    this.mark_changed();
                    cx.notify();
                }),
            ),
        ));

        if open {
            let body = feature_body()
                .child(studio_slider(
                    "sl-key-int",
                    "Virtual Key Light",
                    format!("{:.0}%", cfg.relight_key_intensity * 100.0),
                    cfg.relight_key_intensity,
                    0.0,
                    1.0,
                    false,
                    |v| {
                        Box::new(cx.listener(move |this, _, _, cx| {
                            this.config.relight_enabled = true;
                            this.config.relight_key_intensity = v;
                            this.mark_changed();
                            cx.notify();
                        }))
                    },
                ))
                .child(studio_slider(
                    "sl-key-az",
                    "Key Direction (L ↔ R)",
                    format!("{:+.0}°", cfg.relight_key_azimuth * 60.0),
                    cfg.relight_key_azimuth,
                    -1.0,
                    1.0,
                    true,
                    |v| {
                        Box::new(cx.listener(move |this, _, _, cx| {
                            this.config.relight_enabled = true;
                            this.config.relight_key_azimuth = v;
                            this.mark_changed();
                            cx.notify();
                        }))
                    },
                ))
                .child(studio_slider(
                    "sl-key-warm",
                    "Key Light Warmth",
                    format!("{:+.0}", cfg.relight_key_warmth * 100.0),
                    cfg.relight_key_warmth,
                    -1.0,
                    1.0,
                    true,
                    |v| {
                        Box::new(cx.listener(move |this, _, _, cx| {
                            this.config.relight_enabled = true;
                            this.config.relight_key_warmth = v;
                            this.mark_changed();
                            cx.notify();
                        }))
                    },
                ))
                .child(studio_slider(
                    "sl-rim",
                    "Hair & Shoulder Rim",
                    format!("{:.0}%", cfg.relight_rim_intensity * 100.0),
                    cfg.relight_rim_intensity,
                    0.0,
                    1.0,
                    false,
                    |v| {
                        Box::new(cx.listener(move |this, _, _, cx| {
                            this.config.relight_enabled = true;
                            this.config.relight_rim_intensity = v;
                            this.mark_changed();
                            cx.notify();
                        }))
                    },
                ))
                .child(studio_slider(
                    "sl-catch",
                    "DSLR Eye Catchlights",
                    format!("{:.0}%", cfg.relight_catchlights * 100.0),
                    cfg.relight_catchlights,
                    0.0,
                    1.0,
                    false,
                    |v| {
                        Box::new(cx.listener(move |this, _, _, cx| {
                            this.config.relight_enabled = true;
                            this.config.relight_catchlights = v;
                            this.mark_changed();
                            cx.notify();
                        }))
                    },
                ))
                .child(studio_slider(
                    "sl-fill",
                    "Under-Eye Shadow Fill",
                    format!("{:.0}%", cfg.relight_fill_shadows * 100.0),
                    cfg.relight_fill_shadows,
                    0.0,
                    1.0,
                    false,
                    |v| {
                        Box::new(cx.listener(move |this, _, _, cx| {
                            this.config.relight_enabled = true;
                            this.config.relight_fill_shadows = v;
                            this.mark_changed();
                            cx.notify();
                        }))
                    },
                ));
            card = card.child(body);
        }
        card
    }

    pub(crate) fn render_grooming_card(&self, cx: &mut Context<Self>) -> Div {
        let cfg = &self.config;
        let open = self.open_section == OpenSection::Grooming;
        let on = cfg.grooming_enabled;
        let ref_label = self
            .ref_look_name
            .clone()
            .unwrap_or_else(|| "None".to_string());

        let mut card = feature_card(open, on).child(feature_header(
            "hdr-groom",
            "Grooming & Best-Day Look",
            if on {
                if self.ref_look_stats.active && cfg.reference_look_strength > 0.05 {
                    format!("Look: {} · {:.0}%", ref_label, cfg.reference_look_strength * 100.0)
                } else {
                    format!(
                        "Skin {:.0}% · Smile {:.0}%",
                        cfg.skin_smooth * 100.0,
                        cfg.smile_assist * 100.0
                    )
                }
            } else {
                "Off".to_string()
            },
            open,
            on,
            cx.listener(|this, _, _, cx| {
                this.toggle_section(OpenSection::Grooming);
                cx.notify();
            }),
            toggle_switch(
                "sw-groom",
                on,
                cx.listener(|this, _, _, cx| {
                    this.config.grooming_enabled = !this.config.grooming_enabled;
                    this.mark_changed();
                    cx.notify();
                }),
            ),
        ));

        if open {
            let mut body = feature_body()
                .child(studio_slider(
                    "sl-skin",
                    "Studio Skin Polish",
                    format!("{:.0}%", cfg.skin_smooth * 100.0),
                    cfg.skin_smooth,
                    0.0,
                    1.0,
                    false,
                    |v| {
                        Box::new(cx.listener(move |this, _, _, cx| {
                            this.config.grooming_enabled = true;
                            this.config.skin_smooth = v;
                            this.mark_changed();
                            cx.notify();
                        }))
                    },
                ))
                .child(studio_slider(
                    "sl-jaw",
                    "Double-Chin & Jaw Sculpt",
                    format!("{:.0}%", cfg.jaw_sculpt * 100.0),
                    cfg.jaw_sculpt,
                    0.0,
                    1.0,
                    false,
                    |v| {
                        Box::new(cx.listener(move |this, _, _, cx| {
                            this.config.grooming_enabled = true;
                            this.config.jaw_sculpt = v;
                            this.mark_changed();
                            cx.notify();
                        }))
                    },
                ))
                .child(studio_slider(
                    "sl-shave",
                    "Clean-Shaven Soften",
                    format!("{:.0}%", cfg.clean_shaven * 100.0),
                    cfg.clean_shaven,
                    0.0,
                    1.0,
                    false,
                    |v| {
                        Box::new(cx.listener(move |this, _, _, cx| {
                            this.config.grooming_enabled = true;
                            this.config.clean_shaven = v;
                            this.mark_changed();
                            cx.notify();
                        }))
                    },
                ))
                .child(studio_slider(
                    "sl-smile",
                    "Resting Smile Assist",
                    format!("{:.0}%", cfg.smile_assist * 100.0),
                    cfg.smile_assist,
                    0.0,
                    1.0,
                    false,
                    |v| {
                        Box::new(cx.listener(move |this, _, _, cx| {
                            this.config.grooming_enabled = true;
                            this.config.smile_assist = v;
                            this.mark_changed();
                            cx.notify();
                        }))
                    },
                ))
                .child(studio_slider(
                    "sl-teeth",
                    "Teeth & Eye Brighten",
                    format!("{:.0}%", cfg.teeth_eye_brighten * 100.0),
                    cfg.teeth_eye_brighten,
                    0.0,
                    1.0,
                    false,
                    |v| {
                        Box::new(cx.listener(move |this, _, _, cx| {
                            this.config.grooming_enabled = true;
                            this.config.teeth_eye_brighten = v;
                            this.mark_changed();
                            cx.notify();
                        }))
                    },
                ))
                .child(
                    div()
                        .flex()
                        .gap_1p5()
                        .pt_1()
                        .text_xs()
                        .child(
                            div()
                                .id("import-ref-photo-btn")
                                .flex_1()
                                .py(px(6.0))
                                .flex()
                                .justify_center()
                                .rounded_md()
                                .font_weight(FontWeight::MEDIUM)
                                .bg(theme::accent_soft())
                                .hover(|s| s.bg(theme::accent()))
                                .border_1()
                                .border_color(theme::border_active())
                                .text_color(rgb(0xffffff))
                                .cursor_pointer()
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.import_reference_photo();
                                    cx.notify();
                                }))
                                .child(if self.ref_look_stats.active {
                                    format!("Ref: {}", ref_label)
                                } else {
                                    "+ Import Best-Day Photo…".to_string()
                                }),
                        )
                        .child(
                            div()
                                .id("clear-ref-photo-btn")
                                .px_2p5()
                                .py(px(6.0))
                                .rounded_md()
                                .bg(theme::bg_pill())
                                .hover(|s| s.bg(theme::bg_pill_hover()))
                                .text_color(theme::text_secondary())
                                .cursor_pointer()
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.clear_reference_photo();
                                    cx.notify();
                                }))
                                .child("Clear"),
                        ),
                );

            if self.ref_look_stats.active {
                body = body.child(studio_slider(
                    "sl-ref-str",
                    "Reference Look Match",
                    format!("{:.0}%", cfg.reference_look_strength * 100.0),
                    cfg.reference_look_strength,
                    0.0,
                    1.0,
                    false,
                    |v| {
                        Box::new(cx.listener(move |this, _, _, cx| {
                            this.config.grooming_enabled = true;
                            this.config.reference_look_strength = v;
                            this.mark_changed();
                            cx.notify();
                        }))
                    },
                ));
            }

            card = card.child(body);
        }
        card
    }

    pub(crate) fn render_style_filters_card(&self, cx: &mut Context<Self>) -> Div {
        let cfg = &self.config;
        let open = self.open_section == OpenSection::StyleFilters;
        let on = cfg.hair_style != HairColorPreset::Original
            || cfg.wardrobe_style != WardrobePreset::Original
            || cfg.creative_filter != CreativeFilter::None;

        let summary = if !on {
            "Off".to_string()
        } else {
            let mut parts = Vec::new();
            if cfg.hair_style != HairColorPreset::Original {
                parts.push(cfg.hair_style.label());
            }
            if cfg.wardrobe_style != WardrobePreset::Original {
                parts.push(cfg.wardrobe_style.label());
            }
            if cfg.creative_filter != CreativeFilter::None {
                parts.push(cfg.creative_filter.label());
            }
            parts.join(" · ")
        };

        let mut card = feature_card(open, on).child(feature_header(
            "hdr-style",
            "Hair, Wardrobe & Filters",
            summary,
            open,
            on,
            cx.listener(|this, _, _, cx| {
                this.toggle_section(OpenSection::StyleFilters);
                cx.notify();
            }),
            toggle_switch(
                "sw-style",
                on,
                cx.listener(|this, _, _, cx| {
                    if this.config.hair_style != HairColorPreset::Original
                        || this.config.wardrobe_style != WardrobePreset::Original
                        || this.config.creative_filter != CreativeFilter::None
                    {
                        this.config.hair_style = HairColorPreset::Original;
                        this.config.wardrobe_style = WardrobePreset::Original;
                        this.config.creative_filter = CreativeFilter::None;
                    } else {
                        this.config.creative_filter = CreativeFilter::StudioGlasses;
                    }
                    this.mark_changed();
                    cx.notify();
                }),
            ),
        ));

        if open {
            let mut body = feature_body()
                .child(
                    div()
                        .text_xs()
                        .text_color(theme::text_secondary())
                        .child("Neural Hair Color (BiSeNet)"),
                )
                .child(
                    segmented_track()
                        .child(segmented_item(
                            "hr-nat",
                            "Natural",
                            cfg.hair_style == HairColorPreset::Original,
                            cx.listener(|this, _, _, cx| {
                                this.config.hair_style = HairColorPreset::Original;
                                this.mark_changed();
                                cx.notify();
                            }),
                        ))
                        .child(segmented_item(
                            "hr-blk",
                            "Black",
                            cfg.hair_style == HairColorPreset::JetBlack,
                            cx.listener(|this, _, _, cx| {
                                this.config.hair_style = HairColorPreset::JetBlack;
                                this.mark_changed();
                                cx.notify();
                            }),
                        ))
                        .child(segmented_item(
                            "hr-plt",
                            "Blonde",
                            cfg.hair_style == HairColorPreset::PlatinumBlonde,
                            cx.listener(|this, _, _, cx| {
                                this.config.hair_style = HairColorPreset::PlatinumBlonde;
                                this.mark_changed();
                                cx.notify();
                            }),
                        ))
                        .child(segmented_item(
                            "hr-aub",
                            "Auburn",
                            cfg.hair_style == HairColorPreset::AuburnCopper,
                            cx.listener(|this, _, _, cx| {
                                this.config.hair_style = HairColorPreset::AuburnCopper;
                                this.mark_changed();
                                cx.notify();
                            }),
                        )),
                )
                .child(
                    segmented_track()
                        .child(segmented_item(
                            "hr-slv",
                            "Silver",
                            cfg.hair_style == HairColorPreset::SilverFox,
                            cx.listener(|this, _, _, cx| {
                                this.config.hair_style = HairColorPreset::SilverFox;
                                this.mark_changed();
                                cx.notify();
                            }),
                        ))
                        .child(segmented_item(
                            "hr-ind",
                            "Indigo",
                            cfg.hair_style == HairColorPreset::ElectricIndigo,
                            cx.listener(|this, _, _, cx| {
                                this.config.hair_style = HairColorPreset::ElectricIndigo;
                                this.mark_changed();
                                cx.notify();
                            }),
                        ))
                        .child(segmented_item(
                            "hr-ros",
                            "Rose Gold",
                            cfg.hair_style == HairColorPreset::RoseGold,
                            cx.listener(|this, _, _, cx| {
                                this.config.hair_style = HairColorPreset::RoseGold;
                                this.mark_changed();
                                cx.notify();
                            }),
                        )),
                );

            if cfg.hair_style != HairColorPreset::Original {
                body = body.child(studio_slider(
                    "sl-hair-int",
                    "Hair Color Blend",
                    format!("{:.0}%", cfg.hair_intensity * 100.0),
                    cfg.hair_intensity,
                    0.1,
                    1.0,
                    false,
                    |v| {
                        Box::new(cx.listener(move |this, _, _, cx| {
                            this.config.hair_intensity = v;
                            this.mark_changed();
                            cx.notify();
                        }))
                    },
                ));
            }

            body = body
                .child(
                    div()
                        .pt_1()
                        .text_xs()
                        .text_color(theme::text_secondary())
                        .child("Virtual Wardrobe (Studio Outfit)"),
                )
                .child(
                    segmented_track()
                        .child(segmented_item(
                            "wd-orig",
                            "Orig",
                            cfg.wardrobe_style == WardrobePreset::Original,
                            cx.listener(|this, _, _, cx| {
                                this.config.wardrobe_style = WardrobePreset::Original;
                                this.mark_changed();
                                cx.notify();
                            }),
                        ))
                        .child(segmented_item(
                            "wd-char",
                            "Charcoal",
                            cfg.wardrobe_style == WardrobePreset::CharcoalSuit,
                            cx.listener(|this, _, _, cx| {
                                this.config.wardrobe_style = WardrobePreset::CharcoalSuit;
                                this.mark_changed();
                                cx.notify();
                            }),
                        ))
                        .child(segmented_item(
                            "wd-navy",
                            "Navy",
                            cfg.wardrobe_style == WardrobePreset::MidnightNavy,
                            cx.listener(|this, _, _, cx| {
                                this.config.wardrobe_style = WardrobePreset::MidnightNavy;
                                this.mark_changed();
                                cx.notify();
                            }),
                        ))
                        .child(segmented_item(
                            "wd-wht",
                            "White",
                            cfg.wardrobe_style == WardrobePreset::CrispWhite,
                            cx.listener(|this, _, _, cx| {
                                this.config.wardrobe_style = WardrobePreset::CrispWhite;
                                this.mark_changed();
                                cx.notify();
                            }),
                        ))
                        .child(segmented_item(
                            "wd-blk",
                            "Black",
                            cfg.wardrobe_style == WardrobePreset::MatteBlack,
                            cx.listener(|this, _, _, cx| {
                                this.config.wardrobe_style = WardrobePreset::MatteBlack;
                                this.mark_changed();
                                cx.notify();
                            }),
                        )),
                );

            if cfg.wardrobe_style != WardrobePreset::Original {
                body = body.child(studio_slider(
                    "sl-wd-int",
                    "Wardrobe Blend",
                    format!("{:.0}%", cfg.wardrobe_intensity * 100.0),
                    cfg.wardrobe_intensity,
                    0.15,
                    1.0,
                    false,
                    |v| {
                        Box::new(cx.listener(move |this, _, _, cx| {
                            this.config.wardrobe_intensity = v;
                            this.mark_changed();
                            cx.notify();
                        }))
                    },
                ));
            }

            body = body
                .child(
                    div()
                        .pt_1()
                        .text_xs()
                        .text_color(theme::text_secondary())
                        .child("3D Tracked Creative Filters"),
                )
                .child(
                    segmented_track()
                        .child(segmented_item(
                            "cf-none",
                            "Off",
                            cfg.creative_filter == CreativeFilter::None,
                            cx.listener(|this, _, _, cx| {
                                this.config.creative_filter = CreativeFilter::None;
                                this.mark_changed();
                                cx.notify();
                            }),
                        ))
                        .child(segmented_item(
                            "cf-gl",
                            "Glasses",
                            cfg.creative_filter == CreativeFilter::StudioGlasses,
                            cx.listener(|this, _, _, cx| {
                                this.config.creative_filter = CreativeFilter::StudioGlasses;
                                this.mark_changed();
                                cx.notify();
                            }),
                        ))
                        .child(segmented_item(
                            "cf-vis",
                            "Visor",
                            cfg.creative_filter == CreativeFilter::CyberVisor,
                            cx.listener(|this, _, _, cx| {
                                this.config.creative_filter = CreativeFilter::CyberVisor;
                                this.mark_changed();
                                cx.notify();
                            }),
                        ))
                        .child(segmented_item(
                            "cf-halo",
                            "Halo",
                            cfg.creative_filter == CreativeFilter::NeonHalo,
                            cx.listener(|this, _, _, cx| {
                                this.config.creative_filter = CreativeFilter::NeonHalo;
                                this.mark_changed();
                                cx.notify();
                            }),
                        )),
                )
                .child(
                    segmented_track()
                        .child(segmented_item(
                            "cf-ink",
                            "Anime Ink",
                            cfg.creative_filter == CreativeFilter::AnimeInk,
                            cx.listener(|this, _, _, cx| {
                                this.config.creative_filter = CreativeFilter::AnimeInk;
                                this.mark_changed();
                                cx.notify();
                            }),
                        ))
                        .child(segmented_item(
                            "cf-holo",
                            "Hologram",
                            cfg.creative_filter == CreativeFilter::Hologram,
                            cx.listener(|this, _, _, cx| {
                                this.config.creative_filter = CreativeFilter::Hologram;
                                this.mark_changed();
                                cx.notify();
                            }),
                        ))
                        .child(segmented_item(
                            "cf-spk",
                            "Sparkle",
                            cfg.creative_filter == CreativeFilter::GoldenSparkle,
                            cx.listener(|this, _, _, cx| {
                                this.config.creative_filter = CreativeFilter::GoldenSparkle;
                                this.mark_changed();
                                cx.notify();
                            }),
                        )),
                );

            card = card.child(body);
        }
        card
    }

    pub(crate) fn render_vtuber_card(&self, cx: &mut Context<Self>) -> Div {
        let cfg = &self.config;
        let open = self.open_section == OpenSection::Vtuber;
        let on = cfg.avatar_mode != AvatarMode::Off;
        let vrm_label = self
            .gpu
            .as_ref()
            .and_then(|g| g.active_vrm_name.clone())
            .unwrap_or_else(|| "Import .VRM / .GLB…".to_string());

        let mut card = feature_card(open, on).child(feature_header(
            "hdr-vtuber",
            "VTuber 3D Avatar",
            if on {
                cfg.avatar_mode.label().to_string()
            } else {
                "Off".to_string()
            },
            open,
            on,
            cx.listener(|this, _, _, cx| {
                this.toggle_section(OpenSection::Vtuber);
                cx.notify();
            }),
            toggle_switch(
                "sw-vtuber",
                on,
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
        ));

        if open {
            let body = feature_body()
                .child(
                    div()
                        .text_xs()
                        .text_color(theme::text_muted())
                        .child("60 FPS Metal 3D avatar driven live by your gaze, blinks, mouth lip-sync & head pose."),
                )
                .child(
                    segmented_track()
                        .child(segmented_item(
                            "av-off",
                            "Off",
                            cfg.avatar_mode == AvatarMode::Off,
                            cx.listener(|this, _, _, cx| {
                                this.config.avatar_mode = AvatarMode::Off;
                                this.mark_changed();
                                cx.notify();
                            }),
                        ))
                        .child(segmented_item(
                            "av-ani",
                            "Anime",
                            cfg.avatar_mode == AvatarMode::AnimeCel,
                            cx.listener(|this, _, _, cx| {
                                this.config.avatar_mode = AvatarMode::AnimeCel;
                                this.mark_changed();
                                cx.notify();
                            }),
                        ))
                        .child(segmented_item(
                            "av-3d",
                            "Sculpt",
                            cfg.avatar_mode == AvatarMode::StudioSculpt,
                            cx.listener(|this, _, _, cx| {
                                this.config.avatar_mode = AvatarMode::StudioSculpt;
                                this.mark_changed();
                                cx.notify();
                            }),
                        ))
                        .child(segmented_item(
                            "av-bot",
                            "Cyber",
                            cfg.avatar_mode == AvatarMode::CyberDroid,
                            cx.listener(|this, _, _, cx| {
                                this.config.avatar_mode = AvatarMode::CyberDroid;
                                this.mark_changed();
                                cx.notify();
                            }),
                        )),
                )
                .child(
                    div()
                        .id("import-vrm-btn")
                        .py(px(7.0))
                        .flex()
                        .justify_center()
                        .rounded_lg()
                        .text_xs()
                        .font_weight(FontWeight::MEDIUM)
                        .bg(if cfg.avatar_mode == AvatarMode::CustomVrm {
                            theme::accent()
                        } else {
                            theme::accent_soft()
                        })
                        .hover(|s| s.bg(theme::accent()))
                        .border_1()
                        .border_color(theme::border_active())
                        .text_color(rgb(0xffffff))
                        .cursor_pointer()
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.import_custom_vrm();
                            cx.notify();
                        }))
                        .child(format!("+ {}", vrm_label)),
                );
            card = card.child(body);
        }
        card
    }

    pub(crate) fn render_overlays_pip_card(&self, cx: &mut Context<Self>) -> Div {
        let cfg = &self.config;
        let open = self.open_section == OpenSection::OverlaysPip;
        let on = cfg.lower_third_enabled || cfg.pip_enabled || cfg.teleprompter_enabled;

        let summary = if !on {
            "Off".to_string()
        } else {
            let mut tags = Vec::new();
            if cfg.lower_third_enabled {
                tags.push("Lower-Third");
            }
            if cfg.pip_enabled {
                tags.push("Dual-Cam PiP");
            }
            if cfg.teleprompter_enabled {
                tags.push("Prompter");
            }
            tags.join(" · ")
        };

        let mut card = feature_card(open, on).child(feature_header(
            "hdr-overlays",
            "Overlays, PiP & Prompter",
            summary,
            open,
            on,
            cx.listener(|this, _, _, cx| {
                this.toggle_section(OpenSection::OverlaysPip);
                cx.notify();
            }),
            toggle_switch(
                "sw-overlays",
                on,
                cx.listener(|this, _, _, cx| {
                    if this.config.lower_third_enabled
                        || this.config.pip_enabled
                        || this.config.teleprompter_enabled
                    {
                        this.config.lower_third_enabled = false;
                        this.config.pip_enabled = false;
                        this.config.teleprompter_enabled = false;
                    } else {
                        this.config.lower_third_enabled = true;
                        this.sync_lower_third_texture();
                    }
                    this.mark_changed();
                    cx.notify();
                }),
            ),
        ));

        if open {
            let mut body = feature_body()
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .text_xs()
                        .child(
                            div()
                                .text_color(theme::text_secondary())
                                .child("Broadcast Lower-Third"),
                        )
                        .child(toggle_switch(
                            "sw-lt",
                            cfg.lower_third_enabled,
                            cx.listener(|this, _, _, cx| {
                                this.config.lower_third_enabled = !this.config.lower_third_enabled;
                                this.sync_lower_third_texture();
                                this.mark_changed();
                                cx.notify();
                            }),
                        )),
                );

            if cfg.lower_third_enabled {
                body = body.child(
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

            body = body.child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .pt_1()
                    .text_xs()
                    .child(
                        div()
                            .text_color(theme::text_secondary())
                            .child(format!(
                                "Dual-Cam PiP ({} cams)",
                                self.devices.len()
                            )),
                    )
                    .child(toggle_switch(
                        "sw-pip",
                        cfg.pip_enabled,
                        cx.listener(|this, _, _, cx| {
                            this.config.pip_enabled = !this.config.pip_enabled;
                            this.mark_changed();
                            cx.notify();
                        }),
                    )),
            );

            if cfg.pip_enabled {
                body = body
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
                        "PiP Window Size",
                        format!("{:.0}%", cfg.pip_scale * 100.0),
                        cfg.pip_scale,
                        0.18,
                        0.38,
                        false,
                        |v| {
                            Box::new(cx.listener(move |this, _, _, cx| {
                                this.config.pip_scale = v;
                                this.mark_changed();
                                cx.notify();
                            }))
                        },
                    ));
            }

            body = body.child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .pt_1()
                    .text_xs()
                    .child(
                        div()
                            .text_color(theme::text_secondary())
                            .child("Webcam Teleprompter HUD"),
                    )
                    .child(toggle_switch(
                        "sw-prompter",
                        cfg.teleprompter_enabled,
                        cx.listener(|this, _, _, cx| {
                            this.config.teleprompter_enabled = !this.config.teleprompter_enabled;
                            cx.notify();
                        }),
                    )),
            );

            if cfg.teleprompter_enabled {
                body = body
                    .child(studio_slider(
                        "sl-tp-spd",
                        "Scroll Speed",
                        format!("{:.0}%", cfg.teleprompter_speed * 100.0),
                        cfg.teleprompter_speed,
                        0.10,
                        1.0,
                        false,
                        |v| {
                            Box::new(cx.listener(move |this, _, _, cx| {
                                this.config.teleprompter_speed = v;
                                cx.notify();
                            }))
                        },
                    ))
                    .child(studio_slider(
                        "sl-tp-font",
                        "Script Size",
                        format!("{:.0}pt", cfg.teleprompter_font_size),
                        cfg.teleprompter_font_size,
                        14.0,
                        28.0,
                        false,
                        |v| {
                            Box::new(cx.listener(move |this, _, _, cx| {
                                this.config.teleprompter_font_size = v;
                                cx.notify();
                            }))
                        },
                    ));
            }

            card = card.child(body);
        }
        card
    }
}
