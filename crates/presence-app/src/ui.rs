use gpui::prelude::FluentBuilder;
use gpui::*;

/// Presence flagship dark studio palette (inspired by Linear, Arc, and Discord Phoenix).
pub mod theme {
    use gpui::{rgb, rgba, Rgba};

    pub fn bg_window() -> Rgba {
        rgb(0x090a0e)
    }
    pub fn bg_chrome() -> Rgba {
        rgb(0x0f1117)
    }
    pub fn bg_card() -> Rgba {
        rgb(0x141720)
    }
    pub fn bg_card_open() -> Rgba {
        rgb(0x161a24)
    }
    pub fn bg_track() -> Rgba {
        rgb(0x1d212e)
    }
    pub fn bg_pill() -> Rgba {
        rgb(0x1a1e29)
    }
    pub fn bg_pill_hover() -> Rgba {
        rgb(0x242938)
    }
    pub fn border_subtle() -> Rgba {
        rgb(0x1e222e)
    }
    pub fn border_active() -> Rgba {
        rgb(0x323a5c)
    }
    pub fn accent() -> Rgba {
        rgb(0x5e6ad2)
    }
    pub fn accent_hover() -> Rgba {
        rgb(0x6e7ae2)
    }
    pub fn accent_soft() -> Rgba {
        rgb(0x272e52)
    }
    pub fn success() -> Rgba {
        rgb(0x2ebd78)
    }
    pub fn amber() -> Rgba {
        rgb(0xe8a230)
    }
    pub fn danger_bg() -> Rgba {
        rgb(0x3b1d23)
    }
    pub fn danger_text() -> Rgba {
        rgb(0xf28b97)
    }
    pub fn text_primary() -> Rgba {
        rgb(0xeef0f6)
    }
    pub fn text_secondary() -> Rgba {
        rgb(0x98a0b3)
    }
    pub fn text_muted() -> Rgba {
        rgb(0x61687a)
    }
    pub fn glass_dock() -> Rgba {
        rgba(0x10121ae6)
    }
    pub fn glass_badge() -> Rgba {
        rgba(0x0d0f16d4)
    }
}

/// Real macOS/Linear-style pill toggle switch with circular thumb.
pub fn toggle_switch(
    id: &'static str,
    on: bool,
    on_click: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
) -> Stateful<Div> {
    div()
        .id(id)
        .w(px(34.0))
        .h(px(19.0))
        .p(px(2.0))
        .rounded_full()
        .flex()
        .items_center()
        .when(on, |d| d.justify_end().bg(theme::accent()))
        .when(!on, |d| d.justify_start().bg(rgb(0x272c3b)))
        .cursor_pointer()
        .on_click(on_click)
        .child(
            div()
                .w(px(15.0))
                .h(px(15.0))
                .rounded_full()
                .bg(if on { rgb(0xffffff) } else { rgb(0xb8bfce) }),
        )
}

/// Clean studio section label (uppercase, crisp muted tracking).
pub fn section_label(text: &'static str) -> Div {
    div()
        .px_1()
        .text_xs()
        .font_weight(FontWeight::SEMIBOLD)
        .text_color(theme::text_muted())
        .child(text)
}

/// Recessed segmented control track container.
pub fn segmented_track() -> Div {
    div()
        .flex()
        .p(px(3.0))
        .gap(px(2.0))
        .rounded_lg()
        .bg(rgb(0x0e1016))
        .border_1()
        .border_color(theme::border_subtle())
        .text_xs()
}

/// Single option inside a segmented control.
pub fn segmented_item(
    id: impl Into<ElementId>,
    label: &'static str,
    active: bool,
    on_click: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
) -> Stateful<Div> {
    div()
        .id(id)
        .flex_1()
        .py(px(5.0))
        .px(px(6.0))
        .flex()
        .justify_center()
        .items_center()
        .rounded_md()
        .cursor_pointer()
        .font_weight(if active {
            FontWeight::SEMIBOLD
        } else {
            FontWeight::NORMAL
        })
        .bg(if active {
            theme::accent()
        } else {
            rgba(0x00000000)
        })
        .hover(|s| {
            if active {
                s.bg(theme::accent_hover())
            } else {
                s.bg(theme::bg_pill())
            }
        })
        .text_color(if active {
            rgb(0xffffff)
        } else {
            theme::text_secondary()
        })
        .on_click(on_click)
        .child(label)
}

/// Sleek interactive visual studio fader slider (21 precision clickable stops across the track).
/// Supports unipolar (`0..1`) and bipolar (`-1..+1` with center origin marker) ranges!
pub fn studio_slider<F>(
    id_prefix: &'static str,
    label: &'static str,
    value_text: String,
    value: f32,
    min: f32,
    max: f32,
    bipolar: bool,
    make_handler: F,
) -> Div
where
    F: Fn(f32) -> Box<dyn Fn(&ClickEvent, &mut Window, &mut App)>,
{
    const STEPS: usize = 21;
    let norm = ((value - min) / (max - min).max(1e-5)).clamp(0.0, 1.0);
    let active_step = (norm * (STEPS - 1) as f32).round() as usize;
    let mid_step = (STEPS - 1) / 2;

    let mut track = div()
        .flex()
        .items_center()
        .w_full()
        .h(px(20.0))
        .gap(px(0.0));

    for i in 0..STEPS {
        let t = i as f32 / (STEPS - 1) as f32;
        let step_val = min + t * (max - min);
        let is_filled = if bipolar {
            (i >= mid_step && i <= active_step) || (i <= mid_step && i >= active_step)
        } else {
            i <= active_step
        };
        let is_thumb = i == active_step;
        let is_center_tick = bipolar && i == mid_step;
        let handler = make_handler(step_val);

        let mut bar = div()
            .w_full()
            .h(px(4.0))
            .bg(if is_filled {
                theme::accent()
            } else {
                theme::bg_track()
            });
        if i == 0 {
            bar = bar.rounded_l_full();
        }
        if i == STEPS - 1 {
            bar = bar.rounded_r_full();
        }

        let mut cell = div()
            .id((id_prefix, i))
            .relative()
            .flex_1()
            .h_full()
            .flex()
            .items_center()
            .justify_center()
            .cursor_pointer()
            .on_click(move |ev, win, cx| handler(ev, win, cx))
            .child(bar);

        if is_center_tick && !is_thumb {
            cell = cell.child(
                div()
                    .absolute()
                    .w(px(2.0))
                    .h(px(8.0))
                    .rounded_full()
                    .bg(rgb(0x4b5368)),
            );
        }

        if is_thumb {
            cell = cell.child(
                div()
                    .absolute()
                    .w(px(11.0))
                    .h(px(11.0))
                    .rounded_full()
                    .bg(rgb(0xffffff))
                    .border_2()
                    .border_color(theme::accent()),
            );
        }

        track = track.child(cell);
    }

    div()
        .flex()
        .flex_col()
        .gap(px(2.0))
        .child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .text_xs()
                .child(div().text_color(theme::text_secondary()).child(label))
                .child(
                    div()
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(theme::text_primary())
                        .child(value_text),
                ),
        )
        .child(track)
}

/// Compact pill button for the floating Cinema Action Dock below the video stage.
pub fn dock_pill(
    id: &'static str,
    label: impl Into<SharedString>,
    active: bool,
    amber: bool,
    on_click: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
) -> Stateful<Div> {
    let bg = if active && amber {
        theme::amber()
    } else if active {
        theme::accent()
    } else {
        rgba(0x00000000)
    };
    let fg = if active && amber {
        rgb(0x090a0e)
    } else if active {
        rgb(0xffffff)
    } else {
        theme::text_secondary()
    };

    div()
        .id(id)
        .px_3()
        .py(px(6.0))
        .rounded_full()
        .text_xs()
        .font_weight(FontWeight::MEDIUM)
        .cursor_pointer()
        .bg(bg)
        .hover(move |s| {
            if active {
                s
            } else {
                s.bg(theme::bg_pill_hover()).text_color(theme::text_primary())
            }
        })
        .text_color(fg)
        .on_click(on_click)
        .child(label.into())
}

/// Clean accordion card container for each studio feature.
pub fn feature_card(is_open: bool, is_enabled: bool) -> Div {
    div()
        .flex()
        .flex_col()
        .rounded_xl()
        .bg(if is_open {
            theme::bg_card_open()
        } else {
            theme::bg_card()
        })
        .border_1()
        .border_color(if is_open {
            theme::border_active()
        } else if is_enabled {
            rgb(0x232839)
        } else {
            theme::border_subtle()
        })
}

/// Clean feature accordion header row with live status LED, title, collapsed summary, and toggle switch.
pub fn feature_header(
    header_id: &'static str,
    title: &'static str,
    summary: String,
    is_open: bool,
    is_enabled: bool,
    on_toggle_open: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
    right_control: impl IntoElement,
) -> Div {
    div()
        .flex()
        .items_center()
        .justify_between()
        .px_3()
        .py(px(10.0))
        .gap_2()
        .rounded_t_xl()
        .hover(|s| s.bg(rgba(0xffffff06)))
        .child(
            div()
                .id(header_id)
                .flex_1()
                .flex()
                .items_center()
                .gap(px(9.0))
                .cursor_pointer()
                .on_click(on_toggle_open)
                .child(
                    div()
                        .w(px(6.0))
                        .h(px(6.0))
                        .rounded_full()
                        .bg(if is_enabled {
                            theme::success()
                        } else {
                            rgb(0x363c4d)
                        }),
                )
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .child(
                            div()
                                .text_sm()
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(theme::text_primary())
                                .child(title),
                        )
                        .when(!is_open, |d| {
                            d.child(
                                div()
                                    .text_xs()
                                    .text_color(theme::text_muted())
                                    .child(summary),
                            )
                        }),
                ),
        )
        .child(
            div()
                .flex()
                .items_center()
                .gap_2()
                .child(right_control)
                .child(
                    div()
                        .text_xs()
                        .text_color(theme::text_muted())
                        .child(if is_open { "▾" } else { "▸" }),
                ),
        )
}

/// Subtle indented drawer body for expanded feature settings.
pub fn feature_body() -> Div {
    div()
        .flex()
        .flex_col()
        .px_3()
        .pb_3()
        .pt_2p5()
        .gap_2p5()
        .border_t_1()
        .border_color(theme::border_subtle())
}
