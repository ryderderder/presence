use crate::icons::icon;
use gpui::prelude::FluentBuilder;
use gpui::*;
use std::cell::RefCell;
use std::rc::Rc;

thread_local! {
    static ACTIVE_DRAG_SLIDER: RefCell<Option<&'static str>> = const { RefCell::new(None) };
}

/// Presence Studio design tokens — neutral warm-carbon obsidian palette inspired by
/// Apple Pro Apps (Photomator, Final Cut), Linear, and Leica hardware UI.
/// Zero generic purple-on-navy clutter: true neutral graphite + translucent macOS vibrancy,
/// crisp alabaster active surfaces, 1px specular hairlines, and surgical semantic accents.
pub mod theme {
    use gpui::{rgb, rgba, Rgba};

    /// Deep matte obsidian behind the camera canvas (lets subtle macOS vibrancy breathe).
    pub fn bg_stage() -> Rgba {
        rgba(0x09090bf2)
    }
    /// Translucent neutral graphite for titlebar & right inspector over macOS Blurred vibrancy.
    pub fn bg_chrome() -> Rgba {
        rgba(0x131316d6)
    }
    /// Frosted floating Cinema Action Dock material.
    pub fn bg_floating() -> Rgba {
        rgba(0x16161aeb)
    }
    /// Opaque elevated studio popover surface (zero bleed-through over inspector text).
    pub fn bg_popover() -> Rgba {
        rgb(0x1c1c21)
    }
    /// Machined-graphite active segment / tile surface (macOS Pro Apps / Linear style).
    pub fn bg_elevated_active() -> Rgba {
        rgb(0x2c2c34)
    }
    /// Recessed control well (segmented control track, input wells).
    pub fn bg_well() -> Rgba {
        rgba(0x00000042)
    }
    /// Subtle surface tint for interactive rows / icon tiles.
    pub fn bg_surface() -> Rgba {
        rgba(0xffffff08)
    }
    pub fn bg_surface_hover() -> Rgba {
        rgba(0xffffff11)
    }
    pub fn bg_surface_active() -> Rgba {
        rgba(0xffffff1a)
    }

    /// Ultra-crisp 1px specular hairlines.
    pub fn hairline() -> Rgba {
        rgba(0xffffff12)
    }
    pub fn hairline_strong() -> Rgba {
        rgba(0xffffff24)
    }

    /// Signature crisp alabaster white for active pills, slider fills & primary actions.
    pub fn primary_fill() -> Rgba {
        rgb(0xf4f4f6)
    }
    pub fn primary_hover() -> Rgba {
        rgb(0xffffff)
    }
    pub fn primary_ink() -> Rgba {
        rgb(0x09090b)
    }

    /// Surgical Apple Pro Sapphire accent — reserved strictly for active toggle switches & focus rings.
    pub fn accent() -> Rgba {
        rgb(0x2f7cf6)
    }

    /// Quiet semantic indicators (live health dot, warnings, live recording).
    pub fn live_green() -> Rgba {
        rgb(0x34d399)
    }
    pub fn amber() -> Rgba {
        rgb(0xf59e0b)
    }
    pub fn crimson() -> Rgba {
        rgb(0xef4444)
    }
    pub fn crimson_soft() -> Rgba {
        rgba(0xef444424)
    }
    pub fn danger_bg() -> Rgba {
        rgba(0xef44441f)
    }
    pub fn danger_text() -> Rgba {
        rgb(0xf87171)
    }

    /// High-contrast, eye-friendly neutral typography hierarchy.
    pub fn text_primary() -> Rgba {
        rgb(0xf4f4f5)
    }
    pub fn text_secondary() -> Rgba {
        rgb(0xa1a1aa)
    }
    pub fn text_muted() -> Rgba {
        rgb(0x63636e)
    }
}

/// Hairline horizontal divider separating calm, open inspector sections (no heavy boxed cards).
pub fn hairline_divider() -> Div {
    div().w_full().h(px(1.0)).bg(theme::hairline()).my(px(4.0))
}

/// Refined Apple macOS Sequoia pill toggle switch (`32 × 18` px).
pub fn toggle_switch(
    id: impl Into<ElementId>,
    on: bool,
    on_click: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
) -> Stateful<Div> {
    div()
        .id(id)
        .w(px(32.0))
        .h(px(18.0))
        .p(px(2.0))
        .rounded_full()
        .flex()
        .items_center()
        .flex_shrink_0()
        .cursor_pointer()
        .when(on, |d| d.justify_end().bg(theme::accent()))
        .when(!on, |d| {
            d.justify_start()
                .bg(rgba(0xffffff20))
                .hover(|s| s.bg(rgba(0xffffff2c)))
        })
        .on_click(on_click)
        .child(
            div()
                .w(px(14.0))
                .h(px(14.0))
                .rounded_full()
                .bg(if on {
                    rgb(0xffffff)
                } else {
                    rgb(0xd4d4d8)
                }),
        )
}

/// Open, flat inspector section header with optional right-aligned toggle or status caption.
pub fn section_header(
    title: &'static str,
    subtitle: Option<String>,
    right_control: impl IntoElement,
) -> Div {
    div()
        .flex()
        .items_center()
        .justify_between()
        .gap_2()
        .child(
            div()
                .flex()
                .flex_col()
                .gap(px(1.0))
                .child(
                    div()
                        .text_size(px(12.5))
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(theme::text_primary())
                        .child(title),
                )
                .when_some(subtitle, |d, sub| {
                    d.child(
                        div()
                            .text_size(px(11.0))
                            .text_color(theme::text_muted())
                            .child(sub),
                    )
                }),
        )
        .child(right_control)
}

/// Quiet micro-label above a control group (e.g. "Key Direction", "Color Mood").
pub fn group_label(text: &'static str) -> Div {
    div()
        .text_size(px(11.0))
        .font_weight(FontWeight::MEDIUM)
        .text_color(theme::text_secondary())
        .child(text)
}

/// Clean flat boolean setting row inside an inspector section.
pub fn toggle_row(
    id: impl Into<ElementId>,
    label: impl Into<SharedString>,
    on: bool,
    on_click: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
) -> Div {
    div()
        .flex()
        .items_center()
        .justify_between()
        .py(px(2.0))
        .child(
            div()
                .text_size(px(12.0))
                .text_color(theme::text_secondary())
                .child(label.into()),
        )
        .child(toggle_switch(id, on, on_click))
}

/// Recessed segmented control well with hairline edge.
pub fn segmented_track() -> Div {
    div()
        .flex()
        .w_full()
        .p(px(2.5))
        .gap(px(2.0))
        .rounded(px(8.0))
        .bg(theme::bg_well())
        .border_1()
        .border_color(theme::hairline())
}

/// Single option inside a segmented control — machined-graphite active pill (macOS Sequoia / Linear style).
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
        .rounded(px(6.0))
        .cursor_pointer()
        .border_1()
        .border_color(if active {
            rgba(0xffffff1e)
        } else {
            rgba(0x00000000)
        })
        .text_size(px(11.5))
        .font_weight(if active {
            FontWeight::SEMIBOLD
        } else {
            FontWeight::MEDIUM
        })
        .bg(if active {
            theme::bg_elevated_active()
        } else {
            rgba(0x00000000)
        })
        .hover(move |s| {
            if active {
                s
            } else {
                s.bg(theme::bg_surface_hover()).text_color(theme::text_primary())
            }
        })
        .text_color(if active {
            rgb(0xfafafc)
        } else {
            theme::text_secondary()
        })
        .on_click(on_click)
        .child(label)
}

/// Tactile continuous click-AND-drag studio fader rendered on GPUI canvas (120 Hz smooth scrubbing).
/// Supports unipolar (`0..1`) and bipolar (`-1..+1` with center tick) ranges.
pub fn studio_slider(
    id: &'static str,
    label: &'static str,
    value_text: String,
    value: f32,
    min: f32,
    max: f32,
    bipolar: bool,
    on_change: impl Fn(f32, &mut Window, &mut App) + 'static,
) -> Div {
    let norm = ((value - min) / (max - min).max(1e-5)).clamp(0.0, 1.0);
    let cb: Rc<dyn Fn(f32, &mut Window, &mut App)> = Rc::new(on_change);

    let track_canvas = canvas(
        move |bounds, window, _cx| window.insert_hitbox(bounds, HitboxBehavior::Normal),
        move |bounds, hitbox, window, cx| {
            let is_dragging = ACTIVE_DRAG_SLIDER.with(|c| *c.borrow() == Some(id));
            let is_hovered = hitbox.is_hovered(window) || is_dragging;

            let pad_x = px(6.0);
            let track_left = bounds.origin.x + pad_x;
            let track_w = (bounds.size.width - pad_x * 2.0).max(px(8.0));
            let mid_y = bounds.origin.y + bounds.size.height * 0.5;
            let track_h = px(3.0);

            // 1. Base track (slim matte hairline rail)
            let track_bounds = Bounds::new(
                point(track_left, mid_y - track_h * 0.5),
                size(track_w, track_h),
            );
            let mut base_quad = fill(track_bounds, rgba(0xffffff1a));
            base_quad.corner_radii = Corners::all(px(2.0));
            window.paint_quad(base_quad);

            // 2. Center origin notch for bipolar sliders
            if bipolar {
                let cx_tick = track_left + track_w * 0.5;
                let tick_bounds = Bounds::new(
                    point(cx_tick - px(0.5), mid_y - px(4.0)),
                    size(px(1.0), px(8.0)),
                );
                let mut tick_quad = fill(tick_bounds, rgba(0xffffff33));
                tick_quad.corner_radii = Corners::all(px(1.0));
                window.paint_quad(tick_quad);
            }

            // 3. Active fill segment (crisp platinum white — never loud neon purple)
            let thumb_x = track_left + track_w * norm;
            let (fill_x0, fill_x1) = if bipolar {
                let mid_x = track_left + track_w * 0.5;
                if thumb_x >= mid_x {
                    (mid_x, thumb_x)
                } else {
                    (thumb_x, mid_x)
                }
            } else {
                (track_left, thumb_x)
            };
            if fill_x1 > fill_x0 {
                let fill_bounds = Bounds::new(
                    point(fill_x0, mid_y - track_h * 0.5),
                    size(fill_x1 - fill_x0, track_h),
                );
                let fill_col = if is_hovered {
                    rgb(0xffffff)
                } else {
                    rgb(0xd4d4d8)
                };
                let mut f_quad = fill(fill_bounds, fill_col);
                f_quad.corner_radii = Corners::all(px(2.0));
                window.paint_quad(f_quad);
            }

            // 4. Tactile hover halo + pure white precision knob with subtle dark rim
            if is_hovered {
                let halo_r = px(9.0);
                let halo_bounds = Bounds::new(
                    point(thumb_x - halo_r, mid_y - halo_r),
                    size(halo_r * 2.0, halo_r * 2.0),
                );
                let mut halo_quad = fill(halo_bounds, rgba(0xffffff16));
                halo_quad.corner_radii = Corners::all(halo_r);
                window.paint_quad(halo_quad);
            }

            let knob_r = if is_dragging { px(6.5) } else { px(5.5) };
            let knob_bounds = Bounds::new(
                point(thumb_x - knob_r, mid_y - knob_r),
                size(knob_r * 2.0, knob_r * 2.0),
            );
            let mut knob = fill(knob_bounds, rgb(0xffffff));
            knob.corner_radii = Corners::all(knob_r);
            knob.border_widths = Edges::all(px(1.0));
            knob.border_color = rgba(0x00000058).into();
            window.paint_quad(knob);

            // 5. Continuous mouse-down + window-wide mouse-move drag + mouse-up handlers
            let compute_val = move |mouse_x: Pixels| -> f32 {
                let t = ((mouse_x - track_left) / track_w).clamp(0.0, 1.0);
                min + t * (max - min)
            };

            let cb_down = Rc::clone(&cb);
            let hb_down = hitbox.clone();
            window.on_mouse_event(move |ev: &MouseDownEvent, phase, win, app| {
                if phase == DispatchPhase::Bubble
                    && ev.button == MouseButton::Left
                    && hb_down.is_hovered(win)
                {
                    ACTIVE_DRAG_SLIDER.with(|c| *c.borrow_mut() = Some(id));
                    let new_val = if ev.click_count >= 2 && bipolar {
                        0.0_f32.clamp(min, max)
                    } else {
                        compute_val(ev.position.x)
                    };
                    cb_down(new_val, win, app);
                }
            });

            let cb_move = Rc::clone(&cb);
            window.on_mouse_event(move |ev: &MouseMoveEvent, phase, win, app| {
                if phase == DispatchPhase::Bubble
                    && ACTIVE_DRAG_SLIDER.with(|c| *c.borrow() == Some(id))
                {
                    if ev.pressed_button == Some(MouseButton::Left) {
                        cb_move(compute_val(ev.position.x), win, app);
                    } else {
                        ACTIVE_DRAG_SLIDER.with(|c| *c.borrow_mut() = None);
                    }
                }
            });

            window.on_mouse_event(move |ev: &MouseUpEvent, phase, _win, _app| {
                if phase == DispatchPhase::Bubble
                    && ev.button == MouseButton::Left
                    && ACTIVE_DRAG_SLIDER.with(|c| *c.borrow() == Some(id))
                {
                    ACTIVE_DRAG_SLIDER.with(|c| *c.borrow_mut() = None);
                }
            });

            let _ = cx;
        },
    )
    .w_full()
    .h(px(20.0))
    .cursor_pointer();

    div()
        .flex()
        .flex_col()
        .gap(px(2.0))
        .child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .child(
                    div()
                        .text_size(px(11.5))
                        .text_color(theme::text_secondary())
                        .child(label),
                )
                .child(
                    div()
                        .text_size(px(11.0))
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(theme::text_primary())
                        .child(value_text),
                ),
        )
        .child(track_canvas)
}

/// Top 5-tab Inspector icon button (clean icon + micro-label + tiny active effect dot).
pub fn inspector_tab(
    id: &'static str,
    icon_name: &'static str,
    label: &'static str,
    active: bool,
    has_active_effect: bool,
    on_click: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
) -> Stateful<Div> {
    div()
        .id(id)
        .relative()
        .flex_1()
        .py(px(7.0))
        .px(px(2.0))
        .rounded(px(8.0))
        .flex()
        .flex_col()
        .items_center()
        .justify_center()
        .gap(px(3.0))
        .cursor_pointer()
        .bg(if active {
            theme::bg_surface_active()
        } else {
            rgba(0x00000000)
        })
        .hover(move |s| {
            if active {
                s
            } else {
                s.bg(theme::bg_surface())
            }
        })
        .on_click(on_click)
        .child(
            icon(icon_name, 15.0).text_color(if active {
                theme::text_primary()
            } else {
                theme::text_secondary()
            }),
        )
        .child(
            div()
                .text_size(px(10.0))
                .font_weight(if active {
                    FontWeight::SEMIBOLD
                } else {
                    FontWeight::MEDIUM
                })
                .text_color(if active {
                    theme::text_primary()
                } else {
                    theme::text_muted()
                })
                .child(label),
        )
        .when(has_active_effect, |d| {
            d.child(
                div()
                    .absolute()
                    .top(px(6.0))
                    .right(px(7.0))
                    .w(px(3.5))
                    .h(px(3.5))
                    .rounded_full()
                    .bg(theme::accent()),
            )
        })
}

/// Tactile circular swatch button (Hair Color, Wardrobe, Backdrop tones) with crisp selection ring.
pub fn color_swatch(
    id: impl Into<ElementId>,
    swatch_color: Rgba,
    label: &'static str,
    is_clear: bool,
    active: bool,
    on_click: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
) -> Stateful<Div> {
    div()
        .id(id)
        .flex()
        .flex_col()
        .items_center()
        .gap(px(4.0))
        .cursor_pointer()
        .on_click(on_click)
        .child(
            div()
                .w(px(28.0))
                .h(px(28.0))
                .p(px(2.0))
                .rounded_full()
                .flex()
                .items_center()
                .justify_center()
                .border_1()
                .border_color(if active {
                    theme::primary_fill()
                } else {
                    rgba(0x00000000)
                })
                .child(
                    div()
                        .size_full()
                        .rounded_full()
                        .bg(swatch_color)
                        .border_1()
                        .border_color(rgba(0xffffff38))
                        .flex()
                        .items_center()
                        .justify_center()
                        .when(is_clear, |d| {
                            d.child(icon("x", 10.0).text_color(theme::text_secondary()))
                        }),
                ),
        )
        .child(
            div()
                .text_size(px(10.0))
                .font_weight(if active {
                    FontWeight::MEDIUM
                } else {
                    FontWeight::NORMAL
                })
                .text_color(if active {
                    theme::text_primary()
                } else {
                    theme::text_muted()
                })
                .child(label),
        )
}

/// Sleek 2-column machined-graphite icon tile for Creative Filters & 3D Avatars.
pub fn option_tile(
    id: impl Into<ElementId>,
    icon_name: &'static str,
    label: &'static str,
    active: bool,
    on_click: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
) -> Stateful<Div> {
    div()
        .id(id)
        .flex_1()
        .px(px(10.0))
        .py(px(9.0))
        .rounded(px(9.0))
        .flex()
        .items_center()
        .gap(px(8.0))
        .cursor_pointer()
        .border_1()
        .bg(if active {
            theme::bg_elevated_active()
        } else {
            theme::bg_surface()
        })
        .border_color(if active {
            rgba(0xffffff44)
        } else {
            theme::hairline()
        })
        .hover(move |s| {
            if active {
                s
            } else {
                s.bg(theme::bg_surface_hover())
                    .border_color(theme::hairline_strong())
            }
        })
        .on_click(on_click)
        .child(
            icon(icon_name, 14.0).text_color(if active {
                rgb(0xfafafc)
            } else {
                theme::text_secondary()
            }),
        )
        .child(
            div()
                .text_size(px(11.5))
                .font_weight(if active {
                    FontWeight::SEMIBOLD
                } else {
                    FontWeight::MEDIUM
                })
                .text_color(if active {
                    rgb(0xfafafc)
                } else {
                    theme::text_secondary()
                })
                .child(label),
        )
}

/// Subtle secondary action button (Import Media, Calibrate, Load LUT, etc.).
pub fn subtle_button(
    id: impl Into<ElementId>,
    icon_name: Option<&'static str>,
    label: impl Into<SharedString>,
    active: bool,
    on_click: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
) -> Stateful<Div> {
    div()
        .id(id)
        .px(px(10.0))
        .py(px(6.5))
        .rounded(px(8.0))
        .flex()
        .items_center()
        .justify_center()
        .gap(px(6.0))
        .cursor_pointer()
        .border_1()
        .bg(if active {
            theme::primary_fill()
        } else {
            theme::bg_surface()
        })
        .border_color(if active {
            theme::primary_fill()
        } else {
            theme::hairline()
        })
        .hover(move |s| {
            if active {
                s.bg(theme::primary_hover())
            } else {
                s.bg(theme::bg_surface_hover())
                    .border_color(theme::hairline_strong())
            }
        })
        .on_click(on_click)
        .when_some(icon_name, |d, ic| {
            d.child(
                icon(ic, 13.0).text_color(if active {
                    theme::primary_ink()
                } else {
                    theme::text_secondary()
                }),
            )
        })
        .child(
            div()
                .text_size(px(11.5))
                .font_weight(FontWeight::MEDIUM)
                .text_color(if active {
                    theme::primary_ink()
                } else {
                    theme::text_primary()
                })
                .child(label.into()),
        )
}

/// Refined frosted pill action inside the floating Cinema Dock below the viewfinder.
pub fn dock_action(
    id: &'static str,
    icon_name: &'static str,
    label: impl Into<SharedString>,
    active: bool,
    amber: bool,
    on_click: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
) -> Stateful<Div> {
    let bg = if active && amber {
        theme::amber()
    } else if active {
        theme::primary_fill()
    } else {
        rgba(0x00000000)
    };
    let fg = if active {
        theme::primary_ink()
    } else {
        theme::text_secondary()
    };

    div()
        .id(id)
        .px(px(10.0))
        .py(px(6.0))
        .rounded_full()
        .flex()
        .items_center()
        .gap(px(6.0))
        .cursor_pointer()
        .bg(bg)
        .hover(move |s| {
            if active {
                s
            } else {
                s.bg(theme::bg_surface_hover())
                    .text_color(theme::text_primary())
            }
        })
        .text_color(fg)
        .on_click(on_click)
        .child(icon(icon_name, 13.5).text_color(fg))
        .child(
            div()
                .text_size(px(11.5))
                .font_weight(FontWeight::MEDIUM)
                .child(label.into()),
        )
}

/// Quiet icon-only button for the unified macOS titlebar.
pub fn toolbar_icon_btn(
    id: &'static str,
    icon_name: &'static str,
    active: bool,
    on_click: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
) -> Stateful<Div> {
    div()
        .id(id)
        .w(px(28.0))
        .h(px(28.0))
        .rounded(px(7.0))
        .flex()
        .items_center()
        .justify_center()
        .cursor_pointer()
        .bg(if active {
            theme::bg_surface_active()
        } else {
            rgba(0x00000000)
        })
        .hover(|s| s.bg(theme::bg_surface_hover()))
        .on_click(on_click)
        .child(
            icon(icon_name, 14.5).text_color(if active {
                theme::text_primary()
            } else {
                theme::text_secondary()
            }),
        )
}
