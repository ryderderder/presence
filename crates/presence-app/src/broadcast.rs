use gpui::*;
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// Shared handle connecting the main Presence Studio window with the optional
/// Clean Broadcast Output window (zero UI chrome, pure 16:9 studio feed for OBS / Discord / Zoom).
#[derive(Clone, Default)]
pub struct BroadcastFeedHandle {
    pub latest_image: Arc<Mutex<Option<Arc<RenderImage>>>>,
}

impl BroadcastFeedHandle {
    pub fn publish(&self, image: Arc<RenderImage>) {
        if let Ok(mut g) = self.latest_image.lock() {
            *g = Some(image);
        }
    }
}

pub struct BroadcastFeedWindow {
    feed: BroadcastFeedHandle,
    current_image: Option<Arc<RenderImage>>,
}

impl BroadcastFeedWindow {
    pub fn new(feed: BroadcastFeedHandle, cx: &mut Context<Self>) -> Self {
        cx.spawn(async |this, cx| {
            loop {
                cx.background_executor()
                    .timer(Duration::from_millis(16))
                    .await;
                let alive = this.update(cx, |_, cx| cx.notify()).is_ok();
                if !alive {
                    break;
                }
            }
        })
        .detach();

        Self {
            feed,
            current_image: None,
        }
    }
}

impl Render for BroadcastFeedWindow {
    fn render(&mut self, window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        if let Ok(g) = self.feed.latest_image.lock()
            && let Some(next) = g.clone()
        {
            let is_new = self
                .current_image
                .as_ref()
                .is_none_or(|cur| !Arc::ptr_eq(cur, &next));
            if is_new
                && let Some(old) = self.current_image.replace(next)
            {
                let _ = window.drop_image(old);
            }
        }

        if let Some(image) = self.current_image.clone() {
            div()
                .size_full()
                .bg(rgb(0x000000))
                .flex()
                .items_center()
                .justify_center()
                .child(img(image).size_full().object_fit(ObjectFit::Contain))
        } else {
            div()
                .size_full()
                .bg(rgb(0x07080c))
                .flex()
                .items_center()
                .justify_center()
                .text_sm()
                .text_color(rgb(0x8a92a8))
                .child("Presence Clean Broadcast Output — waiting for video…")
        }
    }
}
