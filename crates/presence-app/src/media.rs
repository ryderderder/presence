use image::codecs::gif::GifDecoder;
use image::{AnimationDecoder, DynamicImage, GenericImageView};
use presence_capture::LoopingVideoDecoder;
use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// Supported replacement media categories.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MediaKind {
    Image,
    AnimatedGif,
    Video,
}

impl MediaKind {
    pub fn from_path(path: &Path) -> Option<Self> {
        let ext = path.extension()?.to_str()?.to_ascii_lowercase();
        match ext.as_str() {
            "png" | "jpg" | "jpeg" | "webp" => Some(MediaKind::Image),
            "gif" => Some(MediaKind::AnimatedGif),
            "mp4" | "mov" | "m4v" => Some(MediaKind::Video),
            _ => None,
        }
    }

    pub fn badge(&self) -> &'static str {
        match self {
            MediaKind::Image => "IMG",
            MediaKind::AnimatedGif => "GIF",
            MediaKind::Video => "VID",
        }
    }
}

#[derive(Debug, Clone)]
pub struct BackgroundAsset {
    pub name: String,
    pub path: PathBuf,
    pub kind: MediaKind,
}

/// Active decoded background source feeding the Metal GPU replacement texture.
pub enum ActiveBackgroundMedia {
    StaticUploaded,
    AnimatedGif {
        width: u32,
        height: u32,
        frames: Vec<(Vec<u8>, Duration)>,
        index: usize,
        last_step: Instant,
    },
    Video {
        decoder: LoopingVideoDecoder,
    },
}

pub struct BackgroundMediaManager {
    pub assets: Vec<BackgroundAsset>,
    pub active_path: Option<PathBuf>,
    active: Option<ActiveBackgroundMedia>,
}

impl Default for BackgroundMediaManager {
    fn default() -> Self {
        Self::new()
    }
}

impl BackgroundMediaManager {
    pub fn new() -> Self {
        let assets = discover_background_assets();
        Self {
            assets,
            active_path: None,
            active: None,
        }
    }

    pub fn refresh_assets(&mut self) {
        self.assets = discover_background_assets();
    }

    pub fn user_backgrounds_dir() -> PathBuf {
        let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
        PathBuf::from(home)
            .join("Library")
            .join("Application Support")
            .join("Presence")
            .join("Backgrounds")
    }

    /// Copies a user-selected media file into Presence's local Backgrounds folder and activates it.
    pub fn import_file(&mut self, source: &Path) -> Result<(PathBuf, Option<(u32, u32, Vec<u8>)>), String> {
        let _kind = MediaKind::from_path(source)
            .ok_or_else(|| "Unsupported file format (use PNG, JPG, WebP, GIF, MP4, or MOV)".to_string())?;
        let dest_dir = Self::user_backgrounds_dir();
        let _ = std::fs::create_dir_all(&dest_dir);

        let file_name = source
            .file_name()
            .ok_or_else(|| "Invalid file path".to_string())?;
        let dest_path = dest_dir.join(file_name);
        if source != dest_path {
            std::fs::copy(source, &dest_path)
                .map_err(|e| format!("Failed to import file: {e}"))?;
        }
        self.refresh_assets();
        let initial = self.load_media(&dest_path)?;
        Ok((dest_path, initial))
    }

    /// Loads an image (PNG/JPG/WebP), animated GIF, or looping video (MP4/MOV/M4V).
    /// Returns an optional initial `(width, height, bgra)` frame ready to upload to Metal immediately.
    pub fn load_media(&mut self, path: &Path) -> Result<Option<(u32, u32, Vec<u8>)>, String> {
        let kind = MediaKind::from_path(path)
            .ok_or_else(|| format!("Unsupported media extension: {}", path.display()))?;

        match kind {
            MediaKind::Image => {
                let img = image::open(path)
                    .map_err(|e| format!("Failed to decode image: {e}"))?;
                let (w, h, bgra) = dynamic_image_to_bgra(img, 3840);
                self.active_path = Some(path.to_path_buf());
                self.active = Some(ActiveBackgroundMedia::StaticUploaded);
                Ok(Some((w, h, bgra)))
            }
            MediaKind::AnimatedGif => {
                let file = File::open(path).map_err(|e| format!("Failed to open GIF: {e}"))?;
                let decoder = GifDecoder::new(BufReader::new(file))
                    .map_err(|e| format!("Failed to parse GIF: {e}"))?;
                let raw_frames = decoder
                    .into_frames()
                    .collect_frames()
                    .map_err(|e| format!("Failed to decode GIF frames: {e}"))?;
                if raw_frames.is_empty() {
                    return Err("GIF contains no frames".to_string());
                }

                let mut width = 0u32;
                let mut height = 0u32;
                let mut frames = Vec::with_capacity(raw_frames.len());

                for f in raw_frames {
                    let (num, den) = f.delay().numer_denom_ms();
                    let delay_ms = if den == 0 || num == 0 {
                        50
                    } else {
                        (num / den).clamp(20, 1000)
                    };
                    let rgba = f.into_buffer();
                    width = rgba.width();
                    height = rgba.height();
                    let mut bgra = rgba.into_raw();
                    for px in bgra.chunks_exact_mut(4) {
                        px.swap(0, 2);
                    }
                    frames.push((bgra, Duration::from_millis(delay_ms as u64)));
                }

                let first = frames[0].0.clone();
                self.active_path = Some(path.to_path_buf());
                self.active = Some(ActiveBackgroundMedia::AnimatedGif {
                    width,
                    height,
                    frames,
                    index: 0,
                    last_step: Instant::now(),
                });
                Ok(Some((width, height, first)))
            }
            MediaKind::Video => {
                let decoder = LoopingVideoDecoder::open(path)
                    .ok_or_else(|| format!("Failed to open video: {}", path.display()))?;
                self.active_path = Some(path.to_path_buf());
                self.active = Some(ActiveBackgroundMedia::Video { decoder });
                Ok(None)
            }
        }
    }

    /// Polls the next animated GIF or hardware-decoded looping video frame if due.
    pub fn poll_next_frame(&mut self) -> Option<(u32, u32, &[u8])> {
        match self.active.as_mut()? {
            ActiveBackgroundMedia::StaticUploaded => None,
            ActiveBackgroundMedia::AnimatedGif {
                width,
                height,
                frames,
                index,
                last_step,
            } => {
                if frames.len() <= 1 {
                    return None;
                }
                let delay = frames[*index].1;
                if last_step.elapsed() >= delay {
                    *index = (*index + 1) % frames.len();
                    *last_step = Instant::now();
                    Some((*width, *height, &frames[*index].0))
                } else {
                    None
                }
            }
            ActiveBackgroundMedia::Video { decoder } => decoder.poll_frame(),
        }
    }

    pub fn active_label(&self) -> String {
        let Some(p) = &self.active_path else {
            return "None".to_string();
        };
        format_asset_name(p)
    }
}

fn dynamic_image_to_bgra(img: DynamicImage, max_dim: u32) -> (u32, u32, Vec<u8>) {
    let (w, h) = img.dimensions();
    let resized = if w > max_dim || h > max_dim {
        img.resize(max_dim, max_dim, image::imageops::FilterType::Triangle)
    } else {
        img
    };
    let rgba = resized.to_rgba8();
    let (rw, rh) = rgba.dimensions();
    let mut bgra = rgba.into_raw();
    for px in bgra.chunks_exact_mut(4) {
        px.swap(0, 2);
    }
    (rw, rh, bgra)
}

fn format_asset_name(path: &Path) -> String {
    path.file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("Background")
        .replace(['_', '-'], " ")
}

fn discover_background_assets() -> Vec<BackgroundAsset> {
    let mut dirs = Vec::new();
    dirs.push(BackgroundMediaManager::user_backgrounds_dir());
    if let Ok(exe) = std::env::current_exe()
        && let Some(macos_dir) = exe.parent()
    {
        dirs.push(macos_dir.join("../Resources/backgrounds"));
    }
    dirs.push(PathBuf::from(
        "/Users/rywo/.gemini/antigravity/scratch/presence/assets/backgrounds",
    ));

    let mut seen = std::collections::HashSet::new();
    let mut assets = Vec::new();

    for dir in dirs {
        if let Ok(entries) = std::fs::read_dir(dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if let Some(kind) = MediaKind::from_path(&path) {
                    let key = path
                        .file_name()
                        .map(|n| n.to_string_lossy().to_ascii_lowercase())
                        .unwrap_or_default();
                    if seen.insert(key) {
                        assets.push(BackgroundAsset {
                            name: format_asset_name(&path),
                            path,
                            kind,
                        });
                    }
                }
            }
        }
    }
    assets.sort_by(|a, b| a.name.cmp(&b.name));
    assets
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_all_five_background_media_formats() {
        let dir = PathBuf::from("/Users/rywo/.gemini/antigravity/scratch/presence/assets/backgrounds");
        let mut mgr = BackgroundMediaManager::new();

        // 1. PNG
        let png = mgr
            .load_media(&dir.join("Warm_Architect_Studio.png"))
            .expect("PNG decode should succeed")
            .expect("PNG should return initial frame");
        assert_eq!((png.0, png.1), (1920, 1080));

        // 2. JPEG / JPG
        let jpg = mgr
            .load_media(&dir.join("Midnight_Creator_Studio.jpg"))
            .expect("JPG decode should succeed")
            .expect("JPG should return initial frame");
        assert_eq!((jpg.0, jpg.1), (1920, 1080));

        // 3. WebP
        let webp = mgr
            .load_media(&dir.join("Daylight_Minimal_Loft.webp"))
            .expect("WebP decode should succeed")
            .expect("WebP should return initial frame");
        assert_eq!((webp.0, webp.1), (1920, 1080));

        // 4. Animated GIF
        let gif = mgr
            .load_media(&dir.join("Ambient_Aurora_Loop.gif"))
            .expect("Animated GIF decode should succeed")
            .expect("GIF should return first frame");
        assert_eq!((gif.0, gif.1), (480, 270));
        match &mgr.active {
            Some(ActiveBackgroundMedia::AnimatedGif { frames, .. }) => {
                assert!(frames.len() >= 20, "GIF should have multiple animated frames, got {}", frames.len());
                println!("Decoded animated GIF: {} frames @ {}x{}", frames.len(), gif.0, gif.1);
            }
            _ => panic!("Expected AnimatedGif state"),
        }

        // 5. Looping H.264 MP4 Video (AVFoundation VideoToolbox)
        let vid = mgr
            .load_media(&dir.join("Studio_Bokeh_Loop.mp4"))
            .expect("MP4 video open should succeed");
        assert!(vid.is_none()); // video frames stream asynchronously from AVPlayerItemVideoOutput
        assert!(matches!(mgr.active, Some(ActiveBackgroundMedia::Video { .. })));
        println!("Opened looping MP4 video player cleanly");
    }
}
