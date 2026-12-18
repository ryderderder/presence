use std::path::Path;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum LutError {
    #[error("failed to read .cube LUT file: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid .cube LUT: {0}")]
    Invalid(String),
}

/// Parsed Adobe/DaVinci Resolve `.cube` 3D LUT ready for Metal `texture3d<float>` upload.
#[derive(Debug, Clone)]
pub struct CubeLut3D {
    pub title: String,
    pub size: u32,
    /// Tightly packed RGBA32F values in Metal 3D order (R fastest, then G, then B).
    pub rgba_data: Vec<f32>,
}

impl CubeLut3D {
    pub fn load_from_file(path: &Path) -> Result<Self, LutError> {
        let content = std::fs::read_to_string(path)?;
        Self::parse(&content)
    }

    pub fn parse(content: &str) -> Result<Self, LutError> {
        let mut title = String::from("Custom LUT");
        let mut size: Option<u32> = None;
        let mut domain_min = [0.0f32; 3];
        let mut domain_max = [1.0f32; 3];
        let mut entries: Vec<f32> = Vec::new();

        for raw_line in content.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if let Some(rest) = line.strip_prefix("TITLE") {
                title = rest.trim().trim_matches('"').to_string();
                continue;
            }
            if let Some(rest) = line.strip_prefix("LUT_3D_SIZE") {
                let n: u32 = rest
                    .trim()
                    .parse()
                    .map_err(|_| LutError::Invalid("bad LUT_3D_SIZE".into()))?;
                if !(2..=65).contains(&n) {
                    return Err(LutError::Invalid(format!(
                        "unsupported LUT_3D_SIZE {n} (expected 2..65)"
                    )));
                }
                size = Some(n);
                entries.reserve((n * n * n * 4) as usize);
                continue;
            }
            if let Some(rest) = line.strip_prefix("DOMAIN_MIN") {
                let vals: Vec<f32> = rest
                    .split_whitespace()
                    .filter_map(|s| s.parse().ok())
                    .collect();
                if vals.len() == 3 {
                    domain_min = [vals[0], vals[1], vals[2]];
                }
                continue;
            }
            if let Some(rest) = line.strip_prefix("DOMAIN_MAX") {
                let vals: Vec<f32> = rest
                    .split_whitespace()
                    .filter_map(|s| s.parse().ok())
                    .collect();
                if vals.len() == 3 {
                    domain_max = [vals[0], vals[1], vals[2]];
                }
                continue;
            }
            if line.starts_with("LUT_1D_SIZE") {
                return Err(LutError::Invalid("only 3D .cube LUTs are supported".into()));
            }

            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() == 3
                && let (Ok(r), Ok(g), Ok(b)) = (
                    parts[0].parse::<f32>(),
                    parts[1].parse::<f32>(),
                    parts[2].parse::<f32>(),
                )
            {
                let nr = ((r - domain_min[0]) / (domain_max[0] - domain_min[0]).max(1e-5))
                    .clamp(0.0, 1.0);
                let ng = ((g - domain_min[1]) / (domain_max[1] - domain_min[1]).max(1e-5))
                    .clamp(0.0, 1.0);
                let nb = ((b - domain_min[2]) / (domain_max[2] - domain_min[2]).max(1e-5))
                    .clamp(0.0, 1.0);
                entries.push(nr);
                entries.push(ng);
                entries.push(nb);
                entries.push(1.0);
            }
        }

        let size = size.ok_or_else(|| LutError::Invalid("missing LUT_3D_SIZE".into()))?;
        let expected = (size * size * size * 4) as usize;
        if entries.len() != expected {
            return Err(LutError::Invalid(format!(
                "expected {} RGB triplets for {}^3 LUT, got {}",
                size * size * size,
                size,
                entries.len() / 4
            )));
        }

        Ok(Self {
            title,
            size,
            rgba_data: entries,
        })
    }
}
