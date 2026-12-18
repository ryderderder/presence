use serde_json::Value;
use std::path::Path;

/// Single 3D mesh vertex uploaded directly into Presence's Metal 3D VTuber renderer.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct AvatarVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub color: [f32; 4],
}

/// Parsed & studio-normalized 3D avatar mesh extracted from a `.vrm` or `.glb` (glTF 2.0 binary) file.
#[derive(Debug, Clone)]
pub struct ParsedVrmAvatar {
    pub name: String,
    pub vertices: Vec<AvatarVertex>,
    pub indices: Vec<u32>,
}

const GLB_MAGIC: u32 = 0x46546C67; // "glTF"
const CHUNK_JSON: u32 = 0x4E4F534A; // "JSON"
const CHUNK_BIN: u32 = 0x004E4942; // "BIN\0"
const MAX_VERTS: usize = 65_000;

/// Loads a `.vrm` (VRM 0.x / 1.0) or `.glb` glTF 2.0 binary 3D avatar file directly with zero extra dependencies.
/// Extracts vertices, normals, material base colors (or sampled base texture color), centers & normalizes
/// the upper-body/head region so it drops seamlessly into Presence's 60 FPS Metal 3D VTuber stage!
pub fn load_vrm_or_glb(path: &Path) -> Result<ParsedVrmAvatar, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("Failed to read avatar file: {e}"))?;
    let fallback_name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("VRM Avatar")
        .to_string();
    parse_glb_bytes(&bytes, &fallback_name)
}

pub fn parse_glb_bytes(bytes: &[u8], fallback_name: &str) -> Result<ParsedVrmAvatar, String> {
    if bytes.len() < 20 {
        return Err("File is too small to be a valid VRM/GLB".into());
    }
    let magic = read_u32_le(bytes, 0);
    let version = read_u32_le(bytes, 4);
    if magic != GLB_MAGIC || version != 2 {
        return Err("Not a valid glTF 2.0 / VRM binary (.vrm / .glb)".into());
    }

    let mut offset = 12usize;
    let mut json_slice: Option<&[u8]> = None;
    let mut bin_slice: Option<&[u8]> = None;

    while offset + 8 <= bytes.len() {
        let chunk_len = read_u32_le(bytes, offset) as usize;
        let chunk_type = read_u32_le(bytes, offset + 4);
        offset += 8;
        if offset + chunk_len > bytes.len() {
            break;
        }
        let data = &bytes[offset..offset + chunk_len];
        if chunk_type == CHUNK_JSON {
            json_slice = Some(data);
        } else if chunk_type == CHUNK_BIN {
            bin_slice = Some(data);
        }
        offset += chunk_len;
    }

    let json_bytes = json_slice.ok_or_else(|| "Missing glTF JSON chunk".to_string())?;
    let bin = bin_slice.ok_or_else(|| "Missing glTF binary buffer chunk".to_string())?;
    let root: Value = serde_json::from_slice(json_bytes)
        .map_err(|e| format!("Invalid glTF JSON metadata: {e}"))?;

    let avatar_name = root
        .pointer("/extensions/VRM/meta/title")
        .or_else(|| root.pointer("/extensions/VRMC_vrm/meta/name"))
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(fallback_name)
        .to_string();

    let accessors = root
        .get("accessors")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "glTF missing accessors".to_string())?;
    let buffer_views = root
        .get("bufferViews")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "glTF missing bufferViews".to_string())?;
    let meshes = root
        .get("meshes")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "glTF contains no 3D meshes".to_string())?;
    let materials = root.get("materials").and_then(|v| v.as_array());

    // Pre-decode embedded base-color images for materials so textured VRM avatars keep rich colors!
    let decoded_images = decode_embedded_images(&root, buffer_views, bin);

    let mut vertices: Vec<AvatarVertex> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();

    for mesh in meshes {
        let Some(primitives) = mesh.get("primitives").and_then(|v| v.as_array()) else {
            continue;
        };
        for prim in primitives {
            if vertices.len() >= MAX_VERTS {
                break;
            }
            let Some(attrs) = prim.get("attributes") else {
                continue;
            };
            let Some(pos_acc) = attrs.get("POSITION").and_then(|v| v.as_u64()) else {
                continue;
            };
            let Some(positions) = read_vec3_accessor(accessors, buffer_views, bin, pos_acc as usize)
            else {
                continue;
            };
            if positions.is_empty() {
                continue;
            }

            let normals = attrs
                .get("NORMAL")
                .and_then(|v| v.as_u64())
                .and_then(|i| read_vec3_accessor(accessors, buffer_views, bin, i as usize));
            let uvs = attrs
                .get("TEXCOORD_0")
                .and_then(|v| v.as_u64())
                .and_then(|i| read_vec2_accessor(accessors, buffer_views, bin, i as usize));

            let mat_idx = prim.get("material").and_then(|v| v.as_u64()).map(|v| v as usize);
            let (base_col, tex_img) = resolve_material_color(&root, materials, mat_idx, &decoded_images);

            let base_vert = vertices.len() as u32;
            let take_n = positions.len().min(MAX_VERTS.saturating_sub(vertices.len()));

            for i in 0..take_n {
                let p = positions[i];
                let n = normals
                    .as_ref()
                    .and_then(|ns| ns.get(i).copied())
                    .unwrap_or([0.0, 0.0, 1.0]);
                let mut col = base_col;
                if let (Some(img), Some(uv_arr)) = (tex_img, uvs.as_ref())
                    && let Some(&uv) = uv_arr.get(i)
                {
                    let sampled = sample_rgba_image(img, uv[0], uv[1]);
                    col = [
                        (col[0] * sampled[0]).clamp(0.0, 1.0),
                        (col[1] * sampled[1]).clamp(0.0, 1.0),
                        (col[2] * sampled[2]).clamp(0.0, 1.0),
                        (col[3] * sampled[3]).clamp(0.0, 1.0),
                    ];
                }
                vertices.push(AvatarVertex {
                    pos: p,
                    normal: n,
                    color: col,
                });
            }

            if let Some(idx_acc) = prim.get("indices").and_then(|v| v.as_u64())
                && let Some(prim_indices) =
                    read_index_accessor(accessors, buffer_views, bin, idx_acc as usize)
            {
                for tri in prim_indices.chunks_exact(3) {
                    if (tri[0] as usize) < take_n
                        && (tri[1] as usize) < take_n
                        && (tri[2] as usize) < take_n
                    {
                        indices.push(base_vert + tri[0]);
                        indices.push(base_vert + tri[1]);
                        indices.push(base_vert + tri[2]);
                    }
                }
            } else {
                for i in (0..take_n.saturating_sub(2)).step_by(3) {
                    indices.push(base_vert + i as u32);
                    indices.push(base_vert + i as u32 + 1);
                    indices.push(base_vert + i as u32 + 2);
                }
            }
        }
    }

    if vertices.is_empty() || indices.is_empty() {
        return Err("No renderable 3D triangles found in avatar file".into());
    }

    // Normalize bounding box into studio bust framing (focusing on top 45% if full-body humanoid VRM)
    let mut min_p = [f32::INFINITY; 3];
    let mut max_p = [f32::NEG_INFINITY; 3];
    for v in &vertices {
        for c in 0..3 {
            min_p[c] = min_p[c].min(v.pos[c]);
            max_p[c] = max_p[c].max(v.pos[c]);
        }
    }
    let span_x = (max_p[0] - min_p[0]).max(1e-4);
    let span_y = (max_p[1] - min_p[1]).max(1e-4);
    let cx = (min_p[0] + max_p[0]) * 0.5;
    let cz = (min_p[2] + max_p[2]) * 0.5;

    // Humanoid full-body VRM models are ~1.5-1.7m tall; frame the head & shoulders cleanly!
    let is_tall_humanoid = span_y > span_x * 1.35;
    let (cy, scale) = if is_tall_humanoid {
        let bust_cy = max_p[1] - span_y * 0.19;
        let bust_scale = 1.65 / (span_y * 0.42);
        (bust_cy, bust_scale)
    } else {
        let cy = (min_p[1] + max_p[1]) * 0.5;
        let scale = 1.45 / span_y.max(span_x);
        (cy, scale)
    };

    for v in &mut vertices {
        v.pos[0] = (v.pos[0] - cx) * scale;
        v.pos[1] = (v.pos[1] - cy) * scale;
        v.pos[2] = (v.pos[2] - cz) * scale;
        let nl = (v.normal[0].powi(2) + v.normal[1].powi(2) + v.normal[2].powi(2)).sqrt();
        if nl > 1e-5 {
            v.normal[0] /= nl;
            v.normal[1] /= nl;
            v.normal[2] /= nl;
        }
    }

    Ok(ParsedVrmAvatar {
        name: avatar_name,
        vertices,
        indices,
    })
}

fn decode_embedded_images(
    root: &Value,
    buffer_views: &[Value],
    bin: &[u8],
) -> Vec<Option<image::RgbaImage>> {
    let Some(images) = root.get("images").and_then(|v| v.as_array()) else {
        return Vec::new();
    };
    images
        .iter()
        .map(|img| {
            let bv_idx = img.get("bufferView")?.as_u64()? as usize;
            let bv = buffer_views.get(bv_idx)?;
            let off = bv.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            let len = bv.get("byteLength")?.as_u64()? as usize;
            if off + len > bin.len() {
                return None;
            }
            image::load_from_memory(&bin[off..off + len])
                .ok()
                .map(|im| im.to_rgba8())
        })
        .collect()
}

fn resolve_material_color<'a>(
    root: &Value,
    materials: Option<&Vec<Value>>,
    mat_idx: Option<usize>,
    decoded_images: &'a [Option<image::RgbaImage>],
) -> ([f32; 4], Option<&'a image::RgbaImage>) {
    let mut color = [0.85, 0.86, 0.92, 1.0];
    let Some(mat) = mat_idx.and_then(|i| materials?.get(i)) else {
        return (color, None);
    };
    if let Some(pbr) = mat.get("pbrMetallicRoughness") {
        if let Some(f) = pbr.get("baseColorFactor").and_then(|v| v.as_array())
            && f.len() >= 3
        {
            color[0] = f[0].as_f64().unwrap_or(0.85) as f32;
            color[1] = f[1].as_f64().unwrap_or(0.85) as f32;
            color[2] = f[2].as_f64().unwrap_or(0.85) as f32;
            color[3] = f.get(3).and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
        }
        if let Some(tex_idx) = pbr
            .pointer("/baseColorTexture/index")
            .and_then(|v| v.as_u64())
            && let Some(src_idx) = root
                .pointer(&format!("/textures/{tex_idx}/source"))
                .and_then(|v| v.as_u64())
            && let Some(Some(img)) = decoded_images.get(src_idx as usize)
        {
            return (color, Some(img));
        }
    }
    (color, None)
}

fn sample_rgba_image(img: &image::RgbaImage, u: f32, v: f32) -> [f32; 4] {
    let w = img.width().max(1);
    let h = img.height().max(1);
    let uu = u.rem_euclid(1.0);
    let vv = v.rem_euclid(1.0);
    let px = ((uu * (w - 1) as f32).round() as u32).min(w - 1);
    let py = ((vv * (h - 1) as f32).round() as u32).min(h - 1);
    let p = img.get_pixel(px, py).0;
    [
        p[0] as f32 / 255.0,
        p[1] as f32 / 255.0,
        p[2] as f32 / 255.0,
        p[3] as f32 / 255.0,
    ]
}

fn accessor_slice<'a>(
    accessors: &[Value],
    buffer_views: &[Value],
    bin: &'a [u8],
    acc_idx: usize,
) -> Option<(&'a [u8], usize, usize, u64)> {
    let acc = accessors.get(acc_idx)?;
    let bv_idx = acc.get("bufferView")?.as_u64()? as usize;
    let bv = buffer_views.get(bv_idx)?;
    let bv_off = bv.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let acc_off = acc.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let count = acc.get("count")?.as_u64()? as usize;
    let comp_type = acc.get("componentType")?.as_u64()?;
    let stride = bv.get("byteStride").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let start = bv_off + acc_off;
    if start >= bin.len() {
        return None;
    }
    Some((&bin[start..], count, stride, comp_type))
}

fn read_vec3_accessor(
    accessors: &[Value],
    buffer_views: &[Value],
    bin: &[u8],
    acc_idx: usize,
) -> Option<Vec<[f32; 3]>> {
    let (data, count, stride, comp) = accessor_slice(accessors, buffer_views, bin, acc_idx)?;
    if comp != 5126 {
        return None;
    }
    let step = if stride >= 12 { stride } else { 12 };
    if count.checked_mul(step)? > data.len() + (step - 12) {
        return None;
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let o = i * step;
        if o + 12 > data.len() {
            break;
        }
        out.push([
            read_f32_le(data, o),
            read_f32_le(data, o + 4),
            read_f32_le(data, o + 8),
        ]);
    }
    Some(out)
}

fn read_vec2_accessor(
    accessors: &[Value],
    buffer_views: &[Value],
    bin: &[u8],
    acc_idx: usize,
) -> Option<Vec<[f32; 2]>> {
    let (data, count, stride, comp) = accessor_slice(accessors, buffer_views, bin, acc_idx)?;
    if comp != 5126 {
        return None;
    }
    let step = if stride >= 8 { stride } else { 8 };
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let o = i * step;
        if o + 8 > data.len() {
            break;
        }
        out.push([read_f32_le(data, o), read_f32_le(data, o + 4)]);
    }
    Some(out)
}

fn read_index_accessor(
    accessors: &[Value],
    buffer_views: &[Value],
    bin: &[u8],
    acc_idx: usize,
) -> Option<Vec<u32>> {
    let (data, count, stride, comp) = accessor_slice(accessors, buffer_views, bin, acc_idx)?;
    let elem = match comp {
        5121 => 1usize, // UNSIGNED_BYTE
        5123 => 2usize, // UNSIGNED_SHORT
        5125 => 4usize, // UNSIGNED_INT
        _ => return None,
    };
    let step = if stride >= elem { stride } else { elem };
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let o = i * step;
        if o + elem > data.len() {
            break;
        }
        let val = match comp {
            5121 => data[o] as u32,
            5123 => u16::from_le_bytes([data[o], data[o + 1]]) as u32,
            5125 => read_u32_le(data, o),
            _ => 0,
        };
        out.push(val);
    }
    Some(out)
}

#[inline]
fn read_u32_le(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

#[inline]
fn read_f32_le(b: &[u8], o: usize) -> f32 {
    f32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_synthetic_vrm_glb_binary_mesh() {
        let mut bin = Vec::new();
        for f in [0.0f32, 1.0, 0.0, -1.0, -1.0, 0.0, 1.0, -1.0, 0.0] {
            bin.extend_from_slice(&f.to_le_bytes());
        }
        for idx in [0u16, 1, 2] {
            bin.extend_from_slice(&idx.to_le_bytes());
        }
        while bin.len() % 4 != 0 {
            bin.push(0);
        }

        let json = serde_json::json!({
            "asset": { "version": "2.0" },
            "extensions": { "VRM": { "meta": { "title": "Studio Test VRM" } } },
            "bufferViews": [
                { "buffer": 0, "byteOffset": 0, "byteLength": 36 },
                { "buffer": 0, "byteOffset": 36, "byteLength": 6 }
            ],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" },
                { "bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR" }
            ],
            "meshes": [{
                "primitives": [{
                    "attributes": { "POSITION": 0 },
                    "indices": 1
                }]
            }]
        });
        let mut json_bytes = serde_json::to_vec(&json).unwrap();
        while json_bytes.len() % 4 != 0 {
            json_bytes.push(b' ');
        }

        let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
        let mut glb = Vec::with_capacity(total_len);
        glb.extend_from_slice(&GLB_MAGIC.to_le_bytes());
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&(total_len as u32).to_le_bytes());
        glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        glb.extend_from_slice(&CHUNK_JSON.to_le_bytes());
        glb.extend_from_slice(&json_bytes);
        glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        glb.extend_from_slice(&CHUNK_BIN.to_le_bytes());
        glb.extend_from_slice(&bin);

        let avatar = parse_glb_bytes(&glb, "fallback").expect("GLB/VRM should parse cleanly");
        assert_eq!(avatar.name, "Studio Test VRM");
        assert_eq!(avatar.vertices.len(), 3);
        assert_eq!(avatar.indices, vec![0, 1, 2]);
    }
}
