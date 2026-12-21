use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::{Mutex, OnceLock};

use filmcraft_geom::Vec2;
use filmcraft_project::MaskPath;
use image::{ImageBuffer, Rgb, imageops::FilterType};
use ort::{environment::Environment, session::Session, value::Tensor};

use crate::PromptPoint;

const INPUT: u32 = 1024;
const MASK: usize = 256;
const MAX_POINTS: usize = 96;

#[derive(Debug, thiserror::Error)]
pub enum RotoscopeError {
    #[error("Rotoscope: {0}")]
    Message(String),
    #[error("AI inference: {0}")]
    Runtime(String),
}

struct Sam2 {
    encoder: Session,
    decoder: Session,
}

impl Sam2 {
    fn load(dir: &Path, runtime_path: &Path) -> Result<Self, RotoscopeError> {
        static ENVIRONMENT: OnceLock<Mutex<Option<Environment>>> = OnceLock::new();
        let environment = ENVIRONMENT.get_or_init(|| Mutex::new(None));
        let mut environment = environment.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if environment.is_none() {
            *environment = Some(ort::init_from(runtime_path).map_err(runtime)?.with_name("HopeCUT Pro Rotoscope").build().map_err(runtime)?);
        }
        let environment_ref = environment.as_ref().ok_or_else(|| RotoscopeError::Message("the ONNX Runtime environment could not be opened".into()))?;
        let encoder_path = dir.join("sam2.1_hiera_small_encoder.onnx");
        let decoder_path = dir.join("sam2.1_hiera_small_decoder.onnx");
        let encoder = Session::builder(environment_ref)
            .map_err(runtime)?
            .with_intra_threads(std::thread::available_parallelism().map_or(4, usize::from).clamp(2, 12))
            .map_err(runtime)?
            .commit_from_file(encoder_path)
            .map_err(runtime)?;
        let decoder = Session::builder(environment_ref)
            .map_err(runtime)?
            .with_intra_threads(std::thread::available_parallelism().map_or(4, usize::from).clamp(2, 12))
            .map_err(runtime)?
            .commit_from_file(decoder_path)
            .map_err(runtime)?;
        Ok(Self { encoder, decoder })
    }

    fn segment(&mut self, rgba: &[u8], width: u32, height: u32, source_size: (u32, u32), points: &[PromptPoint]) -> Result<MaskPath, RotoscopeError> {
        if width == 0 || height == 0 || rgba.len() != width as usize * height as usize * 4 {
            return Err(RotoscopeError::Message("the selected frame is empty".into()));
        }
        if !points.iter().any(|p| p.foreground) {
            return Err(RotoscopeError::Message("add at least one Include point or brush stroke".into()));
        }
        if points.iter().any(|p| !p.x.is_finite() || !p.y.is_finite() || p.x < 0.0 || p.y < 0.0 || p.x > width as f32 || p.y > height as f32) {
            return Err(RotoscopeError::Message("a selection point is outside the frame".into()));
        }

        let rgb: Vec<u8> = rgba.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]).collect();
        let image =
            ImageBuffer::<Rgb<u8>, _>::from_raw(width, height, rgb).ok_or_else(|| RotoscopeError::Message("could not read the selected frame".into()))?;
        let image = image::imageops::resize(&image, INPUT, INPUT, FilterType::Triangle);
        let mut tensor = vec![0.0f32; 3 * INPUT as usize * INPUT as usize];
        let mean = [0.485, 0.456, 0.406];
        let std = [0.229, 0.224, 0.225];
        for (i, pixel) in image.pixels().enumerate() {
            for c in 0..3 {
                tensor[c * INPUT as usize * INPUT as usize + i] = (pixel[c] as f32 / 255.0 - mean[c]) / std[c];
            }
        }
        let image_input = Tensor::from_array(([1i64, 3, INPUT as i64, INPUT as i64], tensor)).map_err(runtime)?;
        let encoded = self.encoder.run(ort::inputs!["image" => image_input]).map_err(runtime)?;
        let image_embed = copy_output(&encoded, "image_embed")?;
        let high0 = copy_output(&encoded, "high_res_feat0")?;
        let high1 = copy_output(&encoded, "high_res_feat1")?;

        let count = points.len().min(MAX_POINTS);
        let mut coords = Vec::with_capacity(count * 2);
        let mut labels = Vec::with_capacity(count);
        for point in points.iter().take(count) {
            coords.push(point.x * INPUT as f32 / width as f32);
            coords.push(point.y * INPUT as f32 / height as f32);
            labels.push(if point.foreground { 1.0f32 } else { 0.0f32 });
        }
        let coords = Tensor::from_array(([1i64, count as i64, 2], coords)).map_err(runtime)?;
        let labels = Tensor::from_array(([1i64, count as i64], labels)).map_err(runtime)?;
        let decoded = self
            .decoder
            .run(ort::inputs![
                "image_embed" => image_embed,
                "high_res_feat0" => high0,
                "high_res_feat1" => high1,
                "point_coords" => coords,
                "point_labels" => labels,
            ])
            .map_err(runtime)?;
        let (mask_shape, masks) = decoded["mask_logits"].try_extract_tensor::<f32>().map_err(runtime)?;
        let (_, iou) = decoded["iou_scores"].try_extract_tensor::<f32>().map_err(runtime)?;
        if mask_shape.num_elements() != 3 * MASK * MASK || iou.len() < 3 {
            return Err(RotoscopeError::Message("the installed segmentation model returned an unexpected mask size".into()));
        }
        let candidate = (0..3).max_by(|a, b| iou[*a].total_cmp(&iou[*b])).unwrap_or(0);
        let logits = &masks[candidate * MASK * MASK..(candidate + 1) * MASK * MASK];
        // The exported graph returns 256×256 logits. Upsample to the preview frame before
        // tracing the outline so a 4K clip doesn't inherit a coarse 15px contour grid.
        let binary = upsample_mask(logits, width as usize, height as usize);
        let contour = largest_contour(&binary, width as usize, height as usize)?;
        let mut tolerance = 1.0;
        let simplified = loop {
            let points = simplify_closed(&contour, tolerance);
            if points.len() <= 128 || tolerance >= 24.0 {
                break points;
            }
            tolerance *= 1.45;
        };
        let (sw, sh) = source_size;
        let path = simplified.iter().map(|(x, y)| Vec2::new(*x * f64::from(sw) / width as f64, *y * f64::from(sh) / height as f64)).collect::<Vec<_>>();
        if path.len() < 3 {
            return Err(RotoscopeError::Message("could not form a usable object outline".into()));
        }
        Ok(MaskPath::polygon(&path))
    }
}

pub(super) fn segment(
    dir: &Path,
    runtime_path: &Path,
    rgba: &[u8],
    width: u32,
    height: u32,
    source_size: (u32, u32),
    points: &[PromptPoint],
) -> Result<MaskPath, RotoscopeError> {
    static MODEL: OnceLock<Mutex<Option<(String, Sam2)>>> = OnceLock::new();
    let key = dir.to_string_lossy().into_owned();
    let slot = MODEL.get_or_init(|| Mutex::new(None));
    let mut held = slot.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if held.as_ref().is_none_or(|(loaded, _)| loaded != &key) {
        *held = Some((key.clone(), Sam2::load(dir, runtime_path)?));
    }
    let Some((_, model)) = held.as_mut() else { return Err(RotoscopeError::Message("model could not be opened".into())) };
    model.segment(rgba, width, height, source_size, points)
}

fn copy_output(outputs: &ort::session::SessionOutputs<'_>, name: &str) -> Result<Tensor<f32>, RotoscopeError> {
    let (shape, values) = outputs[name].try_extract_tensor::<f32>().map_err(runtime)?;
    Tensor::from_array((shape.to_vec(), values.to_vec())).map_err(runtime)
}

fn runtime(error: impl std::fmt::Display) -> RotoscopeError {
    RotoscopeError::Runtime(error.to_string())
}

type Point = (i32, i32);

fn upsample_mask(logits: &[f32], width: usize, height: usize) -> Vec<bool> {
    let mut mask = vec![false; width.saturating_mul(height)];
    if width == 0 || height == 0 {
        return mask;
    }
    for y in 0..height {
        let sy = ((y as f32 + 0.5) * MASK as f32 / height as f32 - 0.5).clamp(0.0, MASK as f32 - 1.0);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(MASK - 1);
        let fy = sy - y0 as f32;
        for x in 0..width {
            let sx = ((x as f32 + 0.5) * MASK as f32 / width as f32 - 0.5).clamp(0.0, MASK as f32 - 1.0);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(MASK - 1);
            let fx = sx - x0 as f32;
            let top = logits[y0 * MASK + x0] * (1.0 - fx) + logits[y0 * MASK + x1] * fx;
            let bottom = logits[y1 * MASK + x0] * (1.0 - fx) + logits[y1 * MASK + x1] * fx;
            mask[y * width + x] = top * (1.0 - fy) + bottom * fy > 0.0;
        }
    }
    mask
}

fn largest_contour(mask: &[bool], width: usize, height: usize) -> Result<Vec<Point>, RotoscopeError> {
    let mut edges: HashMap<Point, Vec<Point>> = HashMap::new();
    let on = |x: i32, y: i32| x >= 0 && y >= 0 && (x as usize) < width && (y as usize) < height && mask[y as usize * width + x as usize];
    for y in 0..height as i32 {
        for x in 0..width as i32 {
            if !on(x, y) {
                continue;
            }
            if !on(x, y - 1) {
                edges.entry((x, y)).or_default().push((x + 1, y));
            }
            if !on(x + 1, y) {
                edges.entry((x + 1, y)).or_default().push((x + 1, y + 1));
            }
            if !on(x, y + 1) {
                edges.entry((x + 1, y + 1)).or_default().push((x, y + 1));
            }
            if !on(x - 1, y) {
                edges.entry((x, y + 1)).or_default().push((x, y));
            }
        }
    }
    let mut used = HashSet::new();
    let mut best = Vec::new();
    for (&start, tos) in &edges {
        for &next in tos {
            if used.contains(&(start, next)) {
                continue;
            }
            let mut loop_points = vec![start];
            let (mut from, mut to) = (start, next);
            used.insert((from, to));
            for _ in 0..width.saturating_mul(height).saturating_mul(4) {
                if to == start {
                    break;
                }
                loop_points.push(to);
                let Some(options) = edges.get(&to) else { break };
                let incoming = direction(from, to);
                let mut ordered = options.clone();
                ordered.sort_by_key(|dest| {
                    let turn = (direction(to, *dest) - incoming).rem_euclid(4);
                    match turn {
                        1 => 0,
                        0 => 1,
                        3 => 2,
                        _ => 3,
                    }
                });
                let Some(dest) = ordered.into_iter().find(|dest| !used.contains(&(to, *dest)) || *dest == start) else { break };
                from = to;
                to = dest;
                used.insert((from, to));
            }
            if loop_points.len() >= 3 && area(&loop_points).abs() > area(&best).abs() {
                best = loop_points;
            }
        }
    }
    if best.len() < 3 { Err(RotoscopeError::Message("the selected object was not found; add another Include brush stroke".into())) } else { Ok(best) }
}

fn direction(a: Point, b: Point) -> i32 {
    match (b.0 - a.0, b.1 - a.1) {
        (1, 0) => 0,
        (0, 1) => 1,
        (-1, 0) => 2,
        (0, -1) => 3,
        _ => 0,
    }
}

fn area(points: &[Point]) -> f64 {
    if points.len() < 3 {
        return 0.0;
    }
    (0..points.len())
        .map(|i| {
            let (x, y) = points[i];
            let (nx, ny) = points[(i + 1) % points.len()];
            f64::from(x * ny - nx * y)
        })
        .sum::<f64>()
        * 0.5
}

fn simplify_closed(points: &[Point], tolerance: f64) -> Vec<(f64, f64)> {
    if points.len() <= 3 {
        return points.iter().map(|(x, y)| (f64::from(*x), f64::from(*y))).collect();
    }
    let first = points[0];
    let split = points.iter().enumerate().max_by_key(|(_, (x, y))| (x - first.0).pow(2) + (y - first.1).pow(2)).map_or(points.len() / 2, |(i, _)| i);
    let mut a = rdp(&points[..=split.min(points.len() - 1)], tolerance * tolerance);
    let mut second = points[split.min(points.len() - 1)..].to_vec();
    second.push(first);
    let mut b = rdp(&second, tolerance * tolerance);
    if !a.is_empty() {
        a.pop();
    }
    if !b.is_empty() {
        b.pop();
    }
    a.extend(b);
    a.into_iter().map(|(x, y)| (f64::from(x), f64::from(y))).collect()
}

fn rdp(points: &[Point], tolerance_sq: f64) -> Vec<Point> {
    if points.len() <= 2 {
        return points.to_vec();
    }
    let (a, b) = (points[0], points[points.len() - 1]);
    let (dx, dy) = (f64::from(b.0 - a.0), f64::from(b.1 - a.1));
    let denominator = dx * dx + dy * dy;
    let mut max = 0.0;
    let mut index = 0;
    for (i, p) in points.iter().enumerate().take(points.len() - 1).skip(1) {
        let distance = if denominator <= f64::EPSILON {
            (f64::from(p.0 - a.0)).powi(2) + (f64::from(p.1 - a.1)).powi(2)
        } else {
            let cross = dx * f64::from(p.1 - a.1) - dy * f64::from(p.0 - a.0);
            cross * cross / denominator
        };
        if distance > max {
            max = distance;
            index = i;
        }
    }
    if max > tolerance_sq {
        let mut left = rdp(&points[..=index], tolerance_sq);
        let right = rdp(&points[index..], tolerance_sq);
        left.pop();
        left.extend(right);
        left
    } else {
        vec![a, b]
    }
}
