//! A tracked mask is a bitmap; the editor's masks are Bézier paths. This turns the bitmap into
//! a path: marching squares traces the mask's edge at sub-pixel accuracy, and
//! Douglas–Peucker simplifies the trace to a polygon the editor can keyframe.
//!
//! Prefer a contour containing the user's positive prompts. Without prompts, keep the
//! largest silhouette. An empty mask (the object is lost) is `None`,
//! and a mask that fills the whole frame is the frame rectangle.

use hopecut_pro_geom::Vec2;

/// Trace the largest contour of `mask` (`w` × `h` coverage, 0..1, row-major) at `threshold`,
/// simplified to at most the Douglas–Peucker `tolerance` (mask pixels). Points are in mask
/// pixels: x is the column, y the row. `None` when the mask is empty.
pub fn trace(mask: &[f32], w: usize, h: usize, threshold: f32, tolerance: f32) -> Option<Vec<Vec2>> {
    trace_near(mask, w, h, threshold, tolerance, &[])
}

/// Coordinates of positive prompts are in mask pixels. Rank by votes first, area second.
pub fn trace_near(mask: &[f32], w: usize, h: usize, threshold: f32, tolerance: f32, prompts: &[Vec2]) -> Option<Vec<Vec2>> {
    if w < 2 || h < 2 || mask.len() < w.checked_mul(h)? {
        return None;
    }
    let inside = |x: usize, y: usize| mask[y * w + x] >= threshold;
    if mask.iter().all(|&v| v < threshold) {
        return None;
    }
    if mask.iter().all(|&v| v >= threshold) {
        return Some(vec![Vec2::new(0.0, 0.0), Vec2::new(w as f64, 0.0), Vec2::new(w as f64, h as f64), Vec2::new(0.0, h as f64)]);
    }
    let segments = trace_segments(mask, w, h, threshold, inside);
    let loops = link_loops(segments);
    let mut best: Option<Vec<Vec2>> = None;
    let mut best_area = 0.0f64;
    let mut best_hits = 0;
    for path in loops {
        let area = signed_area(&path).abs();
        let hits = prompts
            .iter()
            .filter(|p| {
                path.iter()
                    .zip(path.iter().cycle().skip(1))
                    .filter(|(a, b)| (a.y > p.y) != (b.y > p.y) && p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y) + a.x)
                    .count()
                    % 2
                    == 1
            })
            .count();
        if hits > best_hits || (hits == best_hits && area > best_area) {
            best_hits = hits;
            best_area = area;
            best = Some(path);
        }
    }
    best.map(|path| simplify(&path, tolerance as f64))
}

/// One segment per cell edge crossing, as pairs of points in mask pixels.
fn trace_segments(mask: &[f32], w: usize, h: usize, threshold: f32, inside: impl Fn(usize, usize) -> bool) -> Vec<(Vec2, Vec2)> {
    let v = |x: usize, y: usize| mask[y * w + x];
    // Edge point on the edge from corner `a` to corner `b` (both in mask pixels).
    let edge = |ax: f64, ay: f64, av: f32, bx: f64, by: f64, bv: f32| -> Vec2 {
        let t = ((threshold - av) / (bv - av)).clamp(0.0, 1.0) as f64;
        Vec2::new(ax + (bx - ax) * t, ay + (by - ay) * t)
    };
    let mut out = Vec::new();
    for y in 0..h - 1 {
        for x in 0..w - 1 {
            // Corners: TL (x,y), TR (x+1,y), BR (x+1,y+1), BL (x,y+1); bits 1, 2, 4, 8.
            let (tl, tr, br, bl) = (v(x, y), v(x + 1, y), v(x + 1, y + 1), v(x, y + 1));
            let case = (inside(x, y) as u8) | ((inside(x + 1, y) as u8) << 1) | ((inside(x + 1, y + 1) as u8) << 2) | ((inside(x, y + 1) as u8) << 3);
            if case == 0 || case == 15 {
                continue;
            }
            let (fx, fy) = (x as f64, y as f64);
            // The four edge points, each computed from the top/left corner so the same edge
            // gives the same float from either neighbouring cell.
            let top = edge(fx, fy, tl, fx + 1.0, fy, tr);
            let right = edge(fx + 1.0, fy, tr, fx + 1.0, fy + 1.0, br);
            let bottom = edge(fx, fy + 1.0, bl, fx + 1.0, fy + 1.0, br);
            let left = edge(fx, fy, tl, fx, fy + 1.0, bl);
            // The centre decides the saddle cases (5, 10): connect the side the centre belongs to.
            let centre = (tl + tr + br + bl) * 0.25 >= threshold;
            let mut seg = |a: Vec2, b: Vec2| out.push((a, b));
            match case {
                1 | 14 => seg(left, top),
                2 | 13 => seg(top, right),
                3 | 12 => seg(left, right),
                4 | 11 => seg(right, bottom),
                5 => {
                    if centre {
                        seg(left, top);
                        seg(right, bottom);
                    } else {
                        seg(top, right);
                        seg(left, bottom);
                    }
                }
                6 | 9 => seg(top, bottom),
                7 | 8 => seg(left, bottom),
                10 => {
                    if centre {
                        seg(top, right);
                        seg(left, bottom);
                    } else {
                        seg(left, top);
                        seg(right, bottom);
                    }
                }
                _ => {}
            }
        }
    }
    out
}

/// Link segments into closed loops. Endpoints are keyed by their coordinates rounded to a
/// millionth of a pixel, so the same edge point from two neighbouring cells is one key.
fn link_loops(segments: Vec<(Vec2, Vec2)>) -> Vec<Vec<Vec2>> {
    fn key(p: Vec2) -> (i64, i64) {
        ((p.x * 1e6).round() as i64, (p.y * 1e6).round() as i64)
    }
    let mut by_point: std::collections::HashMap<(i64, i64), Vec<usize>> = std::collections::HashMap::new();
    for (i, (a, b)) in segments.iter().enumerate() {
        by_point.entry(key(*a)).or_default().push(i);
        by_point.entry(key(*b)).or_default().push(i);
    }
    let mut used = vec![false; segments.len()];
    let mut loops = Vec::new();
    for start in 0..segments.len() {
        if used[start] {
            continue;
        }
        used[start] = true;
        let mut path = vec![segments[start].0, segments[start].1];
        loop {
            let at = *path.last().expect("path has a last point");
            let next = by_point.get(&key(at)).into_iter().flatten().copied().find(|&i| !used[i]);
            let Some(i) = next else { break };
            used[i] = true;
            let (a, b) = segments[i];
            path.push(if key(a) == key(at) { b } else { a });
            if key(*path.last().expect("path has a last point")) == key(path[0]) {
                path.pop();
                break;
            }
        }
        if path.len() >= 3 {
            loops.push(path);
        }
    }
    loops
}

fn signed_area(path: &[Vec2]) -> f64 {
    path.iter()
        .enumerate()
        .map(|(i, p)| {
            let q = path[(i + 1) % path.len()];
            p.x * q.y - q.x * p.y
        })
        .sum::<f64>()
        / 2.0
}

/// Douglas–Peucker: drop every point within `tolerance` of the line its neighbours span.
/// The loop is closed, so the first point is kept and the rest are simplified in order.
fn simplify(path: &[Vec2], tolerance: f64) -> Vec<Vec2> {
    if path.len() <= 4 || tolerance <= 0.0 {
        return path.to_vec();
    }
    let mut keep = vec![false; path.len()];
    keep[0] = true;
    let mut stack = vec![(0usize, path.len() - 1)];
    while let Some((a, b)) = stack.pop() {
        if b <= a + 1 {
            continue;
        }
        let (pa, pb) = (path[a], path[b]);
        let dx = pb.x - pa.x;
        let dy = pb.y - pa.y;
        let len2 = dx * dx + dy * dy;
        let mut far = 0usize;
        let mut far_d = 0.0f64;
        for i in a + 1..b {
            let p = path[i];
            let d = if len2 == 0.0 { (p.x - pa.x).hypot(p.y - pa.y) } else { ((p.x - pa.x) * dy - (p.y - pa.y) * dx).abs() / len2.sqrt() };
            if d > far_d {
                far_d = d;
                far = i;
            }
        }
        if far_d > tolerance {
            keep[far] = true;
            stack.push((a, far));
            stack.push((far, b));
        }
    }
    path.iter().enumerate().filter(|(i, _)| keep[*i]).map(|(_, p)| *p).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_beats_larger_disconnected_background() {
        let mut mask = rect_mask(32, 24, 15, 3, 29, 20);
        for y in 8..14 {
            for x in 3..8 {
                mask[y * 32 + x] = 1.0;
            }
        }
        let hit = trace_near(&mask, 32, 24, 0.5, 0.25, &[Vec2::new(5.0, 10.0)]).unwrap();
        assert!(hit.iter().all(|p| p.x < 12.0));
        assert!(trace(&mask, 32, 24, 0.5, 0.25).unwrap().iter().all(|p| p.x > 12.0));
    }

    fn rect_mask(w: usize, h: usize, x0: usize, y0: usize, x1: usize, y1: usize) -> Vec<f32> {
        let mut m = vec![0.0; w * h];
        for y in y0..y1 {
            for x in x0..x1 {
                m[y * w + x] = 1.0;
            }
        }
        m
    }

    #[test]
    fn a_filled_rectangle_traces_to_its_corners() {
        let m = rect_mask(20, 20, 5, 5, 15, 12);
        let path = trace(&m, 20, 20, 0.5, 1.0).expect("a contour");
        // Four corners, in mask pixels, within half a pixel of the filled block's edge.
        assert_eq!(path.len(), 4, "{path:?}");
        let (mut xs, mut ys): (Vec<f64>, Vec<f64>) = (path.iter().map(|p| p.x).collect(), path.iter().map(|p| p.y).collect());
        xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        ys.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert!((xs[0] - 5.0).abs() < 0.6 && (xs[3] - 15.0).abs() < 0.6, "{xs:?}");
        assert!((ys[0] - 5.0).abs() < 0.6 && (ys[3] - 12.0).abs() < 0.6, "{ys:?}");
    }

    #[test]
    fn an_empty_mask_has_no_contour_and_a_full_mask_is_the_frame() {
        assert!(trace(&vec![0.0; 100], 10, 10, 0.5, 1.0).is_none());
        let full = trace(&vec![1.0; 100], 10, 10, 0.5, 1.0).expect("the frame");
        assert_eq!(full.len(), 4);
    }

    #[test]
    fn the_largest_contour_wins_over_noise() {
        let mut m = rect_mask(40, 40, 5, 5, 25, 25);
        for y in 30..33 {
            for x in 30..33 {
                m[y * 40 + x] = 1.0;
            }
        }
        let path = trace(&m, 40, 40, 0.5, 1.0).expect("a contour");
        assert_eq!(path.len(), 4, "{path:?}");
        let xs: Vec<f64> = path.iter().map(|p| p.x).collect();
        assert!(xs.iter().all(|&x| x < 26.0), "{xs:?}");
    }
}
