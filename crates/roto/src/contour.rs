//! A tracked mask is a bitmap; the editor's masks are Bézier paths. This turns the bitmap into
//! a path: marching squares traces the mask's edge at sub-pixel accuracy, and
//! Douglas–Peucker simplifies the trace to a polygon the editor can keyframe.
//!
//! Prefer a contour containing the user's positive prompts. Without prompts, keep the
//! main silhouette, its openings and nearby substantial fragments. An empty mask is `None`,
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
    let mut loops = link_loops(segments);
    // Logits sample pixel centres. Keep the frame boundary at the true edge.
    for point in loops.iter_mut().flatten() {
        if point.x > 0. && point.x < w as f64 { point.x += 0.5; }
        if point.y > 0. && point.y < h as f64 { point.y += 0.5; }
    }
    if prompts.len() > 1
        && let Some(path) = prompted_parts(&loops, prompts, tolerance)
    {
        return Some(path);
    }
    let hits = |ring: &[Vec2]| prompts.iter().filter(|&&p| contains(ring, p)).count();
    let (best, _) = loops.iter().enumerate().max_by(|(_, a), (_, b)| {
        hits(a).cmp(&hits(b)).then_with(|| signed_area(a).abs().total_cmp(&signed_area(b).abs()))
    })?;
    let outer = loops.swap_remove(best);
    let area = signed_area(&outer).abs();
    // One model pixel can cover most of a thin limb on a distant subject.
    // Preserve subpixel corners on objects below 2% of the frame.
    let detail = if area < 0.02 * (w * h) as f64 { tolerance.min(0.25) } else { tolerance };
    let mut path = simplify(&outer, detail as f64);
    let mut remaining = 8192usize.saturating_sub(path.len());
    for ring in loops {
        let size = signed_area(&ring).abs();
        if size < 4.0 || remaining < 5 { continue; }
        let hole = contains(&outer, ring[0]);
        // With an explicit click keep just its component. During tracking also
        // preserve comparable fragments split by a foreground obstruction.
        if !hole && (!prompts.is_empty() || size < area * 0.25 || size < 16.) { continue; }
        let mut part = simplify(&ring, (tolerance as f64).min(0.5));
        if part.len() < 3 || part.len()+2 > remaining { continue; }
        if !hole {
            let span = |points: &[Vec2]| points.iter().fold([f64::INFINITY,f64::INFINITY,0.,0.], |[l,t,r,b],p| [l.min(p.x),t.min(p.y),r.max(p.x),b.max(p.y)]);
            let [l,t,r,b] = span(&outer);
            let [x,y,z,q] = span(&ring);
            if (l-z).max(x-r).max(t-q).max(y-b) > (r-l).max(b-t) { continue; }
        }
        if (signed_area(&part).signum() == signed_area(&outer).signum()) == hole { part.reverse(); }
        // A double traversal connects rings in one editable polygon. The renderer
        // cancels paired edges before evaluating feather and expansion.
        let anchor = path[0];
        remaining -= part.len()+2;
        path.push(anchor);
        let first = part[0];
        path.extend(part);
        path.push(first);
    }
    Some(path)
}

// A brush can land on several disjoint foreground regions. Resolve each
// positive sample to its innermost filled ring. Never infer a connection
// between samples, and don't count clicks in a hole as foreground votes.
fn prompted_parts(loops: &[Vec<Vec2>], prompts: &[Vec2], tolerance: f32) -> Option<Vec<Vec2>> {
    let areas: Vec<_> = loops.iter().map(|r| signed_area(r).abs()).collect();
    let mut selected = Vec::new();
    for &p in prompts {
        let mut depth = 0;
        let owner = (0..loops.len())
            .filter(|&i| contains(&loops[i], p))
            .inspect(|_| depth += 1)
            .min_by(|&a, &b| areas[a].total_cmp(&areas[b]));
        if depth % 2 == 1 && let Some(i) = owner && !selected.contains(&i) {
            selected.push(i);
        }
    }
    if selected.len() < 2 {
        return None;
    }
    selected.sort_by(|&a, &b| areas[b].total_cmp(&areas[a]).then(a.cmp(&b)));
    // Save room for all the explicit selections before adding openings.
    let mut path = Vec::new();
    let mut append = |i: usize, hole: bool| {
        let mut part = simplify(&loops[i], f64::from(tolerance.min(0.25)));
        if part.len() < 3 || path.len() + part.len() + 2 > 8192 {
            return;
        }
        if (signed_area(&part) > 0.) == hole {
            part.reverse();
        }
        if path.is_empty() {
            path = part;
        } else {
            path.push(path[0]);
            let first = part[0];
            path.extend(part);
            path.push(first);
        }
    };
    for &i in &selected {
        append(i, false);
    }
    for (i, ring) in loops.iter().enumerate() {
        if areas[i] < 1. || selected.contains(&i) {
            continue;
        }
        // Only direct children are openings. An island inside a hole
        // should stay out unless it has its own positive prompt.
        if let Some(&parent) = selected.iter().rev().find(|&&j| areas[j] > areas[i] && contains(&loops[j], ring[0]))
            && !(0..loops.len()).any(|j| areas[i] < areas[j] && areas[j] < areas[parent] && contains(&loops[j], ring[0]))
        {
            append(i, true);
        }
    }
    (!path.is_empty()).then_some(path)
}

pub(crate) fn contains(path: &[Vec2], p: Vec2) -> bool {
    path.iter().zip(path.iter().cycle().skip(1))
        .filter(|(a,b)| (a.y > p.y) != (b.y > p.y) && p.x < (b.x-a.x)*(p.y-a.y)/(b.y-a.y)+a.x)
        .count() % 2 == 1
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
    // Close runs that intersect the image boundary. Otherwise the loop linker
    // can split a foreground object at the edge and drop part of its outline.
    let mut border = |x: usize, y: usize, xx: usize, yy: usize| {
        let a = inside(x, y);
        let b = inside(xx, yy);
        if !a && !b {
            return;
        }
        let pos = |i: usize, n: usize| if i == n - 1 { n as f64 } else { i as f64 };
        let start = Vec2::new(pos(x, w), pos(y, h));
        let end = Vec2::new(pos(xx, w), pos(yy, h));
        let crossing = || edge(x as f64, y as f64, v(x,y), xx as f64, yy as f64, v(xx,yy));
        out.push((if a { start } else { crossing() }, if b { end } else { crossing() }));
    };
    for x in 0..w - 1 {
        border(x, 0, x + 1, 0);
        border(x, h - 1, x + 1, h - 1);
    }
    for y in 0..h - 1 {
        border(0, y, 0, y + 1);
        border(w - 1, y, w - 1, y + 1);
    }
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
    fn small_targets_keep_their_subpixel_outline() {
        let mut m = rect_mask(256,256,100,100,115,111);
        for y in 102..109 { m[y*256+115..y*256+121].fill(1.); }
        let normal = trace(&m,256,256,0.5,1.).unwrap();
        let fine = trace(&m,256,256,0.5,0.25).unwrap();
        assert_eq!(normal, fine);
        assert!(contains(&normal,Vec2::new(119.,104.)));
        assert!(!contains(&normal,Vec2::new(119.,101.)));
    }

    #[test]
    fn three_positive_regions_keep_openings_and_reject_unmarked_distractors() {
        let mut m = rect_mask(120, 48, 3, 8, 21, 32);
        for y in 3..41 { m[y*120+35..y*120+67].fill(1.); }
        for y in 9..26 { m[y*120+42..y*120+59].fill(0.); }
        for y in 12..16 { m[y*120+48..y*120+53].fill(1.); }
        for y in 9..15 { m[y*120+109..y*120+115].fill(1.); }
        for y in 10..45 { m[y*120+72..y*120+99].fill(1.); }
        let clicks = [Vec2::new(10., 20.), Vec2::new(39., 15.), Vec2::new(112., 12.)];
        let path = trace_near(&m, 120, 48, 0.5, 0.5, &clicks).unwrap();
        for p in clicks { assert!(contains(&path, p)); }
        for x in [30., 45., 50., 79., 103.] {
            assert!(!contains(&path, Vec2::new(x, 13.)));
        }
        let repeated = [clicks[0], clicks[0], Vec2::new(45., 17.)];
        let single = trace_near(&m, 120, 48, 0.5, 0.5, &repeated).unwrap();
        assert!(contains(&single, clicks[0]));
        assert!(!contains(&single, clicks[1]));
    }

    #[test]
    fn hollow_and_split_foreground_do_not_fill_the_gap() {
        let mut mask = rect_mask(48, 40, 3, 3, 45, 37);
        for y in 12..28 { mask[y*48+16..y*48+32].fill(0.); }
        let ring = trace(&mask,48,40,0.5,0.5).unwrap();
        assert!(!contains(&ring,Vec2::new(24.,20.)));
        assert!(contains(&ring,Vec2::new(10.,20.)));
        assert!((signed_area(&ring).abs() - (42.*34.-16.*16.)).abs() < 25.);
        for y in 0..40 { mask[y*48+16..y*48+32].fill(0.); }
        let split = trace(&mask,48,40,0.5,0.5).unwrap();
        assert!(contains(&split,Vec2::new(10.,20.)));
        assert!(contains(&split,Vec2::new(40.,20.)));
        assert!(!contains(&split,Vec2::new(24.,20.)));
        let seed = trace_near(&mask,48,40,0.5,0.5,&[Vec2::new(10.,20.)]).unwrap();
        assert!(!contains(&seed,Vec2::new(40.,20.)));
    }

    #[test]
    fn edge_and_corner_objects_keep_their_visible_area() {
        for (x,y,r,b) in [(0,0,12,10),(9,5,20,20),(0,6,20,11),(7,0,12,20)] {
            let mask = rect_mask(20,20,x,y,r,b);
            let path = trace(&mask,20,20,0.5,0.25).unwrap();
            let area = signed_area(&path).abs();
            let expected = ((r-x)*(b-y)) as f64;
            assert!((area-expected).abs() < expected * 0.15, "{path:?}: {area} vs {expected}");
        }
    }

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
