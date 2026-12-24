//! Turn editing gestures into a bounded set of SAM prompts in source space.
use hopecut_pro_geom::Vec2;

pub fn rectangle(path: &[Vec2]) -> Option<Vec<Vec2>> {
    let (a, b) = (path.first()?, path.last()?);
    if (a.x - b.x).abs() < 1.0 || (a.y - b.y).abs() < 1.0 {
        return None;
    }
    Some(vec![Vec2::new(a.x.min(b.x), a.y.min(b.y)), Vec2::new(a.x.max(b.x), a.y.max(b.y))])
}

/// Sample inner scanline spans, including concave shapes. Keep points away from the
/// stroke itself, where a positive prompt would often include background.
pub fn lasso(path: &[Vec2]) -> Option<(Vec<Vec2>, Vec<f32>)> {
    if path.len() < 3 {
        return None;
    }
    let lo = path.iter().map(|p| p.y).fold(f64::INFINITY, f64::min);
    let hi = path.iter().map(|p| p.y).fold(f64::NEG_INFINITY, f64::max);
    if hi - lo < 1.0 {
        return None;
    }
    let mut points = Vec::new();
    let mut labels = Vec::new();
    for row in 0..5 {
        let y = lo + (hi - lo) * (row as f64 + 0.5) / 5.0;
        let mut cuts = Vec::new();
        for (a, b) in path.iter().zip(path.iter().cycle().skip(1)) {
            if (a.y > y) != (b.y > y) {
                cuts.push(a.x + (b.x - a.x) * (y - a.y) / (b.y - a.y));
            }
        }
        cuts.sort_by(f64::total_cmp);
        for pair in cuts.chunks_exact(2).filter(|pair| pair[1] - pair[0] >= 1.0).take(3) {
            points.push(Vec2::new((pair[0] + pair[1]) / 2.0, y));
            labels.push(1.0);
        }
        for gap in cuts.windows(2).skip(1).step_by(2).filter(|pair| pair[1] - pair[0] > 2.0).take(2) {
            points.push(Vec2::new((gap[0] + gap[1]) / 2.0, y));
            labels.push(0.0);
        }
    }
    labels.contains(&1.0).then_some((points, labels))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reverse_rectangle_and_degenerate_drag() {
        let pts = [Vec2::new(90., 70.), Vec2::new(10., 12.)];
        assert_eq!(rectangle(&pts).unwrap(), vec![pts[1], pts[0]]);
        assert!(rectangle(&pts[..1]).is_none());
    }
    #[test]
    fn concave_lasso_excludes_notch() {
        let shape = [(0., 0.), (10., 0.), (10., 8.), (20., 8.), (20., 0.), (30., 0.), (30., 10.), (0., 10.)].map(|(x, y)| Vec2::new(x, y));
        let (points, labels) = lasso(&shape).unwrap();
        assert!(labels.contains(&0.0));
        for (p, label) in points.iter().zip(labels) {
            assert_eq!(label == 0.0, p.y < 8. && p.x > 10. && p.x < 20.);
        }
    }
}
