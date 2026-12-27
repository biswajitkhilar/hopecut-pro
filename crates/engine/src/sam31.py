"""Local SAM 3.1 interactive video worker. One isolated process per editing job."""
import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import onnxruntime as ort

cv.setNumThreads(2)


def graph(path, accelerated):
    # Dynamic prompt sizes can crash older DirectML drivers. Only submit
    # the encoder and fixed six-frame tracking graph to DirectML.
    opts = ort.SessionOptions()
    opts.enable_mem_pattern = False
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.intra_op_num_threads = 4
    opts.log_severity_level = 3
    if accelerated and "DmlExecutionProvider" in ort.get_available_providers():
        try:
            return ort.InferenceSession(str(path), opts, providers=["DmlExecutionProvider"])
        except (RuntimeError, ValueError, ort.capi.onnxruntime_pybind11_state.Fail):
            pass
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def infer(model, inputs):
    return dict(zip((o.name for o in model.get_outputs()), model.run(None, inputs)))


def edge(rgb, logits):
    """Colour-guided local regression in the uncertain edge band."""
    raw = np.clip(0.5 + logits * 0.44, 0, 1)
    # The most informative channel varies at skin, finger and rim boundaries.
    # Penalise unreliable channels when they have little contrast in a window.
    def smooth(x):
        return cv.boxFilter(x, -1, (11, 11), borderType=cv.BORDER_REFLECT)
    mean = smooth(raw)
    weighted = mean * 0.02
    total = np.full_like(raw, 0.02)
    for ch in cv.split(rgb):
        guide = ch.astype(np.float32) / 255
        mu = smooth(guide)
        var = np.maximum(smooth(guide * guide) - mu * mu, 0)
        cov = smooth(raw * guide) - mean * mu
        slope = cov / (var + 0.0005)
        prediction = smooth(slope) * guide + smooth(mean - slope * mu)
        weight = np.abs(cov) / (np.sqrt(var) + 0.02)
        weighted += prediction * weight
        total += weight
    guided = weighted / total
    # Retain narrow high-confidence structures even when the window
    # straddles both sides of a finger or a spoke.
    return np.clip((guided * 0.76 + raw * 0.24 - 0.19) / 0.62, 0, 1)


def agreement(a, b):
    return np.count_nonzero(a & b) / max(1, np.count_nonzero(a | b))


def prompt_mask(decoder, features, points, size):
    pts = np.array(list(points) + [[0, 0, 4]], np.float32)
    feeds = {key.removeprefix("interactive_"): val for key, val in features.items()
             if key.startswith("interactive_")}
    feeds["prompt_coords"] = np.ascontiguousarray(pts[None, :, :2])
    feeds["prompt_types"] = np.eye(5, dtype=np.float32)[pts[:, 2].astype(int)][None]
    result = infer(decoder, feeds)
    scores = result["ious"].flatten().copy()
    masks = result["masks"][0].astype(np.float32)
    if not np.isfinite(scores).all() or not np.isfinite(masks).all():
        raise ValueError("Invalid object prediction")
    # Prefer the candidate satisfying the actual positive and negative clicks.
    h, w = masks.shape[-2:]
    for x, y, label in points:
        if label in (0, 1):
            hit = masks[:, min(h - 1, int(y*h)), min(w - 1, int(x*w))] > 0
            scores -= (hit != bool(label)) * (0.6 / max(1, len(points)))
    return cv.resize(masks[np.argmax(scores)], size)


class Subject:
    def __init__(self, seed, features, logits):
        mask = cv.resize((logits > 0).astype(np.float32), (576, 576))
        self.prompt = infer(seed, {
            "interactive_lowres": features["interactive_lowres"].astype(np.float16),
            "video_lowres": features["video_lowres"].astype(np.float16),
            "mask": ((mask * 2 - 1) * 1024).astype(np.float16)[None, None],
        })
        self.bank = {k.replace("prompt_", "frame_"): v for k, v in self.prompt.items()}
        self.first = True
        self.mask = np.clip(logits, -5, 5)
        self.missing = 0
        self.score = 1.0

    def update(self, models, features, propagated, reliable):
        model = models[int(self.bank["frame_image"].shape[1] == 6)]
        out = infer(model, {**features, **self.prompt, **self.bank})
        score = float(out["scores"].item())
        raw = out["masks"][0, 0].astype(np.float32)
        if not np.isfinite(score) or not np.isfinite(raw).all():
            raise ValueError("Invalid tracking prediction")
        self.score = score
        now = cv.resize(raw, self.mask.shape[::-1])
        previous = propagated > 0
        supported = previous & reliable
        support = np.count_nonzero(supported) / max(1, np.count_nonzero(previous))
        overlap = agreement(now > 0, previous)
        if score <= 0 or not np.any(now > 0):
            # Bridge a short score dropout only where motion and the current
            # frame agree. Do not feed extrapolated pixels back to the model.
            self.missing += 1
            if self.missing <= 2 and support > 0.75:
                self.mask = np.where(reliable, propagated, -5)
            else:
                self.mask.fill(-5)
            return
        # Reject an unsupported switch during a crossing. Keep the clean
        # memory for reacquisition, without painting the occluded object.
        if score < 2 and self.missing == 0 and support > 0.8 and overlap < 0.12:
            self.mask = np.where(reliable, propagated, -5)
            self.missing = 1
            return
        if overlap > 0.35 and not self.missing:
            # Current logits have priority. Flow only steadies soft edges.
            weight = np.where(reliable & (np.abs(now) < 2), 0.30, 0).astype(np.float32)
            now = (1 - weight) * now + weight * propagated
        self.mask = np.clip(now, -5, 5)
        self.missing = 0
        if score > 1 or self.first or overlap > 0.4:
            self.bank = {"frame_" + k: out["next_" + k if self.first else "frame_" + k + "_bank"]
                         for k in ("image", "memory", "pointer")}
            self.first = False


class RotatingDetail:
    """Register selected thin parts on a wheel turning about a fixed axle."""
    @classmethod
    def create(cls, rgb, masks):
        # A single subject may span multiple prompts including its attachments.
        union = np.maximum.reduce(masks) > 0
        for mask in [union, *masks]:
            rings, _ = cv.findContours((mask > 0).astype(np.uint8), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
            for ring in sorted(rings, key=cv.contourArea, reverse=True)[:4]:
                (x, y), r = cv.minEnclosingCircle(ring)
                if r < 48 or cv.contourArea(ring) < 0.80*np.pi*r*r:
                    continue
                if min(x, y, rgb.shape[1]-x, rgb.shape[0]-y) < r:
                    continue
                disk = np.zeros_like(union, np.uint8)
                cv.drawContours(disk, [ring], 0, 1, -1)
                parts = disk & union.astype(np.uint8)
                fraction = cv.countNonZero(parts)/cv.countNonZero(disk)
                if not 0.25 < fraction < 0.93:
                    continue
                return cls(rgb, parts, (x, y), r)
        return None

    def __init__(self, rgb, parts, center, radius):
        self.center = center
        self.radius = radius
        self.parts = parts
        self.angle = 0.
        self.missed = 0
        a, r = np.meshgrid(np.arange(360)*np.pi/180, np.linspace(0.16, 0.62, 42)*radius)
        self.grid = np.stack((center[0]+r*np.cos(a), center[1]+r*np.sin(a)), 2).astype(np.float32)
        r = np.linspace(.825, .96, 19)[:, None]*radius
        self.band = np.stack((center[0]+r*np.cos(a[:1]), center[1]+r*np.sin(a[:1])), 2).astype(np.float32)
        mark = self.rim(rgb)
        self.stripe = int(np.argmax(mark))
        self.contrast = float(mark[self.stripe])
        self.speed = 0.
        self.source = "reference"
        self.origin = self.polar(rgb).conj()
        self.energy = np.linalg.norm(self.origin)

    def polar(self, rgb):
        disk = cv.remap(rgb, self.grid, None, cv.INTER_LINEAR).astype(np.float32)
        gray = cv.cvtColor(disk, cv.COLOR_RGB2GRAY)
        red, green, blue = cv.split(disk)
        features = np.vstack([np.clip(red-green-24, 0, 110)*1.5, np.clip(blue-red-20, 0, 122),
                              np.clip(green-red-20, 0, 122), np.clip(gray-cv.GaussianBlur(gray, (21, 9), 5), -32, 32)])
        features -= features.mean(axis=1, keepdims=True)
        return np.fft.rfft(features, axis=1)

    def attachments(self, rgb, model):
        """Find a pair of isolated, matching tabs next to the spokes."""
        x, y = self.center
        r = self.radius
        left, top, size = int(x-r), int(y-r), int(2*r)
        crop = rgb[top:top+size, left:left+size]
        region = self.parts[top:top+size, left:left+size]
        features = model.encode(crop)
        candidates = []
        for a in np.deg2rad(np.arange(0, 360, 12)):
            u, v = .5+.315*np.cos(a), .5+.315*np.sin(a)
            px, py = int(u*size), int(v*size)
            if region[py, px]:
                continue
            logits = prompt_mask(model.decoder, features, [[u, v, 1], [.5, .5, 0]], (size, size))
            count, labels, stats, centers = cv.connectedComponentsWithStats((logits > 0).astype(np.uint8))
            label = labels[py, px]
            if not label:
                continue
            area = stats[label, cv.CC_STAT_AREA]
            if not .004*size**2 < area < .028*size**2:
                continue
            part = labels == label
            if np.mean(region[part]) > .15:
                continue
            vector = (centers[label] - size/2)/r
            if not .46 < np.linalg.norm(vector) < .82:
                continue
            rect = cv.minAreaRect(cv.findNonZero(part.astype(np.uint8)))
            lo, hi = sorted(rect[1])
            if hi < 1.55*lo or hi > .62*r:
                continue
            for item in candidates:
                if agreement(item[0], part) > .65:
                    item[1] += 1
                    break
            else:
                candidates.append([part, 1, vector, area])
        # Agreement between different prompts helps reject through-holes,
        # isolated background patches and bright reflections.
        pairs = [(min(a[1], b[1]), i, j)
                 for i, a in enumerate(candidates) for j, b in enumerate(candidates[:i])
                 if a[2] @ b[2] < -.12 and .55 < a[3]/b[3] < 1.8]
        if pairs:
            votes, i, j = max(pairs)
            if votes >= 2:
                for k in (i, j):
                    tab = cv.dilate(candidates[k][0].astype(np.uint8), np.ones((3, 3), np.uint8))
                    region[tab != 0] = 1
                radius = max(1, round(.012*r))
                region[:] = cv.morphologyEx(region, cv.MORPH_CLOSE, np.ones((2*radius+1,)*2, np.uint8))
                return True
        return False

    @classmethod
    def reference(cls, model, first, last, groups, alpha):
        if last is None or last.shape != first.shape or not groups:
            return None
        if any(all(p[2] == 0 for p in group) for group in groups):
            return None
        features = model.encode(last)
        for group in groups[:4]:
            if not group:
                continue
            prediction = prompt_mask(model.decoder, features, group, last.shape[:2][::-1])
            wheel = cls.create(last, [prediction])
            if wheel is None or np.mean(alpha[wheel.parts > 0] > .5) < .68:
                continue
            wheel.missed = 2
            if wheel.align(first) is None:
                continue
            if wheel.attachments(last, model):
                return wheel
        return None

    def rim(self, rgb):
        """Prominence of narrow bright marks across the outer rim."""
        band = cv.remap(rgb, self.band, None, cv.INTER_LINEAR)
        light = np.min(band, axis=2).mean(axis=0)
        contrast = light - np.maximum(np.roll(light, 8), np.roll(light, -8))
        return sum(np.roll(contrast, d) for d in range(-2, 3))/5

    def align(self, rgb):
        live = self.polar(rgb)
        corr = np.fft.irfft((live*self.origin).sum(0))
        offsets = (np.arange(360)-self.angle+180) % 360-180
        maximum = int(np.argmax(corr))
        limit = self.missed < 2
        if limit and abs(offsets[maximum]) > 27:
            maximum = int(np.argmax(np.where(abs(offsets) <= 27, corr, -np.inf)))
        score = corr[maximum]*180/max(1., self.energy*np.linalg.norm(live))
        strength = corr[maximum]/max(1., corr.std())
        self.source = "hub"
        residual = abs(offsets-self.speed)
        if score < 0.16 or strength < 2.0:
            # An occluding hand often hides the hub but leaves the narrow
            # reference stripe visible. Require contrast AND motion continuity.
            mark = np.roll(self.rim(rgb), -self.stripe)
            support = np.where((residual <= 18) & (abs(offsets) <= 24), mark - 0.10*residual**2, -np.inf)
            pick = int(np.argmax(support))
            if limit and self.contrast >= 32 and support[pick] >= 27 and mark[pick] >= mark.max()*0.7:
                maximum = pick
                self.source = "rim"
            elif limit and score >= .075 and strength >= 2.2:
                # Two weaker observations may still agree with the predicted turn.
                z = corr/max(1., corr.std())
                joint = z + np.clip(mark, 0, 50)*0.038 - 0.048*residual**2
                maximum = int(np.argmax(joint))
                if z[maximum] < 0.85 or joint[maximum] < 1.35:
                    self.source = "unresolved"
                    self.missed += 1
                    return None
                self.source = "motion+hub"
            else:
                self.source = "unresolved"
                self.missed += 1
                return None
        self.speed = 0.7*offsets[maximum] + 0.3*self.speed if limit else 0.
        self.missed = 0
        self.angle = maximum
        return cv.getRotationMatrix2D(self.center, -self.angle, 1.)

    def restore(self, rgb, alpha):
        matrix = self.align(rgb)
        if matrix is None:
            return alpha
        warped = cv.warpAffine(self.parts, matrix, alpha.shape[::-1], flags=cv.INTER_NEAREST)
        visible = (alpha > 0.5).astype(np.uint8)
        if cv.countNonZero(warped & visible) < 0.78*cv.countNonZero(warped):
            return alpha
        # Preserve openings and require attachment to a currently visible part.
        span = max(3, round(self.radius*0.32))
        near = cv.dilate(visible, np.ones((2*span+1,)*2, np.uint8))
        detail = cv.erode(warped & near, np.ones((3, 3), np.uint8))
        return np.maximum(alpha, cv.GaussianBlur(detail.astype(np.float32), (5, 5), 1))


class StationaryDetail:
    """Recover stable surfaces when a neighbouring selection crosses them."""
    def __init__(self, rgb, alpha):
        self.frames = 0
        self.reference = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY).astype(np.float32)
        self.support = alpha.copy()
        self.history = alpha.copy()
        self.appearance = self.reference.copy()
        self.chroma = cv.cvtColor(rgb, cv.COLOR_RGB2YCrCb)[:, :, 1:].astype(np.float32)
        self.deviation = np.zeros_like(alpha)
        self.radius = max(1, round(min(alpha.shape)/540))

    def restore(self, rgb, alpha):
        # Learn only from raw model output. Repaired pixels must never reinforce
        # themselves. A long history protects against momentary occlusions.
        gray = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
        self.frames += 1
        rate = max(0.012, 1 / (self.frames + 1))
        delta = cv.absdiff(gray, cv.convertScaleAbs(self.reference))
        confident = cv.compare(alpha, 0.8, cv.CMP_GT)
        cv.accumulateWeighted(delta, self.deviation, rate, mask=confident)
        cv.accumulateWeighted(gray, self.reference, rate, mask=confident)
        # Forget a stable surface more slowly than a new prediction is acquired.
        cv.accumulateWeighted(alpha, self.support, rate)
        slow = max(.002, 1/(self.frames+1))
        cv.accumulateWeighted(alpha, self.history, slow)
        cv.accumulateWeighted(gray, self.appearance, slow, mask=confident)
        chroma = np.ascontiguousarray(cv.cvtColor(rgb, cv.COLOR_RGB2YCrCb)[:, :, 1:])
        cv.accumulateWeighted(chroma, self.chroma, slow, mask=confident)
        if self.frames < 12 or not cv.countNonZero(confident):
            return alpha
        r = self.radius
        stable = (self.support > 0.64) & (self.deviation < 12)
        # Reject moving edges and background revealed by a departing object.
        same = ((delta < 19) & stable) | ((self.history > .78) & (delta < 28) & (self.deviation < 16))
        local = cv.blur(same.astype(np.float32), (15*r, 15*r))
        near = cv.dilate(confident, np.ones((112*r+1,)*2, np.uint8))
        restore = (same & (local > 0.52) & (near > 0)).astype(np.uint8)
        if self.frames > 90:
            # Use the longer appearance history if the immediate reference
            # was itself occluded. Avoid reinstating unrelated moving areas.
            intact = ((cv.absdiff(gray, cv.convertScaleAbs(self.appearance)) < 36)
                      & (self.history > .83)).astype(np.uint8)
            patch = cv.blur(intact.astype(np.float32), (23*r, 23*r))
            restore |= intact & ((patch > .47) & (near > 0)).astype(np.uint8)
            restore = cv.morphologyEx(restore, cv.MORPH_CLOSE, np.ones((6*r+1,)*2, np.uint8))
        restore = cv.morphologyEx(restore, cv.MORPH_OPEN, np.ones((2*r+1,)*2, np.uint8))
        # A moving hand can reveal a desk of nearly identical brightness.
        cr, cb = cv.split(cv.absdiff(chroma, cv.convertScaleAbs(self.chroma)))
        restore[cv.max(cr, cb) > 12] = 0
        # Retain clean boundaries without reinstating an entire old silhouette.
        return np.maximum(alpha, cv.GaussianBlur(restore.astype(np.float32), (2*r+1,)*2, 0))


class Crossing:
    """Reconnect contrasting fragments when multiple selected subjects overlap."""
    @staticmethod
    def bins(rgb):
        _, cr, cb = cv.split(cv.cvtColor(rgb, cv.COLOR_RGB2YCrCb))
        return cr.astype(np.int32) * 256 + cb

    def __init__(self, rgb, alpha):
        self.stationary = StationaryDetail(rgb, alpha)
        idx = self.bins(rgb)
        core = cv.erode((alpha > 0.8).astype(np.uint8), np.ones((5, 5), np.uint8))
        fg = np.bincount(idx[core > 0], minlength=256*256)
        bg = np.bincount(idx[alpha < 0.1], minlength=fg.size)

        def density(values):
            return cv.boxFilter(values.reshape(256, 256).astype(np.float32), -1, (9, 9), normalize=False)
        fg, bg = density(fg), density(bg)
        distinct = (fg > 12*(bg+2)) & (fg > alpha.size * 0.004)
        self.colours = (cv.dilate(distinct.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
                        & (bg < alpha.size * 0.003)).ravel()
        # Use a wider colour tolerance only over surfaces already observed
        # behind moving foreground, not across the surrounding scene.
        expanded = cv.dilate(distinct.astype(np.uint8), np.ones((25, 25), np.uint8))
        self.extension = ((expanded > 0) & (bg < alpha.size*.025)).ravel()
        u, v = np.indices((256, 256)) - 128
        self.faded = ((expanded > 0) & (u*u+v*v >= 12*12)).ravel()
        self.scale = max(1, round(min(alpha.shape)/540))

    def recover(self, rgb, alpha):
        alpha = self.stationary.restore(rgb, alpha)
        selected = (alpha > 0.5).astype(np.uint8)
        n = cv.countNonZero(selected)
        if not n:
            return alpha
        # Grow only a distinctive seed colour that is still in this selection.
        bins = self.bins(rgb)
        unique = self.colours[bins].astype(np.uint8)
        r = self.scale
        size = (2*r+1,)*2
        unique = cv.morphologyEx(unique, cv.MORPH_OPEN, np.ones(size, np.uint8))
        unique = cv.morphologyEx(unique, cv.MORPH_CLOSE, np.ones((6*r+1,)*2, np.uint8))
        near = cv.dilate(unique & selected, np.ones((24*r+1,)*2, np.uint8))
        if not cv.countNonZero(near):
            return alpha
        count, labels, stats, _ = cv.connectedComponentsWithStats(unique)
        hits = np.bincount(labels[near > 0], minlength=count)
        inside = np.bincount(labels[selected > 0], minlength=count)
        areas = stats[:, cv.CC_STAT_AREA]
        allowed = ((hits > 10*r*r) & (areas - inside < n * 0.08) & (areas > 40*r*r))
        # Exclude background patches extending away from the subject.
        far = cv.dilate(selected, np.ones((128*r+1,)*2, np.uint8)) == 0
        allowed[labels[far]] = False
        border = np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
        allowed[border] &= inside[border] > areas[border]*0.65
        allowed[0] = False
        # Only repair gaps inside the selected group. A similarly coloured
        # background behind a fingertip must not grow beyond the silhouette.
        contours, _ = cv.findContours(selected, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        hull = cv.convexHull(np.concatenate(contours))
        interior = np.zeros_like(selected)
        cv.fillConvexPoly(interior, hull, 1)
        # A crossing can temporarily shrink the current convex hull through
        # fingertips. Permit extensions backed by previously observed surfaces.
        backing = (self.stationary.support > 0.6).astype(np.uint8)
        interior |= cv.dilate(backing, np.ones((6*r+1,)*2, np.uint8))
        add = allowed[labels].astype(np.uint8) & interior
        if self.stationary.frames > 24:
            anchor = ((self.stationary.history > .82) & (self.stationary.deviation < 26)).astype(np.uint8)
            reach = max(4, round(min(alpha.shape)*.155))
            vicinity = cv.dilate(anchor, np.ones((2*reach+1,)*2, np.uint8))
            light = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
            change = cv.absdiff(light, cv.convertScaleAbs(self.stationary.appearance)) > 28
            extra = (self.extension[bins] | (self.faded[bins] & change)).astype(np.uint8) & vicinity
            extra &= cv.dilate(unique, np.ones((25*r+1,)*2, np.uint8))
            extra = cv.morphologyEx(extra, cv.MORPH_OPEN, np.ones((4*r+1,)*2, np.uint8))
            extra = cv.morphologyEx(extra, cv.MORPH_CLOSE, np.ones((6*r+1,)*2, np.uint8))
            _, parts, stats, _ = cv.connectedComponentsWithStats(extra)
            touches = np.bincount(parts[(near & vicinity) != 0], minlength=len(stats))
            valid = (touches >= 16*r*r) & (stats[:, cv.CC_STAT_AREA] > 60*r*r)
            # Fingers can be visible through an opening, disconnected from
            # the palm. Require both a strong colour vote and nearby support.
            strong = np.bincount(parts[(unique & interior) != 0], minlength=len(stats))
            close = cv.dilate(near, np.ones((64*r+1,)*2, np.uint8))
            adjacent = np.bincount(parts[close > 0], minlength=len(stats))
            valid |= ((strong > 35*r*r) & (adjacent > 35*r*r)
                      & (stats[:, cv.CC_STAT_AREA] < n*.025))
            valid[0] = False
            add |= valid[parts].astype(np.uint8)
        # Preserve the full contour on a supported crossing, including fine
        # gaps between restored parts that the motion mask already covers.
        if self.stationary.frames > 90:
            inside = (self.stationary.history > .84).astype(np.uint8)
            connected = cv.morphologyEx(add | selected, cv.MORPH_CLOSE, cv.getStructuringElement(cv.MORPH_ELLIPSE, (14*r+1,)*2))
            add |= connected & inside
        # Close very thin cracks between selected surfaces, preserving openings.
        joined = cv.morphologyEx(add | selected, cv.MORPH_CLOSE,
                                 cv.getStructuringElement(cv.MORPH_ELLIPSE, (6*r+1,)*2))
        cracks = cv.erode(joined, np.ones(size, np.uint8)) & (1-selected)
        add |= cracks & cv.dilate(add, np.ones((16*r+1,)*2, np.uint8))
        if cv.countNonZero(add & (1-selected)) > n * 0.12:
            return alpha
        return np.maximum(alpha, cv.GaussianBlur(add.astype(np.float32), size, 0))


class LocalTracker:
    def __init__(self, root, gpu=True):
        self.root = Path(root)
        self.gpu = gpu
        self.encoder = graph(self.root / "encoder-fp16-504-tracking.onnx", gpu)
        self.decoder = graph(self.root / "interactive-504.onnx", False)
        self.seed = None
        self.flow = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_FAST)
        self.subjects = []

    def encode(self, rgb):
        square = cv.resize(rgb, (504, 504), interpolation=cv.INTER_AREA)
        return infer(self.encoder, {"rgb": np.ascontiguousarray(square.transpose(2, 0, 1)[None], np.float32)})

    def begin(self, rgb, groups, path=(), tracking=True, endpoint=None):
        h, w = rgb.shape[:2]
        features = self.encode(rgb)
        masks = []
        if path:
            area = np.zeros((h, w), np.uint8)
            poly = np.rint(np.asarray(path) * [w, h]).astype(np.int32)
            cv.fillPoly(area, [poly], 1)
            masks.append(np.where(area, 5.0, -5.0).astype(np.float32))
        for points in groups:
            if not points:
                continue
            subtract = all(p[2] == 0 for p in points)
            if subtract:
                points = [[x, y, 1] for x, y, _ in points]
            prediction = prompt_mask(self.decoder, features, points, (w, h))
            if subtract:
                masks = [np.minimum(m, -prediction) for m in masks]
            else:
                masks.append(prediction)
        masks = [m for m in masks if np.any(m > 0)]
        if not masks:
            raise ValueError("No visible object. Click farther inside the subject.")
        if tracking:
            if self.seed is None:
                self.seed = graph(self.root / "tracking-seed.onnx", False)
                self.models = [graph(self.root / "tracking-step.onnx", False),
                               graph(self.root / "tracking-step-fixed.onnx", self.gpu)]
            self.subjects = [Subject(self.seed, features, m) for m in masks]
            self.gray = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
            self.grid = np.indices((h, w), dtype=np.float32)[::-1].transpose(1, 2, 0)
            self.age = 0
            self.anchor = True
        alpha = edge(rgb, np.maximum.reduce(masks))
        if tracking:
            self.crossing = Crossing(rgb, alpha) if len(masks) > 1 else None
            self.motion_alpha = alpha
            self.rotating = RotatingDetail.reference(self, rgb, endpoint, groups, alpha)
            if self.rotating is not None:
                alpha = self.rotating.restore(rgb, alpha)
            else:
                self.rotating = RotatingDetail.create(rgb, masks)
        return alpha

    def refresh_needed(self, dense, reliable, delta):
        if dense or self.age >= 12 or any(s.missing in (1, 2) for s in self.subjects):
            return True
        speed = cv.magnitude(delta[:, :, 0], delta[:, :, 1])
        confidence = np.mean(reliable)
        if confidence < .92 or np.mean(speed > 6) > .035:
            return True
        # Limit the gap to five frames in moving shots. Use a longer
        # interval only when the current image agrees with the flow.
        return self.age >= 5 and (confidence < .985 or np.mean(speed > 1.5) > .015)

    def step(self, rgb, dense=False):
        gray = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
        h, w = gray.shape
        if gray.shape != self.gray.shape:
            raise ValueError("Frame dimensions changed while tracking")
        # Backward flow samples the previous silhouette at current-frame pixels.
        half = (max(16, w // 2), max(16, h // 2))
        delta = self.flow.calc(cv.resize(gray, half), cv.resize(self.gray, half), None)
        shift = cv.resize(delta, (w, h))
        shift[:, :, 0] *= w / half[0]
        shift[:, :, 1] *= h / half[1]
        field = self.grid + shift
        old = cv.remap(self.gray, field, None, cv.INTER_LINEAR)
        reliable = cv.absdiff(old, gray) < 22
        self.age += 1
        self.anchor = self.refresh_needed(dense, reliable, delta)
        if self.anchor:
            self.age = 0
            features = {k.removeprefix("video_"): v.astype(np.float16)
                        for k, v in self.encode(rgb).items() if k.startswith("video_")}
        for s in self.subjects:
            warped = cv.remap(s.mask, field, None, cv.INTER_LINEAR, borderValue=-5)
            if self.anchor:
                s.update(self.models, features, warped, reliable)
            else:
                s.mask = warped
        self.gray = gray
        if not self.anchor and np.mean(reliable) >= .985:
            # Do not repeat the colour and overlap analysis on a steady
            # frame. Move the corrected boundary, keeping the per-object
            # logits above independent of this short-lived approximation.
            alpha = cv.remap(self.motion_alpha, field, None, cv.INTER_LINEAR)
        else:
            alpha = edge(rgb, np.maximum.reduce([s.mask for s in self.subjects]))
            if self.crossing is not None:
                alpha = self.crossing.recover(rgb, alpha)
        self.motion_alpha = alpha
        return self.rotating.restore(rgb, alpha) if self.rotating is not None else alpha


def smooth_loop(points, sigma):
    """Smooth along a closed boundary without a seam at its first vertex."""
    pad = int(np.ceil(sigma*3))
    wrapped = np.pad(points, ((pad, pad), (0, 0)), mode="wrap")
    return cv.GaussianBlur(wrapped, (1, 2*pad+1), sigma)[pad:-pad]


def fine_boundary(rgb, binary, xy, scale, pos, normal):
    h, w = binary.shape
    height, width = rgb.shape[:2]
    # Never let the opposite edge of a narrow part attract this boundary.
    radius = min(20, max(5, round(5*float(scale.min()))))
    steps = np.arange(-radius-3, radius+4, dtype=np.float32)
    field = pos[:, None, :] + normal[:, None, :]*steps[None, :, None]
    sample = cv.remap(rgb, field, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
    sample = cv.GaussianBlur(sample.astype(np.float32), (5, 3), 1.05)
    delta = sample[:, 6:] - sample[:, :-6]
    centre = sample[:, -4:].mean(axis=1) - sample[:, :4].mean(axis=1)
    contrast = np.linalg.norm(centre, axis=1, keepdims=True)
    direction = centre/np.maximum(contrast, 1)
    strength = np.sum(delta*direction[:, None, :], axis=2)
    # Favour the nearest consistent colour transition. Ambiguous or flat
    # neighbourhoods keep the shape supplied by the video tracker.
    score = strength * np.exp(-.85*(steps[3:-3]/radius)**2)
    best = np.argmax(score, axis=1)
    peak = score[np.arange(len(best)), best]
    probe = (field[:, [2, -3]]+.5)/scale-.5
    sides = cv.remap(binary, probe, None, cv.INTER_NEAREST, borderMode=cv.BORDER_REPLICATE)
    valid = (sides[:, 0] == 0) & (sides[:, 1] != 0)
    confidence = np.clip((peak-10)/30, 0, 1)*np.clip((contrast[:, 0]-15)/30, 0, 1)*valid
    distance = (best-radius).astype(np.float32)
    moments = smooth_loop(np.column_stack((confidence*distance, confidence)), 2.1)
    offset = moments[:, 0] / np.maximum(.78, moments[:, 1])
    aligned = smooth_loop(pos + normal*offset[:, None], .78)
    aligned[xy == 0] = 0
    at_limit = xy == [w-1, h-1]
    return np.where(at_limit, np.float32([width-1, height-1]), aligned), np.mean(peak > 14)


def normals(points):
    tangent = np.roll(points, -2, axis=0) - np.roll(points, 2, axis=0)
    n = tangent[:, ::-1]*np.float32([1, -1])
    return n/np.maximum(np.linalg.norm(n, axis=1, keepdims=True), .001)


def refine_band(rgb, binary, pos, scale, stride, coarse):
    # Unroll the narrow region around each contour. Rows follow the curve,
    # columns go from background to foreground. Never step over thin parts.
    n = normals(smooth_loop(pos, 3 if coarse else 1.4))
    r = 15 if coarse else 12
    steps = np.arange(-r-5, r+6, dtype=np.float32)
    field = pos[:, None] + n[:, None]*(stride*steps)[None, :, None]
    probe = (field[:, [2, -3]]+.5)/scale-.5
    sides = cv.remap(binary, probe, None, cv.INTER_NEAREST, borderMode=cv.BORDER_REPLICATE)
    valid = (sides[:, 0] == 0) & (sides[:, 1] != 0)
    strip = cv.remap(rgb, field, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
    strip = cv.GaussianBlur(strip.astype(np.float32), (5, 7), .94, sigmaY=1.55)
    # RGB estimate of coverage along the trimap. Both endpoint colours are
    # local estimates, conditioned on the adjacent foreground and background.
    bg = strip[:, :5].mean(axis=1)
    fg = strip[:, -5:].mean(axis=1)
    colour = fg-bg
    contrast = np.linalg.norm(colour, axis=1, keepdims=True)
    direction = colour/np.maximum(contrast, 1)
    projection = np.einsum('ijk,ik->ij', strip, direction)
    shift = np.einsum('ij,ij->i', (fg+bg)*.5, direction)
    projection -= shift[:, None]
    # A transition must persist over a wider interval than a single highlight.
    above = np.maximum(projection - .5*contrast, 0).max(axis=1)
    projection = np.minimum(projection, .57*contrast)
    near = projection[:, 7:-3]-projection[:, 3:-7]
    far = projection[:, 10:]-projection[:, :-10]
    balance = np.abs(projection[:, 10:]+projection[:, :-10])
    # Require a crossing of the midpoint. A second edge entirely within
    # the foreground (e.g. a reflection) must not pull the cutout inwards.
    mid = projection[:, 5:-5]
    ratio = (2*np.abs(mid)+.45*balance)/(contrast+12)
    quiet = np.maximum(0, np.minimum(projection[:, 10:], -projection[:, :-10]))
    quality = np.maximum(.45*near + .22*far + .74*quiet, 0)/(1+2*ratio**2)
    score = quality*np.exp(-1.1*(steps[5:-5]/r)**2)
    best = np.argmax(score, axis=1)
    peak = score[np.arange(len(best)), best]
    # Downweight profiles with many stronger interior transitions.
    reversal = np.maximum(-np.diff(projection, axis=1), 0).sum(axis=1)
    reversal += np.maximum(0, above-contrast[:, 0])*.14
    coherent = np.clip(1.4 - 2.1*reversal/(contrast[:, 0]+16), 0, 1)
    # Neighbours on both sides of the seam vote on the displacement.
    threshold = 18 if coarse else 8
    confidence = np.clip((peak-threshold)/(threshold*1.8), 0, 1)
    confidence *= valid*np.clip((contrast[:, 0]-threshold)/(threshold*2), 0, 1)
    confidence *= coherent if coarse else .5+.5*coherent
    dist = (best-r).astype(np.float32)*stride
    votes = smooth_loop(np.column_stack((confidence*dist, confidence)), 4.1 if coarse else 2)
    offset = votes[:, 0]/np.maximum(.72, votes[:, 1])
    return pos + n*offset[:, None]


def fit_ring(rgb, binary, ring):
    h, w = binary.shape
    height, width = rgb.shape[:2]
    scale = np.float32([width/w, height/h])
    xy = ring[:, 0].astype(np.float32)
    shape = smooth_loop(xy, .95)
    inward = normals(shape)
    pos = (shape + .5 - inward*.43)*scale - .5
    base, support = fine_boundary(rgb, binary, xy, scale, pos, inward)
    # Low area per contour point indicates a thin island or opening.
    if len(xy) < 80 or cv.contourArea(ring) < 10*len(xy):
        return base, support

    # Allow a wider search only on arcs with a clear interior and exterior.
    # Blend back to the narrow fit near corners, parallel strands and gaps.
    direction = normals(smooth_loop(shape, 3))
    steps = np.float32([-15, -9, -5, -2, 2, 5, 9, 15])
    points = shape[:, None] + direction[:, None]*steps[None, :, None]
    sides = cv.remap(binary, points, None, cv.INTER_NEAREST, borderMode=cv.BORDER_REPLICATE)
    clear = (sides[:, :4].sum(axis=1) == 0) & (sides[:, 4:].sum(axis=1) == 4)
    probes = (points[:, [0, -1]]+.5)*scale-.5
    colours = cv.remap(rgb, probes, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
    contrast = np.linalg.norm(colours[:, 0].astype(np.float32)-colours[:, 1], axis=1)
    evidence = np.clip((contrast-18)/36, 0, 1)*clear
    weight = np.clip((smooth_loop(evidence[:, None], 2.5)-.25)/.60, 0, 1)
    if not np.any(weight):
        return base, support
    spacing = scale.min()
    drift = smooth_loop(pos, 4.5)-pos
    pos += drift*np.minimum(1, 2*spacing/np.maximum(.001, np.linalg.norm(drift, axis=1, keepdims=True)))
    pos = refine_band(rgb, binary, pos, scale, spacing, True)
    pos = refine_band(rgb, binary, smooth_loop(pos, 2.1), scale, spacing/3, False)
    aligned = smooth_loop(pos, 1.35)
    aligned[xy == 0] = 0
    at_limit = xy == [w-1, h-1]
    aligned = np.where(at_limit, np.float32([width-1, height-1]), aligned)
    return base + (aligned-base)*weight, support


def native_matte(rgb, alpha):
    """Snap a coarse silhouette to source detail with subpixel coverage."""
    binary = (alpha >= .5).astype(np.uint8)
    rings, tree = cv.findContours(binary, cv.RETR_CCOMP, cv.CHAIN_APPROX_NONE)
    out = np.zeros(rgb.shape[:2], np.uint8)
    if tree is None:
        return out
    paths = []
    for j, ring in enumerate(rings):
        # Keep narrow fingers and wires. Discard only very small fragments.
        if len(ring) < 6 or cv.contourArea(ring) < 4:
            continue
        if len(ring) >= 32000:
            ring = cv.approxPolyDP(ring, .65, True)
        if len(ring) >= 32000:
            raise ValueError("Too much outline detail. Select a smaller area.")
        vertices, support = fit_ring(rgb, binary, ring)
        # Where selected surfaces cross, isolated highlights can give a
        # hairline crack a few sharp pixels. Require more of its perimeter
        # to agree with the image. Never close a gap open to the exterior.
        if tree[0][j, 3] >= 0:
            fraction = cv.contourArea(ring)/binary.size
            if (fraction < .0002 and support < .35) or (fraction < .0018 and support < .17):
                continue
        paths.append(np.rint(vertices*16).astype(np.int32))
    if paths:
        cv.fillPoly(out, paths, 255, lineType=cv.LINE_AA, shift=4)
        out = cv.GaussianBlur(out, (7, 7), 1.16)
    return out


class EdgeHistory:
    """Reduce edge flicker on still surfaces without altering tracker memory."""
    def __init__(self):
        self.previous = self.mean = None

    def update(self, rgb, alpha):
        h, w = alpha.shape
        # Measure colour motion on a small grid. Dilating it around the edge
        # lets changed pixels clear their history immediately on both sides.
        frame = cv.resize(rgb, (max(1, w//2), max(1, h//2)), interpolation=cv.INTER_AREA)
        if self.previous is None or self.mean.shape != alpha.shape or not np.any(alpha >= .5):
            self.mean = alpha.copy()
        else:
            change = cv.absdiff(frame, self.previous).max(axis=2)
            change = cv.dilate(cv.blur(change, (3, 3)), np.ones((7, 7), np.uint8))
            still = np.clip((12-change.astype(np.float32))/8, 0, 1)
            weight = cv.resize(still, (w, h))*.81
            # Stay close to current evidence even on a flat surface. An
            # object that disappears must not remain as a detached patch.
            near = cv.dilate((alpha >= .5).astype(np.uint8), np.ones((25, 25), np.uint8))
            self.mean = alpha + (self.mean-alpha)*weight*near
        self.previous = frame
        return self.mean


class SourceTracker(LocalTracker):
    """Decode at source size. Keep motion fields and memory bounded separately."""

    @staticmethod
    def analysis_frame(rgb):
        if rgb is None:
            return None
        h, w = rgb.shape[:2]
        ratio = 1280/max(h, w)
        if ratio >= 1:
            return rgb
        size = max(1, round(w*ratio)), max(1, round(h*ratio))
        return cv.resize(rgb, size, interpolation=cv.INTER_AREA)

    def encode(self, rgb):
        # Direct source -> encoder sampling avoids a second downscale. Preserve
        # crop inputs for the separate, higher detail attachment decoder.
        if rgb is self.current:
            rgb = self.source
        elif rgb is self.last:
            rgb = self.endpoint
        return super().encode(rgb)

    def process(self, rgb, request, endpoint=None):
        self.source = rgb
        self.current = self.analysis_frame(rgb)
        if request["op"] == "step":
            alpha = self.step(self.current, dense=request["dense"])
        else:
            self.last = self.analysis_frame(endpoint)
            self.endpoint = endpoint
            alpha = self.begin(self.current, request["groups"], request["path"],
                               request["op"] == "begin", self.last)
            self.last = self.endpoint = None
        if request["op"] != "step" or self.history is None:
            self.history = EdgeHistory()
        if alpha.shape == rgb.shape[:2]:
            return alpha
        alpha = self.history.update(self.current, alpha)
        return native_matte(rgb, alpha).astype(np.float32)/255

    current = last = history = None


def subpixel_outline(alpha, ring):
    """Place editable vertices at half coverage, between pixel centres."""
    h, w = alpha.shape
    x, y = ring[:, 0].T
    here = alpha[y, x]
    dx = alpha[y, np.minimum(x+1, w-1)] - alpha[y, np.maximum(x-1, 0)]
    dy = alpha[np.minimum(y+1, h-1), x] - alpha[np.maximum(y-1, 0), x]
    # Interpolate toward the lower-coverage neighbour on the stronger axis.
    # This also works on the inner edge of a hole (opposite winding).
    sx = np.where(np.abs(dx) >= np.abs(dy), -np.sign(dx), 0).astype(np.int32)
    sy = np.where(np.abs(dx) < np.abs(dy), -np.sign(dy), 0).astype(np.int32)
    outside = alpha[np.clip(y+sy, 0, h-1), np.clip(x+sx, 0, w-1)]
    fraction = np.where(outside < .5, (here-.5)/np.maximum(here-outside, 1e-6), 0)
    points = ring[:, 0].astype(np.float32)
    points[:, 0] += sx*fraction
    points[:, 1] += sy*fraction
    return points[:, None]


def trace(alpha, *, compact=False):
    """Encode filled islands and openings with opposite winding on one path."""
    h, w = alpha.shape
    binary = (alpha >= 0.5).astype(np.uint8)
    native = not compact and max(h, w) > 1280 and alpha.dtype.kind == 'f'
    mode = cv.CHAIN_APPROX_NONE if native else cv.CHAIN_APPROX_SIMPLE
    rings, tree = cv.findContours(binary, cv.RETR_CCOMP, mode)
    if tree is None:
        return []
    result = []
    roots = [i for i, links in enumerate(tree[0]) if links[3] < 0]
    for i in sorted(roots, key=lambda j: cv.contourArea(rings[j]), reverse=True):
        j = i
        while j >= 0:
            area = cv.contourArea(rings[j])
            refine = native and area >= 16
            outline = subpixel_outline(alpha, rings[j]) if refine else rings[j]
            tolerance = .55 if area < 400 else .8
            if compact and area >= 400:
                tolerance = min(1.25, max(.8, max(w, h)/3200))
            simple = cv.approxPolyDP(outline, tolerance, True)
            if area >= 3 and len(simple) >= 3:
                if len(result) + len(simple) + 2 > 8192:
                    if native:
                        return trace(alpha, compact=True)
                    raise ValueError("Too much outline detail. Select a smaller area.")
                part = (simple[:, 0, :].astype(float) + 0.5) / [w, h]
                part[part < [1/w, 1/h]] = 0
                part[part > [1-1/w, 1-1/h]] = 1
                points = part.tolist()
                if result:
                    result.extend([result[0], *points, points[0]])
                else:
                    result = points
            elif j == i:
                break
            j = int(tree[0][j][2 if j == i else 0])
    return result


def serve(root):
    worker = SourceTracker(root)
    cached = None
    endpoint = None
    source = sys.stdin.buffer
    while line := source.readline():
        request = json.loads(line)
        op = request["op"]
        w, h = request["width"], request["height"]
        if not (1 <= w <= 4096 and 1 <= h <= 4096):
            raise ValueError("Unsupported tracking resolution")
        if request["frame"]:
            buf = source.read(w*h*4)
            if len(buf) != w*h*4:
                raise ValueError("Truncated frame")
            rgb = cv.cvtColor(np.frombuffer(buf, np.uint8).reshape(h, w, 4), cv.COLOR_RGBA2RGB)
            cached = None
        if op == "endpoint":
            endpoint = rgb
            print("{}", flush=True)
            continue
        if op == "preview":
            if cached is None:
                cached = worker.encode(rgb)
            pred = prompt_mask(worker.decoder, cached, request["groups"][0], (w, h))
            alpha = edge(rgb, pred)
        else:
            alpha = worker.process(rgb, request, endpoint)
            endpoint = None
        gpu = "DmlExecutionProvider" in worker.encoder.get_providers()
        print(json.dumps({"path": trace(alpha), "gpu": gpu}, allow_nan=False, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    try:
        serve(sys.argv[1])
    except Exception as error:
        print(json.dumps({"error": str(error)[:1200]}), flush=True)
        sys.exit(1)
