"""Local SAM 3.1 interactive video worker. One isolated process per editing job."""
import json
import os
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
                self.tabs = []
                for k in (i, j):
                    isolated = candidates[k][0].astype(np.uint8)
                    self.tabs.append((isolated, (left, top)))
                    tab = cv.dilate(isolated, np.ones((3, 3), np.uint8))
                    region[tab != 0] = 1
                radius = max(1, round(.012*r))
                region[:] = cv.morphologyEx(region, cv.MORPH_CLOSE, np.ones((2*radius+1,)*2, np.uint8))
                self.backing = self.hub_cover(model.decoder, features, region)
                return True
        return False

    @staticmethod
    def hub_cover(decoder, features, region):
        """Look for a stationary cover between the rotating hub and the rim."""
        size = region.shape[0]
        candidates = []
        for height in (.28, .30):
            prompts = [[.5, height, 1], [.5, .13, 0], [.5, .50, 0], [.5, .88, 0]]
            logits = prompt_mask(decoder, features, prompts, (size, size))
            rings, _ = cv.findContours((logits > 0).astype(np.uint8), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
            if not rings:
                return None
            ring = max(rings, key=cv.contourArea)
            x, y, w, h = cv.boundingRect(ring)
            if not (.21*size < w < .55*size and .03*size < h < .16*size and w > 2*h and
                    x < size*.5 < x+w and .19*size < y < .34*size):
                return None
            mask = cv.drawContours(np.zeros_like(region), [ring], 0, 1, -1)
            candidates.append(mask)
        if agreement(*candidates) < .73:
            return None
        mask = candidates[0] | candidates[1]
        if cv.countNonZero(mask & cv.dilate(region, np.ones((11, 11), np.uint8))) < .1*cv.countNonZero(mask):
            return None
        return cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((9, 9), np.uint8))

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
                wheel.has_endpoint = True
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
        # Private evaluation profiles never overwrite or repackage the
        # installed pack. Keep box, multi-point and correction prompts on
        # the standard decoder, including internal attachment detection.
        profile = os.environ.get("HOPECUT_SAM31_PROFILE")
        self.video_root = self.root
        self.click_decoder = self.decoder
        if profile:
            directory = Path(profile)
            required = ("interactive-504.onnx", "tracking-step.onnx", "tracking-step-fixed.onnx")
            if not directory.is_absolute() or not all((directory / file).is_file() for file in required):
                raise ValueError("Choose a complete local SAM 3.1 decoder profile.")
            self.click_decoder = graph(directory / required[0], False)
            self.video_root = directory
        self.seed = None
        self.flow = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_FAST)
        self.subjects = []

    def select(self, features, points, size, *, correction=False):
        single = not correction and len(points) == 1 and points[0][2] == 1
        return prompt_mask(self.click_decoder if single else self.decoder, features, points, size)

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
            prediction = self.select(features, points, (w, h), correction=subtract or bool(path))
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
                self.models = [graph(self.video_root / "tracking-step.onnx", False),
                               graph(self.video_root / "tracking-step-fixed.onnx", self.gpu)]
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


class FixedSurface:
    """Re-query an isolated rigid subject with its entire silhouette in view."""

    @classmethod
    def create(cls, model, last, seed):
        x, y, w, h = cv.boundingRect(seed)
        height, width = seed.shape
        # Exclude clipped subjects, sparse structures and large backgrounds.
        if (min(w, h) < 32 or min(x, y, width-x-w, height-y-h) < 4 or
                w*h > seed.size*.18 or cv.countNonZero(seed) < .55*w*h):
            return None
        pad = round(max(w, h)*.25)
        l, t = max(0, x-pad), max(0, y-pad)
        reg = np.s_[t:y+h+pad, l:x+w+pad]
        crop = last[reg]
        ch, cw = crop.shape[:2]
        # Lift shadows only for this second prediction. Include the mounting
        # surface even when the first frame has a partial occlusion.
        lut = np.uint8(255*(np.arange(256)/255)**.53)
        features = model.encode(cv.LUT(crop, lut))
        def predict(margin):
            p = [[max(0, (x-l-margin*w)/cw), max(0, (y-t-margin*h)/ch), 2],
                 [min(1, (x-l+w*(1+margin))/cw), min(1, (y-t+h*(1+margin))/ch), 3]]
            m = (prompt_mask(model.decoder, features, p, (cw, ch)) > 0).astype(np.uint8)
            rings, _ = cv.findContours(m, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
            if not rings:
                return None
            hull = cv.drawContours(np.zeros_like(m), [max(rings, key=cv.contourArea)], 0, 1, -1)
            if cv.countNonZero(hull & m) < .945*cv.countNonZero(hull):
                return None
            return hull
        wide, check = predict(.13), predict(.07)
        if wide is None or check is None or agreement(wide, check) < .9:
            return None
        original = seed[reg]
        if (cv.countNonZero(wide & original) < .88*cv.countNonZero(original)
                or agreement(wide, original) < .64):
            return None
        return cls(reg, crop, wide)

    def __init__(self, reg, crop, wide):
        self.reg = reg
        self.crop = crop.copy()
        self.mask = wide
        self.area = cv.countNonZero(wide)
        self.region = cv.dilate(wide, np.ones((19, 19), np.uint8))
        ring = max(cv.findContours(wide, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)[0], key=cv.contourArea)
        curve = smooth_loop(ring[:, 0].astype(np.float32), 3.)
        self.curve = curve - normals(curve)*.85
        self.template = None
        self.confirmed = 0

    def fit(self, endpoint, shape):
        # Sample across the contour at the original resolution. The tight
        # radius keeps dark edges next to shiny fittings on the casing.
        scale = np.float32(endpoint.shape[1::-1])/shape[1::-1]
        direction = normals(self.curve)
        uv = self.curve + np.float32([self.reg[1].start, self.reg[0].start])
        offset = np.linspace(-8, 8, 65, dtype=np.float32)
        pts = (uv[:, None] + direction[:, None]*offset[None, :, None]+.5)*scale-.5
        strip = cv.remap(endpoint, np.float32(pts), None, cv.INTER_LINEAR)
        light = smooth_loop(strip.astype(np.float32).reshape(len(strip), -1), 1.75).reshape(strip.shape)
        diff = np.linalg.norm(light[:, 8:]-light[:, :-8], axis=2)
        u = offset[4:-4]
        score = np.minimum(diff, 80)*np.exp(-.5*((u+1.3)/3.8)**2)
        pick = u[score.argmax(axis=1)][:, None]
        confidence = np.clip((score.max(axis=1, keepdims=True)-7)/26, 0, 1)
        self.curve += direction * smooth_loop(confidence*pick, 2.2)
        self.curve -= direction*.53

    def fit_shadow(self, original):
        # Find the lit surface where a dark cast shadow has merged with the
        # silhouette. Require the initial prediction to corroborate this edge.
        x,y,w,h=cv.boundingRect(self.mask)
        reach=max(9, min(w,h)*.16)
        axis=normals(smooth_loop(self.curve,5))
        u=np.arange(0,reach,dtype=np.float32)
        pts=self.curve[:,None]+axis[:,None]*u[None,:,None]
        gray=cv.cvtColor(self.crop,cv.COLOR_RGB2GRAY)
        light=smooth_loop(cv.remap(gray,pts,None,cv.INTER_LINEAR).astype(np.float32),2.)
        support=cv.remap(original,pts,None,cv.INTER_NEAREST)
        candidate=np.argmax(support,axis=1)[:,None]
        score=(light[:,6:]-light[:,:-6])*np.exp(-.5*((u[3:-3]-candidate)/5)**2)
        best=np.argmax(score,axis=1)[:,None]+3
        ok=(candidate>=6)&(light[:,:6].mean(axis=1,keepdims=True)<62)&(score.max(axis=1,keepdims=True)>11)
        ok &= axis[:,1:2]<-.5
        wt=smooth_loop(ok.astype(np.float32),14)
        mean=smooth_loop((best-2)*ok.astype(np.float32),14)/np.maximum(.24,wt)
        influence=np.clip(wt/.48,0,1)
        corrected=self.curve+axis*mean*influence
        blend=np.clip(smooth_loop(influence,12)*3,0,1)
        self.curve+=blend*(smooth_loop(corrected,10)-self.curve)

    def apply(self, frame, alpha, out):
        current = frame[self.reg]
        visible = (alpha[self.reg] >= .5).astype(np.uint8)
        self.confirmed = max(0, self.confirmed - 1)
        coverage = cv.countNonZero(visible & self.mask)/self.area
        if coverage < .36:
            self.confirmed = 0
            return False
        # Check colour AND contrast on the same pixels. An empty dark desk
        # must not qualify solely on the strength of its similarity in shade.
        delta = cv.absdiff(current, self.crop).max(axis=2)
        same = cv.blur(delta, (5, 5)) < 32
        matched = same & (self.mask > 0)
        fraction = np.count_nonzero(matched)/self.area
        if fraction < .25:
            # A crossing can conceal nearly the whole mount. Bridge only a
            # short occlusion verified by a surrounding stationary scene,
            # a selected occluder and a contrasting piece still in view.
            if not self.confirmed or coverage < .82 or fraction < .045:
                return False
            outside = self.region == 0
            exposed = outside & (visible == 0)
            if (np.count_nonzero(exposed) < .15*np.count_nonzero(outside) or
                    np.mean(visible[outside]) < .10):
                return False
            # Allow a common shift in exposure, but not a change of scene.
            error = current[exposed].astype(np.float32)-self.crop[exposed]
            bias = np.clip(np.median(error, axis=0), -30., 30.)
            if np.mean(np.abs(error-bias).max(axis=1) < 30) < .42:
                return False
        initial = cv.cvtColor(self.crop, cv.COLOR_RGB2GRAY)[matched]
        if initial.std() < 16:
            return False
        live = cv.cvtColor(current, cv.COLOR_RGB2GRAY)[matched]
        a, b = initial-initial.mean(), live-live.mean()
        if np.mean(a*b) < .84*max(1., initial.std()*live.std()):
            return False
        if fraction >= .35 and np.mean(a*b) >= .93*initial.std()*live.std():
            self.confirmed = 60
        scale = np.float32(out.shape[::-1])/frame.shape[1::-1]
        ox, oy = np.rint([self.reg[1].start, self.reg[0].start]*scale).astype(int)
        w, h = np.rint(self.mask.shape[::-1]*scale).astype(int)
        dst = out[oy:oy+h, ox:ox+w]
        if self.template is None or self.template.shape != dst.shape:
            contour = (self.curve+.5)*scale-.5
            self.template = cv.fillPoly(np.zeros_like(dst), [np.rint(contour*16).astype(np.int32)],
                                        255, lineType=cv.LINE_AA, shift=4)
            self.template = cv.GaussianBlur(self.template, (5, 5), .92)
        if fraction < .25:
            # Do not trim a crossing object using an obscured contour.
            cv.max(dst, self.template, dst)
            return True
        # Keep crossing hands and moving controls. Use the clean silhouette
        # where the same surface is visible, including the sides of its base.
        change = (cv.blur(delta, (7, 7)) > 55).astype(np.uint8)
        change = cv.morphologyEx(change, cv.MORPH_OPEN, np.ones((7, 7), np.uint8))
        change = cv.dilate(change, np.ones((11, 11), np.uint8))
        # Never punch holes in a second selected object that spans the
        # outside edge of the patch, even if its colour matches the desk.
        crossing = cv.dilate(visible & (1-self.region), np.ones((25, 25), np.uint8))
        replace = self.region & (1-change) & (1-crossing)
        cv.copyTo(self.template, cv.resize(replace, dst.shape[::-1], interpolation=cv.INTER_NEAREST), dst)
        # When a foreground hand crosses the surface, both belong to this
        # selection. No partial hole should be left between the two.
        cv.max(dst, self.template, dst)
        return True


class HubSurface:
    """Join the upper housing to the hub, without sealing the openings next to it."""
    def __init__(self, backing, offset, size, exclusions=()):
        self.shape = size
        self.template = None
        self.curve = None
        x, y, w, h = cv.boundingRect(backing)
        if h < 8 or w < 2*h:
            return
        # Measure the taper on each shoulder before the reference mask
        # narrows at the reflection. Keep the cap's measured upper edge.
        rows = backing[y:y+h, x:x+w]
        a, b = round(h*.10), round(h*.42)
        sample = rows[a:b+1]
        if not sample.any(axis=1).all():
            return
        slopes = []
        for side in (sample, sample[:, ::-1]):
            inset = np.argmax(side, axis=1)
            slope = np.polyfit(np.arange(len(inset)), inset, 1)[0]
            slopes.append(np.clip(-slope, 0., 2.6))
        reach = np.minimum(.29*w, np.float32(slopes)*.47*h + .055*w)
        left, right = x-reach[0], x+w-1+reach[1]
        # Limit the extension below the reflection. Stop before the axle.
        bottom = min(y+h+round(.72*h), backing.shape[0]//2)
        anchors = np.float32([[left, y+.91*h], [left, bottom], [right, bottom], [right, y+.91*h]])
        contour = cv.findNonZero(backing).reshape(-1, 2).astype(np.float32)
        hull = cv.convexHull(np.vstack((contour, anchors)))
        area = cv.fillConvexPoly(np.zeros_like(backing), np.rint(hull).astype(np.int32), 1)
        ring = cv.findContours(area, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)[0][0]
        self.curve = smooth_loop(ring[:, 0].astype(np.float32), max(1.5, h*.095)) + np.float32(offset)
        # Respect a manual exclusion even if both automatic prompts agreed.
        for u, v in exclusions:
            if cv.pointPolygonTest(self.curve, (u*size[1], v*size[0]), False) >= 0:
                self.curve = None
                break

    def apply(self, matte):
        if self.curve is None:
            return False
        if self.template is None or self.last != matte.shape:
            scale = np.float32(matte.shape[::-1])/np.float32(self.shape[::-1])
            pts = (self.curve+.5)*scale-.5
            x, y, w, h = cv.boundingRect(pts)
            if x < 0 or y < 0 or x+w > matte.shape[1] or y+h > matte.shape[0]:
                return False
            self.last = matte.shape
            self.reg = np.s_[y:y+h, x:x+w]
            local = np.rint((pts-[x, y])*16).astype(np.int32)
            m = cv.fillPoly(np.zeros((h, w), np.uint8), [local], 255, lineType=cv.LINE_AA, shift=4)
            self.template = cv.GaussianBlur(m, (5, 5), .95, borderType=cv.BORDER_CONSTANT)
        target = matte[self.reg]
        border = self.template > 127
        covered = (target >= 128) & border
        # Require support from both the cap and the face in this frame.
        n = len(target)
        if (np.count_nonzero(covered) < .47*np.count_nonzero(border)
                or np.mean(covered[:n//3]) < .12 or np.mean(covered[-n//5:]) < .52):
            return False
        cv.max(target, self.template, target)
        return True


class PaddleEdges:
    """Use the isolated reference paddle to look for its tip and the gap next to the grip."""

    # Work in a small, fixed-size patch with the rim on the right. Both
    # paddles then have the same orientation, independent of source size.
    size = (282, 258)
    origin = np.float32([252, -180])
    scale = 600.

    def __init__(self, mask, offset, center, radius, shape, exclusions=()):
        self.center, self.radius, self.shape = np.float32(center), radius, shape
        self.tip = None
        yy, xx = np.nonzero(mask)
        if not len(xx):
            return
        dx, dy = np.float32([xx.mean(), yy.mean()])+offset-self.center
        self.phi = np.arctan2(dy, dx)
        self.side = 1 if dx >= 0 else -1
        trans = self.transform(0, shape)
        trans[:, 2] -= offset
        ref = cv.warpAffine(mask*255, trans, self.size, flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP)
        ref = cv.GaussianBlur(ref, (13, 13), 2.5)
        y, x = np.nonzero(ref >= 128)
        if not len(x) or y.min() < 24 or y.min() > 98 or y.max()-y.min() < 135:
            return
        for u, v in exclusions:
            i, j = np.rint(np.float32([u, v])*shape[::-1]-offset).astype(int)
            if 0 <= i < mask.shape[1] and 0 <= j < mask.shape[0] and mask[j, i]:
                return
        top = y.min()
        span = x[(y >= top+16) & (y < top+50)]
        if not len(span) or not 28 <= np.ptp(span) <= 92:
            return
        cx = int(round(x[y <= top+9].mean()))
        if cx < 42 or cx >= self.size[0]-50:
            return
        self.tip = (cx, int(top))
        self.ref = ref
        self.yy, self.xx = np.indices(ref.shape, dtype=np.float32)

    def transform(self, angle, shape):
        a = self.phi + np.deg2rad(angle)
        c, s = np.cos(a), np.sin(a)
        rot = np.float32([[c, -s*self.side], [s, c*self.side]])*(self.radius/self.scale)
        factor = np.float32(shape[::-1])/np.float32(self.shape[::-1])
        return np.column_stack((rot*factor[:, None], (self.center+.5+rot@self.origin)*factor-.5))

    def detect(self, patch):
        cx, top = self.tip
        sm = cv.GaussianBlur(patch, (5, 5), 1.1)
        g = cv.cvtColor(sm, cv.COLOR_RGB2GRAY).astype(np.float32)
        red = sm[:, :, 0].astype(np.float32)
        warm = (red-sm[:, :, 2] > 34) | (red-sm[:, :, 1] > 24)
        # A rounded metal tip has a short, bright highlight across the
        # cap. Only trust it close to the expected pose and off skin.
        ridge = np.minimum(g-190, g-cv.blur(g, (5, 25)))
        shine = cv.blur(np.where(warm, 0., np.maximum(ridge, 0)), (23, 3))
        dist = (self.xx-cx)**2 + (self.yy-top-3)**2
        score = shine - .022*dist
        _, peak, _, (tx, ty) = cv.minMaxLoc(score)
        if peak < 7 or dist[ty, tx] > 23**2:
            return None
        # Shift the tip without dragging its attachment point or the hub.
        decay = np.clip((top+168-self.yy)/145, 0, 1)
        metal = cv.remap(self.ref, self.xx-(tx-cx)*decay, self.yy-(ty-top-3)*decay,
                         cv.INTER_LINEAR)
        metal = cv.dilate(metal, cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5)), anchor=(1, 2))
        metal[self.yy > top+148] = 0
        # A small error in the pose moves the long edge more than the tip.
        # Average the evidence along it, discounting the dark grip.
        border = np.where(metal > 127, self.xx, 0).max(axis=1).astype(int)
        line = np.arange(ty+22, ty+105)
        cols = np.clip(border[line, None]+np.arange(-16, 17), 0, self.size[0]-1)
        samples = sm[line[:, None], cols].astype(np.float32)
        strength = np.linalg.norm(samples[:, 6:]-samples[:, :-6], axis=2)
        neutral = (samples[:, 6:, 1] > 115) & (samples[:, 6:, 0]-samples[:, 6:, 1] < 28)
        profile = (np.minimum(strength, 53)*neutral).mean(axis=0)
        if profile.max() > 16:
            shift = np.clip(profile.argmax()-13, -9, 9)*np.clip((profile.max()-16)/15, 0, 1)
            weight = np.clip((self.yy-ty)/31., 0, 1)*np.clip((self.xx-cx)/23., 0, 1)
            metal = cv.remap(metal, self.xx-float(shift)*weight, self.yy, cv.INTER_LINEAR)
        # Find the inner rim along each scan line. An actual opening has
        # a sustained light-to-dark transition toward the grip. Never
        # punch through skin, the template itself, or an unlit spoke.
        edge = np.roll(g, 3, axis=1)-np.roll(g, -3, axis=1)
        outside = np.max(np.where(metal > 90, self.xx, 0), axis=1)[:, None]
        search = ((self.xx > outside+2) & (self.xx < self.size[0]-6) &
                  (self.xx > .693*self.scale-self.origin[0]) & (np.roll(g, -4, axis=1) < 148))
        contrast = cv.blur(np.where(search, edge, 0), (1, 5))
        rim = contrast.argmax(axis=1)[:, None]
        # Prefer a continuous grip edge over brief reflections inside it.
        rim = cv.morphologyEx(rim.astype(np.float32), cv.MORPH_CLOSE,
                              np.ones((17, 1), np.uint8))
        good = ((contrast.max(axis=1)[:, None] > 26) & (self.yy > ty+3) &
                (self.yy < ty+143) & (outside > 0))
        # Follow the thumb from below. A narrow stripe of reflected colour
        # above it should not split an otherwise continuous opening.
        support = cv.blur(warm.astype(np.float32), (7, 24), anchor=(3, 0))
        skin = warm & (support > .78)
        opening = good & (self.xx > outside) & (self.xx < rim) & (g > 78) & ~skin
        # Retain the thumb at the bottom of the aperture.
        opening = cv.morphologyEx(opening.astype(np.uint8), cv.MORPH_CLOSE, np.ones((9, 5), np.uint8))
        opening[skin | (g < 94)] = 0
        aperture = cv.morphologyEx(opening.astype(np.uint8), cv.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, label, stats, _ = cv.connectedComponentsWithStats(aperture)
        keep = (stats[:, cv.CC_STAT_AREA] >= 100) & (stats[:, cv.CC_STAT_HEIGHT] >= 14)
        keep[0] = False
        if keep.any():
            biggest = np.argmax(stats[:, cv.CC_STAT_AREA]*keep)
            keep &= np.arange(n) == biggest
            if warm[label == biggest].mean() > .4:
                keep[:] = False
        # Recover a narrow sliver of a finger continuous with the paddle.
        finger = skin & (self.xx > outside-5) & (self.xx < outside+38) & (g > 115)
        finger &= (self.yy > ty+10) & (self.yy < ty+138) & (outside > 0)
        finger = cv.morphologyEx(finger.astype(np.uint8), cv.MORPH_OPEN, np.ones((7, 7), np.uint8))
        # Exclude isolated warm reflections with no contact to the tab.
        count, pieces = cv.connectedComponents(finger)
        contact = np.zeros(count, np.uint8)
        contact[pieces[metal > 128]] = 255
        contact[0] = 0
        metal = cv.max(metal, cv.GaussianBlur(contact[pieces], (5, 5), 1.))
        band = cv.dilate(metal, cv.getStructuringElement(cv.MORPH_ELLIPSE, (27, 27)))
        cap = ((band > 120) & (metal < 80) & (self.yy < ty+22) &
               (g > 113) & ~warm & (self.xx < cx+46))
        aperture = cv.GaussianBlur((keep[label] | cap).astype(np.uint8)*255, (7, 7), 1.4)
        aperture[g < 98] = 0
        return metal, aperture

    def patches(self, rgb, out, angle):
        if self.tip is None:
            return
        trans = self.transform(angle, out.shape)
        flags = cv.INTER_LINEAR | cv.WARP_INVERSE_MAP
        matte = cv.warpAffine(out, trans, self.size, flags=flags)
        if cv.mean(matte, (self.ref > 128).astype(np.uint8))[0] < 150:
            return
        patch = cv.warpAffine(rgb, trans, self.size, flags=flags)
        edits = self.detect(patch)
        if edits is None:
            return
        w, h = self.size
        corners = np.float32([[0, 0], [w, 0], [0, h], [w, h]])
        x, y, w, h = cv.boundingRect(cv.transform(corners[None], trans))
        x, y = max(0, x), max(0, y)
        dst = out[y:y+h, x:x+w]
        if not dst.size:
            return
        trans[:, 2] -= (x, y)
        add, remove = [cv.warpAffine(v, trans, dst.shape[::-1]) for v in edits]
        return (x, y), add, remove

    def apply(self, rgb, out, angle):
        edits = self.patches(rgb, out, angle)
        if edits is None:
            return
        (x, y), add, remove = edits
        h, w = add.shape
        dst = out[y:y+h, x:x+w]
        cv.max(dst, add, dst)
        cv.min(dst, cv.bitwise_not(remove), dst)


class RimFit:
    """Measure a rotating rim in polar space, then fit its exposed arcs at source size."""

    def __init__(self, rotating, exclusions=()):
        self.radius = r = rotating.radius
        self.center = np.float32(rotating.center)
        self.backing = getattr(rotating, 'backing', None)
        self.paddles = [PaddleEdges(tab, origin, self.center, r, rotating.parts.shape, exclusions)
                        for tab, origin in getattr(rotating, 'tabs', ())]
        self.housing = None
        if self.backing is not None:
            self.housing = HubSurface(self.backing, (self.center-r).astype(int), rotating.parts.shape, exclusions)
            if self.housing.curve is None:
                self.backing = self.housing = None
        theta = np.linspace(0, 2*np.pi, 1080, endpoint=False)
        self.direction = np.float32(np.stack((np.cos(theta), np.sin(theta)), 1))
        radii = np.linspace(.76*r, 1.06*r, 200, dtype=np.float32)[None, :]
        mask = cv.remap(rotating.parts, self.grid(radii), None, cv.INTER_NEAREST)
        outer = np.max(np.where(mask > 0, radii, 0), axis=1)[:, None]
        robust = smooth_loop(outer, 9)
        self.profile = smooth_loop(np.clip(outer, robust-2, robust+2), 9)
        regular = self.profile > .963*r
        self.profile[regular] = np.maximum(self.profile[regular], np.median(outer)-1.5)
        self.profile = smooth_loop(self.profile, 4.)
        self.valid = np.percentile(outer, 2) > .85*r
        # Estimate a conservative minimum thickness using exposed arcs.
        inner = np.max(np.where((mask == 0) & (radii < outer-.025*r), radii, 0), axis=1)
        self.thickness = min(.165*r, np.percentile(outer.ravel()-inner, 22))
        # A button or highlight can have a small false hole even in the
        # reference mask. Retain every large aperture and all outside gaps.
        limit = .032*r*r
        self.solid = rotating.parts.copy()
        rings, tree = cv.findContours(self.solid, cv.RETR_CCOMP, cv.CHAIN_APPROX_SIMPLE)
        if tree is not None:
            for ring, link in zip(rings, tree[0]):
                if link[3] >= 0 and cv.contourArea(ring) < limit:
                    cv.drawContours(self.solid, [ring], 0, 1, -1)
        self.solid = cv.erode(self.solid, np.ones((7, 7), np.uint8))

    def repair(self, alpha, angle, cue):
        if not self.valid or cue != 'hub':
            return alpha
        rot = cv.getRotationMatrix2D(tuple(map(float, self.center)), -float(angle), 1.)
        solid = cv.warpAffine(self.solid, rot, alpha.shape[::-1], flags=cv.INTER_NEAREST)
        selected = (alpha >= .5).astype(np.uint8)
        if not cv.countNonZero(solid) or cv.countNonZero(selected & solid) < .8*cv.countNonZero(solid):
            return alpha
        rings, tree = cv.findContours(selected, cv.RETR_CCOMP, cv.CHAIN_APPROX_SIMPLE)
        repaired = alpha.copy()
        if self.backing is not None:
            x, y = (self.center-self.radius).astype(int)
            h, w = self.backing.shape
            patch = repaired[y:y+h, x:x+w]
            # The cover stays on the axle, even when all spokes rotate
            # away from it. Require close proximity, not exact overlap.
            if np.mean(cv.dilate(patch, np.ones((19, 19), np.uint8))[self.backing > 0] >= .5) > .12:
                patch[self.backing > 0] = 1.
                close = cv.morphologyEx(patch, cv.MORPH_CLOSE,
                                        cv.getStructuringElement(cv.MORPH_ELLIPSE, (7, 7)))
                cv.copyTo(close, cv.dilate(self.backing, np.ones((9, 9), np.uint8)), patch)
        if self.thickness > .085*self.radius:
            expected = np.roll(self.profile, round(angle*3), axis=0)
            def at(distance):
                return np.rint(self.center+self.direction*(expected-distance)).astype(np.int32)
            cv.fillPoly(repaired, [at(.05*self.radius), at(self.thickness)], 1.)
        for ring, link in zip(rings, tree[0]):
            if link[3] < 0 or cv.contourArea(ring) > .032*self.radius**2:
                continue
            x, y, w, h = cv.boundingRect(ring)
            if max(w, h) > .26*self.radius or np.mean(solid[y:y+h, x:x+w]) < .8:
                continue
            cv.drawContours(repaired, [ring], 0, 1., -1)
        return repaired

    def grid(self, radii):
        return self.center + self.direction[:, None]*radii[:, :, None]

    def apply(self, rgb, alpha, out, angle, cue):
        if not self.valid or cue == 'unresolved':
            return False
        r = self.radius
        scale = np.float32(out.shape[::-1])/np.float32(alpha.shape[::-1])
        expected = np.roll(self.profile, round(angle*3), axis=0)
        # Never substitute the circle for a hand extending beyond the rim.
        sample = self.grid(expected + np.float32([-.09, -.05, .067, .092, .115])*r)
        selected = cv.remap(alpha, sample, None, cv.INTER_LINEAR) >= .5
        if selected[:, :2].mean() < .78:
            return False
        crossing = selected[:, 2:].any(axis=1)
        clear = cv.dilate(np.pad(crossing.astype(np.uint8), 6, mode='wrap')[:, None],
                          np.ones((13, 1), np.uint8))[6:-6, 0] == 0
        # Measure a coherent colour transition across each normal. Suppress
        # surface grain, stitches and sharp background edges far from the rim.
        offset = np.linspace(-.058*r, .058*r, 89, dtype=np.float32)[None]
        points = (self.grid(expected+offset)+.5)*scale-.5
        band = cv.remap(rgb, points, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
        band = cv.GaussianBlur(band, (5, 5), 1.).astype(np.float32)
        diff = np.linalg.norm(band[:, 7:-1]-band[:, 1:-7], axis=2)
        diff += .45*np.linalg.norm(band[:, 8:]-band[:, :-8], axis=2)
        u = offset[:, 4:-4]
        score = smooth_loop(np.minimum(diff, 145), 1.5)*np.exp(-.5*(u/(r*.028))**2)
        idx = score.argmax(axis=1)
        confidence = np.clip((score.max(axis=1, keepdims=True)-10)/28, 0, 1)*clear[:, None]
        shift = u[0, idx, None]
        # Estimate the low-frequency displacement first, then limit the
        # influence of specular highlights and stitching at finer scales.
        trend = smooth_loop(shift*confidence, 8)/np.maximum(.15, smooth_loop(confidence, 8))
        bounded = np.clip(shift, trend-1.25, trend+1.25)
        motion = smooth_loop(trend+(bounded-trend)*confidence, 4.)
        # Where the flattened section passes a textured background there
        # can be many competing peaks. Suppress short ripples on that arc.
        flat = np.clip((.985*r-expected)/(.045*r), 0., 1.)
        edge = expected + motion + (smooth_loop(motion, 13.)-motion)*flat
        def path(radii):
            xy = (self.center+self.direction*radii+.5)*scale-.5
            return np.rint(xy*16).astype(np.int32)
        # Replace a narrow annulus. Both the interior holes and the gaps
        # between fingers remain the responsibility of the live matte.
        width = .066*r*clear[:, None]
        outer, inner, contour = path(expected+width), path(expected-width), path(edge)
        x, y, w, h = cv.boundingRect(outer//16)
        x, y = max(0, x-2), max(0, y-2)
        dst = out[y:y+h+5, x:x+w+5]
        off = np.int32([x, y])*16
        annulus = cv.fillPoly(np.zeros_like(dst), [outer-off, inner-off], 1, shift=4)
        # Coincident edges of non-editable arcs leave a one-pixel stroke.
        annulus = cv.erode(annulus, np.ones((3, 3), np.uint8))
        disk = cv.fillPoly(np.zeros_like(dst), [contour-off], 255, lineType=cv.LINE_AA, shift=4)
        cv.copyTo(cv.GaussianBlur(disk, (5, 5), .9), annulus, dst)
        # Bright metal can pull the native edge search away from the hub.
        # Only restore the verified stationary housing after that search.
        if self.housing is not None:
            self.housing.apply(out)
        if cue == 'hub':
            for paddle in self.paddles:
                paddle.apply(rgb, out, angle)
        return True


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
            self.rim_fit = self.surface = None
            if (request["op"] == "begin" and alpha.shape != rgb.shape[:2] and
                    self.last is not None and not request["path"] and
                    getattr(self.rotating, "has_endpoint", False) and
                    not any(group and all(p[2] == 0 for p in group) for group in request["groups"])):
                exclusions = [(u, v) for group in request["groups"] for u, v, label in group if label == 0]
                self.rim_fit = RimFit(self.rotating, exclusions)
                for subject in self.subjects:
                    seed = (subject.mask > 0).astype(np.uint8)
                    if cv.countNonZero(seed & self.rotating.parts) > .1*cv.countNonZero(seed):
                        continue
                    candidate = FixedSurface.create(self, self.last, seed)
                    if candidate is not None:
                        candidate.fit(endpoint, alpha.shape)
                        candidate.fit_shadow(seed[candidate.reg])
                        self.surface = candidate
                        break
            self.last = self.endpoint = None
        if request["op"] != "step" or self.history is None:
            self.history = EdgeHistory()
        if alpha.shape == rgb.shape[:2]:
            return alpha
        alpha = self.history.update(self.current, alpha)
        return self.finish(rgb, alpha).astype(np.float32)/255

    def finish(self, rgb, alpha):
        if self.rim_fit is None:
            return native_matte(rgb, alpha)
        angle, cue = self.rotating.angle, self.rotating.source
        repaired = self.rim_fit.repair(alpha, angle, cue)
        out = native_matte(rgb, repaired)
        self.rim_fit.apply(rgb, alpha, out, angle, cue)
        if self.surface is not None:
            self.surface.apply(self.current, alpha, out)
        return out

    current = last = history = None
    surface = rim_fit = None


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
            pred = worker.select(cached, request["groups"][0], (w, h))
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
