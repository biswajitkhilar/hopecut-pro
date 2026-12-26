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

    def align(self, rgb):
        live = self.polar(rgb)
        corr = np.fft.irfft((live*self.origin).sum(0))
        # Restrict abrupt jumps at ambiguous orientations or brief occlusions.
        offsets = (np.arange(360)-self.angle+180) % 360-180
        maximum = int(np.argmax(corr))
        if abs(offsets[maximum]) > 27 and self.missed < 2:
            maximum = int(np.argmax(np.where(abs(offsets) <= 27, corr, -np.inf)))
        score = corr[maximum]*180/max(1., self.energy*np.linalg.norm(live))
        if score < 0.16 or corr[maximum] < 2.0*corr.std():
            self.missed += 1
            return None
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
        if self.frames < 12 or not cv.countNonZero(confident):
            return alpha
        r = self.radius
        stable = (self.support > 0.64) & (self.deviation < 12)
        # Reject moving edges and background revealed by a departing object.
        same = (delta < 19) & stable
        local = cv.blur(same.astype(np.float32), (15*r, 15*r))
        near = cv.dilate(confident, np.ones((112*r+1,)*2, np.uint8))
        restore = (same & (local > 0.52) & (near > 0)).astype(np.uint8)
        restore = cv.morphologyEx(restore, cv.MORPH_OPEN, np.ones((2*r+1,)*2, np.uint8))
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
        self.scale = max(1, round(min(alpha.shape)/540))

    def recover(self, rgb, alpha):
        alpha = self.stationary.restore(rgb, alpha)
        selected = (alpha > 0.5).astype(np.uint8)
        n = cv.countNonZero(selected)
        if not n:
            return alpha
        # Grow only a distinctive seed colour that is still in this selection.
        unique = self.colours[self.bins(rgb)].astype(np.uint8)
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

    def begin(self, rgb, groups, path=(), tracking=True):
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
            self.rotating = RotatingDetail.create(rgb, masks)
            self.crossing = Crossing(rgb, alpha) if len(masks) > 1 else None
        return alpha

    def step(self, rgb):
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
        # No frame is skipped. Refresh immediately on abrupt movement,
        # occlusion or poor alignment, and at least once per five frames.
        self.anchor = (self.age >= 5 or np.mean(reliable) < 0.92 or
                       np.mean(np.sum(delta * delta, axis=2) > 36) > 0.035 or
                       any(s.missing in (1, 2) for s in self.subjects))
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
        alpha = edge(rgb, np.maximum.reduce([s.mask for s in self.subjects]))
        if self.crossing is not None:
            alpha = self.crossing.recover(rgb, alpha)
        return self.rotating.restore(rgb, alpha) if self.rotating is not None else alpha


def trace(alpha):
    """Encode each filled island and its openings in one even-odd mask path."""
    h, w = alpha.shape
    binary = (alpha >= 0.5).astype(np.uint8)
    rings, tree = cv.findContours(binary, cv.RETR_CCOMP, cv.CHAIN_APPROX_SIMPLE)
    if tree is None:
        return []
    result = []
    roots = [i for i, links in enumerate(tree[0]) if links[3] < 0]
    for i in sorted(roots, key=lambda j: cv.contourArea(rings[j]), reverse=True):
        j = i
        while j >= 0:
            area = cv.contourArea(rings[j])
            simple = cv.approxPolyDP(rings[j], 0.55 if area < 400 else 0.8, True)
            if area >= 3 and len(simple) >= 3:
                if len(result) + len(simple) + 2 > 8192:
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
    worker = LocalTracker(root)
    cached = None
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
        if op == "preview":
            if cached is None:
                cached = worker.encode(rgb)
            pred = prompt_mask(worker.decoder, cached, request["groups"][0], (w, h))
            alpha = edge(rgb, pred)
        elif op == "step":
            alpha = worker.step(rgb)
        else:
            alpha = worker.begin(rgb, request["groups"], request["path"], op == "begin")
        gpu = "DmlExecutionProvider" in worker.encoder.get_providers()
        print(json.dumps({"path": trace(alpha), "gpu": gpu}, allow_nan=False, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    try:
        serve(sys.argv[1])
    except Exception as error:
        print(json.dumps({"error": str(error)[:1200]}), flush=True)
        sys.exit(1)