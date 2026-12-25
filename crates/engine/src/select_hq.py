"""Offline object proposals for a single paused RGBA frame. Stdout is JSON only."""
import os
import sys
import json
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import cv2
import numpy as np
import torch
from transformers import (AutoProcessor, AutoModelForZeroShotObjectDetection,
    SamHQModel, SamProcessor, VitMatteImageProcessor, VitMatteForImageMatting)

torch.set_num_threads(min(4, os.cpu_count() or 1))
cv2.setNumThreads(1)
PROMPT = "person. car. truck. motorcycle. bicycle. animal. bird. fish. dog. cat. ball. chair. bag. bottle. phone. vehicle. object. drone. aircraft. scooter. cart. rider. bicycle wheel. sports equipment."


def load(cls, root, name):
    return cls.from_pretrained(str(root / name), local_files_only=True)


def isolate_subject(mask, box):
    """Keep the component best supported by the box, not a larger bystander."""
    l, t, r, b = map(int, box)
    if r <= l or b <= t:
        return None
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if count < 2:
        return None
    inside = np.bincount(labels[t:b,l:r].ravel(), minlength=count)
    area = stats[:,cv2.CC_STAT_AREA]
    # Penalise spill and prefer the target over border fragments.
    dx, dy = (r-l)//4, (b-t)//4
    center = np.bincount(labels[t+dy:b-dy,l+dx:r-dx].ravel(), minlength=count)
    score = (inside + center) * inside.astype(float) / np.maximum(area, 1)
    score[(area < 12) | (inside < area * 0.70)] = 0
    score[0] = 0
    best = score.argmax()
    return (labels == best).astype(np.uint8) if best else None


@torch.inference_mode()
def proposals(rgb, root):
    h, w = rgb.shape[:2]
    processor = load(AutoProcessor, root, "dino")
    detector = load(AutoModelForZeroShotObjectDetection, root, "dino")
    data = processor(images=rgb, text=PROMPT, return_tensors="pt")
    pred = detector(**data)
    scores = pred.logits.sigmoid()[0].amax(-1).numpy()
    raw = pred.pred_boxes[0].numpy() * [w, h, w, h]
    raw[:, :2] -= raw[:, 2:] / 2
    ids = cv2.dnn.NMSBoxes(raw.tolist(), scores.tolist(), 0.18, 0.65)
    boxes = []
    for idx in ids:
        x, y, a, b = raw[idx]
        # Fill spare slots with small or less confident proposals only.
        if scores[idx] < 0.24 and (a*b > 0.12*w*h or len(boxes) >= 8):
            continue
        if min(a,b) >= 6 and a*b < 0.95*w*h:
            boxes.append([max(0,x), max(0,y), min(w,x+a), min(h,y+b)])
        if len(boxes) == 12:
            break

    del detector, pred, data
    if not boxes:
        return []
    sam = load(SamHQModel, root, "hq")
    proc = load(SamProcessor, root, "hq")
    matte = load(VitMatteForImageMatting, root, "matte")
    mp = load(VitMatteImageProcessor, root, "matte")
    inputs = proc(images=rgb, input_boxes=[boxes], return_tensors="pt")
    # Transformers 5.27.1 discards the prompt-conditioned keys before
    # upscaling. Feed the two-way transformer's spatial keys to the upscaler.
    keys = []
    def capture(module, args, outputs):
        keys.append(outputs[1])
    def spatial(module, args):
        return (keys.pop().transpose(-2,-1).reshape_as(args[0]),)
    sam.mask_decoder.transformer.register_forward_hook(capture)
    sam.mask_decoder.upscale_conv1.register_forward_pre_hook(spatial)
    result = sam(pixel_values=inputs.pixel_values, input_boxes=inputs.input_boxes, multimask_output=False)
    masks = proc.image_processor.post_process_masks(result.pred_masks, inputs.original_sizes, inputs.reshaped_input_sizes)[0]
    paths = []
    for box, mask, confidence in zip(boxes, masks[:,0].numpy(), result.iou_scores[0,:,0].numpy()):
        # A weak automatic mask would suppress the more specific SAM point
        # prompt. Leave those regions available for the pointer instead.
        if not np.isfinite(confidence) or confidence < 0.70:
            continue
        bit = isolate_subject(mask, box)
        if bit is None:
            continue
        x,y,a,b = cv2.boundingRect(bit)
        roi = np.s_[max(0,y-12):y+b+12,max(0,x-12):x+a+12]
        part = bit[roi]
        radius = 3 if min(a,b) < 32 else 5
        kernel = np.ones((radius,radius), np.uint8)
        trimap = np.where(cv2.erode(part,kernel),255,np.where(cv2.dilate(part,kernel),128,0)).astype(np.uint8)
        if 255 in trimap and min(part.shape) >= 32:
            values = mp(images=rgb[roi], trimaps=trimap, return_tensors="pt")
            alpha = matte(**values).alphas[0,0,:part.shape[0],:part.shape[1]].numpy()
            uncertain = trimap == 128
            candidate = part.copy()
            candidate[uncertain] = alpha[uncertain] >= 0.5
            if 0.65 * part.sum() <= candidate.sum() <= 1.4 * part.sum():
                part[:] = candidate
        contours, hierarchy = cv2.findContours(bit, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        outer = max(range(len(contours)), key=lambda i: cv2.contourArea(contours[i]))
        path = cv2.approxPolyDP(contours[outer], 0.35 if min(a,b) < 32 else 0.65, True).reshape(-1, 2)
        if not 3 <= len(path) <= 8192:
            continue
        # OpenCV indexes pixel centres from zero. Editor coordinates start at
        # the top-left corner of the first pixel, including for interior rings.
        points = (path + 0.5).tolist()
        # CCOMP gives holes opposite winding. Retrace the connector so the
        # editable path keeps the opening without adding a feathered seam.
        for i, (_, _, _, parent) in enumerate(hierarchy[0]):
            if parent != outer or cv2.contourArea(contours[i]) < 8:
                continue
            hole = (cv2.approxPolyDP(contours[i], 0.65, True).reshape(-1, 2) + 0.5).tolist()
            if len(hole) >= 3 and len(points) + len(hole) + 2 <= 8192:
                points.extend([points[0], *hole, hole[0]])
        paths.append((abs(cv2.contourArea(path)), points))
    return [p for _,p in sorted(paths)]


if __name__ == "__main__":
    root, width, height = sys.argv[1:]
    frame = np.frombuffer(sys.stdin.buffer.read(),np.uint8).reshape(int(height),int(width),4)
    print(json.dumps(proposals(frame[:,:,:3].copy(), Path(root))))
