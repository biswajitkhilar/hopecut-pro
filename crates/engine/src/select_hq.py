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
PROMPT = "person. car. truck. motorcycle. bicycle. animal. bird. fish. dog. cat. ball. chair. bag. bottle. phone. vehicle. object."


def load(cls, root, name):
    return cls.from_pretrained(str(root / name), local_files_only=True)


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
    ids = cv2.dnn.NMSBoxes(raw.tolist(), scores.tolist(), 0.24, 0.65)
    boxes = []
    for idx in ids:
        x, y, a, b = raw[idx]
        if min(a,b) >= 10 and a*b < 0.95*w*h:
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
    for box, mask in zip(boxes, masks[:,0].numpy()):
        bit = mask.astype(np.uint8)
        l,t,r,b = map(int,box)
        if bit.sum() < 20 or bit[t:b,l:r].sum() < bit.sum() * 0.70:
            continue
        x,y,a,b = cv2.boundingRect(bit)
        roi = np.s_[max(0,y-12):y+b+12,max(0,x-12):x+a+12]
        part = bit[roi]
        kernel = np.ones((5,5), np.uint8)
        trimap = np.where(cv2.erode(part,kernel),255,np.where(cv2.dilate(part,kernel),128,0)).astype(np.uint8)
        if 255 in trimap and min(part.shape) >= 32:
            values = mp(images=rgb[roi], trimaps=trimap, return_tensors="pt")
            alpha = matte(**values).alphas[0,0,:part.shape[0],:part.shape[1]].numpy()
            part[trimap == 128] = alpha[trimap == 128] >= 0.5
        contours,_ = cv2.findContours(bit, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            path = cv2.approxPolyDP(max(contours, key=cv2.contourArea),0.65,True).reshape(-1,2)
            if len(path) >= 3:
                paths.append((abs(cv2.contourArea(path)),path.tolist()))
    return [p for _,p in sorted(paths)]


if __name__ == "__main__":
    root, width, height = sys.argv[1:]
    frame = np.frombuffer(sys.stdin.buffer.read(),np.uint8).reshape(int(height),int(width),4)
    print(json.dumps(proposals(frame[:,:,:3].copy(), Path(root))))
