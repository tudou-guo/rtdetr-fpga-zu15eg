"""Fast, self-contained VOC-as-COCO PyTorch Dataset & pycocotools Evaluator (no faster_coco_eval dependency)."""
import contextlib
import io
import json
import os
import random
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch.utils.data import Dataset


class VocCocoDataset(Dataset):
    """Loads VOC images using converted COCO JSON annotations.
    Images are scaled to [0, 1] RGB float32 matching official RT-DETRv2 convention (no ImageNet mean/std).
    Target boxes are normalized cxcywh in [0, 1] for training.
    """

    def __init__(
        self,
        img_dir: str,
        ann_json: str,
        img_size: int = 640,
        is_train: bool = True,
        max_samples: int = 0,
    ):
        self.img_dir = img_dir
        self.ann_json = ann_json
        self.img_size = img_size
        self.is_train = is_train

        with open(ann_json, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.images = data["images"]
        if max_samples > 0:
            self.images = self.images[:max_samples]
        self.categories = data["categories"]

        self.img_to_anns: Dict[int, List[dict]] = {im["id"]: [] for im in self.images}
        for ann in data["annotations"]:
            iid = ann["image_id"]
            if iid in self.img_to_anns:
                self.img_to_anns[iid].append(ann)

    def __len__(self):
        return len(self.images)

    @staticmethod
    def _photometric_distort(img: np.ndarray) -> np.ndarray:
        # Lightweight HSV/brightness/contrast jitter in uint8 RGB
        img = img.astype(np.float32)
        if random.random() < 0.5:
            img = img * random.uniform(0.75, 1.25)
        if random.random() < 0.5:
            img = img + random.uniform(-24.0, 24.0)
        img = np.clip(img, 0, 255).astype(np.uint8)
        if random.random() < 0.5:
            hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
            hsv[..., 1] *= random.uniform(0.7, 1.3)
            hsv[..., 0] = (hsv[..., 0] + random.uniform(-10, 10)) % 180
            hsv[..., 1] = np.clip(hsv[..., 1], 0, 255)
            img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
        return img

    @staticmethod
    def _random_zoom_out(img: np.ndarray, boxes: np.ndarray, max_ratio: float = 2.0):
        h, w, _ = img.shape
        ratio = random.uniform(1.0, max_ratio)
        new_h, new_w = int(h * ratio), int(w * ratio)
        left = random.randint(0, new_w - w)
        top = random.randint(0, new_h - h)
        canvas = np.zeros((new_h, new_w, 3), dtype=np.uint8)
        canvas[top:top + h, left:left + w] = img
        if len(boxes) > 0:
            boxes = boxes.copy()
            boxes[:, [0, 2]] += left
            boxes[:, [1, 3]] += top
        return canvas, boxes

    @staticmethod
    def _random_crop(img: np.ndarray, boxes: np.ndarray, labels: np.ndarray):
        if len(boxes) == 0:
            return img, boxes, labels
        h, w, _ = img.shape
        for _ in range(8):
            scale_x = random.uniform(0.55, 1.0)
            scale_y = random.uniform(0.55, 1.0)
            nw, nh = int(w * scale_x), int(h * scale_y)
            if nw < 64 or nh < 64:
                continue
            x0 = random.randint(0, w - nw)
            y0 = random.randint(0, h - nh)
            x1, y1 = x0 + nw, y0 + nh
            # Keep boxes whose center lies inside crop
            cx = 0.5 * (boxes[:, 0] + boxes[:, 2])
            cy = 0.5 * (boxes[:, 1] + boxes[:, 3])
            keep = (cx > x0) & (cx < x1) & (cy > y0) & (cy < y1)
            if not np.any(keep):
                continue
            nb = boxes[keep].copy()
            nl = labels[keep].copy()
            nb[:, [0, 2]] = np.clip(nb[:, [0, 2]] - x0, 0, nw)
            nb[:, [1, 3]] = np.clip(nb[:, [1, 3]] - y0, 0, nh)
            valid = (nb[:, 2] - nb[:, 0] >= 2.0) & (nb[:, 3] - nb[:, 1] >= 2.0)
            if np.any(valid):
                return img[y0:y1, x0:x1], nb[valid], nl[valid]
        return img, boxes, labels

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        info = self.images[idx]
        img_id = info["id"]
        path = os.path.join(self.img_dir, info["file_name"])
        img_bgr = cv2.imread(path, cv2.IMREAD_COLOR)
        if img_bgr is None:
            img = np.array(Image.open(path).convert("RGB"))
        else:
            img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        orig_h, orig_w = img.shape[:2]

        anns = self.img_to_anns[img_id]
        boxes = []
        labels = []
        for a in anns:
            x, y, bw, bh = a["bbox"]
            if bw >= 1.0 and bh >= 1.0:
                boxes.append([x, y, x + bw, y + bh])
                labels.append(a["category_id"])
        boxes = np.array(boxes, dtype=np.float32).reshape(-1, 4)
        labels = np.array(labels, dtype=np.int64)

        if self.is_train:
            if random.random() < 0.5:
                img = self._photometric_distort(img)
            if random.random() < 0.4:
                img, boxes = self._random_zoom_out(img, boxes, max_ratio=1.8)
            if random.random() < 0.5:
                img, boxes, labels = self._random_crop(img, boxes, labels)
            if random.random() < 0.5:
                img = np.ascontiguousarray(img[:, ::-1, :])
                cur_w = img.shape[1]
                if len(boxes) > 0:
                    x1 = cur_w - boxes[:, 2]
                    x2 = cur_w - boxes[:, 0]
                    boxes[:, 0] = x1
                    boxes[:, 2] = x2

        cur_h, cur_w = img.shape[:2]
        img_resized = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        tensor = torch.from_numpy(img_resized).permute(2, 0, 1).contiguous().float() / 255.0

        # Normalize boxes to cxcywh in [0, 1]
        if len(boxes) > 0:
            boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]] / float(cur_w), 0.0, 1.0)
            boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]] / float(cur_h), 0.0, 1.0)
            cx = 0.5 * (boxes[:, 0] + boxes[:, 2])
            cy = 0.5 * (boxes[:, 1] + boxes[:, 3])
            bw = np.clip(boxes[:, 2] - boxes[:, 0], 1e-4, 1.0)
            bh = np.clip(boxes[:, 3] - boxes[:, 1], 1e-4, 1.0)
            boxes_cxcywh = np.stack([cx, cy, bw, bh], axis=-1).astype(np.float32)
            valid = (bw > 1e-3) & (bh > 1e-3)
            boxes_t = torch.from_numpy(boxes_cxcywh[valid])
            labels_t = torch.from_numpy(labels[valid])
        else:
            boxes_t = torch.zeros((0, 4), dtype=torch.float32)
            labels_t = torch.zeros((0,), dtype=torch.int64)

        target = {
            "boxes": boxes_t,
            "labels": labels_t,
            "image_id": torch.tensor([img_id], dtype=torch.int64),
            "orig_size": torch.tensor([orig_w, orig_h], dtype=torch.int64),
        }
        return tensor, target


def collate_fn(batch):
    imgs = torch.stack([b[0] for b in batch], dim=0)
    targets = [b[1] for b in batch]
    return imgs, targets


@torch.no_grad()
def evaluate_coco(
    model: torch.nn.Module,
    dataloader,
    ann_json: str,
    device: torch.device,
    num_classes: int = 20,
    num_top_queries: int = 100,
    amp_dtype=torch.bfloat16,
    use_amp: bool = True,
) -> Dict[str, float]:
    """Run standard pycocotools evaluation returning mAP@0.5:0.95, mAP@0.5, mAP@0.75, AR@100."""
    model.eval()
    results = []
    for imgs, targets in dataloader:
        imgs = imgs.to(device, non_blocking=True)
        if use_amp and device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                outputs = model(imgs)
        else:
            outputs = model(imgs)

        logits = outputs["pred_logits"].float()  # [B, Q, C]
        boxes = outputs["pred_boxes"].float()    # [B, Q, 4] cxcywh in [0, 1]
        bs, nq, nc = logits.shape
        k = min(num_top_queries, nq * nc)

        scores = torch.sigmoid(logits)
        topk_scores, topk_indices = torch.topk(scores.flatten(1), k, dim=-1)
        topk_labels = topk_indices % nc
        topk_box_idx = topk_indices // nc

        # cxcywh -> xywh
        cx, cy, bw, bh = boxes.unbind(-1)
        x1 = (cx - 0.5 * bw).clamp(0.0, 1.0)
        y1 = (cy - 0.5 * bh).clamp(0.0, 1.0)
        x2 = (cx + 0.5 * bw).clamp(0.0, 1.0)
        y2 = (cy + 0.5 * bh).clamp(0.0, 1.0)
        xywh = torch.stack([x1, y1, (x2 - x1).clamp(min=0.0), (y2 - y1).clamp(min=0.0)], dim=-1)

        gathered_boxes = torch.gather(
            xywh, 1, topk_box_idx.unsqueeze(-1).expand(-1, -1, 4)
        ).cpu().numpy()
        topk_scores_np = topk_scores.cpu().numpy()
        topk_labels_np = topk_labels.cpu().numpy()

        for b in range(bs):
            img_id = int(targets[b]["image_id"].item())
            orig_w, orig_h = targets[b]["orig_size"].tolist()
            b_boxes = gathered_boxes[b]
            b_scores = topk_scores_np[b]
            b_labels = topk_labels_np[b]
            for j in range(k):
                sc = float(b_scores[j])
                if sc < 0.005:
                    continue
                bx = float(b_boxes[j, 0] * orig_w)
                by = float(b_boxes[j, 1] * orig_h)
                bw_px = float(b_boxes[j, 2] * orig_w)
                bh_px = float(b_boxes[j, 3] * orig_h)
                if bw_px <= 0.0 or bh_px <= 0.0:
                    continue
                results.append({
                    "image_id": img_id,
                    "category_id": int(b_labels[j]),
                    "bbox": [round(bx, 2), round(by, 2), round(bw_px, 2), round(bh_px, 2)],
                    "score": round(sc, 5),
                })

    if len(results) == 0:
        return {"mAP_50_95": 0.0, "mAP_50": 0.0, "mAP_75": 0.0, "AR_100": 0.0}

    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO(ann_json)
        coco_dt = coco_gt.loadRes(results)
        coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()

    stats = coco_eval.stats
    return {
        "mAP_50_95": float(stats[0]),
        "mAP_50": float(stats[1]),
        "mAP_75": float(stats[2]),
        "mAP_small": float(stats[3]),
        "mAP_medium": float(stats[4]),
        "mAP_large": float(stats[5]),
        "AR_100": float(stats[8]),
    }
