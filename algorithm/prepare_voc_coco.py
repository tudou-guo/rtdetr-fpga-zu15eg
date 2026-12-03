"""Convert PASCAL VOC XML dataset to COCO JSON format with exact COCO-80 -> VOC-20 mapping."""
import argparse
import json
import os
import sys
import xml.etree.ElementTree as ET
from collections import Counter

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_VOC_ROOT = os.environ.get("VOC_ROOT", os.path.join(REPO_ROOT, "VOCdevkit", "VOC2007"))
DEFAULT_OUT_DIR = os.path.join(REPO_ROOT, "data")

# Canonical alphabetical VOC 20 classes
VOC_CLASSES = [
    "aeroplane", "bicycle", "bird", "boat", "bottle",
    "bus", "car", "cat", "chair", "cow",
    "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor",
]

VOC_TO_COCO_NAME = {
    "aeroplane": "airplane",
    "bicycle": "bicycle",
    "bird": "bird",
    "boat": "boat",
    "bottle": "bottle",
    "bus": "bus",
    "car": "car",
    "cat": "cat",
    "chair": "chair",
    "cow": "cow",
    "diningtable": "dining table",
    "dog": "dog",
    "horse": "horse",
    "motorbike": "motorcycle",
    "person": "person",
    "pottedplant": "potted plant",
    "sheep": "sheep",
    "sofa": "couch",
    "train": "train",
    "tvmonitor": "tv",
}

# Exact ordered COCO-80 table matching rtdetrv2_pytorch/src/data/dataset/coco_dataset.py
MSCOCO_CATEGORY2NAME = {
    1: 'person', 2: 'bicycle', 3: 'car', 4: 'motorcycle', 5: 'airplane',
    6: 'bus', 7: 'train', 8: 'truck', 9: 'boat', 10: 'traffic light',
    11: 'fire hydrant', 13: 'stop sign', 14: 'parking meter', 15: 'bench', 16: 'bird',
    17: 'cat', 18: 'dog', 19: 'horse', 20: 'sheep', 21: 'cow',
    22: 'elephant', 23: 'bear', 24: 'zebra', 25: 'giraffe', 27: 'backpack',
    28: 'umbrella', 31: 'handbag', 32: 'tie', 33: 'suitcase', 34: 'frisbee',
    35: 'skis', 36: 'snowboard', 37: 'sports ball', 38: 'kite', 39: 'baseball bat',
    40: 'baseball glove', 41: 'skateboard', 42: 'surfboard', 43: 'tennis racket', 44: 'bottle',
    46: 'wine glass', 47: 'cup', 48: 'fork', 49: 'knife', 50: 'spoon',
    51: 'bowl', 52: 'banana', 53: 'apple', 54: 'sandwich', 55: 'orange',
    56: 'broccoli', 57: 'carrot', 58: 'hot dog', 59: 'pizza', 60: 'donut',
    61: 'cake', 62: 'chair', 63: 'couch', 64: 'potted plant', 65: 'bed',
    67: 'dining table', 70: 'toilet', 72: 'tv', 73: 'laptop', 74: 'mouse',
    75: 'remote', 76: 'keyboard', 77: 'cell phone', 78: 'microwave', 79: 'oven',
    80: 'toaster', 81: 'sink', 82: 'refrigerator', 84: 'book', 85: 'clock',
    86: 'vase', 87: 'scissors', 88: 'teddy bear', 89: 'hair drier', 90: 'toothbrush',
}


def build_coco_mapping():
    coco_name_to_label80 = {name: idx for idx, (_, name) in enumerate(MSCOCO_CATEGORY2NAME.items())}
    voc_to_coco80 = []
    for voc_cls in VOC_CLASSES:
        coco_name = VOC_TO_COCO_NAME[voc_cls]
        assert coco_name in coco_name_to_label80, f"Missing {coco_name}"
        voc_to_coco80.append(coco_name_to_label80[coco_name])
    return voc_to_coco80


def convert_split(split_name: str, voc_root: str, out_json: str):
    split_file = os.path.join(voc_root, "ImageSets", "Main", f"{split_name}.txt")
    with open(split_file, "r", encoding="utf-8") as f:
        ids = [line.strip().split()[0] for line in f if line.strip()]

    cls_to_id = {c: i for i, c in enumerate(VOC_CLASSES)}
    images = []
    annotations = []
    ann_id = 1
    skipped_missing = 0
    skipped_empty = 0
    cls_counts = Counter()

    for img_idx, stem in enumerate(ids, start=1):
        img_name = f"{stem}.jpg"
        img_path = os.path.join(voc_root, "JPEGImages", img_name)
        xml_path = os.path.join(voc_root, "Annotations", f"{stem}.xml")
        if not (os.path.exists(img_path) and os.path.exists(xml_path)):
            skipped_missing += 1
            continue

        root = ET.parse(xml_path).getroot()
        size_node = root.find("size")
        width = int(float(size_node.find("width").text))
        height = int(float(size_node.find("height").text))
        if width <= 0 or height <= 0:
            skipped_missing += 1
            continue

        img_anns = []
        for obj in root.findall("object"):
            name = obj.find("name").text.strip()
            if name not in cls_to_id:
                continue
            diff_node = obj.find("difficult")
            difficult = int(diff_node.text) if diff_node is not None and diff_node.text else 0
            # Keep standard non-difficult boxes for clean evaluation/training; in VOC trainval difficult=1 is usually ignored in val
            if split_name in ("val", "test") and difficult == 1:
                continue

            bnd = obj.find("bndbox")
            xmin = max(0.0, min(float(bnd.find("xmin").text), width - 1.0))
            ymin = max(0.0, min(float(bnd.find("ymin").text), height - 1.0))
            xmax = max(0.0, min(float(bnd.find("xmax").text), float(width)))
            ymax = max(0.0, min(float(bnd.find("ymax").text), float(height)))
            bw = xmax - xmin
            bh = ymax - ymin
            if bw < 1.0 or bh < 1.0:
                continue

            cat_id = cls_to_id[name]
            img_anns.append({
                "id": ann_id,
                "image_id": img_idx,
                "category_id": cat_id,
                "bbox": [round(xmin, 2), round(ymin, 2), round(bw, 2), round(bh, 2)],
                "area": round(bw * bh, 2),
                "iscrowd": 0,
            })
            ann_id += 1
            cls_counts[name] += 1

        if len(img_anns) == 0:
            skipped_empty += 1
            continue

        images.append({
            "id": img_idx,
            "file_name": img_name,
            "width": width,
            "height": height,
        })
        annotations.extend(img_anns)

    categories = [{"id": i, "name": c, "supercategory": "voc"} for i, c in enumerate(VOC_CLASSES)]
    coco_dict = {
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(coco_dict, f)

    print(
        f"[{split_name:5s}] images={len(images):5d}, anns={len(annotations):6d}, "
        f"skipped_missing={skipped_missing}, skipped_empty={skipped_empty}, classes={len(cls_counts)}"
    )
    return len(images), len(annotations)


def main():
    parser = argparse.ArgumentParser(description="Convert PASCAL VOC XML annotations to COCO JSON format.")
    parser.add_argument("--voc-root", default=DEFAULT_VOC_ROOT, help="Path to VOCdevkit/VOC2007 directory")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="Output directory for COCO JSON files")
    args = parser.parse_args()

    voc_root = os.path.abspath(args.voc_root)
    out_dir = os.path.abspath(args.out_dir)
    if not os.path.isdir(voc_root):
        raise FileNotFoundError(f"VOC root directory not found: {voc_root}. Pass --voc-root /path/to/VOCdevkit/VOC2007")

    os.makedirs(out_dir, exist_ok=True)
    voc_to_coco80 = build_coco_mapping()
    mapping_info = {
        "voc_classes": VOC_CLASSES,
        "voc_to_coco80": voc_to_coco80,
        "pairs": [
            {"voc_id": i, "voc_name": c, "coco80_id": voc_to_coco80[i], "coco_name": VOC_TO_COCO_NAME[c]}
            for i, c in enumerate(VOC_CLASSES)
        ],
    }
    with open(os.path.join(out_dir, "class_mapping.json"), "w", encoding="utf-8") as f:
        json.dump(mapping_info, f, indent=2)

    for split in ("train", "val", "test"):
        convert_split(split, voc_root, os.path.join(out_dir, f"voc_{split}.json"))
    print("VOC -> COCO JSON conversion finished successfully.")


if __name__ == "__main__":
    main()
