"""test셋 실패 사례 후보 추출: 정답(초록) vs 예측(smoke=파랑, fire=빨강)을 그려서 저장"""
import random
from pathlib import Path

import cv2
import torch
from torchvision.ops import box_iou
from ultralytics import YOLO

from cv_task_local import ROOT, RUNS, RUN_NAME, CLASS_NAMES, has_label, label_path, predict_chunks

OUT = Path(__file__).resolve().parent / "failure_candidates"
GT_COLOR, PRED_COLOR = (0, 255, 0), {0: (255, 0, 0), 1: (0, 0, 255)}


def read_gt(p, W, H):
    out = []
    if has_label(p):
        for l in open(label_path(p)):
            if l.strip():
                c, x, y, bw, bh = map(float, l.split())
                out.append((int(c), [(x - bw / 2) * W, (y - bh / 2) * H, (x + bw / 2) * W, (y + bh / 2) * H], bw * bh))
    return out


def draw(r, gt, path):
    img = r.orig_img.copy()
    for c, b, _ in gt:
        x1, y1, x2, y2 = map(int, b)
        cv2.rectangle(img, (x1, y1), (x2, y2), GT_COLOR, 2)
        cv2.putText(img, f"GT {CLASS_NAMES[c]}", (x1, max(y2 + 18, 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, GT_COLOR, 2)
    for b, c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.int().tolist(), r.boxes.conf.tolist()):
        x1, y1, x2, y2 = map(int, b)
        cv2.rectangle(img, (x1, y1), (x2, y2), PRED_COLOR[c], 2)
        cv2.putText(img, f"{CLASS_NAMES[c]} {s:.2f}", (x1, max(y1 - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, PRED_COLOR[c], 2)
    cv2.imwrite(str(path), img)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    best = YOLO(RUNS / RUN_NAME / "weights" / "best.pt")
    imgs = sorted(str(p) for p in (ROOT / "test" / "images").glob("*"))
    small_miss, big_miss, false_alarm = [], [], []

    for r in predict_chunks(best, imgs, conf=0.25):
        H, W = r.orig_shape
        gt = read_gt(r.path, W, H)
        if not gt:
            if len(r.boxes):
                false_alarm.append((float(r.boxes.conf.max()), r, gt))
            continue
        fire = [g for g in gt if g[0] == 1]
        if not fire:
            continue
        pf = r.boxes.xyxy[r.boxes.cls == 1].cpu()
        g = torch.tensor([b for _, b, _ in fire])
        hit = (box_iou(g, pf).max(1).values >= 0.5) if len(pf) else torch.zeros(len(fire), dtype=torch.bool)
        if hit.any():
            continue                                   # 불을 하나라도 맞혔으면 제외 (완전히 놓친 경우만)
        area = max(a for _, _, a in fire)
        (small_miss if area < 0.005 else big_miss).append((area, r, gt))

    print(f"불 전부 놓침: 작은 불 {len(small_miss)}장, 큰 불 {len(big_miss)}장 / 배경 오검출 {len(false_alarm)}장")
    random.seed(0)
    picks = {"small_miss": random.sample(small_miss, min(6, len(small_miss))),
             "big_miss": sorted(big_miss, key=lambda t: -t[0])[:6],
             "false_alarm": sorted(false_alarm, key=lambda t: -t[0])[:6]}
    for kind, items in picks.items():
        for v, r, gt in items:
            name = f"{kind}_{Path(r.path).stem}.jpg"
            draw(r, gt, OUT / name)
            print(kind, name, f"{v:.4f}")
