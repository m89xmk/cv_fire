# -*- coding: utf-8 -*-
"""D-Fire 화재·연기 검출 (YOLO26n) - 로컬(Windows) 실행 버전
원본: cv_task_fin.py (Colab)

실행:  python cv_task_local.py
"""
import gc
import glob
import os
import random
import shutil
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.ops import box_iou
from ultralytics import YOLO

# ───────── 0. 경로·설정 (여기만 본인 환경에 맞게 수정) ─────────
BASE = Path(__file__).resolve().parent
DATA_ZIP = BASE / "archive.zip"            # Drive에서 받은 archive.zip을 이 폴더에 두기
ROOT = BASE / "dfire"                      # 압축 해제 위치
RUNS = BASE / "runs"                       # 학습 결과 저장 위치
DATA_YAML = BASE / "data.yaml"
CLASS_NAMES = {0: "smoke", 1: "fire"}

TRAIN = False         # 학습 완료(runs/fire_y26n_e50). True로 바꾸면 다시 학습. False면 학습을 건너뛰고 기존 best.pt로 평가만
RESUME = False        # 학습이 중간에 끊겼을 때만 True (last.pt에서 이어서)
RUN_NAME = "fire_y26n_e50"
SRC = None            # 임의 이미지/영상 경로 (예: BASE / "sample.mp4"), 없으면 None


def label_path(p):
    """images/xxx.jpg -> labels/xxx.txt (Windows 경로 구분자와 무관하게 동작)"""
    p = Path(p)
    return p.parent.parent / "labels" / (p.stem + ".txt")


def has_label(p):
    lbl = label_path(p)
    return lbl.exists() and lbl.stat().st_size > 0


def gt_counts(p):  # (smoke 개수, fire 개수)
    cls = [int(l.split()[0]) for l in open(label_path(p)) if l.strip()]
    return cls.count(0), cls.count(1)


def predict_chunks(model, paths, chunk=16, **kw):
    """경로 리스트를 한 번에 넘기면 전부 한 배치로 GPU에 올라가 OOM이 나므로 나눠서 추론"""
    for i in range(0, len(paths), chunk):
        yield from model.predict(paths[i:i + chunk], verbose=False, **kw)


def main():
    # ───────── 1. 데이터 준비 ─────────
    if not (ROOT / "train").exists():
        print(f"압축 해제: {DATA_ZIP} -> {ROOT}")
        with zipfile.ZipFile(DATA_ZIP) as z:
            z.extractall(ROOT)
    for d in sorted(p for p in ROOT.glob("*/*") if p.is_dir()):
        print(d)
    first_lbl = next(ROOT.rglob("*.txt"))
    print(first_lbl, "\n", "".join(open(first_lbl).readlines()[:3]))

    # ───────── 2. 라벨 시각화 (파일로 저장) ─────────
    name = "WEB10602"
    hits = glob.glob(str(ROOT / "test" / "images" / f"{name}.*"))
    if hits:
        img = cv2.imread(hits[0])
        h, w = img.shape[:2]
        colors = {0: (0, 0, 255), 1: (255, 0, 0)}
        for line in open(ROOT / "test" / "labels" / f"{name}.txt"):
            c, x, y, bw, bh = line.split()
            c = int(c); x, y, bw, bh = map(float, (x, y, bw, bh))
            x1, y1 = int((x - bw / 2) * w), int((y - bh / 2) * h)
            x2, y2 = int((x + bw / 2) * w), int((y + bh / 2) * h)
            cv2.rectangle(img, (x1, y1), (x2, y2), colors[c], 3)
            cv2.putText(img, CLASS_NAMES[c], (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 1, colors[c], 2)
        out = BASE / f"label_vis_{name}.jpg"
        cv2.imwrite(str(out), img)
        print("라벨 시각화 저장:", out)

    # ───────── 3. train / val 분할 ─────────
    random.seed(0)
    val_img = ROOT / "val" / "images"
    if not val_img.exists():
        val_img.mkdir(parents=True); (ROOT / "val" / "labels").mkdir(parents=True)
        imgs = sorted(glob.glob(str(ROOT / "train" / "images" / "*")))
        for p in random.sample(imgs, int(len(imgs) * 0.1)):
            shutil.move(p, val_img)
            lbl = label_path(p)
            if lbl.exists():
                shutil.move(str(lbl), ROOT / "val" / "labels")
    else:
        print("이미 분할되어 있음")
    print("train/val:", len(os.listdir(ROOT / "train" / "images")), len(os.listdir(val_img)))

    # ───────── 4. data.yaml 생성 및 GPU 확인 ─────────
    DATA_YAML.write_text(
        f"path: {ROOT.as_posix()}\ntrain: train/images\nval: val/images\ntest: test/images\n"
        "names:\n  0: smoke\n  1: fire\n", encoding="utf-8")
    print("CUDA 사용 가능:", torch.cuda.is_available(),
          torch.cuda.get_device_name(0) if torch.cuda.is_available() else "(CPU로 학습됨 - 매우 느림)")

    # ───────── 5. 학습 ─────────
    if RESUME:
        YOLO(RUNS / RUN_NAME / "weights" / "last.pt").train(resume=True)
    elif TRAIN:
        model = YOLO("yolo26n.pt")
        model.train(data=str(DATA_YAML), epochs=50, patience=10, cache="disk",
                    imgsz=640, batch=16, project=str(RUNS), name=RUN_NAME, exist_ok=True)
        del model
        gc.collect(); torch.cuda.empty_cache()

    # ───────── 6. 테스트셋 평가 ─────────
    best = YOLO(RUNS / RUN_NAME / "weights" / "best.pt")
    metrics = best.val(data=str(DATA_YAML), split="test", project=str(RUNS), name="test_eval", exist_ok=True)
    print(f"\nmAP50={metrics.box.map50:.3f}  mAP50-95={metrics.box.map:.3f}")
    for i, a50, a in zip(metrics.box.ap_class_index, metrics.box.ap50, metrics.box.ap):
        print(f"  {CLASS_NAMES[int(i)]:6s} mAP50={a50:.3f}  mAP50-95={a:.3f}")
    print("결과 이미지:", RUNS / "test_eval" / "confusion_matrix.png", RUNS / RUN_NAME / "results.png")

    # ───────── 7. 샘플 예측과 정답 비교 ─────────
    test_imgs = sorted(glob.glob(str(ROOT / "test" / "images" / "*")))
    pos = [p for p in test_imgs if has_label(p)]
    bg = [p for p in test_imgs if not has_label(p)]
    print(f"라벨 있음 {len(pos)} / 배경 {len(bg)} / 전체 {len(test_imgs)}")

    random.seed(0)
    sample = random.sample(pos, 12)
    preds = best.predict(sample, conf=0.25, save=True, verbose=False,
                         project=str(RUNS), name="demo_pos", exist_ok=True)
    for p, r in zip(sample, preds):
        pred = r.boxes.cls.int().tolist()
        print(os.path.basename(p), "GT(s,f)=", gt_counts(p), "pred(s,f)=", (pred.count(0), pred.count(1)))

    # ───────── 8. 불(fire) 크기별 검출률 ─────────
    fire_imgs = [p for p in pos if gt_counts(p)[1] > 0]
    rows = []
    for r in predict_chunks(best, fire_imgs, conf=0.25):
        gt = [list(map(float, l.split())) for l in open(label_path(r.path)) if l.strip()]
        gt = [g for g in gt if int(g[0]) == 1]
        H, W = r.orig_shape
        g_xyxy = torch.tensor([[(x - bw / 2) * W, (y - bh / 2) * H, (x + bw / 2) * W, (y + bh / 2) * H]
                               for _, x, y, bw, bh in gt])
        p_xyxy = r.boxes.xyxy[r.boxes.cls == 1].cpu()
        for i, g in enumerate(gt):
            hit = len(p_xyxy) > 0 and box_iou(g_xyxy[i:i + 1], p_xyxy).max().item() >= 0.5
            rows.append((g[3] * g[4], hit))
    a = np.array([x[0] for x in rows]); h = np.array([x[1] for x in rows])
    for lo, hi in [(0, .001), (.001, .005), (.005, .02), (.02, 1)]:
        m = (a >= lo) & (a < hi)
        print(f"면적 {lo}-{hi}: n={m.sum():4d}, recall={h[m].mean():.2f}")

    # ───────── 9. 배경 이미지 오검출률 ─────────
    random.seed(0)
    bg_sample = random.sample(bg, min(500, len(bg)))
    false_alarm = 0
    for r in predict_chunks(best, bg_sample, conf=0.25):
        false_alarm += len(r.boxes) > 0
    print(f"배경 {len(bg_sample)}장 중 오검출 {false_alarm}장 ({false_alarm / len(bg_sample):.1%})")

    # ───────── 10. 임의 이미지·영상 추론 ─────────
    if SRC:
        best.predict(str(SRC), conf=0.25, save=True, project=str(RUNS), name="custom", exist_ok=True)


if __name__ == "__main__":   # Windows에서는 이 가드가 없으면 DataLoader 워커가 스크립트를 재실행해서 에러남
    main()
