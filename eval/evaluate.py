"""
Оценка качества — две части:

  1. Детектор: precision / recall / F1 / mAP по каждому классу
     (через встроенный val() ultralytics — берёт test-сплит из data.yaml).

  2. Сквозные метрики на тестовых фото:
       - доля успешно раскодированных штрихкодов;
       - точность извлечения даты (нужен файл ground_truth.csv,
         см. формат ниже) — exact-match по ISO-дате.

Формат ground_truth.csv (заполняется вручную по test-фото):
    image,barcode,expiry_iso
    test_00344_jpg.rf.xxx.jpg,8801037078688,2022-06-30
    ...
Пустые поля допустимы (если на фото нет штрихкода/даты).

Запуск:
    python eval/evaluate.py --weights runs/detect/labels-detector/weights/best.pt \
                            --data data.yaml \
                            --images test/images \
                            --gt ground_truth.csv
"""

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.pipeline import LabelPipeline, load_image  # noqa: E402


def detector_metrics(weights: str, data: str):
    from ultralytics import YOLO
    m = YOLO(weights)
    r = m.val(data=data, split="test")
    print("\n=== Метрики детектора (test) ===")
    print(f"mAP@0.5      : {r.box.map50:.3f}")
    print(f"mAP@0.5:0.95 : {r.box.map:.3f}")
    names = r.names
    print(f"{'класс':12} {'precision':>10} {'recall':>8} {'F1':>8}")
    for i, p, rec in zip(range(len(r.box.p)), r.box.p, r.box.r):
        f1 = 2 * p * rec / (p + rec) if (p + rec) else 0.0
        print(f"{names.get(i, i):12} {p:10.3f} {rec:8.3f} {f1:8.3f}")


def endtoend_metrics(weights: str, images_dir: str, gt_csv: str):
    gt = {}
    with open(gt_csv, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            gt[row["image"]] = row
    pipe = LabelPipeline(weights, gpu=True, lookup_product=False)  # без сети при оценке

    bc_total = bc_ok = date_total = date_ok = 0
    for img_name, row in gt.items():
        path = os.path.join(images_dir, img_name)
        if not os.path.exists(path):
            continue
        res = pipe.process(load_image(path))

        if row.get("barcode"):
            bc_total += 1
            if res.barcode == row["barcode"]:
                bc_ok += 1
        if row.get("expiry_iso"):
            date_total += 1
            if res.expiry_date == row["expiry_iso"]:
                date_ok += 1

    print("\n=== Сквозные метрики (test) ===")
    if bc_total:
        print(f"Штрихкод (decode accuracy): {bc_ok}/{bc_total} = {bc_ok/bc_total:.1%}")
    if date_total:
        print(f"Срок годности (exact match): {date_ok}/{date_total} = {date_ok/date_total:.1%}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default="data.yaml")
    ap.add_argument("--images", default="test/images")
    ap.add_argument("--gt", default=None, help="ground_truth.csv для сквозных метрик")
    args = ap.parse_args()

    detector_metrics(args.weights, args.data)
    if args.gt:
        endtoend_metrics(args.weights, args.images, args.gt)


if __name__ == "__main__":
    main()
