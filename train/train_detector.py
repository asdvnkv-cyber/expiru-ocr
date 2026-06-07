"""
Обучение детектора областей этикетки (YOLOv8).

Запуск:
    python train/train_detector.py --data data.yaml --epochs 100 --model yolov8n.pt

В Colab перед этим:
    !pip install ultralytics
    # датасет тянется тем же экспорт-ссылкой Roboflow в формате YOLOv8
"""

import argparse

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data.yaml", help="путь к data.yaml")
    ap.add_argument("--model", default="yolov8n.pt",
                    help="базовые веса (n/s/m — по бюджету GPU)")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--name", default="labels-detector")
    args = ap.parse_args()

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        name=args.name,
        patience=20,              # ранняя остановка
        # аугментации полезны: фото с руки, разные ракурсы и блики
        degrees=10, translate=0.1, scale=0.5, fliplr=0.5, mosaic=1.0,
    )
    # метрики на валидации (mAP, precision, recall по каждому классу)
    metrics = model.val(data=args.data)
    print("mAP50-95:", metrics.box.map)
    print("mAP50:   ", metrics.box.map50)
    print("Лучшие веса:", f"runs/detect/{args.name}/weights/best.pt")


if __name__ == "__main__":
    main()
