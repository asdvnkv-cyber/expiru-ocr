"""
MVP-демо (этап 5): Gradio-интерфейс для извлечения данных с этикетки.

Запуск:
    python app/gradio_app.py --weights runs/detect/labels-detector/weights/best.pt

Открывает локальный веб-интерфейс: пользователь загружает фото упаковки,
получает наименование, срок годности, штрихкод и изображение с рамками.
"""

import argparse
import os
import sys

import cv2
import numpy as np
import gradio as gr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.pipeline import LabelPipeline  # noqa: E402
from src.detector import CLASS_NAMES    # noqa: E402

PIPE = None
COLORS = {
    "barcode": (255, 90, 0),
    "exp-date": (0, 200, 0),
    "name": (0, 120, 255),
    "prod-date": (200, 0, 200),
}


def draw(image_bgr, dets):
    out = image_bgr.copy()
    for d in dets:
        x1, y1, x2, y2 = d.xyxy
        color = COLORS.get(d.cls_name, (255, 255, 255))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 3)
        cv2.putText(out, f"{d.cls_name} {d.conf:.2f}", (x1, max(0, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    return out


def analyze(image_rgb):
    if image_rgb is None:
        return None, "Загрузите фото упаковки."
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    dets = PIPE.detector.detect(image_bgr)
    result = PIPE.process(image_bgr)

    annotated = cv2.cvtColor(draw(image_bgr, dets), cv2.COLOR_BGR2RGB)

    lines = [
        f"**Наименование:** {result.product_name or '—'}"
        + (f"  _(источник: {result.name_source})_" if result.product_name else ""),
        f"**Срок годности:** {result.expiry_date or '—'}",
        f"**Дата изготовления:** {result.production_date or '—'}",
        f"**Штрихкод:** {result.barcode or '—'}",
    ]
    if result.raw_exp_text:
        lines.append(f"\n_OCR области даты:_ `{result.raw_exp_text}`")
    for n in result.notes:
        lines.append(f"\n⚠️ {n}")
    return annotated, "\n\n".join(lines)


def build_ui():
    with gr.Blocks(title="OCR товарных этикеток") as demo:
        gr.Markdown(
            "# OCR товарных этикеток\n"
            "Загрузите фото упаковки — система извлечёт **наименование, "
            "срок годности и штрихкод** для автоматизированного контроля запасов."
        )
        with gr.Row():
            inp = gr.Image(type="numpy", label="Фото упаковки", sources=["upload", "webcam"])
            with gr.Column():
                out_img = gr.Image(label="Найденные области")
                out_txt = gr.Markdown(label="Результат")
        gr.Button("Распознать", variant="primary").click(
            analyze, inputs=inp, outputs=[out_img, out_txt]
        )
    return demo


def main():
    global PIPE
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--no-gpu", action="store_true")
    ap.add_argument("--share", action="store_true", help="публичная ссылка (для скринкаста)")
    args = ap.parse_args()

    PIPE = LabelPipeline(args.weights, conf=args.conf, gpu=not args.no_gpu)
    build_ui().launch(share=args.share)


if __name__ == "__main__":
    main()
