# OCR товарных этикеток (ритейл / логистика)

Извлечение из фотографий упаковок: **наименование, срок годности, штрихкод** —
для автоматизированного контроля запасов и обновления данных о товарах.

## Архитектура

Задача разбита на части, под каждую — свой инструмент:

| Часть | Решение | Обучается? |
|---|---|---|
| Поиск областей (barcode / exp-date / name / prod-date) | детектор **YOLOv8** | **да** — на нашей разметке |
| Распознавание текста (кор. + лат.) | **EasyOCR** `['ko','en']` | нет (предобучен) |
| Срок годности из текста | парсер на регулярках (`src/dates.py`) | нет |
| Штрихкод | **pyzbar** (EAN-13/UPC) | нет |
| Наименование по штрихкоду | **Open Food Facts** | нет |

**Почему так.** Обучать OCR с нуля для смешанных корейско-латинских надписей
нереалистично (нужны десятки тысяч строк и GPU). Поэтому обучается лёгкий
детектор областей — он даёт честные метрики precision/recall/F1/mAP и
позволяет запускать OCR только внутри нужных рамок, повышая точность.

**Важно про датасет.** Классы `name` (5 разметок) и `prod-date` (1) в данных
почти отсутствуют, тогда как `barcode` и `exp-date` размечены почти везде.
Поэтому детектор уверенно работает по штрихкоду и сроку годности, а
наименование берётся по штрихкоду из базы (не от детектора). Дисбаланс классов —
известное ограничение, см. раздел «Ограничения».

## Структура

```
expiry-ocr/
├── data.yaml                  # конфиг датасета (YOLO, 4 класса)
├── requirements.txt
├── src/
│   ├── detector.py            # YOLOv8: поиск областей
│   ├── ocr.py                 # EasyOCR (ko+en)
│   ├── barcode.py             # pyzbar: чтение штрихкодов
│   ├── dates.py               # парсер дат (тестируемый, без зависимостей)
│   ├── product_lookup.py      # Open Food Facts
│   └── pipeline.py            # сборка: фото -> структурированный результат
├── train/train_detector.py    # обучение детектора
├── eval/evaluate.py           # метрики детектора + сквозные метрики
└── app/gradio_app.py          # MVP-демо (Gradio)
```

## Установка

```bash
pip install -r requirements.txt
# системная зависимость pyzbar:
sudo apt-get install -y libzbar0     # Ubuntu/Colab;  macOS: brew install zbar
```

## 1. Обучение детектора (Google Colab, GPU)

```python
# Colab: Среда выполнения -> Сменить среду -> GPU
!pip install ultralytics
!curl -L "https://app.roboflow.com/ds/L13amh1AN0?key=iBwbhb08ce" -o ds.zip
!unzip -q ds.zip -d dataset
# ВАЖНО: в data.yaml пути должны указывать на dataset/train, dataset/valid, dataset/test
!yolo detect train data=dataset/data.yaml model=yolov8n.pt epochs=100 imgsz=640
```

или локально: `python train/train_detector.py --data data.yaml --epochs 100`

Лучшие веса: `runs/detect/*/weights/best.pt`.

## 2. Оценка (метрики для отчёта)

```bash
python eval/evaluate.py --weights runs/detect/labels-detector/weights/best.pt \
                        --data data.yaml --images test/images \
                        --gt eval/ground_truth.csv
```

Выводит mAP@0.5, mAP@0.5:0.95, precision/recall/F1 по каждому классу (детектор),
а также точность чтения штрихкода и срока годности (сквозные метрики).
Для сквозных метрик заполни `eval/ground_truth.csv` по шаблону
`eval/ground_truth_TEMPLATE.csv` (два примера уже размечены).

## 3. Запуск демо (MVP)

```bash
python app/gradio_app.py --weights runs/detect/labels-detector/weights/best.pt
# публичная ссылка для скринкаста:
python app/gradio_app.py --weights .../best.pt --share
```

## Скринкаст (этап 5)

Запиши экран с `--share`: загрузка 3–4 разных фото (уксус с `BEST BEFORE`,
кофе с корейским `유통기한`, фото со смазанным штрихкодом) и вывод результата.

## Ограничения и будущая работа

- `name` / `prod-date` слабо представлены в датасете → детектор по ним
  ненадёжен; наименование берётся по штрихкоду. Решение: доразметить эти классы.
- Open Food Facts слабо покрывает корейские товары → наименование часто `—`.
  Альтернатива: локальный справочник штрихкодов ритейлера.
- Неоднозначность форматов дат (ДД/ММ/ГГ vs ГГ.ММ.ДД) разрешается эвристикой
  по разделителю и диапазонам; редкие форматы могут требовать правил.
