# Entrenar YOLOv8 para BOA en Google Colab (gratis)

## 1. Capturar datos en tu Mac

```bash
cd proyecto-tridimensional
source .venv/bin/activate
python scripts/capture_training_frames.py
```

Objetivo: **200–400** fotos con boca abierta, variando iluminación y perfil (niño/adulto simulado en pose).

## 2. Etiquetar

Sube `data/captures/<sesion>/` a [Roboflow](https://roboflow.com) o CVAT.

Clases recomendadas (6 grupos, ver `data/boa_mouth_groups.yaml`):

| ID | Clase | Qué etiquetar |
|----|-------|----------------|
| 0 | `inc_sup` | Incisivos superiores visibles |
| 1 | `inc_inf` | Incisivos inferiores |
| 2 | `can_sup` | Caninos superiores |
| 3 | `can_inf` | Caninos inferiores |
| 4 | `post_sup` | Premolares/molares superiores |
| 5 | `post_inf` | Premolares/molares inferiores |

Exporta formato **YOLOv8**.

Dataset auxiliar solo para ROI de boca (opcional): [mouthOnFace detect](https://universe.roboflow.com/yolo-v8-txseb/mouthonface-detect).

## 3. Notebook Colab

```python
!pip install ultralytics roboflow

from google.colab import files
uploaded = files.upload()  # sube dental_dataset.zip exportado

!unzip -q dental_dataset.zip -d /content/

from ultralytics import YOLO
model = YOLO("yolov8n.pt")
model.train(
    data="/content/dental_dataset/data.yaml",
    epochs=80,
    imgsz=640,
    batch=16,
    project="/content/runs",
    name="boa_teeth",
)
```

## 4. Descargar pesos

```python
from google.colab import files
files.download("/content/runs/detect/boa_teeth/weights/best.pt")
```

Copia a `models/modelo_dientes.pt` en el repo BOA.

## 5. Entrenamiento local (alternativa)

```bash
export ROBOFLOW_API_KEY=tu_clave
python scripts/train_yolo_example.py --local data/boa_mouth_groups.yaml
```

O solo Roboflow:

```bash
python scripts/train_yolo_example.py
```

## 6. Export ONNX (inferencia CPU sin PyTorch)

```bash
yolo export model=models/modelo_dientes.pt format=onnx imgsz=640
```

Integración OpenCV DNN en BOA: fase 2b (pendiente).

## 7. Probar en BOA

Trackbar **Deteccion = 1** en `python main.py`. El buffer temporal suaviza la salida YOLO igual que HSV.
