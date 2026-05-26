# Modelo YOLO para BOA

Coloca aquí tu modelo entrenado con dataset dental (Roboflow Universe, etc.):

```
models/modelo_dientes.pt
```

## Cómo obtener el modelo

1. **Roboflow Universe** — Busca proyectos con etiqueta `yolov8`: [universe.roboflow.com](https://universe.roboflow.com) (ej. "teeth detection", "dental").
2. Entrena o descarga pesos en formato **YOLOv8** (`.pt`).
3. Copia el archivo como `modelo_dientes.pt` en esta carpeta.

## Entrenar el tuyo (rápido)

```bash
pip install ultralytics roboflow
```

Descarga dataset en formato YOLOv8 desde Roboflow y entrena:

```python
from ultralytics import YOLO

model = YOLO("yolov8n.pt")
model.train(data="ruta/al/data.yaml", epochs=50, imgsz=640)
# Copia runs/detect/train/weights/best.pt -> models/modelo_dientes.pt
```

## Clases del modelo

- **Ideal:** nombres FDI (`11`, `21`, `31`, …) — el odontograma se llena pieza a pieza.
- **Genérico:** `Incisivo`, `Canino`, … — BOA asigna el cuadrante según la posición de la caja dentro de la boca (MediaPipe).

## Sin modelo

Si no hay `.pt`, BOA usa detección HSV (trackbar **Deteccion = 0**).
