# BOA — Recursos open source (GitHub y alternativas)

BOA combina **MediaPipe Face Mesh** + heurísticas HSV con suavizado temporal por diente. YOLOv8 es opcional (`models/modelo_dientes.pt`) cuando hay un modelo entrenado con capturas propias.

## Lo que ya usamos

| Proyecto | Uso en BOA | Licencia |
|----------|-----------|----------|
| MediaPipe Face Mesh | ROI boca, yaw, polígono labial | Apache 2.0 |
| OpenCV | Webcam, UI, DNN/ONNX futuro | Apache 2.0 |
| NumPy | Máscaras HSV, rejilla FDI | BSD |
| websockets | Telemetría `ws://127.0.0.1:8765` | BSD |
| Ultralytics YOLOv8 (opcional) | Detección por grupo dental | AGPL-3.0 |

## Ranking por utilidad (complementos)

| # | Proyecto | Aporte |
|---|----------|--------|
| 1 | [react-odontogram](https://github.com/biomathcode/react-odontogram) | Esquema FDI en React; referencia para payload WebSocket |
| 2 | [odontogram (npm)](https://www.npmjs.com/package/odontogram) | Modos `adult` / `baby` / `old` = perfiles BOA |
| 3 | [zendev2112/odontograma](https://github.com/zendev2112/odontograma) | Mapeo superficies FDI (JSON) |
| 4 | [yolov8_caries_detector](https://github.com/AndreyGermanov/yolov8_caries_detector) | Patrón servicio + `best.pt` |
| 5 | [mouthOnFace detect (Roboflow)](https://universe.roboflow.com/yolo-v8-txseb/mouthonface-detect) | Pre-train ROI boca (no FDI fino) |
| 6 | [yolov8-live-tracker](https://github.com/dananjayaabeytd/yolov8-live-tracker) | Streaming MJPEG + Flask (dashboard futuro) |

**Domain gap:** la mayoría de modelos dentales en GitHub están entrenados en **radiografías**, no en webcam intraoral en vivo. No hay un `modelo_dientes.pt` genérico fiable; hay que entrenar con capturas propias (ver `docs/COLAB_TRAINING.md`).

## Roadmap técnico

1. **Fase 1 (actual):** HSV + `TemporalToothBuffer` + confianza por frame + WebSocket enriquecido.
2. **Fase 2:** YOLOv8n con 6 clases (grupos dentales), export ONNX, fusión: diente activo si `(HSV temporal ≥ 55%) OR (YOLO conf ≥ 0.4 en ≥ 3 frames)`.
3. **Fase 3:** Dashboard React (`react-odontogram` o `<og-odontogram>`), REST de sesiones, hardware LED opcional.

## MediaPipe Tasks API

No migrar aún a Face Landmarker nuevo: en algunos dispositivos la API legacy usada por BOA sigue siendo más rápida. Ver issue [mediapipe#5699](https://github.com/google-ai-edge/mediapipe/issues/5699).

## Licencias

- **MediaPipe / OpenCV:** Apache 2.0 — uso académico sin restricción especial.
- **Ultralytics YOLO:** AGPL-3.0 — publicar BOA bajo AGPL si distribuyes binarios con YOLO; alternativa Apache 2.0: portes como keras-cv (ecosistema distinto).
- Revisar licencia de cada repo antes de copiar código literal.
