# BOA — Boca Optical Assistant

Prototipo universitario de **lámpara dental virtual** + **odontograma FDI en vivo** desde webcam.

Detecta la boca con **MediaPipe Face Mesh**, estima qué dientes están visibles (heurística HSV + suavizado temporal), dibuja un foco de luz ajustable y exporta telemetría por **WebSocket** para un futuro dashboard web.

> **Aviso:** prototipo académico, no es un dispositivo médico certificado.

---

## Qué hace hoy

| Función | Estado |
|---------|--------|
| Webcam espejada + foco gaussiano | OK |
| Tracking boca / manos / pose cabeza | OK |
| Odontograma FDI (Niño 20 / Adulto 32 / Abuelo 28) | OK |
| Detección HSV + buffer temporal por diente | OK |
| CSV de sesión + capturas (`S`) | OK |
| WebSocket `ws://127.0.0.1:8765` | OK |
| YOLO opcional (`models/modelo_dientes.pt`) | Opcional |
| Dashboard React | Pendiente (Fase 3) |

---

## Requisitos (Mac)

- **macOS** 12+ (Apple Silicon o Intel)
- **Python 3.9–3.11** (recomendado 3.11; evita 3.12+ con MediaPipe legacy)
- Webcam integrada o externa
- [Cursor](https://cursor.com) o Terminal con permiso de **Cámara**

Comprueba Python:

```bash
python3 --version
# Debe mostrar 3.9.x, 3.10.x o 3.11.x
```

---

## Instalación rápida (Mac)

### 1. Clonar el repo

```bash
git clone https://github.com/TU_USUARIO/TU_REPO.git
cd TU_REPO
```

> Si el repo tiene una carpeta anidada `proyecto-tridimensional/`, entra en ella:
>
> ```bash
> cd proyecto-tridimensional
> ```

### 2. Entorno virtual e dependencias

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

La primera instalación puede tardar varios minutos (OpenCV, MediaPipe, Ultralytics).

### 3. Permiso de cámara (importante en Mac)

**Ajustes del Sistema** → **Privacidad y seguridad** → **Cámara** → activa:

- **Terminal**, o
- **Cursor** (si ejecutas desde el IDE)

Cierra y vuelve a abrir Terminal/Cursor si ya habías denegado el permiso.

### 4. Ejecutar

```bash
source .venv/bin/activate
python main.py
```

Deberías ver la ventana **`BOA - Boca Optical Assistant`** y en consola algo como:

```text
Registro de sesion: .../sesiones_boa/20260526_HHMMSS
Telemetria WebSocket: ws://127.0.0.1:8765
```

**Salir:** `Q`, `q` o `Esc`.

---

## Controles (trackbars en la ventana)

| Control | Uso |
|---------|-----|
| **Brillo / Radio / Suavizado / Offset Vertical** | Lámpara virtual |
| **Sector** | `0` = automático; `1–6` = forzar zona (demo) |
| **Paciente** | `0` Niño · `1` Adulto · `2` Abuelo |
| **Deteccion** | `0` HSV (default) · `1` YOLO (si hay modelo) |
| **Debug** | `1` = máscara HSV + ratios por cuadrante (SD/SI/ID/II) |

| Tecla | Acción |
|-------|--------|
| **S** | Guardar captura PNG + línea en CSV |
| **Q** | Salir |

---

## Estructura del proyecto

```text
.
├── main.py                 # Entrada principal (webcam + UI)
├── perception.py           # MediaPipe: boca, labios, manos
├── illuminator.py          # Foco gaussiano
├── dental_zones.py         # HSV, cuadrantes FDI, odontograma HUD
├── temporal_fdi.py         # Suavizado temporal por diente
├── patient_profile.py      # Perfiles NINO / ADULTO / ABUELO
├── pose_estimator.py       # Pitch / yaw / roll
├── session_log.py          # CSV en sesiones_boa/
├── telemetry_server.py     # WebSocket
├── yolo_teeth.py           # Detección opcional YOLOv8
├── requirements.txt
├── models/                 # Colocar modelo_dientes.pt aquí (opcional)
├── scripts/
│   ├── capture_training_frames.py
│   └── train_yolo_example.py
├── docs/
│   └── COLAB_TRAINING.md
├── data/
│   └── boa_mouth_groups.yaml
├── OPENSOURCE.md           # Referencias y roadmap
└── sesiones_boa/           # Generado al correr (gitignored)
```

---

## Telemetría WebSocket

Cada frame se publica en `ws://127.0.0.1:8765` (JSON):

```json
{
  "pose": { "pitch": 0, "yaw": -5.2, "roll": 1.1 },
  "dental_state": {
    "upper_left": true,
    "upper_right": true,
    "lower_left": true,
    "lower_right": true
  },
  "hand_block": false,
  "profile_id": "ADULTO",
  "confidence": 0.71,
  "fdi_active": [11, 12, 21, 22],
  "quadrant_evidence": {
    "sup_izq": 0.12,
    "sup_der": 0.11,
    "inf_izq": 0.06,
    "inf_der": 0.10
  }
}
```

Prueba rápida (con [websocat](https://github.com/vi/websocat)):

```bash
brew install websocat
websocat ws://127.0.0.1:8765
```

---

## Registro de sesión

Cada ejecución crea:

```text
sesiones_boa/<YYYYMMDD_HHMMSS>/
  registro.csv      # zona, FDI activos, confianza, ev_* por cuadrante
  captura_001_....png
```

---

## YOLO (opcional)

Sin modelo, BOA funciona solo con HSV (`Deteccion = 0`).

Para usar YOLO:

1. Entrena o descarga un `.pt` (ver [docs/COLAB_TRAINING.md](docs/COLAB_TRAINING.md)).
2. Cópialo como `models/modelo_dientes.pt`.
3. En la app, trackbar **Deteccion = 1**.

---

## Abrir en Cursor y seguir el desarrollo

### 1. Abrir la carpeta correcta

En Cursor: **File → Open Folder** → selecciona la carpeta que contiene `main.py` y `requirements.txt`.

### 2. Terminal integrada

```bash
source .venv/bin/activate
python main.py
```

### 3. Prompt sugerido para el agente de Cursor

Copia y pega esto en el chat de Cursor (Agent mode):

```text
Estoy en el repo BOA (Boca Optical Assistant), tesis universitaria.
Stack: Python, OpenCV, MediaPipe Face Mesh, odontograma FDI en vivo.

Lee README.md y OPENSOURCE.md. El código principal está en main.py,
dental_zones.py, perception.py y temporal_fdi.py.

Fase 1 ya implementada: buffer temporal FDI, WebSocket, CSV con evidencia.
Quiero que continúes con la Fase 2:
- Entrenar YOLOv8n con capturas propias (docs/COLAB_TRAINING.md)
- Fusión HSV + YOLO
- Mejorar detección en cuadrante inferior con sombra de labio

Antes de cambiar código, ejecuta python main.py y confirma que corre en Mac.
Respóndeme en español.
```

Ajusta el final del prompt según lo que quieras priorizar (dashboard React, evaluación con matriz de confusión, etc.).

---

## Roadmap (resumen)

| Fase | Objetivo |
|------|----------|
| **1** | HSV confiable + telemetría + CSV (hecho) |
| **2** | Dataset propio + YOLOv8n + fusión HSV/YOLO + ONNX CPU |
| **3** | Dashboard React (`react-odontogram`) + REST sesiones |

Detalle: [OPENSOURCE.md](OPENSOURCE.md).

---

## Solución de problemas

### `No se pudo abrir la webcam`

- Revisa permiso de **Cámara** para Terminal/Cursor (ver arriba).
- Cierra Zoom/Meet/FaceTime que usen la cámara.

### `ModuleNotFoundError: mediapipe` / `cv2`

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

### MediaPipe falla en Python 3.12+

Usa Python 3.11:

```bash
brew install python@3.11
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### FPS bajo en Intel Mac

En `main.py`, al crear el tracker:

```python
tracker = BocaTracker(process_scale=0.5)
```

### Odontograma no marca todos los dientes

- Trackbar **Sector = 0** (automático).
- **Debug = 1** y mira `II:` (inf. izq.); si es bajo, mejora luz frontal.
- Abre la boca más y mira de frente unos 0,5 s (buffer temporal).

### `RuntimeError: Event loop is closed` al salir

Actualiza a la última versión del repo; el cierre de WebSocket ya está corregido en `telemetry_server.py`.

### YOLO no carga

- Archivo esperado: `models/modelo_dientes.pt` (no se sube a Git por tamaño).
- Sin modelo → deja **Deteccion = 0**.

---

## Subir a GitHub (para el dueño del repo)

Desde la carpeta del proyecto (donde está `main.py`):

```bash
git init
git add .
git commit -m "BOA: prototipo lámpara dental + odontograma FDI en vivo"
git branch -M main
git remote add origin https://github.com/TU_USUARIO/TU_REPO.git
git push -u origin main
```

No se suben (ver `.gitignore`): `.venv/`, `sesiones_boa/`, `models/*.pt`, capturas de entrenamiento.

---

## Licencias

| Componente | Licencia |
|------------|----------|
| BOA (código propio) | Definir en el repo (ej. MIT o AGPL si usas YOLO en producción) |
| MediaPipe, OpenCV | Apache 2.0 |
| Ultralytics YOLO | AGPL-3.0 — ver [documentación](https://docs.ultralytics.com/) |

---

## Créditos

Proyecto de tesis — detección intraoral en vivo sin dataset dental público equivalente; composición de piezas open source documentada en [OPENSOURCE.md](OPENSOURCE.md).
