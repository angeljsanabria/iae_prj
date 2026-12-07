# UNIHIKER M10 — info basica

| Item | Valor |
|------|--------|
| Placa | UNIHIKER M10 (DFR0706) |
| CPU | Rockchip RK3308 — 4x Cortex-A35 @ 1.2 GHz |
| Co-procesador | GD32VF103C8T6 (RISC-V) |
| RAM | 512 MB DDR3 |
| Almacenamiento | 16 GB eMMC |
| OS Unihiker | v0.4.2 |
| Distro base | Debian 10 (buster) |
| Python de trabajo (ML / ONNX) | **3.8.5** — seteado con `pyenv global 3.8.5` |
| Python system (placa) | 3.7.3 — `pyenv global system` si hace falta |
| pyenv | Instalado. Versiones: system (3.7.3), **3.8.5 (activa)**, 3.12.7 |
| NPU | **No** — el RK3308 no trae NPU |
| GPU | **No** |
| SIMD / vectorial | **Si: NEON** (ARMv8 Advanced SIMD) + **VFPv4** (FPU). No tiene extensiones tipo ESP32-S3 (PIE/vector AI dedicadas) ni SVE |
| Crypto HW | Extensiones ARMv8 Crypto (AES/SHA) en CPU |
| Audio HW util para ML | Codec integrado multi-ADC + **VAD por hardware** (deteccion de actividad de voz) |
| ML / Computer Vision | Por **CPU + NEON** (software). Tipico: OpenCV, ONNX Runtime, Torch, MediaPipe, YOLO/MobileNet livianos. Sin aceleracion NPU |
| Pantalla | 2.8" touch 240x320 |
| Microfono | Capacitive + codec interno RK3308 (ALSA) |
| Wi-Fi / BT | RTL8723DS 2.4 GHz / BT 4.0 |

Comparacion rapida vs ESP32-S3: la S3 es MCU con instrucciones vectoriales propias y TinyML embebido; la M10 es SBC Linux (mas RAM/storage/libs) pero **sin NPU** — acelera ML via **NEON/FPU** y 4 nucleos A35, no via motor de IA dedicado.

---

## Python (pyenv)

Entorno de este proyecto: **3.8.5** (onnxruntime, numpy, prueba de modelo; luego TFLite).

```bash
pyenv global 3.8.5
python --version      # debe decir 3.8.5
which python

# volver al de la placa:
pyenv global system   # 3.7.3
```

## Comandos opcionales (si queres completar mas)

```bash
arecord -l
cat /proc/asound/cards
python3 -c "import cv2; print('opencv', cv2.__version__)" 2>/dev/null || echo "opencv: no"
python3 -c "import onnxruntime as ort; print('onnxruntime', ort.__version__)" 2>/dev/null || echo "onnxruntime: no"
python3 -c "import torch; print('torch', torch.__version__)" 2>/dev/null || echo "torch: no"
```

