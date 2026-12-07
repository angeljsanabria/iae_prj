# modelo_tflite — bombo leguero v2 int8

- Artefacto: `ei_bombo_leguero_v2_int8.tflite` (105.3 KB)
- Origen: `ei_bombo_leguero_v2_float32_2026-12-03.onnx` via onnx2tf + TFLiteConverter PTQ
- Modo: `full_integer_int8_io` — I/O `int8` / `int8`, shape in `[1, 760]`, out `[1, 3]`
- PC: TensorFlow `2.13.1`, numpy `1.24.3`, onnx2tf `1.17.0`
- Placa: Python 3.8.5 + `tflite-runtime==2.13.0` (CPU+NEON, sin NPU)
- Features: MFE EI flat 760; no cambiar preprocesado
- Acc train (referencia): float 98.88 % / int8 98.88 %; agree argmax 100.00 %
- Ver tambien: `noGit/output/reporte_cuantizacion_tflite_int8.md`
