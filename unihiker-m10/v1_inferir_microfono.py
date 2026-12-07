# -*- coding: utf-8 -*-
"""
Inferencia en vivo (SSH, sin UI) — v1 TFLite int8.

  pyenv global 3.8.5
  python v1_inferir_microfono.py

Mic: mic_base (card 1). Audio: 16 kHz mono. Features: mfe_ei -> TFLite int8.
Runtime: tflite-runtime (compatible 2.13.0).

Presupuesto real-time = un hop (PRESUPUESTO_HOP_MS). Si MFE+TFLite lo pasan,
se descartan hops de audio hasta reenganchar.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from tflite_runtime.interpreter import Interpreter

from config import UMBRAL_ANILLO, UMBRAL_PARCHE
from mic_base import close_stream, open_stream, read_chunk, rms_s16, vu_text
from mfe_ei import (
    CLASES,
    FFT_LENGTH,
    FRAME_LENGTH_S,
    FRAME_STRIDE_S,
    FS,
    HIGH_FREQ,
    HOP_MS,
    HOP_SAMPLES,
    LOW_FREQ,
    N_FEATURES,
    NOISE_FLOOR_DB,
    NUM_FILTERS,
    WINDOW_MS,
    WINDOW_SAMPLES,
    mfe_ei,
)

TFLITE_PATH = Path(__file__).resolve().parent / "modelo_tflite" / (
    "v1_ei_bombo_leguero_v2_int8.tflite"
)

MIN_CAIDA = 0.15
MIN_SUBIDA = 0.10

PRESUPUESTO_HOP_MS = HOP_MS
PRESUPUESTO_HOP_S = PRESUPUESTO_HOP_MS / 1000.0


class TfliteInt8Classifier:
    """Carga .tflite con I/O int8; quantiza features float y dequantiza scores."""

    def __init__(self, model_path):
        self.interpreter = Interpreter(model_path=str(model_path))
        self.interpreter.allocate_tensors()
        self.inp = self.interpreter.get_input_details()[0]
        self.out = self.interpreter.get_output_details()[0]
        self.in_scale, self.in_zp = self.inp["quantization"]
        self.out_scale, self.out_zp = self.out["quantization"]
        self.in_idx = self.inp["index"]
        self.out_idx = self.out["index"]

    def predict(self, feats_float_1x760):
        """feats float32 shape (1, 760) ~0..1 -> scores float32 shape (3,)."""
        x = feats_float_1x760.astype(np.float32)
        if self.in_scale == 0:
            q = x.astype(self.inp["dtype"])
        else:
            q = np.round(x / self.in_scale + self.in_zp)
            q = np.clip(q, -128, 127).astype(self.inp["dtype"])
        self.interpreter.set_tensor(self.in_idx, q)
        self.interpreter.invoke()
        yq = self.interpreter.get_tensor(self.out_idx)
        if self.out_scale == 0:
            return yq.reshape(-1).astype(np.float32)
        y = (yq.astype(np.float32) - self.out_zp) * self.out_scale
        return y.reshape(-1)


class DetectorPicos:
    """Un evento por pico de score; separa golpes si hay valle entre picos.

    Latencias del hop del pico: mfe luego tflite. total = suma.
    """

    def __init__(self, min_caida, min_subida):
        self.min_caida = min_caida
        self.min_subida = min_subida
        self.clase = None
        self.fase = "idle"
        self.peak = 0.0
        self.peak_mfe_ms = 0.0
        self.peak_inf_ms = 0.0
        self.valley = 0.0
        self.hops_pico = 0

    def _score_clase(self, clase, scores):
        return float(scores[1] if clase == "anillo" else scores[2])

    def _guardar_latencia(self, mfe_ms, inf_ms):
        self.peak_mfe_ms = mfe_ms
        self.peak_inf_ms = inf_ms

    def _emitir(self, clase, score, hops, mfe_ms, inf_ms):
        total_ms = mfe_ms + inf_ms
        print()
        print(
            "-> %s  score=%.3f  hops=%d  "
            "mfe_ms=%.1f  tflite_ms=%.1f  total_ms=%.1f"
            % (clase, score, hops, mfe_ms, inf_ms, total_ms),
            flush=True,
        )

    def _cerrar_pico(self):
        if self.clase is not None and self.hops_pico >= 1:
            self._emitir(
                self.clase,
                self.peak,
                self.hops_pico,
                self.peak_mfe_ms,
                self.peak_inf_ms,
            )
        self.fase = "idle"
        self.clase = None
        self.peak = 0.0
        self.valley = 0.0
        self.hops_pico = 0

    def actualizar(self, golpe, scores, mfe_ms, inf_ms):
        if golpe is None:
            if self.fase != "idle":
                self._cerrar_pico()
            return

        s = self._score_clase(golpe, scores)

        if self.clase is not None and golpe != self.clase and self.fase != "idle":
            self._cerrar_pico()

        if self.fase == "idle":
            self.clase = golpe
            self.fase = "up"
            self.peak = s
            self._guardar_latencia(mfe_ms, inf_ms)
            self.valley = s
            self.hops_pico = 1
            return

        self.clase = golpe
        self.hops_pico += 1

        if self.fase == "up":
            if s >= self.peak:
                self.peak = s
                self._guardar_latencia(mfe_ms, inf_ms)
            elif self.peak - s >= self.min_caida:
                self.fase = "down"
                self.valley = s
            return

        if s <= self.valley:
            self.valley = s
            return
        if s - self.valley >= self.min_subida:
            self._emitir(
                self.clase,
                self.peak,
                self.hops_pico,
                self.peak_mfe_ms,
                self.peak_inf_ms,
            )
            self.fase = "up"
            self.peak = s
            self._guardar_latencia(mfe_ms, inf_ms)
            self.valley = s
            self.hops_pico = 1

    def flush(self):
        if self.fase != "idle":
            self._cerrar_pico()


def bytes_to_i16(pcm_bytes):
    return np.frombuffer(pcm_bytes, dtype="<i2").copy()


def clase_por_umbral(scores, umbral_anillo, umbral_parche):
    s_anillo = float(scores[1])
    s_parche = float(scores[2])
    ok_anillo = s_anillo >= umbral_anillo
    ok_parche = s_parche >= umbral_parche
    if ok_anillo and ok_parche:
        return "anillo" if s_anillo >= s_parche else "parche"
    if ok_anillo:
        return "anillo"
    if ok_parche:
        return "parche"
    return None


def _fila(nombre, valor, ancho=28):
    print("  %-*s %s" % (ancho, nombre, valor))


def leer_hop(proc, buf):
    data = read_chunk(proc, chunk=HOP_SAMPLES)
    if data is None:
        return buf, None
    mono = bytes_to_i16(data)
    buf = np.concatenate([buf[HOP_SAMPLES:], mono])
    return buf, mono


def reenganchar_tiempo_real(proc, buf, t_audio):
    saltadas = 0
    while (time.perf_counter() - t_audio) > PRESUPUESTO_HOP_S:
        buf, mono = leer_hop(proc, buf)
        if mono is None:
            break
        print("\r%s" % vu_text(rms_s16(mono.tobytes())), end="", flush=True)
        saltadas += 1
        t_audio += PRESUPUESTO_HOP_S
    return buf, saltadas


def imprimir_tabla_arranque(clf):
    bytes_model = TFLITE_PATH.stat().st_size
    print("=== Parametros / modelo v1 TFLite ===")
    _fila("modelo", TFLITE_PATH.name)
    _fila("archivo TFLite", "%.1f KB" % (bytes_model / 1024.0))
    _fila(
        "entrada",
        "dtype=%s  shape=%s  scale=%s zp=%s"
        % (clf.inp["dtype"], clf.inp["shape"], clf.in_scale, clf.in_zp),
    )
    _fila(
        "salida",
        "dtype=%s  shape=%s  scale=%s zp=%s"
        % (clf.out["dtype"], clf.out["shape"], clf.out_scale, clf.out_zp),
    )
    _fila("clases", ", ".join(CLASES))
    print("  --- audio / MFE ---")
    _fila("fs", "%d Hz, mono int16" % FS)
    _fila(
        "ventana / hop",
        "%d ms (%d samp) / %d ms (%d samp)"
        % (WINDOW_MS, WINDOW_SAMPLES, HOP_MS, HOP_SAMPLES),
    )
    _fila(
        "presupuesto hop",
        "%d ms (si total_ms lo pasa, descarta audio)" % PRESUPUESTO_HOP_MS,
    )
    _fila("MFE frame/stride", "%s s / %s s" % (FRAME_LENGTH_S, FRAME_STRIDE_S))
    _fila("MFE filtros / FFT", "%d / %d" % (NUM_FILTERS, FFT_LENGTH))
    _fila("MFE low/high", "%g / %g Hz" % (LOW_FREQ, HIGH_FREQ))
    _fila("noise floor", "%s dB" % NOISE_FLOOR_DB)
    _fila("features", "%d (= 19 x 40)" % N_FEATURES)
    print("  --- decision (config.py) ---")
    _fila("umbral parche", "%.2f" % UMBRAL_PARCHE)
    _fila("umbral anillo", "%.2f" % UMBRAL_ANILLO)
    _fila("min caida / subida", "%.2f / %.2f" % (MIN_CAIDA, MIN_SUBIDA))
    print("====================================")


def main():
    if not TFLITE_PATH.is_file():
        raise SystemExit("no esta el modelo: %s" % TFLITE_PATH)

    clf = TfliteInt8Classifier(TFLITE_PATH)
    detector = DetectorPicos(MIN_CAIDA, MIN_SUBIDA)

    imprimir_tabla_arranque(clf)
    print("Ctrl+C para salir. Atraso > presupuesto hop => saltar audio.")
    print("---")

    buf = np.zeros(WINDOW_SAMPLES, dtype=np.int16)
    llenado = 0
    idx = 0
    saltadas = 0
    latencias_ms = []

    proc = open_stream()
    try:
        while True:
            data = read_chunk(proc, chunk=HOP_SAMPLES)
            if data is None:
                print("stream corto")
                break

            mono = bytes_to_i16(data)
            print("\r%s" % vu_text(rms_s16(data)), end="", flush=True)

            if llenado < WINDOW_SAMPLES:
                n = min(HOP_SAMPLES, WINDOW_SAMPLES - llenado)
                buf[llenado : llenado + n] = mono[:n]
                llenado += n
                if llenado < WINDOW_SAMPLES:
                    continue
            else:
                buf = np.concatenate([buf[HOP_SAMPLES:], mono])

            t_audio = time.perf_counter()
            feats = mfe_ei(buf).reshape(1, N_FEATURES)
            t1 = time.perf_counter()
            scores = clf.predict(feats)
            t2 = time.perf_counter()

            mfe_ms = (t1 - t_audio) * 1000.0
            inf_ms = (t2 - t1) * 1000.0
            total_ms = mfe_ms + inf_ms
            latencias_ms.append(total_ms)

            golpe = clase_por_umbral(scores, UMBRAL_ANILLO, UMBRAL_PARCHE)
            detector.actualizar(golpe, scores, mfe_ms, inf_ms)
            idx += 1

            print(
                "\r%s  amb=%.2f ani=%.2f par=%.2f  %s  "
                "mfe=%.1fms tflite=%.1fms tot=%.1fms   "
                % (
                    vu_text(rms_s16(data)),
                    float(scores[0]),
                    float(scores[1]),
                    float(scores[2]),
                    golpe if golpe else "-",
                    mfe_ms,
                    inf_ms,
                    total_ms,
                ),
                end="",
                flush=True,
            )

            buf, n_skip = reenganchar_tiempo_real(proc, buf, t_audio)
            saltadas += n_skip
    except KeyboardInterrupt:
        detector.flush()
        print("\n---")
        print("inferidas: %d  saltadas_por_atraso: %d" % (idx, saltadas))
        if latencias_ms:
            arr = np.asarray(latencias_ms, dtype=np.float64)
            print(
                "total_ms  mean=%.1f  p50=%.1f  p95=%.1f  max=%.1f"
                % (
                    float(arr.mean()),
                    float(np.percentile(arr, 50)),
                    float(np.percentile(arr, 95)),
                    float(arr.max()),
                )
            )
    finally:
        close_stream(proc)


if __name__ == "__main__":
    main()
