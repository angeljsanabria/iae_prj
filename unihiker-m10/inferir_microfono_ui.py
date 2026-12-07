# -*- coding: utf-8 -*-
"""
Inferencia en vivo + UI Unihiker (VU + evento en pantalla).

  pyenv global 3.8.5
  python inferir_microfono_ui.py

Misma logica que inferir_microfono.py, mas:
  - barra VU [####----------------] en pantalla
  - linea Parche/Anillo + score (3 decimales) al detectar
  - logs: ui_ms y total_ui_ms = total_ms + ui_ms
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from unihiker import GUI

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

ONNX_PATH = Path(__file__).resolve().parent / "modelo_base_onnx" / (
    "ei_bombo_leguero_v2_float32_2026-12-03.onnx"
)

MIN_CAIDA = 0.15
MIN_SUBIDA = 0.10

PRESUPUESTO_HOP_MS = HOP_MS
PRESUPUESTO_HOP_S = PRESUPUESTO_HOP_MS / 1000.0

VU_ANCHO = 20
VU_RMS_REF = 3000.0

# Historial visual (1 linea, 18 slots). "<" vacio; "O" parche; "X" anillo.
HIST_LEN = 18
HIST_VACIO = "<"
HIST_PARCHE = "O"
HIST_ANILLO = "X"


class DetectorPicos:
    """Un evento por pico de score; separa golpes si hay valle entre picos."""

    def __init__(self, min_caida, min_subida):
        self.min_caida = min_caida
        self.min_subida = min_subida
        self.clase = None
        self.fase = "idle"
        self.peak = 0.0
        self.peak_mfe_ms = 0.0
        self.peak_ort_ms = 0.0
        self.valley = 0.0
        self.hops_pico = 0
        self.last_emit = None  # (clase, score, hops, mfe_ms, ort_ms)

    def _score_clase(self, clase, scores):
        return float(scores[1] if clase == "anillo" else scores[2])

    def _guardar_latencia(self, mfe_ms, ort_ms):
        self.peak_mfe_ms = mfe_ms
        self.peak_ort_ms = ort_ms

    def _emitir(self, clase, score, hops, mfe_ms, ort_ms):
        total_ms = mfe_ms + ort_ms
        self.last_emit = (clase, score, hops, mfe_ms, ort_ms)
        print()
        print(
            "-> %s  score=%.3f  hops=%d  "
            "mfe_ms=%.1f  ort_ms=%.1f  total_ms=%.1f"
            % (clase, score, hops, mfe_ms, ort_ms, total_ms),
            flush=True,
        )

    def _cerrar_pico(self):
        if self.clase is not None and self.hops_pico >= 1:
            self._emitir(
                self.clase,
                self.peak,
                self.hops_pico,
                self.peak_mfe_ms,
                self.peak_ort_ms,
            )
        self.fase = "idle"
        self.clase = None
        self.peak = 0.0
        self.valley = 0.0
        self.hops_pico = 0

    def actualizar(self, golpe, scores, mfe_ms, ort_ms):
        self.last_emit = None
        if golpe is None:
            if self.fase != "idle":
                self._cerrar_pico()
            return self.last_emit

        s = self._score_clase(golpe, scores)

        if self.clase is not None and golpe != self.clase and self.fase != "idle":
            self._cerrar_pico()

        if self.fase == "idle":
            self.clase = golpe
            self.fase = "up"
            self.peak = s
            self._guardar_latencia(mfe_ms, ort_ms)
            self.valley = s
            self.hops_pico = 1
            return self.last_emit

        self.clase = golpe
        self.hops_pico += 1

        if self.fase == "up":
            if s >= self.peak:
                self.peak = s
                self._guardar_latencia(mfe_ms, ort_ms)
            elif self.peak - s >= self.min_caida:
                self.fase = "down"
                self.valley = s
            return self.last_emit

        if s <= self.valley:
            self.valley = s
            return self.last_emit
        if s - self.valley >= self.min_subida:
            self._emitir(
                self.clase,
                self.peak,
                self.hops_pico,
                self.peak_mfe_ms,
                self.peak_ort_ms,
            )
            self.fase = "up"
            self.peak = s
            self._guardar_latencia(mfe_ms, ort_ms)
            self.valley = s
            self.hops_pico = 1

        return self.last_emit

    def flush(self):
        self.last_emit = None
        if self.fase != "idle":
            self._cerrar_pico()
        return self.last_emit


def bytes_to_i16(pcm_bytes):
    return np.frombuffer(pcm_bytes, dtype="<i2").copy()


def vu_bar(rms, ancho=VU_ANCHO, ref=VU_RMS_REF):
    """Solo la barra [####----------------] para la UI."""
    nivel = rms / ref
    if nivel > 1.0:
        nivel = 1.0
    n = int(round(nivel * ancho))
    return "[" + "#" * n + "-" * (ancho - n) + "]"


def hist_nuevo():
    return [HIST_VACIO] * HIST_LEN


def hist_shift(vec, char_final):
    """Desplaza a la izquierda y pone char_final al final."""
    return vec[1:] + [char_final]


def hist_texto(vec):
    return "[" + "".join(vec) + "]"


def hist_aplicar_deteccion(vec_hist, clase):
    """Una sola linea: Parche -> O, Anillo -> X."""
    if clase == "parche":
        return hist_shift(vec_hist, HIST_PARCHE)
    if clase == "anillo":
        return hist_shift(vec_hist, HIST_ANILLO)
    return vec_hist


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


def imprimir_tabla_arranque(sess):
    inp = sess.get_inputs()[0]
    out = sess.get_outputs()[0]
    bytes_onnx = ONNX_PATH.stat().st_size

    print("=== Parametros / modelo (UI) ===")
    _fila("modelo", ONNX_PATH.name)
    _fila("archivo ONNX", "%.1f KB" % (bytes_onnx / 1024.0))
    _fila("entrada", "%s  shape=%s" % (inp.name, inp.shape))
    _fila("salida", "%s  shape=%s" % (out.name, out.shape))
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
    print("==============================")


def main():
    if not ONNX_PATH.is_file():
        raise SystemExit("no esta el modelo: %s" % ONNX_PATH)

    sess = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    detector = DetectorPicos(MIN_CAIDA, MIN_SUBIDA)

    gui = GUI()
    vec_hist = hist_nuevo()

    # Una sola linea de historial. x alto = arriba (angle=270); centrado.
    hist_label = gui.draw_text(
        x=210,
        y=160,
        text=hist_texto(vec_hist),
        origin="center",
        font_size=15,
        angle=270,
    )
    vu_label = gui.draw_text(
        x=100,
        y=160,
        text="[--------------------]",
        origin="center",
        font_size=16,
        angle=270,
    )
    evt_label = gui.draw_text(
        x=150,
        y=160,
        text="-",
        origin="center",
        font_size=22,
        angle=270,
    )

    imprimir_tabla_arranque(sess)
    print("Ctrl+C para salir. UI: hist + VU + evento | logs: tot + ui = total_ui")
    print("---")

    buf = np.zeros(WINDOW_SAMPLES, dtype=np.int16)
    llenado = 0
    idx = 0
    saltadas = 0
    latencias_ms = []
    latencias_ui_ms = []
    latencias_total_ui_ms = []

    proc = open_stream()
    try:
        while True:
            data = read_chunk(proc, chunk=HOP_SAMPLES)
            if data is None:
                print("stream corto")
                break

            mono = bytes_to_i16(data)
            rms = rms_s16(data)
            print("\r%s" % vu_text(rms), end="", flush=True)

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
            scores = sess.run([out_name], {in_name: feats})[0][0]
            t2 = time.perf_counter()

            mfe_ms = (t1 - t_audio) * 1000.0
            ort_ms = (t2 - t1) * 1000.0
            total_ms = mfe_ms + ort_ms

            golpe = clase_por_umbral(scores, UMBRAL_ANILLO, UMBRAL_PARCHE)
            emitido = detector.actualizar(golpe, scores, mfe_ms, ort_ms)
            idx += 1

            barra = vu_bar(rms)
            t_ui0 = time.perf_counter()
            vu_label.config(text=barra)
            if emitido is not None:
                clase_e, score_e, _h, _m, _o = emitido
                vec_hist = hist_aplicar_deteccion(vec_hist, clase_e)
                hist_label.config(text=hist_texto(vec_hist))
                evt_label.config(
                    text="%s %.3f" % (clase_e.capitalize(), score_e)
                )
            t_ui1 = time.perf_counter()

            ui_ms = (t_ui1 - t_ui0) * 1000.0
            total_ui_ms = total_ms + ui_ms

            latencias_ms.append(total_ms)
            latencias_ui_ms.append(ui_ms)
            latencias_total_ui_ms.append(total_ui_ms)

            print(
                "\r%s  amb=%.2f ani=%.2f par=%.2f  %s  "
                "mfe=%.1fms ort=%.1fms tot=%.1fms ui=%.1fms total_ui=%.1fms   "
                % (
                    vu_text(rms),
                    float(scores[0]),
                    float(scores[1]),
                    float(scores[2]),
                    golpe if golpe else "-",
                    mfe_ms,
                    ort_ms,
                    total_ms,
                    ui_ms,
                    total_ui_ms,
                ),
                end="",
                flush=True,
            )

            buf, n_skip = reenganchar_tiempo_real(proc, buf, t_audio)
            saltadas += n_skip
    except KeyboardInterrupt:
        emitido = detector.flush()
        if emitido is not None:
            clase_e, score_e, _h, _m, _o = emitido
            vec_hist = hist_aplicar_deteccion(vec_hist, clase_e)
            hist_label.config(text=hist_texto(vec_hist))
            evt_label.config(text="%s %.3f" % (clase_e.capitalize(), score_e))
        print("\n---")
        print("inferidas: %d  saltadas_por_atraso: %d" % (idx, saltadas))
        if latencias_ms:
            arr = np.asarray(latencias_ms, dtype=np.float64)
            arr_ui = np.asarray(latencias_ui_ms, dtype=np.float64)
            arr_tot_ui = np.asarray(latencias_total_ui_ms, dtype=np.float64)
            print(
                "total_ms     mean=%.1f  p50=%.1f  p95=%.1f  max=%.1f"
                % (
                    float(arr.mean()),
                    float(np.percentile(arr, 50)),
                    float(np.percentile(arr, 95)),
                    float(arr.max()),
                )
            )
            print(
                "ui_ms        mean=%.1f  p50=%.1f  p95=%.1f  max=%.1f"
                % (
                    float(arr_ui.mean()),
                    float(np.percentile(arr_ui, 50)),
                    float(np.percentile(arr_ui, 95)),
                    float(arr_ui.max()),
                )
            )
            print(
                "total_ui_ms  mean=%.1f  p50=%.1f  p95=%.1f  max=%.1f"
                % (
                    float(arr_tot_ui.mean()),
                    float(np.percentile(arr_tot_ui, 50)),
                    float(np.percentile(arr_tot_ui, 95)),
                    float(arr_tot_ui.max()),
                )
            )
    finally:
        close_stream(proc)


if __name__ == "__main__":
    main()
