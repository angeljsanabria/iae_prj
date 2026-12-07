# -*- coding: utf-8 -*-
"""MFE alineado a Edge Impulse processing-blocks (implementation_version 4).

Misma logica que tiynML_ESP/pruebas_py/check_modelos/mfe_ei.py
"""
from __future__ import annotations

import math

import numpy as np

FS = 16000
WINDOW_MS = 200
HOP_MS = 100
WINDOW_SAMPLES = FS * WINDOW_MS // 1000  # 3200
HOP_SAMPLES = FS * HOP_MS // 1000  # 1600

FRAME_LENGTH_S = 0.02
FRAME_STRIDE_S = 0.01
NUM_FILTERS = 40
FFT_LENGTH = 256
LOW_FREQ = 0.0
HIGH_FREQ = 8000.0
NOISE_FLOOR_DB = -52

CLASES = ("ambiente", "anillo", "parche")
N_FEATURES = 760


def ceil_unless_very_close_to_floor(v):
    if (v > np.floor(v)) and (v - np.floor(v) < 0.001):
        return float(np.floor(v))
    return float(np.ceil(v))


def frequency_to_mel(f):
    return 1127.0 * np.log(1.0 + np.asarray(f) / 700.0)


def mel_to_frequency(mel):
    return 700.0 * (np.exp(np.asarray(mel) / 1127.0) - 1.0)


def triangle(x, left, middle, right):
    out = np.zeros(x.shape, dtype=np.float64)
    first_half = np.logical_and(left < x, x <= middle)
    second_half = np.logical_and(middle <= x, x < right)
    if middle != left:
        out[first_half] = (x[first_half] - left) / (middle - left)
    if right != middle:
        out[second_half] = (right - x[second_half]) / (right - middle)
    return out


def zero_handling(x):
    return np.where(x == 0, 1e-10, x)


def preemphasis(signal, shift=1, cof=0.98):
    rolled = np.roll(signal, shift)
    return signal - cof * rolled


def stack_frames(sig):
    frame_sample_length = int(ceil_unless_very_close_to_floor(FS * FRAME_LENGTH_S))
    frame_stride = float(ceil_unless_very_close_to_floor(FS * FRAME_STRIDE_S))
    length_signal = sig.shape[0]
    x = length_signal - (frame_sample_length - frame_stride)
    numframes = int(math.floor(x / frame_stride))
    if numframes < 1:
        raise ValueError("ventana demasiado corta para el MFE")
    len_sig = int((numframes - 1) * frame_stride + frame_sample_length)
    signal = sig[0:len_sig]
    indices = (
        np.tile(np.arange(0, frame_sample_length), (numframes, 1))
        + np.tile(
            np.arange(0, numframes * frame_stride, frame_stride),
            (frame_sample_length, 1),
        ).T
    ).astype(np.int32)
    return signal[indices]


def mel_filterbanks(coefficients):
    mels = np.linspace(
        frequency_to_mel(LOW_FREQ),
        frequency_to_mel(HIGH_FREQ),
        NUM_FILTERS + 2,
    )
    hertz = mel_to_frequency(mels)
    hertz[-1] = hertz[-1] - 0.001
    fftpoints = (coefficients - 1) * 2
    freq_index = np.floor((fftpoints + 1) * hertz / FS).astype(int)
    filterbank = np.zeros((NUM_FILTERS, coefficients), dtype=np.float64)
    for i in range(NUM_FILTERS):
        left = int(freq_index[i])
        middle = int(freq_index[i + 1])
        right = int(freq_index[i + 2])
        z = np.linspace(left, right, num=right - left + 1)
        filterbank[i, left : right + 1] = triangle(z, left, middle, right)
    return filterbank


def mfe_ei(pcm_i16):
    """Devuelve vector flat (760,) float32 listo para el Classifier."""
    signal = (pcm_i16.astype(np.float32) / (2**15)).astype(np.float32)
    signal = preemphasis(signal, cof=0.98, shift=1)
    frames = stack_frames(signal)
    spectrum = np.fft.rfft(frames, n=FFT_LENGTH, axis=-1, norm=None)
    power = (1.0 / FFT_LENGTH) * np.square(np.abs(spectrum))
    banks = mel_filterbanks(power.shape[1])
    features = np.dot(power, banks.T)
    features = zero_handling(features)
    features = np.clip(features, 1e-30, None)
    features = 10.0 * np.log10(features)
    features = (features - NOISE_FLOOR_DB) / ((-1 * NOISE_FLOOR_DB) + 12)
    features = np.clip(features, 0, 1)
    features = np.uint8(np.around(features * (2**8)))
    features = np.clip(features, 0, 255)
    features = np.float32(features / (2**8))
    flat = features.flatten().astype(np.float32)
    if flat.size != N_FEATURES:
        raise ValueError("MFE produjo %d features, se esperaban %d" % (flat.size, N_FEATURES))
    return flat
