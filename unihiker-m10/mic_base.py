# -*- coding: utf-8 -*-
"""
Base de microfono Unihiker M10.
- card 0 = Loopback (no usar)
- card 1 = rockchip,rk3308-acodec (mic real)
"""
import array
import subprocess

CARD = 1
DEVICE = "plughw:1,0"
RATE = 16000
CHANNELS = 1
FORMAT = "S16_LE"
GAIN_PERCENT = 30
CHUNK = 1024  # ~64 ms a 16 kHz


def setup_gain(gain_percent=None):
    """Aplica Capture Volume en el codec (card 1)."""
    if gain_percent is None:
        gain_percent = GAIN_PERCENT
    subprocess.call(["amixer", "-c", str(CARD), "-q", "sset", "Capture", "cap"])
    subprocess.call(
        ["amixer", "-c", str(CARD), "-q", "sset", "Capture", "%d%%" % gain_percent]
    )


def record_wav(out_file, seconds=5, gain_percent=None):
    """Graba mono 16 kHz S16_LE. Retorna 0 si ok."""
    setup_gain(gain_percent)
    cmd = [
        "arecord",
        "-D", DEVICE,
        "-c", str(CHANNELS),
        "-r", str(RATE),
        "-f", FORMAT,
        "-d", str(seconds),
        out_file,
    ]
    g = gain_percent if gain_percent is not None else GAIN_PERCENT
    print("mic:", DEVICE, "| rate:", RATE, "| gain:", g)
    print("grabando", seconds, "s ->", out_file)
    return subprocess.call(cmd)


def open_stream(gain_percent=None):
    """
    Abre captura continua (raw S16_LE por stdout de arecord).
    Usar read_chunk() / close_stream().
    """
    setup_gain(gain_percent)
    cmd = [
        "arecord",
        "-D", DEVICE,
        "-c", str(CHANNELS),
        "-r", str(RATE),
        "-f", FORMAT,
        "-t", "raw",
        "-q",
        "-",
    ]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)


def read_chunk(proc, chunk=None):
    """Lee un bloque de muestras. Retorna bytes o None si corto/EOF."""
    if chunk is None:
        chunk = CHUNK
    nbytes = chunk * CHANNELS * 2
    data = proc.stdout.read(nbytes)
    if not data or len(data) < nbytes:
        return None
    return data


def close_stream(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            proc.kill()


def rms_s16(pcm_bytes):
    samples = array.array("h")
    samples.frombytes(pcm_bytes)
    if not samples:
        return 0
    acc = 0
    for s in samples:
        acc += s * s
    return int((acc / len(samples)) ** 0.5)


def vu_text(rms, ancho=20, ref=3000.0):
    """Barra tipo VU para pantalla/consola."""
    nivel = rms / ref
    if nivel > 1.0:
        nivel = 1.0
    n = int(round(nivel * ancho))
    return "[" + "#" * n + "-" * (ancho - n) + "] %d" % rms
