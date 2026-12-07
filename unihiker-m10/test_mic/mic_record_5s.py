# -*- coding: utf-8 -*-
"""Prueba: graba 5 s usando mic_base."""
from mic_base import record_wav

OUT_FILE = "../mic_test_5s.wav"
SECONDS = 5


def main():
    r = record_wav(OUT_FILE, seconds=SECONDS)
    if r != 0:
        print("arecord fallo:", r)
        return
    print("listo:", OUT_FILE)


if __name__ == "__main__":
    main()
