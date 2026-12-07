# -*- coding: utf-8 -*-
"""
Monitor de microfono en vivo (sin modelo).
Muestra VU / RMS en pantalla (horizontal) y consola.
"""
from unihiker import GUI

from mic_base import close_stream, open_stream, read_chunk, rms_s16, vu_text

gui = GUI()
log = gui.draw_text(
    x=120,
    y=160,
    text="MIC...",
    origin="center",
    font_size=18,
    angle=270,
)


def main():
    proc = open_stream()
    print("mic en vivo — Ctrl+C para salir")
    try:
        while True:
            data = read_chunk(proc)
            if data is None:
                print("stream corto")
                break
            rms = rms_s16(data)
            msg = vu_text(rms)
            print("\r" + msg + "   ", end="")
            log.config(text=msg)
    except KeyboardInterrupt:
        print("\nstop")
    finally:
        close_stream(proc)


if __name__ == "__main__":
    main()
