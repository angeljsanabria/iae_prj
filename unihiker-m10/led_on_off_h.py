# -*- coding: utf-8 -*-
"""LED P25 + log en pantalla (texto rotado 90 grados a la derecha)."""
import time
from pinpong.board import Board, Pin
from unihiker import GUI

Board().begin()
led = Pin(Pin.P25, Pin.OUT)

gui = GUI()
# angle=90: rotacion horaria; leer con la placa en horizontal
log = gui.draw_text(
    x=120,
    y=160,
    text="INICIANDO...",
    origin="center",
    font_size=24,
    angle=270,
)


def main():
    while True:
        led.write_digital(1)
        print("LED ON")
        log.config(text="LED ON")
        time.sleep(1)

        led.write_digital(0)
        print("LED OFF")
        log.config(text="LED OFF")
        time.sleep(1)


if __name__ == "__main__":
    main()
