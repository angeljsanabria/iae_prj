# -*- coding: utf-8 -*-
import time
from pinpong.board import Board, Pin

Board().begin()
led = Pin(Pin.P25, Pin.OUT)


def main():
    while True:
        led.write_digital(1)
        print("LED ON")
        time.sleep(1)

        led.write_digital(0)
        print("LED OFF")
        time.sleep(1)


if __name__ == "__main__":
    main()
