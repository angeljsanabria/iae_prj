# -*- coding: utf-8 -*-
"""Umbrales de decision para inferencia en vivo (microfono).

Editar aca las confiabilidades minimas. inferir_microfono.py las importa.
"""

# Score minimo del softmax para aceptar la clase (0..1).
UMBRAL_PARCHE = 0.80  # golpe de parche (bombo)
UMBRAL_ANILLO = 0.65  # golpe de anillo
