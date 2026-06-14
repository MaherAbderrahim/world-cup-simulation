"""
video/animations.py - Fonctions d'easing et helpers d'animation.
"""
import math


def ease_in_out_cubic(t):
    """Easing cubic pour transitions douces."""
    if t < 0.5:
        return 4 * t * t * t
    else:
        return 1 - pow(-2 * t + 2, 3) / 2


def ease_out_bounce(t):
    """Rebond pour arrivee dynamique d'un element."""
    n1, d1 = 7.5625, 2.75
    if t < 1 / d1:
        return n1 * t * t
    elif t < 2 / d1:
        t -= 1.5 / d1
        return n1 * t * t + 0.75
    elif t < 2.5 / d1:
        t -= 2.25 / d1
        return n1 * t * t + 0.9375
    else:
        t -= 2.625 / d1
        return n1 * t * t + 0.984375


def ease_out_expo(t):
    """Sortie rapide puis plateau."""
    if t == 1:
        return 1
    return 1 - pow(2, -10 * t)


def lerp(a, b, t):
    """Interpolation lineaire."""
    return a + (b - a) * t


def lerp_color(c1, c2, t):
    """Interpolation entre 2 couleurs hex."""
    if isinstance(c1, str):
        c1 = tuple(int(c1[i:i+2], 16) for i in (1, 3, 5))
    if isinstance(c2, str):
        c2 = tuple(int(c2[i:i+2], 16) for i in (1, 3, 5))
    return tuple(int(lerp(c1[i], c2[i], t)) for i in range(3))


def slide_in_offset(progress, max_offset=80):
    """Retourne un offset Y pour un slide-in de bas en haut."""
    return -int(max_offset * (1 - ease_out_expo(progress)))


def fade_alpha(progress):
    """Alpha 0->255 selon progress 0->1."""
    return int(255 * ease_in_out_cubic(progress))
