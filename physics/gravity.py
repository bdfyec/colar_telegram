import numpy as np
from data.constants import G

def acceleration(body, all_bodies, ring=None, softening=1e-6):
    a = np.zeros(3, dtype=np.float64)
    for other in all_bodies:
        if other is body:
            continue
        dr = other.pos - body.pos
        r2 = np.dot(dr, dr) + softening
        r3 = r2 * np.sqrt(r2)
        a += G * other.mass * dr / r3
    if ring is not None:
        a += ring.acceleration(body.pos)
    return a
