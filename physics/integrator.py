import numpy as np
from .gravity import acceleration

def verlet_step(bodies, ring, dt):
    accels = [acceleration(b, bodies, ring) for b in bodies]
    for b, a in zip(bodies, accels):
        b.pos += b.vel * dt + 0.5 * a * dt*dt
    new_accels = [acceleration(b, bodies, ring) for b in bodies]
    for b, a, a_new in zip(bodies, accels, new_accels):
        b.vel += 0.5 * (a + a_new) * dt
    return bodies
