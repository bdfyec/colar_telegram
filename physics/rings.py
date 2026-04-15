import numpy as np
from data.constants import G

class AsteroidBelt:
    def __init__(self, M_belt, R_in, R_out, N_segments=180):
        self.M_belt = M_belt
        self.R_in = R_in
        self.R_out = R_out
        self.N_segments = N_segments
        self.dm = M_belt / N_segments
        self.angles = np.linspace(0, 2*np.pi, N_segments, endpoint=False)
        self.radii = np.linspace(R_in, R_out, N_segments)
        
    def acceleration(self, pos):
        a = np.zeros(3)
        x, y, z = pos
        for r in self.radii:
            for angle in self.angles:
                xe = r * np.cos(angle)
                ye = r * np.sin(angle)
                ze = 0.0
                dx = xe - x
                dy = ye - y
                dz = ze - z
                r2 = dx*dx + dy*dy + dz*dz + 1e-10
                r3 = r2 * np.sqrt(r2)
                factor = G * self.dm / r3
                a[0] += factor * dx
                a[1] += factor * dy
                a[2] += factor * dz
        return a
