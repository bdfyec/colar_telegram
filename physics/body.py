import numpy as np

class Body:
    def __init__(self, name, mass, pos, vel, radius=0.01, color=(255,255,255)):
        self.name = name
        self.mass = mass
        self.pos = np.array(pos, dtype=np.float64)
        self.vel = np.array(vel, dtype=np.float64)
        self.radius = radius
        self.color = color
