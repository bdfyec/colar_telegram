import numpy as np

# Гравитационный параметр Солнца в единицах а.е.^3/год^2
# G * M_sun = 4*pi^2 = 39.4784176
MU_SUN = 39.47841760435743

# Кеплеровские элементы планет (эпоха J2000.0, средние элементы)
# a [а.е.], e, i [°], omega [°] - долгота восх. узла, w [°] - аргумент перицентра, M0 [°] - средняя аномалия
orbital_elements = {
    'mercury': {'a': 0.387098, 'e': 0.205630, 'i': 7.00497902,  'omega': 48.33076593,  'w': 29.12428,  'M0': 174.79641},
    'venus':   {'a': 0.723332, 'e': 0.006772, 'i': 3.39467605,  'omega': 76.67984255,  'w': 54.92262,  'M0': 50.41161},
    'earth':   {'a': 1.000000, 'e': 0.016709, 'i': 0.00001531,  'omega': 348.73936,    'w': 102.93768, 'M0': 100.46457},
    'mars':    {'a': 1.523679, 'e': 0.093405, 'i': 1.84969142,  'omega': 49.55953891,  'w': 286.46,    'M0': 19.39330},
    'jupiter': {'a': 5.202603, 'e': 0.048498, 'i': 1.30439695,  'omega': 100.47390909, 'w': 273.86701, 'M0': 20.02010},
    'saturn':  {'a': 9.554909, 'e': 0.055546, 'i': 2.48599187,  'omega': 113.66242448, 'w': 339.39200, 'M0': 317.02007},
    'uranus':  {'a': 19.21845, 'e': 0.046381, 'i': 0.77263783,  'omega': 74.01692503,  'w': 96.99800,  'M0': 141.05000},
    'neptune': {'a': 30.11039, 'e': 0.009456, 'i': 1.77004347,  'omega': 131.78422574, 'w': 265.64600, 'M0': 256.22800},
}

def kepler_to_cartesian(a, e, i_deg, omega_deg, w_deg, M0_deg, t=0):
    """
    Точный перевод кеплеровых элементов в декартовы координаты.
    t - время от J2000 в годах.
    Возвращает (pos [а.е.], vel [а.е./год]) в эклиптической системе.
    """
    # Среднее движение [рад/год] по 3-му закону Кеплера: T = a^1.5 лет
    n = 2.0 * np.pi / (a ** 1.5)

    # Средняя аномалия на момент t
    M = np.radians(M0_deg) + n * t
    M = M % (2.0 * np.pi)

    # Решение уравнения Кеплера методом Ньютона (высокая точность)
    E = M + e * np.sin(M) * (1.0 + e * np.cos(M))  # хорошее начальное приближение
    for _ in range(30):
        dE = (M - E + e * np.sin(E)) / (1.0 - e * np.cos(E))
        E += dE
        if abs(dE) < 1e-14:
            break

    # Истинная аномалия
    nu = 2.0 * np.arctan2(
        np.sqrt(1.0 + e) * np.sin(E / 2.0),
        np.sqrt(1.0 - e) * np.cos(E / 2.0)
    )
    # Расстояние
    r = a * (1.0 - e * np.cos(E))

    # Параметр орбиты (semi-latus rectum)
    p = a * (1.0 - e * e)

    # Позиция и скорость в перифокальной (PQW) системе
    x_pqw = r * np.cos(nu)
    y_pqw = r * np.sin(nu)

    sqrt_mu_p = np.sqrt(MU_SUN / p)
    vx_pqw = -sqrt_mu_p * np.sin(nu)
    vy_pqw =  sqrt_mu_p * (e + np.cos(nu))

    # Перевод в эклиптическую систему: R3(omega)*R1(i)*R3(w)
    i_r = np.radians(i_deg)
    o_r = np.radians(omega_deg)
    w_r = np.radians(w_deg)

    cos_w, sin_w = np.cos(w_r), np.sin(w_r)
    cos_i, sin_i = np.cos(i_r), np.sin(i_r)
    cos_O, sin_O = np.cos(o_r), np.sin(o_r)

    # Матрица перехода PQW -> ECI (эклиптика)
    Rxx = cos_O * cos_w - sin_O * sin_w * cos_i
    Rxy = -(cos_O * sin_w + sin_O * cos_w * cos_i)
    Ryx = sin_O * cos_w + cos_O * sin_w * cos_i
    Ryy = -(sin_O * sin_w - cos_O * cos_w * cos_i)
    Rzx = sin_w * sin_i
    Rzy = cos_w * sin_i

    pos = np.array([
        Rxx * x_pqw + Rxy * y_pqw,
        Ryx * x_pqw + Ryy * y_pqw,
        Rzx * x_pqw + Rzy * y_pqw,
    ])
    vel = np.array([
        Rxx * vx_pqw + Rxy * vy_pqw,
        Ryx * vx_pqw + Ryy * vy_pqw,
        Rzx * vx_pqw + Rzy * vy_pqw,
    ])
    return pos, vel


# Эпоха: 2026.0 = J2000 + 26 лет
T_EPOCH = 26.0

# Массы в единицах массы Солнца (JPL DE440)
real_masses = {
    'sun':     1.0,
    'mercury': 1.6601e-7,
    'venus':   2.4478e-6,
    'earth':   3.0035e-6,
    'mars':    3.2272e-7,
    'jupiter': 9.5480e-4,
    'saturn':  2.8589e-4,
    'uranus':  4.3662e-5,
    'neptune': 5.1514e-5,
    'moon':    3.6943e-8,
}

# Вычисляем начальные условия из орбитальных элементов
real_init_pos = {'sun': (0.0, 0.0, 0.0)}
real_init_vel = {'sun': (0.0, 0.0, 0.0)}

for name, elem in orbital_elements.items():
    pos, vel = kepler_to_cartesian(
        elem['a'], elem['e'], elem['i'],
        elem['omega'], elem['w'], elem['M0'],
        t=T_EPOCH
    )
    real_init_pos[name] = tuple(pos)
    real_init_vel[name] = tuple(vel)

# --- Луна ---
# Расстояние Луна-Земля: 384400 км = 0.0025695 а.е.
R_MOON = 0.0025695  # а.е.
# Орбитальная скорость Луны вокруг Земли (круговое приближение)
# v = sqrt(G * M_earth / r)
V_MOON = np.sqrt(MU_SUN * real_masses['earth'] / R_MOON)

# Помещаем Луну на +X от Земли, скорость — в +Y (орбита против часовой стрелки)
earth_pos = np.array(real_init_pos['earth'])
earth_vel = np.array(real_init_vel['earth'])

real_init_pos['moon'] = tuple(earth_pos + np.array([R_MOON, 0.0, 0.0]))
real_init_vel['moon'] = tuple(earth_vel + np.array([0.0, V_MOON, 0.0]))

# Цвета тел
body_colors = {
    'sun':     '#FFD700',
    'mercury': '#B0B0B0',
    'venus':   '#E8C99A',
    'earth':   '#4FC3F7',
    'mars':    '#EF6C00',
    'jupiter': '#C8A882',
    'saturn':  '#E8D5A3',
    'uranus':  '#80DEEA',
    'neptune': '#5C6BC0',
    'moon':    '#BDBDBD',
}

# Визуальные радиусы (условные, для отображения)
body_radii = {
    'sun':     0.50,
    'mercury': 0.06,
    'venus':   0.09,
    'earth':   0.10,
    'mars':    0.07,
    'jupiter': 0.25,
    'saturn':  0.22,
    'uranus':  0.15,
    'neptune': 0.14,
    'moon':    0.04,
}
