import asyncio
import io
import json
import logging
import os
import threading
import time

import matplotlib
matplotlib.use('Agg')
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.ext import Application, CallbackQueryHandler, CommandHandler

from keep_alive import keep_alive
from physics.rings import AsteroidBelt
from data.constants import G
from data.real_data import real_masses, real_init_pos, real_init_vel, body_colors, body_radii

logging.basicConfig(level=logging.INFO)
logging.getLogger("httpx").setLevel(logging.WARNING)

TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN")
SAVE_FILE = "sim_save.json"
CHAT_IDS_FILE = "chat_ids.json"
C = 63239.7
KM_PER_AU = 149597870.7

PLANET_NAMES = {
    "sun": "Солнце",
    "mercury": "Меркурий",
    "venus": "Венера",
    "earth": "Земля",
    "moon": "Луна",
    "mars": "Марс",
    "jupiter": "Юпитер",
    "saturn": "Сатурн",
    "uranus": "Уран",
    "neptune": "Нептун",
    "io": "Ио",
    "europa": "Европа",
    "ganymede": "Ганимед",
    "callisto": "Каллисто",
    "titan": "Титан",
}

PLANET_ICONS = {
    "sun": "☀️",
    "mercury": "☿",
    "venus": "♀",
    "earth": "🌍",
    "moon": "🌙",
    "mars": "♂",
    "jupiter": "♃",
    "saturn": "♄",
    "uranus": "♅",
    "neptune": "♆",
    "io": "🛰",
    "europa": "🛰",
    "ganymede": "🛰",
    "callisto": "🛰",
    "titan": "🛰",
}

MARKER_PX = {
    "sun": 11,
    "jupiter": 7,
    "saturn": 6,
    "uranus": 5,
    "neptune": 5,
    "earth": 5,
    "venus": 5,
    "mars": 4,
    "mercury": 3,
    "moon": 3,
    "io": 2,
    "europa": 2,
    "ganymede": 2,
    "callisto": 2,
    "titan": 2,
}

ZOOM_HALF_WIDTH = {
    "sun": 5.0,
    "mercury": 0.5,
    "venus": 0.8,
    "earth": 0.15,
    "moon": 0.006,
    "mars": 0.30,
    "jupiter": 1.5,
    "saturn": 2.0,
    "uranus": 3.0,
    "neptune": 3.5,
    "io": 0.004,
    "europa": 0.006,
    "ganymede": 0.009,
    "callisto": 0.015,
    "titan": 0.011,
}

SATELLITES = [
    {"name": "io", "parent": "jupiter", "mass": 4.49e-8, "distance_km": 421700, "angle": 0.0, "radius": 0.025, "color": "#F5D76E"},
    {"name": "europa", "parent": "jupiter", "mass": 1.21e-8, "distance_km": 671100, "angle": 1.4, "radius": 0.022, "color": "#D8CAB8"},
    {"name": "ganymede", "parent": "jupiter", "mass": 7.45e-8, "distance_km": 1070400, "angle": 2.7, "radius": 0.028, "color": "#A99A86"},
    {"name": "callisto", "parent": "jupiter", "mass": 5.41e-8, "distance_km": 1882700, "angle": 4.2, "radius": 0.026, "color": "#7D6F63"},
    {"name": "titan", "parent": "saturn", "mass": 6.77e-8, "distance_km": 1221870, "angle": 0.8, "radius": 0.027, "color": "#D6A54A"},
]

class Body:
    def __init__(self, name, mass, pos, vel, radius=0.01, color="white"):
        self.name = name
        self.mass = mass
        self.pos = np.array(pos, dtype=np.float64)
        self.vel = np.array(vel, dtype=np.float64)
        self.radius = radius
        self.color = color


def create_bodies():
    result = []
    for name in real_masses:
        result.append(Body(
            name,
            real_masses[name],
            real_init_pos.get(name, (0, 0, 0)),
            real_init_vel.get(name, (0, 0, 0)),
            body_radii.get(name, 0.05),
            body_colors.get(name, "white"),
        ))
    by_name = {body.name: body for body in result}
    for satellite in SATELLITES:
        parent = by_name[satellite["parent"]]
        distance_au = satellite["distance_km"] / KM_PER_AU
        angle = satellite["angle"]
        direction = np.array([np.cos(angle), np.sin(angle), 0.0], dtype=np.float64)
        tangent = np.array([-np.sin(angle), np.cos(angle), 0.0], dtype=np.float64)
        orbital_speed = np.sqrt(G * parent.mass / distance_au)
        body = Body(
            satellite["name"],
            satellite["mass"],
            parent.pos + distance_au * direction,
            parent.vel + orbital_speed * tangent,
            satellite["radius"],
            satellite["color"],
        )
        result.append(body)
        by_name[body.name] = body
    return result


view_min, view_max = -35.0, 35.0
view_cx, view_cy = 0.0, 0.0
dt = 5e-6
time_curr = 0.0
speed = 1.0
paused = False
use_gr = True
step_count = 0
cmd_queue = []
focused_body = None
known_chat_ids = set()
sim_lock = threading.Lock()

bodies = create_bodies()
ring = AsteroidBelt(M_belt=1e-4, R_in=2.0, R_out=3.5, N_segments=90)


def save_state():
    with sim_lock:
        data = {
            "time": time_curr,
            "speed": speed,
            "paused": paused,
            "use_gr": use_gr,
            "step_count": step_count,
            "view": [view_min, view_max, view_cx, view_cy],
            "focused_body": focused_body,
            "bodies": [
                {"name": b.name, "pos": b.pos.tolist(), "vel": b.vel.tolist()}
                for b in bodies
            ],
        }
    with open(SAVE_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f)


def load_state():
    global bodies, time_curr, speed, paused, use_gr, step_count
    global view_min, view_max, view_cx, view_cy, focused_body
    if not os.path.exists(SAVE_FILE):
        return False
    try:
        with open(SAVE_FILE, encoding="utf-8") as f:
            data = json.load(f)
        with sim_lock:
            time_curr = data["time"]
            speed = data["speed"]
            paused = data["paused"]
            use_gr = data["use_gr"]
            step_count = data["step_count"]
            view_min, view_max, view_cx, view_cy = data["view"]
            focused_body = data.get("focused_body")
            saved = {b["name"]: b for b in data["bodies"]}
            for body in bodies:
                if body.name in saved:
                    body.pos = np.array(saved[body.name]["pos"], dtype=np.float64)
                    body.vel = np.array(saved[body.name]["vel"], dtype=np.float64)
        print(f"✅ Загружено сохранение: t={time_curr:.4f} лет, шагов={step_count}")
        return True
    except Exception as exc:
        print(f"⚠️ Ошибка загрузки: {exc}")
        return False


def compute_accelerations(current_bodies, current_ring, gr_enabled):
    n = len(current_bodies)
    positions = np.array([b.pos for b in current_bodies])
    velocities = np.array([b.vel for b in current_bodies])
    masses = np.array([b.mass for b in current_bodies])
    accels = np.zeros((n, 3))

    for i in range(n):
        dr = positions - positions[i]
        r2 = np.sum(dr * dr, axis=1) + 1e-10
        r3 = r2 * np.sqrt(r2)
        accels[i] = np.sum(masses[:, np.newaxis] * dr / r3[:, np.newaxis], axis=0)
        accels[i] -= masses[i] * dr[i] / (r2[i] * np.sqrt(r2[i]))
    accels *= G

    if gr_enabled:
        sun_idx = next(i for i, b in enumerate(current_bodies) if b.name == "sun")
        sun_pos = positions[sun_idx]
        sun_mass = masses[sun_idx]
        for i in range(n):
            if i == sun_idx:
                continue
            dr = sun_pos - positions[i]
            r = np.linalg.norm(dr)
            if r < 0.01:
                continue
            v2 = np.sum(velocities[i] ** 2)
            gm = G * sun_mass
            factor = gm / (C * C * r ** 3) * (4 * gm / r - v2)
            accels[i] += factor * dr

    if current_ring:
        for i, body in enumerate(current_bodies):
            accels[i] += current_ring.acceleration(positions[i])

    return accels


def _apply_cmd(cmd):
    global bodies, time_curr, speed, paused, use_gr, ring
    global view_min, view_max, view_cx, view_cy, step_count, focused_body

    if cmd == "play":
        paused = False
        speed = abs(speed) if speed != 0 else 1.0
    elif cmd == "pause":
        paused = True
    elif cmd == "rewind":
        speed = -abs(speed) if speed != 0 else -1.0
        paused = False
    elif cmd == "forward":
        speed = min(max(abs(speed) * 2, 1.0), 100.0)
        paused = False
    elif cmd == "reset":
        bodies = create_bodies()
        ring = AsteroidBelt(M_belt=1e-4, R_in=2.0, R_out=3.5, N_segments=90)
        time_curr = 0.0
        step_count = 0
        paused = False
        speed = 1.0
        use_gr = True
        view_min, view_max = -35.0, 35.0
        view_cx, view_cy = 0.0, 0.0
        focused_body = None
    elif cmd == "view_full":
        view_min, view_max = -35.0, 35.0
        view_cx, view_cy = 0.0, 0.0
        focused_body = None
    elif cmd == "speed_up":
        direction = -1.0 if speed < 0 else 1.0
        speed = direction * min(max(abs(speed) * 2, 0.1), 100.0)
    elif cmd == "speed_down":
        direction = -1.0 if speed < 0 else 1.0
        speed = direction * max(abs(speed) / 2, 0.1)
    elif cmd == "gr_toggle":
        use_gr = not use_gr
    elif cmd.startswith("zoom_planet:"):
        planet_name = cmd.split(":", 1)[1]
        target = next((b for b in bodies if b.name == planet_name), None)
        if target:
            half_width = ZOOM_HALF_WIDTH.get(planet_name, 5.0)
            view_cx = float(target.pos[0])
            view_cy = float(target.pos[1])
            view_min, view_max = -half_width, half_width
            focused_body = planet_name
    elif cmd.startswith("set_speed:"):
        try:
            speed = max(min(float(cmd.split(":", 1)[1]), 100.0), -100.0)
        except ValueError:
            pass


def push_cmd(cmd):
    with sim_lock:
        cmd_queue.append(cmd)


def load_chat_ids():
    if not os.path.exists(CHAT_IDS_FILE):
        return set()
    try:
        with open(CHAT_IDS_FILE, encoding="utf-8") as f:
            return {int(chat_id) for chat_id in json.load(f)}
    except Exception:
        return set()


def save_chat_ids():
    with open(CHAT_IDS_FILE, "w", encoding="utf-8") as f:
        json.dump(sorted(known_chat_ids), f)


def remember_chat(chat_id):
    if chat_id is None:
        return
    if chat_id not in known_chat_ids:
        known_chat_ids.add(chat_id)
        save_chat_ids()


def remember_update_chat(update):
    if update.effective_chat:
        remember_chat(update.effective_chat.id)


def simulation_loop():
    global bodies, time_curr, speed, paused, use_gr, ring
    global view_min, view_max, view_cx, view_cy, step_count
    print("🚀 Симуляция запущена")
    last_autosave = time.time()

    while True:
        with sim_lock:
            while cmd_queue:
                _apply_cmd(cmd_queue.pop(0))

            if not paused:
                dt_step = dt * speed
                if abs(dt_step) > 0.002:
                    dt_step = 0.002 * (1 if dt_step > 0 else -1)

                a1 = compute_accelerations(bodies, ring, use_gr)
                for i, body in enumerate(bodies):
                    body.pos += body.vel * dt_step + 0.5 * a1[i] * dt_step ** 2
                a2 = compute_accelerations(bodies, ring, use_gr)
                for i, body in enumerate(bodies):
                    body.vel += 0.5 * (a1[i] + a2[i]) * dt_step
                time_curr += dt_step
                step_count += 1

        now = time.time()
        if now - last_autosave >= 300:
            save_state()
            last_autosave = now
            print(f"💾 Автосохранение: t={time_curr:.4f} лет")

        time.sleep(0.0005)


def generate_image():
    with sim_lock:
        snap = [(b.name, b.pos.copy(), b.color) for b in bodies]
        t_snapshot = time_curr
        vmin, vmax, vcx, vcy = view_min, view_max, view_cx, view_cy
        gr_enabled = use_gr
        steps = step_count
        focus = focused_body

    if focus:
        focus_point = next((pos for name, pos, color in snap if name == focus), None)
        if focus_point is not None:
            vcx = float(focus_point[0])
            vcy = float(focus_point[1])

    earth_p = next(p for n, p, c in snap if n == "earth")
    moon_p = next(p for n, p, c in snap if n == "moon")
    moon_km = np.linalg.norm(moon_p - earth_p) * KM_PER_AU / 1000

    fig = Figure(figsize=(12, 11), facecolor="black")
    ax = fig.add_subplot(111)
    ax.set_facecolor("black")
    ax.set_xlim(vcx + vmin, vcx + vmax)
    ax.set_ylim(vcy + vmin, vcy + vmax)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.10, color="gray", linewidth=0.5)

    title = f"t = {t_snapshot:.4f} лет | шагов: {steps} | ОТО: {'вкл' if gr_enabled else 'выкл'}"
    if moon_km > 500:
        title += " | ⚠ ЛУНА УЛЕТАЕТ"
    ax.set_title(title, color="#888888", fontsize=10, pad=5)
    ax.set_xlabel("X (а.е.)", color="#555555", fontsize=9)
    ax.set_ylabel("Y (а.е.)", color="#555555", fontsize=9)
    ax.tick_params(colors="#444444", labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor("#222222")

    for name, pos, color in snap:
        marker_size = MARKER_PX.get(name, 4)
        point_color = "red" if name == "moon" and moon_km > 500 else color
        ax.plot(pos[0], pos[1], "o", markersize=marker_size, color=point_color, markeredgewidth=0, zorder=5)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor="black", dpi=110, bbox_inches="tight", pad_inches=0.1)
    buf.seek(0)
    buf.name = "solar_snapshot.png"
    plt.close(fig)
    return buf


def get_status():
    with sim_lock:
        earth = next(b for b in bodies if b.name == "earth")
        moon = next(b for b in bodies if b.name == "moon")
        objects = []
        for body in bodies:
            distance_from_sun = float(np.linalg.norm(body.pos))
            velocity = float(np.linalg.norm(body.vel))
            objects.append({
                "name": body.name,
                "mass": float(body.mass),
                "pos": body.pos.copy(),
                "vel": body.vel.copy(),
                "distance_from_sun": distance_from_sun,
                "velocity": velocity,
            })
        return {
            "time": time_curr,
            "paused": paused,
            "speed": speed,
            "steps": step_count,
            "earth_dist": float(np.linalg.norm(earth.pos)),
            "moon_dist": float(np.linalg.norm(moon.pos - earth.pos) * KM_PER_AU / 1000),
            "use_gr": use_gr,
            "view": (view_min, view_max, view_cx, view_cy),
            "objects": objects,
        }


def format_status(full=True):
    st = get_status()
    lines = [
        "📊 Статус симуляции",
        f"📅 Время: {st['time']:.5f} лет",
        f"{'▶ Играет' if not st['paused'] else '⏸ Пауза'} | ⚡ {st['speed']:.2f}x | шагов: {st['steps']}",
        f"🌌 ОТО: {'включена' if st['use_gr'] else 'выключена'}",
        f"🌍 Земля от Солнца: {st['earth_dist']:.5f} а.е.",
        f"🌙 Луна от Земли: {st['moon_dist']:.0f} тыс. км",
    ]
    if full:
        lines.append("")
        lines.append("Объекты:")
        for obj in st["objects"]:
            pos = obj["pos"]
            vel = obj["vel"]
            icon = PLANET_ICONS.get(obj["name"], "•")
            label = PLANET_NAMES.get(obj["name"], obj["name"])
            lines.extend([
                f"{icon} {label}",
                f"  масса: {obj['mass']:.6g} M☉",
                f"  r от Солнца: {obj['distance_from_sun']:.6f} а.е.; |v|: {obj['velocity']:.6f} а.е./год",
                f"  pos: x={pos[0]:.6f}, y={pos[1]:.6f}, z={pos[2]:.6f}",
                f"  vel: x={vel[0]:.6f}, y={vel[1]:.6f}, z={vel[2]:.6f}",
            ])
    return "\n".join(lines)


def control_keyboard():
    return InlineKeyboardMarkup([
        [
            InlineKeyboardButton("▶ Играть", callback_data="play"),
            InlineKeyboardButton("⏸ Пауза", callback_data="pause"),
        ],
        [
            InlineKeyboardButton("◀◀ Назад", callback_data="rewind"),
            InlineKeyboardButton("▶▶ Вперёд", callback_data="forward"),
            InlineKeyboardButton("🔄 Сброс", callback_data="reset"),
        ],
        [
            InlineKeyboardButton("1x", callback_data="set_speed:1"),
            InlineKeyboardButton("5x", callback_data="set_speed:5"),
            InlineKeyboardButton("10x", callback_data="set_speed:10"),
            InlineKeyboardButton("50x", callback_data="set_speed:50"),
        ],
        [
            InlineKeyboardButton("💾 Сохранить", callback_data="save"),
            InlineKeyboardButton("📂 Загрузить", callback_data="load"),
        ],
        [
            InlineKeyboardButton("📊 Статус", callback_data="status"),
            InlineKeyboardButton("📸 Снимок", callback_data="snapshot"),
        ],
        [InlineKeyboardButton("🌐 Вся система", callback_data="view_full")],
        [
            InlineKeyboardButton("☀️", callback_data="zoom_planet:sun"),
            InlineKeyboardButton("☿", callback_data="zoom_planet:mercury"),
            InlineKeyboardButton("♀", callback_data="zoom_planet:venus"),
            InlineKeyboardButton("🌍", callback_data="zoom_planet:earth"),
            InlineKeyboardButton("🌙", callback_data="zoom_planet:moon"),
        ],
        [
            InlineKeyboardButton("♂", callback_data="zoom_planet:mars"),
            InlineKeyboardButton("♃", callback_data="zoom_planet:jupiter"),
            InlineKeyboardButton("♄", callback_data="zoom_planet:saturn"),
            InlineKeyboardButton("♅", callback_data="zoom_planet:uranus"),
            InlineKeyboardButton("♆", callback_data="zoom_planet:neptune"),
        ],
        [
            InlineKeyboardButton("Ио", callback_data="zoom_planet:io"),
            InlineKeyboardButton("Европа", callback_data="zoom_planet:europa"),
            InlineKeyboardButton("Ганимед", callback_data="zoom_planet:ganymede"),
        ],
        [
            InlineKeyboardButton("Каллисто", callback_data="zoom_planet:callisto"),
            InlineKeyboardButton("Титан", callback_data="zoom_planet:titan"),
        ],
    ])


async def start(update: Update, context):
    remember_update_chat(update)
    await update.message.reply_text(
        "🚀 Солнечная система\n\n"
        "/control — панель управления с кнопками\n"
        "/snapshot — текущий снимок\n"
        "/status — полная информация об объектах\n"
        "/save — сохранить состояние\n"
        "/load — загрузить последнее сохранение\n"
        "/speed <число> — установить скорость\n"
        "/zoom <planet> — приблизить объект, например /zoom earth\n"
        "Авто-снимок отправляется раз в минуту после первого сообщения боту.\n"
        "/play /pause /reset /rewind /forward"
    )


async def control(update: Update, context):
    remember_update_chat(update)
    st = get_status()
    text = (
        "🎮 Панель управления\n\n"
        f"📅 Время: {st['time']:.4f} лет\n"
        f"{'▶ Играет' if not st['paused'] else '⏸ Пауза'} | ⚡ {st['speed']:.1f}x\n"
        f"🌍 {st['earth_dist']:.4f} а.е. | 🌙 {st['moon_dist']:.0f} тыс. км"
    )
    await update.message.reply_text(text, reply_markup=control_keyboard())


async def _do_snapshot(target):
    img = generate_image()
    st = get_status()
    caption = f"🌌 t = {st['time']:.4f} лет | ⚡ {st['speed']:.1f}x"
    if st["moon_dist"] > 500:
        caption += " | ⚠️ ЛУНА УЛЕТАЕТ!"
    await target.reply_photo(photo=img, caption=caption)


async def cmd_snapshot(update: Update, context):
    remember_update_chat(update)
    await _do_snapshot(update.message)


async def cmd_status(update: Update, context):
    remember_update_chat(update)
    await update.message.reply_text(format_status(full=True))


async def cmd_save(update: Update, context):
    remember_update_chat(update)
    save_state()
    st = get_status()
    await update.message.reply_text(f"💾 Сохранено: t = {st['time']:.4f} лет, шагов = {st['steps']}")


async def cmd_load(update: Update, context):
    remember_update_chat(update)
    ok = load_state()
    if ok:
        st = get_status()
        await update.message.reply_text(f"📂 Загружено: t = {st['time']:.4f} лет, шагов = {st['steps']}")
    else:
        await update.message.reply_text("❌ Нет файла сохранения")


async def cmd_play(update, context):
    remember_update_chat(update)
    push_cmd("play")
    await update.message.reply_text("▶ Запущено")


async def cmd_pause(update, context):
    remember_update_chat(update)
    push_cmd("pause")
    await update.message.reply_text("⏸ Пауза")


async def cmd_rewind(update, context):
    remember_update_chat(update)
    push_cmd("rewind")
    await update.message.reply_text("◀◀ Назад")


async def cmd_forward(update, context):
    remember_update_chat(update)
    push_cmd("forward")
    await update.message.reply_text("▶▶ Ускорено")


async def cmd_reset(update, context):
    remember_update_chat(update)
    push_cmd("reset")
    await update.message.reply_text("🔄 Сброшено")


async def cmd_zoomreset(update, context):
    remember_update_chat(update)
    push_cmd("view_full")
    await update.message.reply_text("🌐 Вся система")


async def cmd_zoomin(update, context):
    remember_update_chat(update)
    push_cmd("zoom_planet:sun")
    await update.message.reply_text("🔭 Фокус: Солнце")


async def cmd_speed(update: Update, context):
    remember_update_chat(update)
    try:
        value = float(context.args[0])
        push_cmd(f"set_speed:{value}")
        await update.message.reply_text(f"⚡ Скорость: {value}x")
    except (IndexError, ValueError):
        await update.message.reply_text("Пример: /speed 5.0")


async def cmd_zoom(update: Update, context):
    remember_update_chat(update)
    if not context.args:
        await update.message.reply_text("Пример: /zoom earth. Доступно: sun, mercury, venus, earth, moon, mars, jupiter, saturn, uranus, neptune, io, europa, ganymede, callisto, titan")
        return
    planet = context.args[0].lower()
    if planet not in PLANET_NAMES:
        await update.message.reply_text("Не знаю такой объект. Пример: /zoom earth")
        return
    push_cmd(f"zoom_planet:{planet}")
    await update.message.reply_text(f"🔭 Фокус: {PLANET_NAMES[planet]}")


async def cmd_gr(update: Update, context):
    remember_update_chat(update)
    push_cmd("gr_toggle")
    await update.message.reply_text("🌌 Переключаю ОТО")


async def button_handler(update: Update, context):
    query = update.callback_query
    await query.answer()
    if query.message:
        remember_chat(query.message.chat_id)
    data = query.data

    if data == "snapshot":
        await _do_snapshot(query.message)
        return

    if data == "status":
        await query.message.reply_text(format_status(full=True))
        return

    if data == "save":
        save_state()
        st = get_status()
        await query.message.reply_text(f"💾 Сохранено: t = {st['time']:.4f} лет")
        return

    if data == "load":
        ok = load_state()
        if ok:
            st = get_status()
            await query.message.reply_text(f"📂 Загружено: t = {st['time']:.4f} лет, шагов = {st['steps']}")
        else:
            await query.message.reply_text("❌ Нет файла сохранения")
        return

    if data.startswith("zoom_planet:"):
        planet = data.split(":", 1)[1]
        push_cmd(data)
        await query.message.reply_text(f"🔭 Фокус: {PLANET_NAMES.get(planet, planet)}")
        return

    if data.startswith("set_speed:"):
        push_cmd(data)
        await query.message.reply_text(f"⚡ Скорость: {data.split(':', 1)[1]}x")
        return

    labels = {
        "play": "▶ Запущено",
        "pause": "⏸ Пауза",
        "rewind": "◀◀ Назад",
        "forward": "▶▶ Ускорено",
        "reset": "🔄 Сброшено",
        "view_full": "🌐 Вся система",
        "speed_up": "⚡ Быстрее",
        "speed_down": "⚡ Медленнее",
        "gr_toggle": "🌌 ОТО переключена",
    }
    push_cmd(data)
    await query.message.reply_text(labels.get(data, "✅ Выполнено"))


async def auto_snapshot_loop(application):
    await asyncio.sleep(60)
    while True:
        for chat_id in list(known_chat_ids):
            try:
                img = generate_image()
                st = get_status()
                caption = f"🕒 Авто-снимок | t = {st['time']:.4f} лет | ⚡ {st['speed']:.1f}x"
                await application.bot.send_photo(chat_id=chat_id, photo=img, caption=caption)
            except Exception as exc:
                print(f"⚠️ Авто-снимок не отправлен в чат {chat_id}: {exc}")
        await asyncio.sleep(60)


async def on_startup(application):
    asyncio.create_task(auto_snapshot_loop(application))


def main():
    global known_chat_ids
    if not TOKEN:
        raise RuntimeError("TELEGRAM_BOT_TOKEN is not set. Add it in Replit Secrets before starting the bot.")

    keep_alive()
    known_chat_ids = load_chat_ids()

    if load_state():
        print(f"📂 Продолжаем с t={time_curr:.4f} лет")
    else:
        print("🆕 Начинаем с начала")

    sim_thread = threading.Thread(target=simulation_loop, daemon=True)
    sim_thread.start()

    app = Application.builder().token(TOKEN).post_init(on_startup).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("control", control))
    app.add_handler(CommandHandler("snapshot", cmd_snapshot))
    app.add_handler(CommandHandler("status", cmd_status))
    app.add_handler(CommandHandler("save", cmd_save))
    app.add_handler(CommandHandler("load", cmd_load))
    app.add_handler(CommandHandler("play", cmd_play))
    app.add_handler(CommandHandler("pause", cmd_pause))
    app.add_handler(CommandHandler("rewind", cmd_rewind))
    app.add_handler(CommandHandler("forward", cmd_forward))
    app.add_handler(CommandHandler("reset", cmd_reset))
    app.add_handler(CommandHandler("zoomin", cmd_zoomin))
    app.add_handler(CommandHandler("zoomreset", cmd_zoomreset))
    app.add_handler(CommandHandler("speed", cmd_speed))
    app.add_handler(CommandHandler("zoom", cmd_zoom))
    app.add_handler(CommandHandler("gr", cmd_gr))
    app.add_handler(CallbackQueryHandler(button_handler))

    print("🤖 Бот запущен с полной панелью управления")
    app.run_polling()


if __name__ == "__main__":
    main()
