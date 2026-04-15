from flask import Flask, jsonify, render_template_string
from threading import Thread

web = Flask("")
_state_provider = None


def set_state_provider(provider):
    global _state_provider
    _state_provider = provider


@web.route("/")
def home():
    return '<a href="/3d">Открыть интерактивную 3D-сцену</a>'


@web.route("/api/state")
def api_state():
    if _state_provider is None:
        return jsonify({"error": "state provider is not configured"}), 503
    return jsonify(_state_provider())


@web.route("/3d")
def scene_3d():
    return render_template_string(
        """
<!doctype html>
<html lang="ru">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Solar 3D Viewer</title>
  <style>
    :root { color-scheme: dark; }
    html, body {
      margin: 0;
      width: 100%;
      height: 100%;
      overflow: hidden;
      background: radial-gradient(circle at 30% 20%, #17244d 0%, #070c1b 45%, #02040a 100%);
      font-family: Inter, Segoe UI, system-ui, sans-serif;
      color: #e4ebff;
    }
    #hud {
      position: fixed;
      left: 12px;
      top: 12px;
      z-index: 10;
      width: min(360px, calc(100vw - 24px));
      background: rgba(4, 9, 24, 0.76);
      border: 1px solid rgba(126, 160, 255, 0.35);
      border-radius: 12px;
      padding: 12px;
      box-shadow: 0 10px 30px rgba(0, 0, 0, 0.45);
      backdrop-filter: blur(6px);
    }
    .muted { color: #9eb0df; font-size: 12px; }
    #meta { margin: 4px 0 8px; font-size: 13px; }
    #picker {
      width: 100%;
      margin-bottom: 8px;
      border-radius: 8px;
      border: 1px solid rgba(126, 160, 255, 0.55);
      background: rgba(9, 17, 42, 0.9);
      color: #e4ebff;
      padding: 7px 9px;
      font-size: 13px;
    }
    #objectInfo {
      white-space: pre-line;
      line-height: 1.3;
      font-size: 12px;
      color: #ccd8ff;
    }
  </style>
</head>
<body>
  <div id="hud">
    <div><b>🪐 Полноценная 3D-визуализация</b></div>
    <div id="meta" class="muted">Подключение...</div>
    <select id="picker">
      <option value="">Свободная камера</option>
    </select>
    <div class="muted">ЛКМ — вращать, ПКМ — панорама, колёсико — зум, клик по планете — фокус.</div>
    <div id="objectInfo" class="muted" style="margin-top: 8px;">Нет выбранного объекта</div>
  </div>

  <script type="module">
    import * as THREE from 'https://unpkg.com/three@0.161.0/build/three.module.js';
    import { OrbitControls } from 'https://unpkg.com/three@0.161.0/examples/jsm/controls/OrbitControls.js';

    const DISTANCE_SCALE = 8.0;
    const EARTH_RADIUS_KM = 6371.0;
    const MIN_VISUAL_RADIUS = 0.03;

    const textureMap = {
      sun: 'https://threejs.org/examples/textures/planets/sun.jpg',
      mercury: 'https://threejs.org/examples/textures/planets/mercury.jpg',
      venus: 'https://threejs.org/examples/textures/planets/venus.jpg',
      earth: 'https://threejs.org/examples/textures/planets/earth_atmos_2048.jpg',
      moon: 'https://threejs.org/examples/textures/planets/moon_1024.jpg',
      mars: 'https://threejs.org/examples/textures/planets/mars_1024.jpg',
      jupiter: 'https://threejs.org/examples/textures/planets/jupiter.jpg',
      saturn: 'https://threejs.org/examples/textures/planets/saturn.jpg',
      uranus: 'https://threejs.org/examples/textures/planets/uranus.jpg',
      neptune: 'https://threejs.org/examples/textures/planets/neptune.jpg',
    };

    const scene = new THREE.Scene();
    scene.fog = new THREE.FogExp2(0x060915, 0.010);

    const camera = new THREE.PerspectiveCamera(58, window.innerWidth / window.innerHeight, 0.001, 3000);
    camera.position.set(6, 3, 8);

    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setSize(window.innerWidth, window.innerHeight);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    document.body.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.055;
    controls.minDistance = 0.02;
    controls.maxDistance = 900;

    scene.add(new THREE.AmbientLight(0xffffff, 0.28));
    const sunlight = new THREE.PointLight(0xffe4b2, 2.1, 0, 1.7);
    sunlight.position.set(0, 0, 0);
    scene.add(sunlight);

    const fillLight = new THREE.DirectionalLight(0xb4cbff, 0.36);
    fillLight.position.set(-8, 4, 4);
    scene.add(fillLight);

    const starsGeom = new THREE.BufferGeometry();
    const starCount = 5200;
    const stars = new Float32Array(starCount * 3);
    for (let i = 0; i < starCount; i++) {
      const r = 140 + Math.random() * 420;
      const theta = Math.random() * Math.PI * 2;
      const phi = Math.acos(2 * Math.random() - 1);
      stars[i * 3] = r * Math.sin(phi) * Math.cos(theta);
      stars[i * 3 + 1] = r * Math.sin(phi) * Math.sin(theta);
      stars[i * 3 + 2] = r * Math.cos(phi);
    }
    starsGeom.setAttribute('position', new THREE.BufferAttribute(stars, 3));
    scene.add(new THREE.Points(starsGeom, new THREE.PointsMaterial({ size: 0.44, opacity: 0.92, transparent: true, color: 0xffffff })));

    const textureLoader = new THREE.TextureLoader();
    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();

    const bodies = new Map();
    const trails = new Map();
    const bodyByMesh = new Map();
    let saturnRingMesh = null;

    let selected = '';
    const picker = document.getElementById('picker');
    const info = document.getElementById('objectInfo');

    function auToScene(v) {
      return v * DISTANCE_SCALE;
    }

    function radiusKmToScene(radiusKm) {
      const compressed = Math.pow(Math.max(radiusKm, 1) / EARTH_RADIUS_KM, 0.43) * 0.1;
      return Math.max(MIN_VISUAL_RADIUS, compressed);
    }

    function ensureOption(name, label) {
      if ([...picker.options].some(opt => opt.value === name)) return;
      const option = document.createElement('option');
      option.value = name;
      option.textContent = label;
      picker.appendChild(option);
    }

    function materialFor(item, color) {
      const textureUrl = textureMap[item.name];
      const base = {
        color,
        roughness: item.name === 'sun' ? 0.85 : 0.95,
        metalness: 0.02,
        emissive: item.name === 'sun' ? color.clone() : new THREE.Color(0x000000),
        emissiveIntensity: item.name === 'sun' ? 0.7 : 0,
      };
      const mat = new THREE.MeshStandardMaterial(base);
      if (!textureUrl) return mat;

      textureLoader.load(
        textureUrl,
        (tex) => {
          tex.colorSpace = THREE.SRGBColorSpace;
          mat.map = tex;
          mat.needsUpdate = true;
        },
        undefined,
        () => {}
      );
      return mat;
    }

    function upsertBody(item) {
      const color = new THREE.Color(item.color || '#ffffff');
      if (!bodies.has(item.name)) {
        const radius = radiusKmToScene(item.radius_km || 1000);
        const sphere = new THREE.Mesh(
          new THREE.SphereGeometry(radius, 36, 36),
          materialFor(item, color),
        );
        sphere.userData.name = item.name;
        scene.add(sphere);
        bodies.set(item.name, sphere);
        bodyByMesh.set(sphere, item.name);

        const trail = new THREE.Line(
          new THREE.BufferGeometry(),
          new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.55 })
        );
        scene.add(trail);
        trails.set(item.name, trail);

        ensureOption(item.name, item.label || item.name);

        if (item.name === 'saturn' && !saturnRingMesh) {
          const ringGeo = new THREE.RingGeometry(radius * 1.35, radius * 2.3, 80);
          const ringMat = new THREE.MeshBasicMaterial({ color: 0xcbb591, side: THREE.DoubleSide, transparent: true, opacity: 0.48 });
          saturnRingMesh = new THREE.Mesh(ringGeo, ringMat);
          saturnRingMesh.rotation.x = Math.PI / 2.35;
          scene.add(saturnRingMesh);
        }
      }

      const mesh = bodies.get(item.name);
      mesh.position.set(auToScene(item.pos[0]), auToScene(item.pos[1]), auToScene(item.pos[2]));
      mesh.rotation.y += item.name === 'sun' ? 0.0012 : 0.003;

      if (item.name === 'saturn' && saturnRingMesh) {
        saturnRingMesh.position.copy(mesh.position);
      }

      const trail = trails.get(item.name);
      const points = item.trail || [];
      if (trail && points.length > 1) {
        const arr = new Float32Array(points.length * 3);
        points.forEach((p, i) => {
          arr[i * 3] = auToScene(p[0]);
          arr[i * 3 + 1] = auToScene(p[1]);
          arr[i * 3 + 2] = auToScene(p[2]);
        });
        trail.geometry.dispose();
        trail.geometry = new THREE.BufferGeometry();
        trail.geometry.setAttribute('position', new THREE.BufferAttribute(arr, 3));
      }
    }

    function selectBody(name) {
      selected = name || '';
      picker.value = selected;
      const mesh = selected ? bodies.get(selected) : null;
      if (mesh) controls.target.copy(mesh.position);
    }

    function updateInfo(data) {
      if (!selected) {
        info.textContent = 'Нет выбранного объекта';
        return;
      }
      const item = (data.objects || []).find(obj => obj.name === selected);
      if (!item) return;
      const dist = Number(item.distance_from_sun_au || 0).toFixed(4);
      const radius = Number(item.radius_km || 0).toLocaleString('ru-RU');
      info.textContent = `${item.label || item.name}\nРадиус: ${radius} км\nРасстояние от Солнца: ${dist} а.е.`;
    }

    picker.addEventListener('change', () => selectBody(picker.value));

    renderer.domElement.addEventListener('pointerdown', (event) => {
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);
      const intersects = raycaster.intersectObjects([...bodies.values()]);
      if (intersects.length > 0) {
        selectBody(intersects[0].object.userData.name || '');
      }
    });

    async function refresh() {
      try {
        const resp = await fetch('/api/state');
        if (!resp.ok) return;
        const data = await resp.json();

        (data.objects || []).forEach(upsertBody);

        if (!selected && data.focused_body) {
          selectBody(data.focused_body);
        }

        if (selected) {
          const mesh = bodies.get(selected);
          if (mesh) controls.target.lerp(mesh.position, 0.27);
        }

        const mode = data.paused ? 'пауза' : 'играет';
        document.getElementById('meta').textContent = `t=${Number(data.time || 0).toFixed(4)} лет | ${Number(data.speed || 0).toFixed(1)}x | ${mode}`;
        updateInfo(data);
      } catch (_e) {
        document.getElementById('meta').textContent = 'Ошибка чтения /api/state';
      }
    }

    function animate() {
      requestAnimationFrame(animate);
      controls.update();
      renderer.render(scene, camera);
    }

    refresh();
    setInterval(refresh, 1000);
    animate();

    window.addEventListener('resize', () => {
      camera.aspect = window.innerWidth / window.innerHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(window.innerWidth, window.innerHeight);
    });
  </script>
</body>
</html>
        """
    )


def run():
    web.run(host="0.0.0.0", port=8080)


def keep_alive():
    t = Thread(target=run)
    t.daemon = True
    t.start()
