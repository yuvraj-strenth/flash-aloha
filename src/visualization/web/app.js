import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import URDFLoader from 'urdf-loader';

const JOINT_NAMES = ['Joint 1', 'Joint 2', 'Joint 3', 'Joint 4', 'Joint 5', 'Joint 6'];
const JOINT_COLORS = ['#58a6ff', '#3fb950', '#d29922', '#f778ba', '#a371f7', '#79c0ff'];
const GRIPPER_COLOR = '#ffa657';

const state = {
  config: null,
  paused: false,
  useDegrees: false,
  windowSec: 15,
  samples: [], // { ts, qpos[7], qvel[7], teaching }
  latestJointStatus: { status: 'waiting', detail: 'Connecting...', teaching: false, hz: 0 },
  cameraStatus: {},
  urdfRobot: null,
  urdfTcpLink: null,
};

const els = {
  appTitle: document.getElementById('app-title'),
  jointBadge: document.getElementById('joint-badge'),
  teachBadge: document.getElementById('teach-badge'),
  windowSelect: document.getElementById('window-select'),
  unitBtn: document.getElementById('unit-btn'),
  pauseBtn: document.getElementById('pause-btn'),
  clearBtn: document.getElementById('clear-btn'),
  camSummary: document.getElementById('cam-summary'),
  cameraGrid: document.getElementById('camera-grid'),
  jointsGrid: document.getElementById('joints-grid'),
  gripperPill: document.getElementById('gripper-pill'),
  gripperReadout: document.getElementById('gripper-readout'),
  gripperGauge: document.getElementById('gripper-gauge'),
  gripperPlot: document.getElementById('gripper-plot'),
  urdfViewport: document.getElementById('urdf-viewport'),
  urdfStatus: document.getElementById('urdf-status'),
  urdfJoints: document.getElementById('urdf-joints'),
  urdfGripper: document.getElementById('urdf-gripper'),
  urdfTcp: document.getElementById('urdf-tcp'),
};

const jointCards = [];
const camTiles = {};

function buildJointCards() {
  els.jointsGrid.innerHTML = '';
  for (let i = 0; i < 6; i++) {
    const card = document.createElement('div');
    card.className = 'joint-card';
    const header = document.createElement('div');
    header.className = 'card-header';
    const title = document.createElement('span');
    title.className = 'joint-title';
    title.style.color = JOINT_COLORS[i];
    title.textContent = JOINT_NAMES[i];
    const val = document.createElement('span');
    val.className = 'joint-val';
    val.textContent = '--';
    header.append(title, val);
    const canvas = document.createElement('canvas');
    canvas.className = 'plot-canvas';
    card.append(header, canvas);
    els.jointsGrid.appendChild(card);
    jointCards.push({ canvas, val });
  }
}

function buildCameraTiles(cameras) {
  els.cameraGrid.innerHTML = '';
  if (!cameras.length) {
    const empty = document.createElement('div');
    empty.className = 'camera-tile';
    empty.innerHTML = '<div class="camera-overlay">No cameras configured</div>';
    els.cameraGrid.appendChild(empty);
    return;
  }
  for (const name of cameras) {
    const tile = document.createElement('div');
    tile.className = 'camera-tile';
    const head = document.createElement('div');
    head.className = 'camera-tile-head';
    const title = document.createElement('span');
    title.className = 'camera-tile-name';
    title.textContent = name;
    const meta = document.createElement('span');
    meta.className = 'camera-tile-meta badge-warn';
    meta.textContent = 'WAITING';
    head.append(title, meta);

    const body = document.createElement('div');
    body.className = 'camera-tile-body';
    const canvas = document.createElement('canvas');
    const overlay = document.createElement('div');
    overlay.className = 'camera-overlay';
    overlay.textContent = `Waiting for shm://flash_aloha_cam_${name.replace(/^video_/, '')}`;
    body.append(canvas, overlay);

    tile.append(head, body);
    els.cameraGrid.appendChild(tile);
    camTiles[name] = { meta, canvas, overlay };
    startCameraLoop(name, canvas);
  }
}

async function startCameraLoop(name, canvas) {
  let lastFrameNum = -1;
  const ctx = canvas.getContext('2d');
  while (true) {
    if (state.paused) {
      await new Promise((r) => setTimeout(r, 80));
      continue;
    }
    try {
      const resp = await fetch(`/api/camera/${encodeURIComponent(name)}.jpg?after=${lastFrameNum}`, {
        cache: 'no-store',
      });
      if (resp.status === 204) {
        await new Promise((r) => setTimeout(r, 20));
        continue;
      }
      if (!resp.ok) {
        await new Promise((r) => setTimeout(r, 150));
        continue;
      }
      const fnHeader = resp.headers.get('X-Frame-Number');
      if (fnHeader !== null) {
        lastFrameNum = Number(fnHeader);
      }
      const blob = await resp.blob();
      const bitmap = await createImageBitmap(blob);
      if (canvas.width !== bitmap.width || canvas.height !== bitmap.height) {
        canvas.width = bitmap.width;
        canvas.height = bitmap.height;
      }
      ctx.drawImage(bitmap, 0, 0);
      bitmap.close();
    } catch (_err) {
      await new Promise((r) => setTimeout(r, 200));
    }
  }
}

function resizeCanvasToDisplaySize(canvas) {
  const rect = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(2, Math.floor(rect.width * dpr));
  const h = Math.max(2, Math.floor(rect.height * dpr));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  return { w, h, dpr };
}

function drawTimeseries(canvas, relTimes, values, { color, unitLabel, fixedMin = null, minSpan = 0.25 }) {
  const { w, h, dpr } = resizeCanvasToDisplaySize(canvas);
  const ctx = canvas.getContext('2d');
  ctx.save();
  ctx.scale(dpr, dpr);
  const cw = w / dpr;
  const ch = h / dpr;
  ctx.clearRect(0, 0, cw, ch);

  const padL = 42, padR = 8, padT = 8, padB = 18;
  const pw = Math.max(10, cw - padL - padR);
  const ph = Math.max(10, ch - padT - padB);
  const win = state.windowSec;

  let vmin = fixedMin !== null ? fixedMin : -1.0;
  let vmax = 1.0;
  if (values.length > 0) {
    let lo = Infinity, hi = -Infinity;
    for (const v of values) {
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
    vmin = fixedMin !== null ? Math.min(fixedMin, lo) : lo;
    vmax = hi;
  }
  const span = vmax - vmin;
  if (span < minSpan) {
    const mid = 0.5 * (vmin + vmax);
    vmin = fixedMin !== null ? fixedMin : mid - 0.5 * minSpan;
    vmax = vmin + minSpan;
  } else {
    const margin = 0.1 * span;
    if (fixedMin === null) vmin -= margin;
    vmax += margin;
  }

  ctx.font = '10px ui-monospace, SFMono-Regular, Menlo, monospace';
  ctx.textBaseline = 'middle';
  for (const frac of [0, 0.5, 1]) {
    const y = padT + ph * (1 - frac);
    const val = vmin + frac * (vmax - vmin);
    ctx.strokeStyle = '#1f2937';
    ctx.setLineDash([2, 3]);
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(padL + pw, y);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = '#8b949e';
    ctx.textAlign = 'right';
    ctx.fillText(val.toFixed(2), padL - 4, y);
  }

  if (vmin < 0 && vmax > 0) {
    const y0 = padT + ph * (1 - (0 - vmin) / (vmax - vmin));
    ctx.strokeStyle = '#374151';
    ctx.beginPath();
    ctx.moveTo(padL, y0);
    ctx.lineTo(padL + pw, y0);
    ctx.stroke();
  }

  ctx.strokeStyle = '#253041';
  ctx.strokeRect(padL, padT, pw, ph);
  ctx.fillStyle = '#8b949e';
  ctx.textBaseline = 'top';
  ctx.textAlign = 'left';
  ctx.fillText(`-${win}s`, padL, padT + ph + 4);
  ctx.textAlign = 'right';
  ctx.fillText(`0s (${unitLabel})`, padL + pw, padT + ph + 4);

  if (relTimes.length >= 2) {
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let i = 0; i < relTimes.length; i++) {
      const x = padL + ((relTimes[i] + win) / win) * pw;
      const y = padT + ph * (1 - (values[i] - vmin) / (vmax - vmin));
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  } else if (values.length === 0) {
    ctx.fillStyle = '#8b949e';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('No samples yet', padL + pw / 2, padT + ph / 2);
  }
  ctx.restore();
}

function formatGripper(widthM, maxM) {
  const clamped = Math.max(0, Number.isFinite(widthM) ? widthM : 0);
  const widthMm = clamped * 1000;
  const fraction = Math.min(1, clamped / maxM);
  const percent = fraction * 100;
  let label = 'PARTIAL';
  if (widthMm <= 3.0) label = 'CLOSED';
  else if (fraction >= 0.90) label = 'OPEN';
  return { widthM: clamped, widthMm, fraction, percent, label };
}

function drawGripperGauge(info, maxM) {
  const canvas = els.gripperGauge;
  const { w, h, dpr } = resizeCanvasToDisplaySize(canvas);
  const ctx = canvas.getContext('2d');
  ctx.save();
  ctx.scale(dpr, dpr);
  const cw = w / dpr;
  const ch = h / dpr;
  ctx.clearRect(0, 0, cw, ch);

  const padX = 18;
  const trackW = Math.max(20, cw - 2 * padX);
  const cy = ch * 0.36;
  const cx = cw * 0.5;
  const maxHalfGap = trackW * 0.42;
  const frac = info ? info.fraction : 0;
  const halfGap = frac * maxHalfGap;
  const jawW = 12;
  const jawH = 22;

  ctx.strokeStyle = '#30363d';
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.moveTo(cx - maxHalfGap - jawW, cy);
  ctx.lineTo(cx + maxHalfGap + jawW, cy);
  ctx.stroke();

  ctx.strokeStyle = '#374151';
  ctx.lineWidth = 1;
  ctx.setLineDash([2, 2]);
  ctx.beginPath();
  ctx.moveTo(cx, cy - 14);
  ctx.lineTo(cx, cy + 14);
  ctx.stroke();
  ctx.setLineDash([]);

  const jawColor = info ? GRIPPER_COLOR : '#8b949e';
  ctx.fillStyle = jawColor;
  ctx.strokeStyle = '#e6edf3';
  ctx.lineWidth = 1;
  ctx.fillRect(cx - halfGap - jawW, cy - jawH / 2, jawW, jawH);
  ctx.strokeRect(cx - halfGap - jawW, cy - jawH / 2, jawW, jawH);
  ctx.fillRect(cx + halfGap, cy - jawH / 2, jawW, jawH);
  ctx.strokeRect(cx + halfGap, cy - jawH / 2, jawW, jawH);

  const barY = ch * 0.64;
  const barH = 8;
  ctx.fillStyle = '#1f2937';
  ctx.fillRect(padX, barY, trackW, barH);
  if (info && frac > 0) {
    ctx.fillStyle = GRIPPER_COLOR;
    ctx.fillRect(padX, barY, trackW * frac, barH);
  }
  ctx.strokeStyle = '#30363d';
  ctx.strokeRect(padX, barY, trackW, barH);

  ctx.fillStyle = '#8b949e';
  ctx.font = '9px ui-monospace, SFMono-Regular, Menlo, monospace';
  ctx.textBaseline = 'top';
  ctx.textAlign = 'left';
  ctx.fillText('0 mm (Closed)', padX, barY + barH + 3);
  ctx.textAlign = 'right';
  ctx.fillText(`${(maxM * 1000).toFixed(0)} mm (Open)`, padX + trackW, barY + barH + 3);
  ctx.restore();
}

function pruneSamples() {
  if (!state.samples.length) return;
  const latest = state.samples[state.samples.length - 1].ts;
  const cutoff = latest - Math.max(state.windowSec, 30);
  let cut = 0;
  while (cut < state.samples.length && state.samples[cut].ts < cutoff) cut++;
  if (cut > 0) state.samples.splice(0, cut);
}

function getWindowedSamples() {
  if (!state.samples.length) return { relTimes: [], samples: [] };
  const latest = state.samples[state.samples.length - 1].ts;
  const minTs = latest - state.windowSec;
  const relTimes = [];
  const subset = [];
  for (const s of state.samples) {
    if (s.ts >= minTs) {
      relTimes.push(s.ts - latest);
      subset.push(s);
    }
  }
  return { relTimes, samples: subset };
}

function renderLeftTelemetry() {
  const st = state.latestJointStatus;
  const shmName = state.config ? state.config.shm_name : 'piperx_joint';
  if (st.status === 'live') {
    const hzTxt = st.hz > 0 ? `${Math.round(st.hz)} Hz` : 'live';
    els.jointBadge.textContent = `SHM: ${shmName} (${hzTxt})`;
    els.jointBadge.className = 'badge badge-ok';
    els.teachBadge.textContent = st.teaching ? 'TEACH: ON' : 'TEACH: OFF';
    els.teachBadge.className = st.teaching ? 'badge badge-ok' : 'badge badge-warn';
  } else if (st.status === 'stale' || st.status === 'waiting') {
    els.jointBadge.textContent = `SHM: ${st.status.toUpperCase()} (${shmName})`;
    els.jointBadge.className = 'badge badge-warn';
    els.teachBadge.textContent = 'TEACH: --';
    els.teachBadge.className = 'badge badge-muted';
  } else {
    els.jointBadge.textContent = `SHM: ERROR`;
    els.jointBadge.className = 'badge badge-err';
  }

  for (const [name, cstat] of Object.entries(state.cameraStatus)) {
    const tile = camTiles[name];
    if (!tile) continue;
    if (cstat.status === 'live') {
      const fpsTxt = cstat.fps > 0 ? `${cstat.fps.toFixed(1)} fps` : '-- fps';
      const ageTxt = cstat.age_ms != null ? `${Math.round(cstat.age_ms)} ms` : '-- ms';
      tile.meta.textContent = `${fpsTxt} | #${cstat.frame_number} | ${ageTxt}`;
      tile.meta.className = 'camera-tile-meta badge-ok';
      tile.overlay.classList.add('hidden');
    } else {
      tile.meta.textContent = (cstat.status || 'waiting').toUpperCase();
      tile.meta.className = `camera-tile-meta ${cstat.status === 'error' ? 'badge-err' : 'badge-warn'}`;
      tile.overlay.textContent = cstat.detail || `Waiting for camera ${name}`;
      tile.overlay.classList.remove('hidden');
    }
  }
  const camEntries = Object.values(state.cameraStatus);
  const liveCount = camEntries.filter((c) => c.status === 'live').length;
  els.camSummary.textContent = camEntries.length ? `${liveCount}/${camEntries.length} live` : 'none';

  const { relTimes, samples } = getWindowedSamples();
  const latest = samples.length ? samples[samples.length - 1] : null;
  const scale = state.useDegrees ? (180 / Math.PI) : 1;
  const unit = state.useDegrees ? 'deg' : 'rad';
  const minSpan = state.useDegrees ? 15 : 0.25;

  for (let i = 0; i < 6; i++) {
    const { canvas, val } = jointCards[i];
    if (latest) {
      const v = latest.qpos[i] * scale;
      const vel = latest.qvel[i];
      val.textContent = `${v >= 0 ? '+' : ''}${v.toFixed(3)} ${unit} (${vel >= 0 ? '+' : ''}${vel.toFixed(2)} r/s)`;
    } else {
      val.textContent = '--';
    }
    const series = samples.map((s) => s.qpos[i] * scale);
    drawTimeseries(canvas, relTimes, series, { color: JOINT_COLORS[i], unitLabel: unit, minSpan });
  }

  const maxM = state.config ? state.config.gripper_max_m : 0.070;
  if (latest) {
    const info = formatGripper(latest.qpos[6], maxM);
    els.gripperPill.textContent = info.label;
    els.gripperPill.className = `badge ${info.label === 'CLOSED' ? 'badge-err' : info.label === 'OPEN' ? 'badge-ok' : 'badge-warn'}`;
    els.gripperReadout.textContent = `Width: ${info.widthMm.toFixed(1)} mm (${info.widthM.toFixed(4)} m) | ${info.percent.toFixed(0)}% open`;
    drawGripperGauge(info, maxM);
  } else {
    els.gripperPill.textContent = 'NO DATA';
    els.gripperPill.className = 'badge badge-muted';
    els.gripperReadout.textContent = 'Width: -- mm (--%)';
    drawGripperGauge(null, maxM);
  }
  const gripSeries = samples.map((s) => s.qpos[6] * 1000);
  drawTimeseries(els.gripperPlot, relTimes, gripSeries, {
    color: GRIPPER_COLOR,
    unitLabel: 'mm',
    fixedMin: 0,
    minSpan: Math.max(10, maxM * 1000),
  });
}

// --- Three.js + URDFLoader PiperX + Gripper 3D Renderer ---
function createFallbackMeshForLink(meshUrl) {
  const filename = (meshUrl.split('/').pop() || '').toLowerCase();
  const group = new THREE.Group();
  const bodyMat = new THREE.MeshStandardMaterial({ color: 0xc9d1d9, metalness: 0.45, roughness: 0.4 });
  const accentMat = new THREE.MeshStandardMaterial({ color: 0x3b82f6, metalness: 0.5, roughness: 0.35 });
  const darkMat = new THREE.MeshStandardMaterial({ color: 0x2b313a, metalness: 0.55, roughness: 0.45 });
  const jawMat = new THREE.MeshStandardMaterial({ color: 0xffa657, metalness: 0.35, roughness: 0.45 });

  if (filename.includes('base_link')) {
    const base = new THREE.Mesh(new THREE.CylinderGeometry(0.055, 0.065, 0.035, 24), darkMat);
    base.rotation.x = Math.PI / 2;
    base.position.z = 0.0175;
    const col = new THREE.Mesh(new THREE.CylinderGeometry(0.036, 0.042, 0.095, 24), bodyMat);
    col.rotation.x = Math.PI / 2;
    col.position.z = 0.075;
    group.add(base, col);
  } else if (filename.includes('link1')) {
    const hub = new THREE.Mesh(new THREE.CylinderGeometry(0.038, 0.038, 0.06, 20), accentMat);
    hub.rotation.x = Math.PI / 2;
    group.add(hub);
  } else if (filename.includes('link2')) {
    const joint = new THREE.Mesh(new THREE.CylinderGeometry(0.035, 0.035, 0.072, 20), darkMat);
    joint.rotation.x = Math.PI / 2;
    const arm = new THREE.Mesh(new THREE.BoxGeometry(0.285, 0.044, 0.044), bodyMat);
    arm.position.set(0.1425, 0, 0);
    group.add(joint, arm);
  } else if (filename.includes('link3')) {
    const joint = new THREE.Mesh(new THREE.CylinderGeometry(0.031, 0.031, 0.064, 20), accentMat);
    joint.rotation.x = Math.PI / 2;
    const len = Math.hypot(-0.021984, -0.25075);
    const arm = new THREE.Mesh(new THREE.BoxGeometry(0.036, len, 0.036), bodyMat);
    arm.position.set(-0.021984 / 2, -0.25075 / 2, 0);
    arm.rotation.z = Math.atan2(-0.021984, 0.25075);
    group.add(joint, arm);
  } else if (filename.includes('link4')) {
    const collar = new THREE.Mesh(new THREE.CylinderGeometry(0.026, 0.026, 0.055, 20), darkMat);
    collar.rotation.x = Math.PI / 2;
    group.add(collar);
  } else if (filename.includes('link5')) {
    const joint = new THREE.Mesh(new THREE.CylinderGeometry(0.025, 0.025, 0.052, 20), accentMat);
    joint.rotation.x = Math.PI / 2;
    const wrist = new THREE.Mesh(new THREE.BoxGeometry(0.030, 0.091, 0.030), bodyMat);
    wrist.position.set(0, -0.0455, 0);
    group.add(joint, wrist);
  } else if (filename.includes('link6')) {
    const flange = new THREE.Mesh(new THREE.CylinderGeometry(0.026, 0.026, 0.016, 20), darkMat);
    flange.rotation.x = Math.PI / 2;
    group.add(flange);
  } else if (filename.includes('gripper_base')) {
    const body = new THREE.Mesh(new THREE.BoxGeometry(0.052, 0.068, 0.095), darkMat);
    body.position.set(0, 0, 0.0475);
    const rail = new THREE.Mesh(new THREE.BoxGeometry(0.036, 0.092, 0.032), bodyMat);
    rail.position.set(0, 0, 0.112);
    group.add(body, rail);
  } else if (filename.includes('link7') || filename.includes('link8')) {
    // In URDF link7/link8 local coords: -Y points forward from gripper_base +Z,
    // +Z points outward along the jaw separation direction.
    const carriage = new THREE.Mesh(new THREE.BoxGeometry(0.020, 0.018, 0.012), darkMat);
    carriage.position.set(0, -0.009, 0.006);
    const finger = new THREE.Mesh(new THREE.BoxGeometry(0.014, 0.052, 0.008), jawMat);
    finger.position.set(0, -0.042, 0.004);
    group.add(carriage, finger);
  } else {
    group.add(new THREE.Mesh(new THREE.SphereGeometry(0.018, 12, 12), bodyMat));
  }
  return group;
}

function initThreeUrdfViewer(config) {
  const container = els.urdfViewport;
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0xe6e8ec);

  const camera = new THREE.PerspectiveCamera(45, 1, 0.01, 20);
  camera.position.set(0.62, 0.48, 0.62);

  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  container.appendChild(renderer.domElement);

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.set(0.08, 0.25, 0.0);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.update();

  scene.add(new THREE.HemisphereLight(0xffffff, 0xb8c0cc, 1.25));
  const dir1 = new THREE.DirectionalLight(0xffffff, 1.2);
  dir1.position.set(1.5, 2.5, 1.5);
  scene.add(dir1);
  const dir2 = new THREE.DirectionalLight(0xdbeafe, 0.65);
  dir2.position.set(-1.5, 1.0, -1.5);
  scene.add(dir2);

  const grid = new THREE.GridHelper(1.2, 12, 0x9aa4b2, 0xcbd2db);
  scene.add(grid);
  scene.add(new THREE.AxesHelper(0.18));

  const setView = (pos, target) => {
    camera.position.set(...pos);
    controls.target.set(...target);
    controls.update();
  };
  document.getElementById('view-iso-btn').addEventListener('click', () => setView([0.62, 0.48, 0.62], [0.08, 0.25, 0.0]));
  document.getElementById('view-front-btn').addEventListener('click', () => setView([0.75, 0.28, 0.0], [0.05, 0.25, 0.0]));
  document.getElementById('view-side-btn').addEventListener('click', () => setView([0.0, 0.28, 0.75], [0.08, 0.25, 0.0]));
  document.getElementById('view-top-btn').addEventListener('click', () => setView([0.08, 0.95, 0.01], [0.08, 0.20, 0.0]));

  const loader = new URDFLoader();
  loader.packages = {
    agx_arm_description: '/urdf',
    piper_description: '/urdf',
  };
  loader.loadMeshCb = (path, manager, material, onComplete) => {
    loader.defaultMeshLoader(path, manager, material, (obj, err) => {
      if (err || !obj) {
        onComplete(createFallbackMeshForLink(path));
      } else {
        onComplete(obj);
      }
    });
  };

  loader.load(
    config.urdf_url,
    (robot) => {
      // URDF is Z-up, Three.js is Y-up
      robot.rotation.x = -Math.PI / 2;
      scene.add(robot);
      state.urdfRobot = robot;
      state.urdfTcpLink = robot.links['gripper_base'] || robot.links['link6'] || null;
      const meshCount = (config.available_meshes || []).length;
      els.urdfStatus.textContent = `PiperX URDF loaded (${Object.keys(robot.joints).length} joints) • ${meshCount ? 'DAE CAD meshes' : 'kinematic model'}`;
      applyLatestPoseToUrdf();
    },
    undefined,
    (err) => {
      els.urdfStatus.textContent = `URDF load error: ${err.message || err}`;
    },
  );

  const resizeObserver = new ResizeObserver(() => {
    const rect = container.getBoundingClientRect();
    const w = Math.max(10, Math.floor(rect.width));
    const h = Math.max(10, Math.floor(rect.height));
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h, false);
  });
  resizeObserver.observe(container);

  const tcpVec = new THREE.Vector3();
  function animate() {
    requestAnimationFrame(animate);
    controls.update();
    if (state.urdfTcpLink) {
      state.urdfTcpLink.getWorldPosition(tcpVec);
      // Convert Three.js Y-up back to URDF Z-up (x, -z, y) for operator display
      els.urdfTcp.textContent = `Gripper Base (URDF xyz): [${tcpVec.x.toFixed(3)}, ${(-tcpVec.z).toFixed(3)}, ${tcpVec.y.toFixed(3)}] m`;
    }
    renderer.render(scene, camera);
  }
  animate();
}

function applyLatestPoseToUrdf() {
  const robot = state.urdfRobot;
  if (!robot || !state.samples.length) return;
  const latest = state.samples[state.samples.length - 1];
  const qpos = latest.qpos;
  for (let i = 0; i < 6; i++) {
    robot.setJointValue(`joint${i + 1}`, qpos[i]);
  }
  const widthM = Math.max(0, qpos[6]);
  let half = widthM * 0.5;
  if ('gripper' in robot.joints) {
    // Official agx_arm_urdf piper_x_with_gripper: 'gripper' drives gripper_joint1 (+0.5x) & gripper_joint2 (-0.5x)
    const upper = robot.joints.gripper.limit?.upper ?? 0.1;
    const clamped = Math.min(upper, widthM);
    half = clamped * 0.5;
    robot.setJointValue('gripper', clamped);
  } else {
    const maxM = state.config ? state.config.gripper_max_m : 0.070;
    half = Math.min(maxM * 0.5, half);
    robot.setJointValue('joint7', half);
    robot.setJointValue('joint8', -half);
  }

  const jStr = qpos.slice(0, 6).map((v, idx) => `J${idx + 1}:${v.toFixed(2)}`).join(' ');
  els.urdfJoints.textContent = jStr;
  els.urdfGripper.textContent = `Gripper width: ${(widthM * 1000).toFixed(1)} mm (jaws: +${(half * 1000).toFixed(1)} / -${(half * 1000).toFixed(1)} mm)`;
}

function connectEvents() {
  const es = new EventSource('/api/events');
  es.onmessage = (ev) => {
    const payload = JSON.parse(ev.data);
    state.latestJointStatus = payload.joint_status || state.latestJointStatus;
    state.cameraStatus = payload.cameras || state.cameraStatus;

    if (!state.paused && Array.isArray(payload.new_samples) && payload.new_samples.length) {
      for (const s of payload.new_samples) {
        state.samples.push(s);
      }
      pruneSamples();
      applyLatestPoseToUrdf();
    } else if (!state.paused && payload.latest_sample && !state.samples.length) {
      state.samples.push(payload.latest_sample);
      applyLatestPoseToUrdf();
    }
    if (!state.paused) {
      renderLeftTelemetry();
    } else {
      // Still refresh connection badges while paused
      renderLeftTelemetry();
    }
  };
  es.onerror = () => {
    els.jointBadge.textContent = 'SHM: SERVER DISCONNECTED';
    els.jointBadge.className = 'badge badge-err';
  };
}

async function init() {
  const resp = await fetch('/api/config');
  state.config = await resp.json();
  state.windowSec = state.config.window_sec || 15;
  els.windowSelect.value = String([5, 10, 15, 30].includes(state.windowSec) ? state.windowSec : 15);
  els.appTitle.textContent = `PiperX Collection Monitor • ${state.config.role} (${state.config.can_interface})`;

  buildJointCards();
  buildCameraTiles(state.config.cameras || []);
  initThreeUrdfViewer(state.config);
  renderLeftTelemetry();
  connectEvents();

  els.windowSelect.addEventListener('change', () => {
    state.windowSec = Number(els.windowSelect.value) || 15;
    renderLeftTelemetry();
  });
  els.unitBtn.addEventListener('click', () => {
    state.useDegrees = !state.useDegrees;
    els.unitBtn.textContent = state.useDegrees ? 'Units: deg' : 'Units: rad';
    renderLeftTelemetry();
  });
  els.pauseBtn.addEventListener('click', () => {
    state.paused = !state.paused;
    els.pauseBtn.textContent = state.paused ? 'Resume' : 'Pause';
  });
  els.clearBtn.addEventListener('click', () => {
    state.samples = [];
    renderLeftTelemetry();
  });
  window.addEventListener('resize', renderLeftTelemetry);
}

init().catch((err) => {
  console.error(err);
  els.urdfStatus.textContent = `Init failed: ${err.message || err}`;
});
