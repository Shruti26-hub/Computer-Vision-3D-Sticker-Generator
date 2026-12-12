/* Sticker3D AR Frontend: Video + Hand Skeleton HUD + Three.js 3D Puffy Sticker Overlay */

const stageEl = document.getElementById("stage");
const videoCanvas = document.getElementById("videoCanvas");
const threeCanvas = document.getElementById("threeCanvas");
const overlayCanvas = document.getElementById("overlayCanvas");

const vCtx = videoCanvas.getContext("2d");
const oCtx = overlayCanvas.getContext("2d");

const wsChip = document.getElementById("wsChip");
const anchorChip = document.getElementById("anchorChip");
const camStatusPill = document.getElementById("camStatusPill");
const popBadge = document.getElementById("popBadge");
const gestureName = document.getElementById("gestureName");
const zoomValue = document.getElementById("zoomValue");
const meshStats = document.getElementById("meshStats");
const downloadGlbBtn = document.getElementById("downloadGlbBtn");
const selectBoxModeBtn = document.getElementById("selectBoxModeBtn");
const toastEl = document.getElementById("toast");

const webcamSelect = document.getElementById("webcamSelect");
const ipUrlInput = document.getElementById("ipUrlInput");
const mirrorToggle = document.getElementById("mirrorToggle");

const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

const GESTURE_LABELS = {
  open_palm: "Open Palm (Pop / Stop Spin)",
  fist: "Closed Fist (Cancelled)",
  pinch_zoom: "Thumb + Index Zoom",
  two_hand_zoom: "2-Hand Spread (Zoom)",
  rock: "Rock Sign (360 Spin)",
  thumbs_up: "Thumbs Up (Stop & Reset)",
  hover: "Hand Detected",
  none: "Waiting for hand...",
};

let videoRect = { ox: 0, oy: 0, rw: 640, rh: 480 };
let latestTelemetry = {
  hand: { detected: false, gesture: "none", popped: false, zoom: 1.0, rot_x: 0, rot_y: 0, landmarks_2d: [] },
  anchor: { locked: false, tracking_ok: false, center: [0.5, 0.5], scale: 0.35, angle_deg: 0, corners: [] },
};

let boxSelectMode = false;
let dragBox = null;
let manualOrbit = { rx: 0, ry: 0, dragging: false, lastX: 0, lastY: 0 };

// Three.js scene setup
const renderer = new THREE.WebGLRenderer({ canvas: threeCanvas, alpha: true, antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(42, 1, 0.1, 100);
const CAM_DIST = 5.0;
camera.position.set(0, 0, CAM_DIST);

const ambientLight = new THREE.AmbientLight(0xffffff, 0.78);
scene.add(ambientLight);

const keyLight = new THREE.DirectionalLight(0xffffff, 0.95);
keyLight.position.set(2.5, 3.2, 4.5);
scene.add(keyLight);

const rimLight = new THREE.DirectionalLight(0x7dd3fc, 0.55);
rimLight.position.set(-3.0, -1.5, 2.5);
scene.add(rimLight);

const stickerGroup = new THREE.Group();
scene.add(stickerGroup);

let stickerMesh = null;
let shadowMesh = null;
let currentAspect = 1.0;

// Smooth spring animation state
let animPop = 0.0;
let animZoom = 1.0;
let animX = 0.0;
let animY = 0.0;
let animBaseScale = 1.0;
let animRotX = 0.0;
let animRotY = 0.0;
let animAngleZ = 0.0;
let spinAngleY = 0.0;
let lastFrameTimeMs = 0;

function clearThreeSticker(statusText = "No mesh") {
  if (stickerMesh) {
    stickerGroup.remove(stickerMesh);
    stickerMesh.geometry.dispose();
    if (stickerMesh.material.map) stickerMesh.material.map.dispose();
    stickerMesh.material.dispose();
    stickerMesh = null;
  }
  if (shadowMesh) {
    stickerGroup.remove(shadowMesh);
    shadowMesh.geometry.dispose();
    shadowMesh.material.dispose();
    shadowMesh = null;
  }
  stickerGroup.visible = false;
  meshStats.textContent = statusText;
  downloadGlbBtn.classList.add("disabled");
  manualOrbit.rx = 0;
  manualOrbit.ry = 0;
  spinAngleY = 0;
  animPop = 0.0;
  animZoom = 1.0;
  animRotX = 0.0;
  animRotY = 0.0;
}

function showToast(msg, isError = false) {
  toastEl.textContent = msg;
  toastEl.className = isError ? "toast error" : "toast";
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => toastEl.classList.add("hidden"), 4000);
}

function resizeCanvases() {
  const rect = stageEl.getBoundingClientRect();
  const w = Math.max(1, Math.floor(rect.width));
  const h = Math.max(1, Math.floor(rect.height));

  videoCanvas.width = w;
  videoCanvas.height = h;
  overlayCanvas.width = w;
  overlayCanvas.height = h;

  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}

window.addEventListener("resize", resizeCanvases);
resizeCanvases();

function normToScreen(nx, ny) {
  return [videoRect.ox + nx * videoRect.rw, videoRect.oy + ny * videoRect.rh];
}

function screenToNorm(sx, sy) {
  const nx = (sx - videoRect.ox) / Math.max(videoRect.rw, 1);
  const ny = (sy - videoRect.oy) / Math.max(videoRect.rh, 1);
  return [Math.max(0, Math.min(1, nx)), Math.max(0, Math.min(1, ny))];
}

function buildThreeSticker(meshPayload) {
  clearThreeSticker();

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(meshPayload.vertices, 3));
  geometry.setAttribute("normal", new THREE.Float32BufferAttribute(meshPayload.normals, 3));
  geometry.setAttribute("uv", new THREE.Float32BufferAttribute(meshPayload.uvs, 2));
  geometry.setIndex(meshPayload.indices);
  geometry.computeBoundingSphere();

  const texture = new THREE.TextureLoader().load(meshPayload.texture_data_url);
  texture.encoding = THREE.sRGBEncoding;
  texture.anisotropy = 4;

  const material = new THREE.MeshStandardMaterial({
    map: texture,
    roughness: 0.28,
    metalness: 0.06,
    transparent: true,
    alphaTest: 0.12,
    side: THREE.DoubleSide,
  });

  stickerMesh = new THREE.Mesh(geometry, material);
  stickerGroup.add(stickerMesh);

  // Soft shadow disc beneath popped sticker.
  const shadowCanvas = document.createElement("canvas");
  shadowCanvas.width = 128;
  shadowCanvas.height = 128;
  const sCtx = shadowCanvas.getContext("2d");
  const grad = sCtx.createRadialGradient(64, 64, 6, 64, 64, 60);
  grad.addColorStop(0, "rgba(0,0,0,0.48)");
  grad.addColorStop(1, "rgba(0,0,0,0.0)");
  sCtx.fillStyle = grad;
  sCtx.fillRect(0, 0, 128, 128);

  const shadowTex = new THREE.CanvasTexture(shadowCanvas);
  const shadowMat = new THREE.MeshBasicMaterial({
    map: shadowTex,
    transparent: true,
    depthWrite: false,
  });
  shadowMesh = new THREE.Mesh(new THREE.PlaneGeometry(1.15, 1.15), shadowMat);
  shadowMesh.position.set(0.03, -0.05, -0.02);
  stickerGroup.add(shadowMesh);

  currentAspect = meshPayload.aspect || 1.0;
  meshStats.textContent = `${meshPayload.vertex_count} verts / ${meshPayload.triangle_count} tris`;
  downloadGlbBtn.classList.remove("disabled");
  manualOrbit.rx = 0;
  manualOrbit.ry = 0;
}

function drawOverlay() {
  const w = overlayCanvas.width;
  const h = overlayCanvas.height;
  oCtx.clearRect(0, 0, w, h);

  const anchor = latestTelemetry.anchor;
  if (anchor && anchor.locked && anchor.corners && anchor.corners.length === 4) {
    oCtx.save();
    oCtx.beginPath();
    anchor.corners.forEach((pt, idx) => {
      const [sx, sy] = normToScreen(pt[0], pt[1]);
      if (idx === 0) oCtx.moveTo(sx, sy);
      else oCtx.lineTo(sx, sy);
    });
    oCtx.closePath();
    oCtx.strokeStyle = anchor.tracking_ok ? "rgba(52, 211, 153, 0.85)" : "rgba(251, 191, 36, 0.75)";
    oCtx.lineWidth = 2;
    oCtx.setLineDash([6, 4]);
    oCtx.stroke();
    oCtx.restore();
  }

  // Draw hand landmarks & skeleton.
  const hand = latestTelemetry.hand;
  if (hand && hand.detected && hand.landmarks_2d) {
    oCtx.save();
    for (const lms of hand.landmarks_2d) {
      oCtx.strokeStyle = "rgba(56, 189, 248, 0.85)";
      oCtx.lineWidth = 2.2;
      for (const [a, b] of HAND_CONNECTIONS) {
        if (!lms[a] || !lms[b]) continue;
        const [x1, y1] = normToScreen(lms[a][0], lms[a][1]);
        const [x2, y2] = normToScreen(lms[b][0], lms[b][1]);
        oCtx.beginPath();
        oCtx.moveTo(x1, y1);
        oCtx.lineTo(x2, y2);
        oCtx.stroke();
      }
      for (let i = 0; i < lms.length; i++) {
        const [px, py] = normToScreen(lms[i][0], lms[i][1]);
        const isPinchPt = i === 4 || i === 8;
        oCtx.fillStyle = isPinchPt ? "#f472b6" : "#e0f2fe";
        oCtx.beginPath();
        oCtx.arc(px, py, isPinchPt ? 5.5 : 3.2, 0, Math.PI * 2);
        oCtx.fill();
      }
      if (hand.gesture === "pinch_zoom" && lms[4] && lms[8]) {
        const [x4, y4] = normToScreen(lms[4][0], lms[4][1]);
        const [x8, y8] = normToScreen(lms[8][0], lms[8][1]);
        oCtx.strokeStyle = "#f472b6";
        oCtx.lineWidth = 3;
        oCtx.beginPath();
        oCtx.moveTo(x4, y4);
        oCtx.lineTo(x8, y8);
        oCtx.stroke();
      }
    }
    oCtx.restore();
  }

  // Draw ROI selection rectangle when user draws a box.
  if (dragBox) {
    const x = Math.min(dragBox.x0, dragBox.x1);
    const y = Math.min(dragBox.y0, dragBox.y1);
    const bw = Math.abs(dragBox.x1 - dragBox.x0);
    const bh = Math.abs(dragBox.y1 - dragBox.y0);
    oCtx.save();
    oCtx.fillStyle = "rgba(56, 189, 248, 0.16)";
    oCtx.strokeStyle = "#38bdf8";
    oCtx.lineWidth = 2;
    oCtx.fillRect(x, y, bw, bh);
    oCtx.strokeRect(x, y, bw, bh);
    oCtx.restore();
  }
}

function animate(nowMs) {
  requestAnimationFrame(animate);

  const dt = lastFrameTimeMs ? Math.min(0.1, (nowMs - lastFrameTimeMs) * 0.001) : 0.016;
  lastFrameTimeMs = nowMs;

  const W = threeCanvas.width || 1;
  const H = threeCanvas.height || 1;
  const visH = 2.0 * CAM_DIST * Math.tan((camera.fov * Math.PI) / 360.0);
  const visW = visH * (W / H);

  const hand = latestTelemetry.hand || {};
  const anchor = latestTelemetry.anchor || {};

  if (stickerMesh && anchor.locked) {
    stickerGroup.visible = true;

    const targetPop = hand.popped ? 1.0 : 0.0;
    const targetZoom = hand.zoom || 1.0;

    if (hand.auto_spin && hand.popped) {
      spinAngleY += dt * 1.9;
    } else {
      // Wrap to [-PI, PI] and smoothly return to front-facing 0 when spin stops.
      spinAngleY = ((spinAngleY + Math.PI) % (Math.PI * 2) + Math.PI * 2) % (Math.PI * 2) - Math.PI;
      spinAngleY *= 0.84;
    }

    const [sx, sy] = normToScreen(anchor.center[0], anchor.center[1]);
    const ndcX = (sx / W) * 2.0 - 1.0;
    const ndcY = 1.0 - (sy / H) * 2.0;
    const targetX = ndcX * visW * 0.5;
    const targetY = ndcY * visH * 0.5;

    // When popped out, bias softly toward viewport center so zoomed 3D stays framed.
    const framedX = targetX * (1.0 - 0.55 * animPop);
    const framedY = targetY * (1.0 - 0.55 * animPop);

    const stickerWorldSize = ((anchor.scale * videoRect.rw) / W) * visW;

    animPop += (targetPop - animPop) * 0.16;
    animZoom += (targetZoom - animZoom) * 0.22;
    animX += (framedX - animX) * 0.22;
    animY += (framedY - animY) * 0.22;
    animBaseScale += (stickerWorldSize - animBaseScale) * 0.22;

    const idleFloat = animPop * Math.sin(nowMs * 0.0024) * 0.05;

    const targetRotX = manualOrbit.rx;
    const targetRotY = spinAngleY + manualOrbit.ry;
    animRotX += (targetRotX - animRotX) * 0.18;
    animRotY += (targetRotY - animRotY) * 0.18;

    const targetAngleZ = -((anchor.angle_deg || 0) * Math.PI) / 180.0 * (1.0 - animPop * 0.85);
    animAngleZ += (targetAngleZ - animAngleZ) * 0.2;

    stickerGroup.position.set(animX, animY + idleFloat, animPop * 1.15);

    const finalScale = animBaseScale * (0.98 + 0.22 * animPop) * (1.0 + (animZoom - 1.0) * animPop);
    stickerMesh.scale.set(finalScale, finalScale, finalScale);
    stickerMesh.rotation.set(animRotX, animRotY, animAngleZ);

    if (shadowMesh) {
      shadowMesh.position.set(0.05 * animPop, -0.10 * animPop, -animPop * 1.12);
      const shScale = finalScale * (1.0 + 0.15 * animPop);
      shadowMesh.scale.set(shScale, shScale / Math.max(currentAspect, 0.3), 1);
      shadowMesh.material.opacity = 0.18 + 0.65 * animPop;
    }
  } else {
    stickerGroup.visible = false;
  }

  drawOverlay();
  renderer.render(scene, camera);
}

requestAnimationFrame(animate);

// WebSocket live feed + telemetry
const frameImg = new Image();
frameImg.onload = () => {
  const cw = videoCanvas.width;
  const ch = videoCanvas.height;
  vCtx.clearRect(0, 0, cw, ch);
  const scale = Math.min(cw / frameImg.width, ch / frameImg.height);
  const rw = frameImg.width * scale;
  const rh = frameImg.height * scale;
  const ox = (cw - rw) * 0.5;
  const oy = (ch - rh) * 0.5;
  videoRect = { ox, oy, rw, rh };
  vCtx.drawImage(frameImg, ox, oy, rw, rh);
};

function updateTelemetryHUD(data) {
  latestTelemetry = data;

  const cam = data.camera || {};
  camStatusPill.textContent = cam.mode === "demo" ? "Demo" : cam.mode === "uploaded" ? "Photo" : "Live Cam";
  camStatusPill.className = cam.mode === "demo" ? "pill pill-demo" : "pill pill-live";

  const hand = data.hand || {};
  gestureName.textContent = GESTURE_LABELS[hand.gesture] || hand.gesture || "None";
  zoomValue.textContent = `${(hand.zoom || 1.0).toFixed(2)}x`;

  if (hand.popped && hand.auto_spin) {
    popBadge.textContent = "360 Spin";
    popBadge.className = "pill pill-popped";
  } else if (hand.popped) {
    popBadge.textContent = "Popped 3D";
    popBadge.className = "pill pill-popped";
  } else if (anchor && anchor.locked) {
    popBadge.textContent = "Ready (Show Palm)";
    popBadge.className = "pill pill-live";
  } else {
    popBadge.textContent = "No Sticker";
    popBadge.className = "pill";
  }

  if (data.sticker_cleared) {
    clearThreeSticker("Cancelled (Fist)");
    showToast("Sticker cancelled! Click Auto-Capture for a new sticker.");
  }

  const anchor = data.anchor || {};
  if (!anchor.locked) {
    anchorChip.textContent = "No sticker locked — click Auto-Capture";
  } else if (anchor.tracking_ok) {
    anchorChip.textContent = "Sticker locked & tracking";
  } else {
    anchorChip.textContent = "Sticker anchored (hand occlusion hold)";
  }
}

function connectWebSocket() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws`);
  ws.onopen = () => {
    wsChip.textContent = "Live Stream Connected";
    if (webcamSelect.options.length <= 1 && webcamSelect.value.startsWith("0|auto")) {
      scanCameras();
    }
  };
  ws.onmessage = (ev) => {
    const data = JSON.parse(ev.data);
    if (data.frame_b64) {
      frameImg.src = `data:image/jpeg;base64,${data.frame_b64}`;
    }
    updateTelemetryHUD(data);
  };
  ws.onclose = () => {
    wsChip.textContent = "Reconnecting...";
    setTimeout(connectWebSocket, 1000);
  };
}
connectWebSocket();

// Tabs
document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
    document.querySelectorAll(".tab-body").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
  });
});

async function scanCameras() {
  webcamSelect.innerHTML = `<option value="0|auto">Scanning cameras...</option>`;
  try {
    const res = await fetch("/api/camera/scan");
    const data = await res.json();
    webcamSelect.innerHTML = "";
    if (!data.cameras || data.cameras.length === 0) {
      webcamSelect.innerHTML = `<option value="1|msmf">Camera #1 [MSMF]</option><option value="0|msmf">Camera #0 [MSMF]</option><option value="0|dshow">Camera #0 [DSHOW]</option>`;
      showToast("No active camera detected yet. Turn on GlideX SharedCam on phone & laptop, then click Scan.", true);
      return;
    }
    for (const cam of data.cameras) {
      const opt = document.createElement("option");
      const backend = cam.backend || "auto";
      opt.value = `${cam.index}|${backend}`;
      opt.textContent = cam.label;
      webcamSelect.appendChild(opt);
    }
    showToast(`Found ${data.cameras.length} camera feed(s). Select one and click Connect Mobile Webcam.`);
  } catch (err) {
    showToast("Failed to scan cameras.", true);
  }
}

document.getElementById("scanCamBtn").addEventListener("click", scanCameras);
scanCameras();

async function connectCamera(body) {
  const res = await fetch("/api/camera/connect", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await res.json();
  if (!res.ok) {
    showToast(data.detail || "Camera connection failed.", true);
    return;
  }
  showToast(data.message || "Camera connected.");
}

document.getElementById("connectWebcamBtn").addEventListener("click", () => {
  const [idxStr, backend] = (webcamSelect.value || "0|auto").split("|");
  connectCamera({ mode: "webcam", index: parseInt(idxStr, 10), backend: backend || "auto" });
});

document.getElementById("connectIpBtn").addEventListener("click", () => {
  connectCamera({ mode: "ip_url", url: ipUrlInput.value });
});

document.getElementById("demoBtn").addEventListener("click", () => {
  connectCamera({ mode: "demo" });
});

mirrorToggle.addEventListener("change", async () => {
  await fetch(`/api/camera/mirror?mirror=${mirrorToggle.checked}`, { method: "POST" });
});

document.getElementById("uploadInput").addEventListener("change", async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  const form = new FormData();
  form.append("file", file);
  showToast("Segmenting sticker & building 3D mesh...");
  const res = await fetch("/api/sticker/upload", { method: "POST", body: form });
  const data = await res.json();
  if (!res.ok) {
    showToast(data.detail || "Upload failed.", true);
    return;
  }
  buildThreeSticker(data.mesh);
  showToast("3D sticker created! Signal Open Palm or click Pop to view in 3D.");
});

async function captureSticker(roi = null) {
  showToast("Generating 3D puffy sticker...");
  const res = await fetch("/api/sticker/capture", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ roi }),
  });
  const data = await res.json();
  if (!res.ok) {
    showToast(data.detail || "Capture failed.", true);
    return;
  }
  buildThreeSticker(data.mesh);
  showToast("Sticker locked! Show Open Palm to pop it out into 3D.");
}

document.getElementById("autoCaptureBtn").addEventListener("click", () => captureSticker(null));

document.getElementById("clearStickerBtn").addEventListener("click", async () => {
  await fetch("/api/sticker/clear", { method: "POST" });
  clearThreeSticker("No mesh");
  showToast("Cleared active 3D sticker.");
});

selectBoxModeBtn.addEventListener("click", () => {
  boxSelectMode = !boxSelectMode;
  selectBoxModeBtn.classList.toggle("active-mode", boxSelectMode);
  overlayCanvas.classList.toggle("selecting", boxSelectMode);
  selectBoxModeBtn.textContent = boxSelectMode ? "Drawing Box (Click & Drag)" : "Draw Box on Sticker";
});

// Pointer interaction: Draw Sticker Box OR Orbit 3D Sticker manually
overlayCanvas.addEventListener("pointerdown", (e) => {
  const rect = overlayCanvas.getBoundingClientRect();
  const x = e.clientX - rect.left;
  const y = e.clientY - rect.top;
  if (boxSelectMode) {
    dragBox = { x0: x, y0: y, x1: x, y1: y };
  } else {
    manualOrbit.dragging = true;
    manualOrbit.lastX = x;
    manualOrbit.lastY = y;
  }
});

overlayCanvas.addEventListener("pointermove", (e) => {
  const rect = overlayCanvas.getBoundingClientRect();
  const x = e.clientX - rect.left;
  const y = e.clientY - rect.top;
  if (boxSelectMode && dragBox) {
    dragBox.x1 = x;
    dragBox.y1 = y;
  } else if (manualOrbit.dragging) {
    const dx = x - manualOrbit.lastX;
    const dy = y - manualOrbit.lastY;
    manualOrbit.lastX = x;
    manualOrbit.lastY = y;
    manualOrbit.ry = Math.max(-2.2, Math.min(2.2, manualOrbit.ry + dx * 0.01));
    manualOrbit.rx = Math.max(-1.4, Math.min(1.4, manualOrbit.rx + dy * 0.01));
  }
});

overlayCanvas.addEventListener("pointerup", () => {
  if (boxSelectMode && dragBox) {
    const x0 = Math.min(dragBox.x0, dragBox.x1);
    const y0 = Math.min(dragBox.y0, dragBox.y1);
    const x1 = Math.max(dragBox.x0, dragBox.x1);
    const y1 = Math.max(dragBox.y0, dragBox.y1);
    dragBox = null;
    if (x1 - x0 > 18 && y1 - y0 > 18) {
      const [nx0, ny0] = screenToNorm(x0, y0);
      const [nx1, ny1] = screenToNorm(x1, y1);
      boxSelectMode = false;
      selectBoxModeBtn.classList.remove("active-mode");
      overlayCanvas.classList.remove("selecting");
      selectBoxModeBtn.textContent = "Draw Box on Sticker";
      captureSticker([nx0, ny0, Math.max(0.05, nx1 - nx0), Math.max(0.05, ny1 - ny0)]);
    }
  }
  manualOrbit.dragging = false;
});

document.querySelectorAll("[data-override]").forEach((btn) => {
  btn.addEventListener("click", async () => {
    const action = btn.dataset.override;
    if (action === "reset") {
      manualOrbit.rx = 0;
      manualOrbit.ry = 0;
    }
    await fetch("/api/gesture/override", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action }),
    });
  });
});
