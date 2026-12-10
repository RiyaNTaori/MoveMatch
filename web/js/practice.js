import { FilesetResolver, PoseLandmarker } from "../vendor/tasks-vision/vision_bundle.mjs";
import { Scorer, mirrorPose, poseFromFlat, poseFromMediaPipe } from "./scoring.js";

const $ = (id) => document.getElementById(id);
const teacherVideo = $("teacher");
const webcam = $("webcam");
const teacherCanvas = $("teacher-canvas");
const studentCanvas = $("student-canvas");

const COLORS = { good: "#22c55e", close: "#facc15", wrong: "#ef4444", unknown: "rgba(226, 232, 240, 0.75)" };
const TEACHER_COLOR = "rgba(164, 139, 255, 0.95)";

// Skeleton lines coloured by the body part they belong to; others are drawn in a neutral colour.
const PART_LINES = {
  left_upper_arm: [[11, 13]], left_forearm: [[13, 15]],
  right_upper_arm: [[12, 14]], right_forearm: [[14, 16]],
  left_thigh: [[23, 25]], left_shin: [[25, 27]],
  right_thigh: [[24, 26]], right_shin: [[26, 28]],
  torso: [[11, 12], [11, 23], [12, 24], [23, 24]],
};
const EXTRA_LINES = [[15, 17], [15, 19], [17, 19], [16, 18], [16, 20], [18, 20], [27, 29], [29, 31], [27, 31],
  [28, 30], [30, 32], [28, 32]];
// Landmarks that must be visible for a fair comparison: shoulders, hips, knees, ankles.
const FULL_BODY = [11, 12, 23, 24, 25, 26, 27, 28];

const state = {
  clip: null,
  teacher: null,      // pose data
  scorer: null,
  landmarker: null,
  running: false,     // countdown finished and teacher video started
  countdown: null,
  lastWebcamTime: -1,
  session: { sum: 0, count: 0 },
  fps: { frames: 0, since: performance.now(), value: 0 },
  lastStudentPose: null,
  lastResult: null,
};

function setStatus(text) { $("status").textContent = text; }

function showOverlay({ big = "", msg = "", button = null }) {
  $("overlay").hidden = false;
  $("overlay-big").textContent = big;
  $("overlay-msg").textContent = msg;
  const btn = $("overlay-button");
  btn.hidden = !button;
  if (button) { btn.textContent = button.label; btn.onclick = button.onClick; }
}
function hideOverlay() { $("overlay").hidden = true; }

function formatTime(s) {
  return `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
}

// ---------- Setup ----------

async function loadClip() {
  const id = new URLSearchParams(location.search).get("id");
  const library = await (await fetch("data/library.json")).json();
  const clip = library.clips.find((c) => c.id === id) ?? library.clips[0];
  if (!clip) throw new Error("the library is empty");
  state.clip = clip;
  document.title = `${clip.genre} ${clip.level} · MoveMatch`;
  $("clip-title").textContent = `${clip.genre} · ${clip.level} · ${clip.choreo}`;

  state.teacher = await (await fetch(clip.poses)).json();
  state.scorer = new Scorer(library.scoring, library.body_parts);
  state.scorer.setTeacher(state.teacher);

  teacherVideo.src = clip.video;
  await new Promise((resolve, reject) => {
    teacherVideo.onloadedmetadata = resolve;
    teacherVideo.onerror = () => reject(new Error("could not load the teacher video"));
  });
  $("teacher-media").style.aspectRatio = `${teacherVideo.videoWidth} / ${teacherVideo.videoHeight}`;
}

async function startCamera() {
  if (!navigator.mediaDevices?.getUserMedia) {
    throw new Error("this browser can't access a webcam here (open the site via http://localhost)");
  }
  const stream = await navigator.mediaDevices.getUserMedia({
    video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" }, audio: false,
  });
  webcam.srcObject = stream;
  await webcam.play();
  $("student-media").style.aspectRatio = `${webcam.videoWidth} / ${webcam.videoHeight}`;
}

async function loadModel() {
  const vision = await FilesetResolver.forVisionTasks("vendor/tasks-vision/wasm");
  const options = (delegate) => ({
    baseOptions: { modelAssetPath: "models/pose_landmarker_full.task", delegate },
    runningMode: "VIDEO",
    numPoses: 1,
    minPoseDetectionConfidence: 0.5,
    minPosePresenceConfidence: 0.5,
    minTrackingConfidence: 0.5,
  });
  try {
    state.landmarker = await PoseLandmarker.createFromOptions(vision, options("GPU"));
    state.delegate = "GPU";
  } catch (err) {
    console.warn("GPU delegate unavailable, using CPU", err);
    state.landmarker = await PoseLandmarker.createFromOptions(vision, options("CPU"));
    state.delegate = "CPU";
  }
}

// ---------- Session control ----------

function resetSession() {
  state.scorer.reset();
  state.session = { sum: 0, count: 0 };
  updateScore(null);
}

function startCountdown() {
  clearInterval(state.countdown);
  state.running = false;
  teacherVideo.pause();
  let n = 3;
  showOverlay({ big: n, msg: "Get ready: stand back so your whole body is in view" });
  state.countdown = setInterval(() => {
    n -= 1;
    if (n > 0) {
      $("overlay-big").textContent = n;
    } else {
      clearInterval(state.countdown);
      hideOverlay();
      state.running = true;
      teacherVideo.play();
      updateButtons();
    }
  }, 1000);
  updateButtons();
}

function start() {
  resetSession();
  teacherVideo.currentTime = 0;
  startCountdown();
}

function togglePause() {
  if (!state.running) return;
  if (teacherVideo.paused) {
    teacherVideo.play();
  } else {
    teacherVideo.pause();
  }
  updateButtons();
}

function updateButtons() {
  const ready = !!state.landmarker;
  $("start").disabled = !ready || state.running;
  $("pause").disabled = !state.running;
  $("pause").textContent = teacherVideo.paused && state.running ? "Resume" : "Pause";
  $("restart").disabled = !state.running && teacherVideo.currentTime === 0;
}

teacherVideo.addEventListener("ended", () => {
  state.running = false;
  updateButtons();
  const shown = sessionAverage();
  const avg = shown === null ? null : Math.round(shown * 100);
  showOverlay({
    big: avg === null ? "–" : `${avg}%`,
    msg: avg === null ? "We couldn't see you during the routine. Check the webcam and try again."
      : "Average pose match for this routine.",
    button: { label: "Try again", onClick: start },
  });
});

// ---------- Drawing ----------

function fitCanvas(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const w = Math.round(canvas.clientWidth * dpr);
  const h = Math.round(canvas.clientHeight * dpr);
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, w, h);
  return ctx;
}

function drawSkeleton(ctx, pose, { flipX = false, levels = null, color = null }) {
  if (!pose) return;
  const w = ctx.canvas.width, h = ctx.canvas.height;
  const scale = Math.max(2, w / 300);
  const px = (p) => [(flipX ? 1 - p.x : p.x) * w, p.y * h];
  const visible = (i) => pose[i].v >= 0.5;

  const line = (a, b, stroke) => {
    if (!visible(a) || !visible(b)) return;
    const [x1, y1] = px(pose[a]);
    const [x2, y2] = px(pose[b]);
    ctx.strokeStyle = stroke;
    ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
  };

  ctx.lineCap = "round";
  ctx.lineWidth = scale;
  for (const [a, b] of EXTRA_LINES) line(a, b, color ?? COLORS.unknown);
  ctx.lineWidth = scale * 1.8;
  for (const [part, lines] of Object.entries(PART_LINES)) {
    const stroke = color ?? COLORS[levels?.[part] ?? "unknown"];
    for (const [a, b] of lines) line(a, b, stroke);
  }
  ctx.fillStyle = "white";
  for (let i = 11; i < 33; i++) {
    if (!visible(i)) continue;
    const [x, y] = px(pose[i]);
    ctx.beginPath(); ctx.arc(x, y, scale * 1.4, 0, 2 * Math.PI); ctx.fill();
  }
  // Head marker at the nose.
  if (visible(0)) {
    const [x, y] = px(pose[0]);
    ctx.strokeStyle = color ?? COLORS.unknown;
    ctx.lineWidth = scale;
    ctx.beginPath(); ctx.arc(x, y, scale * 4, 0, 2 * Math.PI); ctx.stroke();
  }
}

function teacherPoseAt(timeMs) {
  const t = state.teacher;
  const idx = Math.min(t.frames.length - 1, Math.max(0, Math.round((timeMs / 1000) * t.fps)));
  return poseFromFlat(t.frames[idx]);
}

// ---------- Score display ----------

function scoreColor(shown) {
  const s = state.scorer.config;
  if (shown >= s.display_good) return COLORS.good;
  if (shown >= s.display_close) return COLORS.close;
  return COLORS.wrong;
}

/** Session average as shown to the student (average raw score, rescaled like the live score). */
function sessionAverage() {
  return state.session.count ? state.scorer.display(state.session.sum / state.session.count) : null;
}

function updateScore(result) {
  const shown = result?.display;
  if (shown === null || shown === undefined) {
    $("score").textContent = "–";
    $("score").style.color = "";
    $("score-bar").style.width = "0";
  } else {
    const pct = Math.round(shown * 100);
    $("score").textContent = `${pct}%`;
    $("score").style.color = scoreColor(shown);
    $("score-bar").style.width = `${pct}%`;
    $("score-bar").style.background = scoreColor(shown);
  }
  const avg = sessionAverage();
  $("score-average").textContent = `Average: ${avg === null ? "–" : `${Math.round(avg * 100)}%`}`;
  $("lag").textContent = result?.lagMs != null && result.score !== null
    ? (result.lagMs > 80 ? `${(result.lagMs / 1000).toFixed(1)}s behind` : "on time") : "";
}

// ---------- Main loop ----------

function frame() {
  const now = performance.now();

  // 1. Detect the student's pose on each new webcam frame.
  if (state.landmarker && webcam.readyState >= 2 && webcam.currentTime !== state.lastWebcamTime) {
    state.lastWebcamTime = webcam.currentTime;
    const result = state.landmarker.detectForVideo(webcam, now);
    state.lastStudentPose = result.landmarks?.[0] ? poseFromMediaPipe(result.landmarks[0]) : null;
    state.fps.frames += 1;

    // 2. Compare with the teacher while the routine is playing.
    const mirror = $("mirror").checked;
    // Mirroring the student's pose = comparing as if the student were seen in a mirror.
    const comparePose = state.lastStudentPose && mirror ? mirrorPose(state.lastStudentPose) : state.lastStudentPose;
    state.comparePose = comparePose;
    if (state.running && !teacherVideo.paused && comparePose) {
      const r = state.scorer.compare(comparePose, webcam.videoWidth, webcam.videoHeight,
        teacherVideo.currentTime * 1000, teacherVideo.playbackRate, now);
      state.lastResult = r;
      if (r.score !== null) { state.session.sum += r.score; state.session.count += 1; }
    } else {
      state.lastResult = null;
    }
    updateScore(state.lastResult ?? (state.running ? { display: state.scorer.display(state.scorer.smoothed) } : null));
    updateBanner();
  }

  // 3. Draw. The webcam is displayed mirrored. A mirrored pose already has flipped x, so it is
  //    drawn as-is; an unmirrored pose is flipped at draw time to line up with the video.
  const sctx = fitCanvas(studentCanvas);
  drawSkeleton(sctx, state.comparePose, { flipX: !$("mirror").checked, levels: state.lastResult?.levels });

  const tctx = fitCanvas(teacherCanvas);
  if ($("teacher-skeleton").checked && state.teacher) {
    drawSkeleton(tctx, teacherPoseAt(teacherVideo.currentTime * 1000), { color: TEACHER_COLOR });
  }
  $("teacher-time").textContent = `${formatTime(teacherVideo.currentTime)} / ${formatTime(teacherVideo.duration || 0)}`;

  if (now - state.fps.since > 1000) {
    state.fps.value = (state.fps.frames * 1000) / (now - state.fps.since);
    state.fps = { frames: 0, since: now, value: state.fps.value };
    setStatus(`Pose tracking ${state.fps.value.toFixed(0)} FPS (${state.delegate})`);
  }
  requestAnimationFrame(frame);
}

function updateBanner() {
  const banner = $("banner");
  const pose = state.lastStudentPose;
  let text = "";
  if (!pose) text = "Can't see you. Step into view";
  else if (FULL_BODY.some((i) => pose[i].v < 0.5)) text = "Step back so your whole body is visible";
  banner.textContent = text;
  banner.hidden = !text;
}

// ---------- Wire up ----------

$("start").onclick = start;
$("restart").onclick = start;
$("pause").onclick = togglePause;
$("speed").onchange = () => { teacherVideo.playbackRate = Number($("speed").value); };
$("mirror").onchange = () => {
  $("you-hint").textContent = $("mirror").checked ? "mirrored, like a mirror" : "same side as the teacher";
  state.scorer?.reset();
};
document.addEventListener("keydown", (e) => {
  if (e.code === "Space" && e.target === document.body) { e.preventDefault(); state.running ? togglePause() : start(); }
});

async function main() {
  try {
    setStatus("Loading routine…");
    await loadClip();
    showOverlay({ msg: "Allow webcam access when your browser asks." });
    setStatus("Starting webcam…");
    await startCamera();
    showOverlay({ msg: "Loading the pose model…" });
    setStatus("Loading pose model…");
    await loadModel();
    setStatus(`Pose model ready (${state.delegate})`);
    showOverlay({
      msg: "Stand 2–3 m from the camera so your whole body is visible, then press Start.",
      button: { label: "Start", onClick: start },
    });
    updateButtons();
    requestAnimationFrame(frame);
  } catch (err) {
    console.error(err);
    const msg = err.name === "NotAllowedError"
      ? "Webcam access was blocked. Allow the camera for this site in your browser settings, then reload."
      : `Something went wrong: ${err.message}`;
    showOverlay({ big: "!", msg });
    setStatus("Error");
  }
}

main();
