// Replace the image and geometry together only if the request is still current.
const element = id => document.getElementById(id);
let displayedFrame;

export function clearScene() {
  displayedFrame = undefined;
  element("views").hidden = true;
}

export function redrawLayers() {
  if (displayedFrame) drawTopView(displayedFrame);
}

function playbackTime(us) {
  const ms = Math.round(us / 1000);
  const minutes = String(Math.floor(ms / 60000)).padStart(2, "0");
  const seconds = String(Math.floor(ms / 1000) % 60).padStart(2, "0");
  return minutes + ":" + seconds + "." + String(ms % 1000).padStart(3, "0");
}

export async function renderScene(frame, info, isCurrent) {
  const camera = new Image();
  camera.id = "camera";
  camera.alt = "Front camera image";
  camera.src = "data:" + frame.image_mime + ";base64," + frame.image;
  await camera.decode();
  if (!isCurrent()) return;
  element("camera").replaceWith(camera);
  element("processing").textContent = "Processing " + frame.processing_ms.toFixed(1) + " ms · " +
    (frame.cell_size === null ? "No model output" : frame.occupied.length + " occupied cells");
  element("ground-truth-count").textContent = frame.ground_truth_boxes === null
    ? "(unavailable)" : "(" + frame.ground_truth_boxes.length + ")";
  element("prediction-count").textContent = "(" + frame.boxes.length + ")";
  element("timestamps").textContent = "Capture times (µs): " +
    Object.entries(frame.timestamps).map(([name, time]) => name + " " + time).join(" · ");
  if (!info.live) {
    element("position").textContent = (frame.index + 1) + " / " + info.count;
    element("time").textContent = playbackTime(frame.elapsed_us) + " / " + playbackTime(info.duration_us);
  }
  element("occupancy").disabled = frame.cell_size === null;
  element("availability").textContent = frame.cell_size === null ? "(unavailable)" : "";
  displayedFrame = frame;
  drawTopView(frame);
  element("views").hidden = false;
}

function drawTopView(frame) {
  const canvas = element("points"), ctx = canvas.getContext("2d"), range = frame.range || 60;
  const scale = canvas.width / (2 * range);
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.strokeStyle = "#324555";
  ctx.beginPath(); ctx.moveTo(300, 0); ctx.lineTo(300, 600); ctx.moveTo(0, 300); ctx.lineTo(600, 300); ctx.stroke();
  function drawLayer(name, points, size) {
    const toggle = element(name);
    if (toggle.disabled || !toggle.checked) return;
    ctx.fillStyle = getComputedStyle(toggle).color;
    for (const [x, y] of points) ctx.fillRect(300 - y * scale - size / 2, 300 - x * scale - size / 2, size, size);
  }
  ctx.globalAlpha = .55;
  drawLayer("occupancy", frame.occupied, Math.max(1, frame.cell_size * scale));
  ctx.globalAlpha = 1;
  drawLayer("lidar", frame.lidar, 2);
  drawLayer("radar", frame.radar, 5);
  function drawBoxes(id, boxes) {
    const toggle = element(id);
    if (!toggle.checked || !boxes?.length) return;
    ctx.strokeStyle = getComputedStyle(toggle).color;
    ctx.beginPath();
    for (const box of boxes) {
      for (const [[x, y], [u, v]] of box) {
        ctx.moveTo(300 - y * scale, 300 - x * scale);
        ctx.lineTo(300 - v * scale, 300 - u * scale);
      }
    }
    ctx.stroke();
  }
  drawBoxes("ground-truth", frame.ground_truth_boxes);
  drawBoxes("predictions", frame.boxes);
  ctx.fillStyle = "#ffb667"; ctx.beginPath(); ctx.arc(300, 300, 4, 0, 2 * Math.PI); ctx.fill();
}
