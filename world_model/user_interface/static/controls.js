import {clearScene, redrawLayers, renderScene} from "./scene_renderer.js";

const element = id => document.getElementById(id);
let info, current = 0, playing = false, request = 0, timer, pendingDeletion, watchingServer;

function sourceURL(path, selection, extra = {}) {
  const query = new URLSearchParams(extra);
  if (selection.source) query.set("source", selection.source);
  if (selection.recording) query.set("recording", selection.recording);
  if (selection.source === "nuscenes" && selection.scene) query.set("scene", selection.scene);
  return query.size ? path + "?" + query : path;
}

async function getJSON(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) throw new Error((await response.json()).error || "Request failed");
  return response.json();
}

function stop() { playing = false; clearTimeout(timer); element("play").textContent = "Play"; }

element("layers").onchange = redrawLayers;

async function show(index) {
  current = Math.max(0, Math.min(info.count - 1, index));
  const id = ++request;
  element("frame").value = current;
  try {
    const frame = await getJSON(sourceURL("/api/frame", info, {index: current}));
    if (id !== request) return;
    await renderScene(frame, info, () => id === request);
    if (id !== request) return;
    element("error").textContent = "";
    if (playing && current < info.count - 1) timer = setTimeout(() => show(current + 1), 1000 / info.fps);
    else if (playing) stop();
  } catch (error) { if (id === request) { stop(); element("error").textContent = error.message; } }
}
element("previous").onclick = () => { stop(); show(current - 1); };
element("next").onclick = () => { stop(); show(current + 1); };
element("play").onclick = () => {
  if (playing) { stop(); return; }
  playing = true; element("play").textContent = "Pause";
  show(current === info.count - 1 ? 0 : current);
};
element("frame").oninput = event => { stop(); show(Number(event.target.value)); };

async function pollLatest(session, sequence = 0) {
  if (session !== request) return;
  try {
    const frame = await getJSON(sourceURL("/api/latest", info, {since: sequence}));
    if (session !== request) return;
    if (frame.image) await renderScene(frame, info, () => session === request);
    if (session !== request) return;
    sequence = frame.sequence;
    showRecordingState(frame.recording_active);
    element("error").textContent = frame.error || "";
    const status = frame.error ? "Stream failed" : frame.ended ? "Stream ended" :
      sequence ? "Monitoring" : "Waiting for a complete frame";
    element("scene").textContent = status + (sequence ?
      " · Update " + sequence + " · Result age at server " + frame.age.toFixed(1) + " s" : "");
    if (frame.ended) return;
  } catch (error) {
    if (session !== request) return;
    element("scene").textContent = "Disconnected · Retrying";
    element("error").textContent = error.message;
  }
  setTimeout(() => pollLatest(session, sequence), 1000 / info.fps);
}

function updateRecordingPicker(data) {
  const picker = element("recording");
  picker.replaceChildren();
  for (const name of data.recordings) picker.add(new Option(name, name));
  picker.value = data.recording ?? "";
  picker.disabled = !picker.options.length;
  element("download-recording").href = sourceURL("/recording.zip", data);
}
function showRecordingState(active) {
  element("start-recording").disabled = active;
  element("stop-recording").disabled = !active;
  element("recording-status").textContent = active ? "Recording…" : "";
}
async function changeRecording(start) {
  ++request;
  for (const id of ["source", "start-recording", "stop-recording"]) element(id).disabled = true;
  try {
    const result = await getJSON("/api/live-recording", {method: start ? "POST" : "DELETE"});
    info.recording_active = result.recording_active;
    showSource(info);
    element("notice").textContent = start ? "" : "Saved " + result.saved_recording + ". Open Saved recordings to replay.";
  } catch (error) {
    showSource(info);
    element("notice").textContent = error.message;
  } finally {
    element("source").disabled = false;
  }
}
element("start-recording").onclick = () => changeRecording(true);
element("stop-recording").onclick = () => changeRecording(false);

function showSource(data) {
  stop();
  const session = ++request;
  info = data;
  watchServer(data.reload_id);
  const source = element("source");
  source.value = data.source;
  const replay = data.source === "replay";
  element("recording-picker").hidden = !replay;
  element("live-recording-controls").hidden = !data.recording_controls;
  showRecordingState(data.recording_active);
  if (replay) updateRecordingPicker(data);
  element("scene-picker").hidden = data.source !== "nuscenes";
  if (data.scenes) {
    const picker = element("nuscenes-scene");
    picker.replaceChildren(...data.scenes.map(name => new Option(name, name)));
    picker.value = data.scene;
  }
  element("download-recording").hidden = !data.download_recording;
  element("delete-recording").hidden = !data.delete_recording;
  element("error").textContent = "";
  element("processing").textContent = "";
  element("timestamps").textContent = "";
  clearScene();
  element("controls").hidden = data.live || !data.count;
  if (data.live) {
    element("title").textContent = "Live sensors";
    element("scene").textContent = "Connecting to sensors…";
    pollLatest(session);
  } else {
    element("title").textContent = "Scene playback";
    element("scene").textContent = data.count ? data.scene : "No completed recordings";
    if (data.count) {
      element("frame").max = data.count - 1;
      show(data.start);
    }
  }
}

async function activateSource(data) {
  if (info?.live && info.source !== data.source) {
    await getJSON(sourceURL("/api/live", info), {method: "DELETE"});
  }
  if (data.live) {
    await getJSON(sourceURL("/api/live", data), {method: "POST"});
  }
  showSource(data);
}
async function changeSource(selection) {
  const controls = ["source", "recording", "nuscenes-scene", "refresh-recordings", "delete-recording"];
  controls.forEach(id => element(id).disabled = true);
  try {
    const next = await getJSON(sourceURL("/api/viewer", selection));
    await activateSource(next);
    history.replaceState(null, "", sourceURL(location.pathname, info));
  } catch (error) {
    if (info) {
      element("source").value = info.source;
      element("recording").value = info.recording ?? "";
      element("nuscenes-scene").value = info.scene;
    }
    element("error").textContent = error.message;
  } finally {
    controls.forEach(id => element(id).disabled = false);
    element("recording").disabled = !element("recording").options.length;
  }
}

function renderModelStatus(status) {
  const select = element("model");
  if (!select.options.length) {
    select.replaceChildren(...Object.entries(status.options).map(([id, label]) => new Option(label, id)));
    if (!Object.hasOwn(status.options, status.active)) {
      const initialModel = new Option("Server-configured model", status.active);
      initialModel.disabled = true;
      select.add(initialModel);
    }
  }
  select.value = status.loading ?? status.active;
  select.dataset.active = status.active;
  select.disabled = Boolean(status.loading);
  element("model-controls").hidden = false;
  element("model-status").textContent = status.loading
    ? "Loading " + status.options[status.loading] + "…"
    : status.error ?? "";
}
async function waitForModel(status, refresh = false) {
  const wasLoading = Boolean(status.loading);
  renderModelStatus(status);
  while (status.loading) {
    await new Promise(resolve => setTimeout(resolve, 350));
    status = await getJSON("/api/model");
    renderModelStatus(status);
  }
  if ((refresh || wasLoading) && !status.error && info && !info.live && info.count) {
    clearTimeout(timer);
    await show(current);
  }
}
element("model").onchange = async event => {
  const select = event.target;
  const previous = select.dataset.active;
  select.disabled = true;
  try {
    const name = select.value;
    const status = await getJSON("/api/model?name=" + encodeURIComponent(name), {method: "POST"});
    await waitForModel(status, true);
  } catch (error) {
    select.value = previous;
    element("model-status").textContent = error.message;
  } finally {
    select.disabled = false;
  }
};
async function startModelControls() {
  try {
    await waitForModel(await getJSON("/api/model"));
  } catch (error) {
    element("model-status").textContent = error.message;
  }
}

element("source").onchange = event => changeSource({source: event.target.value});
element("nuscenes-scene").onchange = event => changeSource({source: "nuscenes", scene: event.target.value});
element("recording").onchange = event => changeSource({source: "replay", recording: event.target.value});
element("refresh-recordings").onclick = () => changeSource({source: "replay", recording: info.recording});
element("delete-recording").onclick = () => {
  pendingDeletion = info.recording;
  const dialog = element("confirm-delete");
  element("delete-message").textContent = "Permanently delete " + pendingDeletion + " and its sensor files?";
  dialog.returnValue = "cancel";
  dialog.showModal();
};
element("confirm-delete").onclose = async event => {
  const name = pendingDeletion;
  pendingDeletion = undefined;
  if (event.target.returnValue !== "delete" || !name) return;
  element("delete-recording").disabled = true;
  try {
    await getJSON(sourceURL("/api/recording", {recording: name}), {
      method: "DELETE", headers: {"X-Confirm-Delete": name}
    });
    element("notice").textContent = "Deleted " + name + ".";
    await changeSource({source: "replay"});
  } catch (error) {
    element("error").textContent = error.message;
  } finally {
    element("delete-recording").disabled = false;
  }
};

function watchServer(reloadId) {
  if (!reloadId || watchingServer) return;
  watchingServer = true;
  async function check() {
    try {
      if ((await getJSON("/api/reload")).id !== reloadId) {
        location.reload();
        return;
      }
    } catch {
      // The development server may be restarting.
    }
    setTimeout(check, 1000);
  }
  setTimeout(check, 1000);
}

async function startViewer() {
  const selection = Object.fromEntries(new URLSearchParams(location.search));
  let data;
  try {
    data = await getJSON(sourceURL("/api/viewer", selection));
  } catch (error) {
    if (!selection.recording) throw error;
    data = await getJSON("/api/viewer?source=replay");
    history.replaceState(null, "", sourceURL(location.pathname, data));
  }
  await activateSource(data);
}
startViewer().catch(error => { element("error").textContent = error.message; });
startModelControls();
