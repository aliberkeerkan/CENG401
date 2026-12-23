// API layer between the UI and the FastAPI backend.
//
// Backend contract (see backend/app/main.py, docs at <API_URL>/docs):
//   GET  /health                          -> { status, operations }
//   POST /upload   multipart "file"       -> { image_id, width, height, scaled, source_format }
//   GET  /images/{id}/original            -> image/png
//   POST /process  { image_id, operations }-> image/png
//   POST /process-frame  multipart "file" (JPEG) + "operations" (JSON) -> image/jpeg
//                         one camera frame, nothing stored (live camera)
//   POST /export   { image_id, operations, format, quality } -> file
//
// On start (and when the status pill is clicked) the client checks /health. If the backend is not running, it
// falls back to simulating the same requests in the browser, so the UI
// can still be developed without the server.

import { applyPipeline } from "./imageOps.js";

// VITE_API_URL wins when set. Otherwise the backend is assumed on the same
// host the page was opened with (localhost or a LAN IP such as
// 192.168.1.20), so a phone on the same network reaches it too.
function resolveApiUrl() {
  const fromEnv = import.meta.env.VITE_API_URL;
  if (fromEnv) return fromEnv.replace(/\/$/, "");
  if (typeof window !== "undefined" && window.location?.hostname) {
    return `http://${window.location.hostname}:8000`;
  }
  return "http://localhost:8000";
}

export const API_URL = resolveApiUrl();
const MAX_SIDE = 1600;

let mode = "checking"; // "checking" | "server" | "mock"
let listeners = [];
let statusListeners = [];
let counter = 0;
const mockStore = new Map();

export function onRequest(fn) {
  listeners.push(fn);
  return () => { listeners = listeners.filter((l) => l !== fn); };
}

export function onStatus(fn) {
  statusListeners.push(fn);
  fn(mode);
  return () => { statusListeners = statusListeners.filter((l) => l !== fn); };
}

function setMode(m) {
  mode = m;
  statusListeners.forEach((l) => l(m));
}

function log(entry) {
  const e = { id: ++counter, time: new Date().toLocaleTimeString(), simulated: mode !== "server", ...entry };
  listeners.forEach((l) => l(e));
}

// The operation names the running backend reports on /health, or null when
// there is no backend. A backend that was started before the code was updated
// lists fewer operations than the UI offers.
let backendOps = null;
export const getBackendOperations = () => backendOps;

export async function checkBackend() {
  try {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), 4000);
    const r = await fetch(`${API_URL}/health`, { signal: ctrl.signal });
    clearTimeout(timer);
    const info = r.ok ? await r.json().catch(() => null) : null;
    backendOps = Array.isArray(info?.operations) ? info.operations : null;
    setMode(r.ok ? "server" : "mock");
  } catch {
    backendOps = null;
    setMode("mock");
  }
  return mode;
}

// ---------- helpers ----------

function imageDataFromBitmap(bitmap) {
  const c = document.createElement("canvas");
  c.width = bitmap.width;
  c.height = bitmap.height;
  const g = c.getContext("2d");
  g.drawImage(bitmap, 0, 0);
  return g.getImageData(0, 0, c.width, c.height);
}

async function blobToImageData(blob) {
  const bitmap = await createImageBitmap(blob, { colorSpaceConversion: "none", premultiplyAlpha: "none" });
  return imageDataFromBitmap(bitmap);
}

function imageDataToBlob(image) {
  const c = document.createElement("canvas");
  c.width = image.width;
  c.height = image.height;
  c.getContext("2d").putImageData(image, 0, 0);
  return new Promise((resolve) => c.toBlob(resolve, "image/png"));
}

async function errorMessage(r) {
  try {
    const body = await r.json();
    if (typeof body.detail === "string") return body.detail;
    // Pydantic prefixes its messages with "Value error, " — drop the prefix
    if (Array.isArray(body.detail)) {
      return body.detail.map((d) => d.msg.replace(/^Value error,\s*/i, "")).join("; ");
    }
  } catch { /* not JSON */ }
  return `Request failed with status ${r.status}.`;
}

function unreachable() {
  setMode("mock");
  return new Error("The backend stopped responding. Start it again, then reload the image.");
}

// ---------- server mode ----------

async function serverUpload(file, name) {
  const t0 = performance.now();
  const form = new FormData();
  form.append("file", file, name);
  let r;
  try {
    r = await fetch(`${API_URL}/upload`, { method: "POST", body: form });
  } catch {
    throw unreachable();
  }
  if (!r.ok) {
    const msg = await errorMessage(r);
    log({ method: "POST", path: "/upload", status: r.status, body: `multipart: ${name}`, result: msg, ms: Math.round(performance.now() - t0) });
    throw new Error(msg);
  }
  const info = await r.json();
  log({
    method: "POST", path: "/upload", status: r.status,
    body: `multipart: ${name} (${(file.size / 1024).toFixed(0)} KB)`,
    result: JSON.stringify(info),
    ms: Math.round(performance.now() - t0),
  });

  const t1 = performance.now();
  const png = await fetch(`${API_URL}/images/${info.image_id}/original`);
  const image = await blobToImageData(await png.blob());
  log({
    method: "GET", path: `/images/${info.image_id}/original`, status: png.status,
    body: "", result: `image/png ${image.width}×${image.height}`,
    ms: Math.round(performance.now() - t1),
  });
  return { imageId: info.image_id, image, scaled: info.scaled };
}

async function serverProcess(imageId, operations) {
  const t0 = performance.now();
  const payload = { image_id: imageId, operations };
  let r;
  try {
    r = await fetch(`${API_URL}/process`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  } catch {
    throw unreachable();
  }
  if (!r.ok) {
    const msg = await errorMessage(r);
    log({ method: "POST", path: "/process", status: r.status, body: JSON.stringify(payload), result: msg, ms: Math.round(performance.now() - t0) });
    throw new Error(msg);
  }
  const image = await blobToImageData(await r.blob());
  log({
    method: "POST", path: "/process", status: r.status,
    body: JSON.stringify(payload), result: `image/png ${image.width}×${image.height}`,
    ms: Math.round(performance.now() - t0),
  });
  return image;
}

/**
 * Process one camera frame on the backend (live camera). `frame` is a JPEG
 * blob. Nothing is stored and, unlike the other calls, nothing is added to
 * the request log: this runs many times a second.
 * Returns an ImageBitmap, which the camera draws as it is: turning it into
 * ImageData first would cost a copy of every pixel per frame. The caller
 * closes it.
 */
export async function processFrame(frame, operations, { fast = false } = {}) {
  const form = new FormData();
  form.append("file", frame, "frame.jpg");
  form.append("operations", JSON.stringify(operations));
  // fast: the window filters use their OpenCV versions (same formulas)
  if (fast) form.append("fast", "true");
  let r;
  try {
    r = await fetch(`${API_URL}/process-frame`, { method: "POST", body: form });
  } catch {
    throw unreachable();
  }
  if (!r.ok) throw new Error(await errorMessage(r));
  return createImageBitmap(await r.blob(), { colorSpaceConversion: "none", premultiplyAlpha: "none" });
}

// ---------- AI assistant ----------

// Ask the "Ask AI" assistant. messages: [{ role: "user" | "assistant", text }],
// the last one the new question. attach: "result" (the image after the
// applied steps), "original", "file" (with `file`) or "none".
// Returns { mode: "gemini" | "fallback", model, reply, suggestions, measurements, notice }.
// view: "edit" | "camera" | "compare" (sets the tools it may suggest); imageLabel:
// what the attached image is; panels (attach "compare"): [{ label, operations }].
export async function askAssistant({
  messages, view = "edit", attach = "none", imageId = null, operations = [], file = null,
  imageLabel = "", panels = [], signal,
}) {
  if (mode !== "server") throw new Error("The AI assistant needs the backend. Start it and reload the page.");
  const form = new FormData();
  form.append("payload", JSON.stringify({
    messages, view, attach, image_id: imageId, operations, image_label: imageLabel, panels,
  }));
  if (attach === "file" && file) form.append("file", file, file.name || "image");
  let r;
  try {
    r = await fetch(`${API_URL}/assistant/chat`, { method: "POST", body: form, signal });
  } catch (e) {
    if (e?.name === "AbortError") throw e;
    throw unreachable();
  }
  if (!r.ok) throw new Error(await errorMessage(r));
  return r.json();
}

// ---------- mock mode (no backend running) ----------

function decodeInBrowser(file) {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      let { naturalWidth: w, naturalHeight: h } = img;
      const scale = Math.min(1, MAX_SIDE / Math.max(w, h));
      w = Math.round(w * scale); h = Math.round(h * scale);
      const c = document.createElement("canvas");
      c.width = w; c.height = h;
      const g = c.getContext("2d");
      g.drawImage(img, 0, 0, w, h);
      URL.revokeObjectURL(url);
      resolve({ data: g.getImageData(0, 0, w, h), scaled: scale < 1 });
    };
    img.onerror = () => { URL.revokeObjectURL(url); reject(new Error("decode")); };
    img.src = url;
  });
}

async function mockUpload(file, name) {
  const t0 = performance.now();
  const isTiff = /tiff?$/i.test(name) || file.type === "image/tiff";
  try {
    const { data, scaled } = await decodeInBrowser(file);
    const id = "img_" + Math.random().toString(36).slice(2, 8);
    mockStore.set(id, data);
    log({
      method: "POST", path: "/upload", status: 200,
      body: `multipart: ${name} (${(file.size / 1024).toFixed(0)} KB)`,
      result: `{ image_id: "${id}", width: ${data.width}, height: ${data.height} }`,
      ms: Math.round(performance.now() - t0),
    });
    return { imageId: id, image: data, scaled };
  } catch {
    log({ method: "POST", path: "/upload", status: 415, body: `multipart: ${name}`, result: "Unsupported image", ms: 0 });
    throw new Error(
      isTiff
        ? "This browser can't display TIFF files. Start the backend, which converts TIFF to PNG, or use a JPEG or PNG."
        : "This file couldn't be read as an image. Use a JPEG, PNG or TIFF file."
    );
  }
}

async function mockProcess(imageId, operations) {
  const t0 = performance.now();
  const out = applyPipeline(mockStore.get(imageId), operations);
  log({
    method: "POST", path: "/process", status: 200,
    body: JSON.stringify({ image_id: imageId, operations }),
    result: `image/png ${out.width}×${out.height}`,
    ms: Math.round(performance.now() - t0),
  });
  return out;
}

// ---------- public API used by the UI ----------

export function upload(file) {
  return mode === "server" ? serverUpload(file, file.name) : mockUpload(file, file.name);
}

/** Load a bundled sample from `public/` (same upload path as user files). */
export async function uploadFromUrl(url, filename) {
  let res;
  try {
    res = await fetch(url);
  } catch {
    throw new Error("Could not reach the sample image.");
  }
  if (!res.ok) throw new Error(`Sample "${filename}" is missing (${res.status}).`);
  const blob = await res.blob();
  const lower = filename.toLowerCase();
  const type = blob.type
    || (lower.endsWith(".png") ? "image/png" : lower.endsWith(".tif") || lower.endsWith(".tiff") ? "image/tiff" : "image/jpeg");
  const file = new File([blob], filename, { type });
  return upload(file);
}

export async function uploadSample(image) {
  const blob = await imageDataToBlob(image);
  const file = new File([blob], "sample.png", { type: "image/png" });
  return mode === "server" ? serverUpload(file, file.name) : mockUpload(file, file.name);
}

/** The stored original of an earlier upload, or null when the server no
    longer has it (it keeps uploads in memory until it restarts). */
export async function fetchOriginal(imageId) {
  const t0 = performance.now();
  let r;
  try {
    r = await fetch(`${API_URL}/images/${imageId}/original`);
  } catch {
    throw unreachable();
  }
  if (r.status === 404) return null;
  if (!r.ok) throw new Error(await errorMessage(r));
  const image = await blobToImageData(await r.blob());
  log({
    method: "GET", path: `/images/${imageId}/original`, status: r.status,
    body: "", result: `image/png ${image.width}×${image.height}`,
    ms: Math.round(performance.now() - t0),
  });
  return image;
}

export function processImage(imageId, operations) {
  return mode === "server" ? serverProcess(imageId, operations) : mockProcess(imageId, operations);
}

/** Optional IPOL-inspired Gaussian/DoG teaching sheet; never a pipeline step. */
export async function siftScaleSpace(imageId, operations, sigma, layers) {
  if (mode !== "server") throw new Error("The Gaussian/DoG preview needs the FastAPI backend.");
  const t0 = performance.now();
  const payload = { image_id: imageId, operations, sigma, layers };
  let r;
  try {
    r = await fetch(`${API_URL}/sift/scale-space`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  } catch {
    throw unreachable();
  }
  if (!r.ok) {
    const msg = await errorMessage(r);
    log({ method: "POST", path: "/sift/scale-space", status: r.status, body: JSON.stringify(payload), result: msg, ms: Math.round(performance.now() - t0) });
    throw new Error(msg);
  }
  const image = await blobToImageData(await r.blob());
  log({
    method: "POST", path: "/sift/scale-space", status: r.status,
    body: JSON.stringify(payload), result: `image/png ${image.width}×${image.height}`,
    ms: Math.round(performance.now() - t0),
  });
  return image;
}

// ---------- export ----------

export const EXPORT_FORMATS = {
  png: { label: "PNG", ext: "png", mime: "image/png" },
  jpeg: { label: "JPEG", ext: "jpg", mime: "image/jpeg" },
  tiff: { label: "TIFF", ext: "tif", mime: "image/tiff" },
};

async function serverExport(imageId, operations, format) {
  const t0 = performance.now();
  const payload = { image_id: imageId, operations, format, quality: 92 };
  let r;
  try {
    r = await fetch(`${API_URL}/export`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  } catch {
    throw unreachable();
  }
  if (!r.ok) {
    const msg = await errorMessage(r);
    log({ method: "POST", path: "/export", status: r.status, body: JSON.stringify(payload), result: msg, ms: Math.round(performance.now() - t0) });
    throw new Error(msg);
  }
  const blob = await r.blob();
  log({
    method: "POST", path: "/export", status: r.status,
    body: JSON.stringify(payload),
    result: `${blob.type} ${(blob.size / 1024).toFixed(0)} KB`,
    ms: Math.round(performance.now() - t0),
  });
  return blob;
}

async function mockExport(imageId, operations, format) {
  if (format === "tiff") {
    throw new Error("TIFF export needs the backend. Start it, or export as PNG or JPEG.");
  }
  const t0 = performance.now();
  const out = applyPipeline(mockStore.get(imageId), operations);
  const c = document.createElement("canvas");
  c.width = out.width;
  c.height = out.height;
  const g = c.getContext("2d");
  if (format === "jpeg") {  // JPEG has no transparency: flatten onto white
    g.fillStyle = "#ffffff";
    g.fillRect(0, 0, c.width, c.height);
    const tmp = document.createElement("canvas");
    tmp.width = out.width; tmp.height = out.height;
    tmp.getContext("2d").putImageData(out, 0, 0);
    g.drawImage(tmp, 0, 0);
  } else {
    g.putImageData(out, 0, 0);
  }
  const blob = await new Promise((res) => c.toBlob(res, EXPORT_FORMATS[format].mime, 0.92));
  log({
    method: "POST", path: "/export", status: 200,
    body: JSON.stringify({ image_id: imageId, operations, format }),
    result: `${blob.type} ${(blob.size / 1024).toFixed(0)} KB`,
    ms: Math.round(performance.now() - t0),
  });
  return blob;
}

export function exportImage(imageId, operations, format = "png") {
  return mode === "server"
    ? serverExport(imageId, operations, format)
    : mockExport(imageId, operations, format);
}

export function saveBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
