// Camera view: the live picture of a chosen camera, processed on the backend
// frame by frame and shown in one window with the frame rate in its top-left
// corner. Only tools that keep up with a live picture are offered. With no
// tool in the chain the camera picture is drawn directly, without the backend.
import React, { useEffect, useRef, useState } from "react";
import { processFrame } from "./api.js";
import AssistantPanel, { thumbnail } from "./Assistant.jsx";

// Frames go to the backend at most this many pixels on the longest side:
// the filters take time in proportion to the pixels.
const MAX_SIDE = 640;
const JPEG_QUALITY = 0.8;
// Window filters stop at 7 x 7 here; larger windows drop below a live rate.
const WINDOW_LIMIT = 7;
// Frames on their way to the backend at once. With one, the browser waits
// while the backend computes and the backend waits while the browser encodes
// and draws; with two, these overlap. A result older than the picture on
// screen is dropped, so the order never goes backwards.
const IN_FLIGHT = 2;

// The tools the camera offers, by category.
export const CAMERA_GROUPS = [
  {
    id: "basic", label: "Basic tools",
    tools: ["grayscale", "color_space", "brightness", "contrast", "histogram_equalization", "histogram_matching",
      "gaussian_blur", "sharpen"],
  },
  {
    id: "noise", label: "Noise",
    tools: ["salt_pepper_noise", "quantization_noise", "uniform_noise", "rayleigh_noise",
      "exponential_noise", "gamma_noise", "poisson_noise"],
  },
  {
    id: "filters", label: "Filters",
    tools: ["arithmetic_mean", "geometric_mean", "harmonic_mean", "median", "minimum", "maximum", "midpoint"],
  },
  {
    id: "frequency", label: "Frequency",
    tools: ["band_reject", "band_pass", "wiener", "kalman"],
  },
  {
    id: "denoise", label: "Denoise",
    tools: ["denoise_salt_pepper", "denoise_uniform", "denoise_quantization", "denoise_poisson",
      "denoise_gaussian", "denoise_rayleigh", "denoise_exponential", "denoise_gamma"],
  },
  {
    id: "advanced", label: "Advanced tools",
    tools: ["line_detection", "lane_detection", "edge_detection", "corner_detection", "keypoint_detection"],
  },
];

// Detection tools draw on their result (red lines, edges, circles).
// A detection tool therefore replaces detection steps at the end of the
// chain instead of running on their drawing.
const DETECTION = new Set(["line_detection", "lane_detection", "edge_detection", "corner_detection", "keypoint_detection"]);

function withoutTrailingDetection(chain) {
  let end = chain.length;
  while (end > 0 && DETECTION.has(chain[end - 1].type)) end -= 1;
  return chain.slice(0, end);
}

// The chain plus the tool being adjusted on top of it.
function frameOps(chain, tool, params, neutral, makeOp) {
  if (neutral) return chain;
  const base = DETECTION.has(tool) ? withoutTrailingDetection(chain) : chain;
  return [...base, makeOp(tool, params)];
}

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const newSeed = () => Math.floor(Math.random() * 2 ** 32);

function cameraErrorMessage(e) {
  if (!navigator.mediaDevices?.getUserMedia) {
    return "The camera needs a secure page: open the app at http://localhost:5173 or over https.";
  }
  switch (e?.name) {
    case "NotAllowedError": return "Camera access was blocked. Allow it for this page and try again.";
    case "NotFoundError":
    case "OverconstrainedError": return "That camera was not found. Choose another one.";
    case "NotReadableError": return "The camera is in use by another program.";
    default: return `The camera could not be started${e?.message ? `: ${e.message}` : "."}`;
  }
}

// Draws the current video frame on `canvas`, scaled to at most `maxSide`.
// Returns false until the video has a picture.
function drawVideoFrame(video, canvas, maxSide) {
  if (!video || video.readyState < 2 || !video.videoWidth) return false;
  const scale = Math.min(1, maxSide / Math.max(video.videoWidth, video.videoHeight));
  const w = Math.max(1, Math.round(video.videoWidth * scale));
  const h = Math.max(1, Math.round(video.videoHeight * scale));
  if (canvas.width !== w) canvas.width = w;
  if (canvas.height !== h) canvas.height = h;
  canvas.getContext("2d").drawImage(video, 0, 0, w, h);
  return true;
}

// Waits for a camera picture that no lane has taken yet and returns its
// time. requestVideoFrameCallback fires once per new picture; where it is
// missing, the video's current time tells pictures apart. A timeout keeps
// the loop alive if the video stalls.
function nextVideoFrame(video) {
  return new Promise((resolve) => {
    const done = () => resolve(video ? video.currentTime : 0);
    const timer = setTimeout(done, 100);
    const settle = (_, meta) => { clearTimeout(timer); resolve(meta ? meta.mediaTime : video.currentTime); };
    if (video?.requestVideoFrameCallback) video.requestVideoFrameCallback(settle);
    else requestAnimationFrame(() => { clearTimeout(timer); done(); });
  });
}

const canvasToJpeg = (canvas) => new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", JPEG_QUALITY));

// the label of a step without its TeX marks, for the text sent to Ask AI
const plain = (text) => String(text).replace(/\$([^$]+)\$/g, (_, tex) => tex.replace(/[{}\\]/g, ""));

// Random noise draws a new pattern on every frame, like a real sensor.
const freshSeeds = (ops) => ops.map((op) => (
  op.params && "seed" in op.params ? { ...op, params: { ...op.params, seed: newSeed() } } : op
));

export default function CameraPanel({
  tools, defaultParams, opParams, makeOp, isNeutral, opLabel, ToolControls, Formula, TexBits, icons, backend,
  toolsOpen, setToolsOpen, aiOpen = false, onCloseAi, suggestionParams,
}) {
  const [devices, setDevices] = useState([]);
  const [deviceId, setDeviceId] = useState("");
  const [running, setRunning] = useState(false);
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState("");
  const [fps, setFps] = useState(null);
  // what the window shows: the camera picture as it is, or processed frames
  const [direct, setDirect] = useState(true);
  const [frameSize, setFrameSize] = useState(null);
  // the applied chain, plus the tool being adjusted on top of it
  const [chain, setChain] = useState([]);
  // tools menu like the Edit view: the categories first, then one category's tools
  const [group, setGroup] = useState(null);
  // direction of the last move in the menu, for the slide animation
  const [navDir, setNavDir] = useState("");
  const [tool, setTool] = useState(null);
  const [params, setParams] = useState({});

  const panelRef = useRef(null);
  const videoRef = useRef(null);
  const viewRef = useRef(null);
  const grabRef = useRef(null);
  const streamRef = useRef(null);
  // the loop reads the newest chain and sliders from here instead of restarting
  const live = useRef({});
  const size = frameSize || { width: 1, height: 1 };
  live.current = { chain, tool, params, neutral: !tool || isNeutral(tool, params, size) };

  // camera list; names appear once the page has camera permission
  async function refreshDevices() {
    if (!navigator.mediaDevices?.enumerateDevices) return;
    const cams = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput");
    setDevices(cams);
    setDeviceId((id) => (id && cams.some((c) => c.deviceId === id) ? id : cams[0]?.deviceId || ""));
  }

  useEffect(() => {
    refreshDevices();
    const md = navigator.mediaDevices;
    md?.addEventListener?.("devicechange", refreshDevices);
    return () => {
      md?.removeEventListener?.("devicechange", refreshDevices);
      streamRef.current?.getTracks().forEach((t) => t.stop());
    };
  }, []);

  // Like the Edit tools panel: scrolling down over the panel moves the page
  // first, until the panel is fully on screen, then the panel's content.
  // Scrolling up empties the panel first, then the page follows.
  useEffect(() => {
    const panel = panelRef.current;
    if (!panel) return undefined;
    function onWheel(e) {
      if (e.deltaY <= 0 || getComputedStyle(panel).position !== "sticky") return;
      const stickyTop = parseFloat(getComputedStyle(panel).top) || 0;
      const pageEnd = document.documentElement.scrollHeight - window.innerHeight;
      if (panel.getBoundingClientRect().top <= stickyTop + 1 || window.scrollY >= pageEnd - 1) return;
      e.preventDefault();
      const unit = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? window.innerHeight : 1;
      window.scrollBy(0, e.deltaY * unit);
    }
    panel.addEventListener("wheel", onWheel, { passive: false });
    return () => panel.removeEventListener("wheel", onWheel);
  }, []);

  function stop() {
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    setRunning(false);
    setFps(null);
  }

  async function start(id = deviceId) {
    setError("");
    if (backend !== "server") {
      setError("The camera needs the backend. Start it and reload the page.");
      return;
    }
    stop();
    setStarting(true);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { ...(id ? { deviceId: { exact: id } } : {}), width: { ideal: 640 }, height: { ideal: 480 } },
        audio: false,
      });
      streamRef.current = stream;
      const video = videoRef.current;
      video.srcObject = stream;
      await video.play();
      // with permission granted the cameras now have names
      await refreshDevices();
      const used = stream.getVideoTracks()[0]?.getSettings().deviceId;
      if (used) setDeviceId(used);
      setRunning(true);
    } catch (e) {
      stop();
      setError(cameraErrorMessage(e));
    } finally {
      setStarting(false);
    }
  }

  // The loop. With no tool in the chain, each new camera picture is drawn
  // straight into the window. Otherwise IN_FLIGHT lanes each grab a new
  // picture, send it with the chain and draw the result if nothing newer is
  // on screen yet. Frames are never queued, so the picture stays current
  // even when a filter is slow; the frame rate drops instead.
  useEffect(() => {
    if (!running) return undefined;
    let alive = true;
    let grabbed = 0;  // number of the last picture taken from the camera
    let onScreen = 0; // number of the picture in the window
    let taken = -1;   // time of the last camera picture a lane took
    const shown = []; // display times of the last second, for the frame rate
    let lastFpsUpdate = 0;
    let failing = false;
    let wasDirect = null;

    // a camera picture that no lane has taken yet
    async function freshPicture() {
      for (;;) {
        const t = await nextVideoFrame(videoRef.current);
        if (!alive) return false;
        if (t !== taken) { taken = t; return true; }
      }
    }

    function counted(isDirect) {
      const view = viewRef.current;
      const now = performance.now();
      shown.push(now);
      while (shown.length && now - shown[0] > 1000) shown.shift();
      if (isDirect !== wasDirect) {
        // the rate of one kind of frames only
        wasDirect = isDirect;
        shown.splice(0, shown.length - 1);
        setDirect(isDirect);
      }
      if (now - lastFpsUpdate > 250) {
        lastFpsUpdate = now;
        setFps(shown.length > 1 ? (shown.length - 1) * 1000 / (now - shown[0]) : null);
        if (view) {
          setFrameSize((f) => (f && f.width === view.width && f.height === view.height ? f : { width: view.width, height: view.height }));
        }
      }
    }

    async function lane(index) {
      const grab = document.createElement("canvas");
      while (alive) {
        if (document.hidden) { await sleep(300); continue; }
        const s = live.current;
        const ops = frameOps(s.chain, s.tool, s.params, s.neutral, makeOp);
        if (!ops.length) {
          // nothing to compute: one lane copies the camera picture to the window
          if (index > 0) { await sleep(50); continue; }
          if (!(await freshPicture())) break;
          if (!frameOps(live.current.chain, live.current.tool, live.current.params, live.current.neutral, makeOp).length
            && viewRef.current && drawVideoFrame(videoRef.current, viewRef.current, MAX_SIDE)) {
            onScreen = ++grabbed;
            counted(true);
            if (failing) { failing = false; setError(""); }
          }
          continue;
        }
        try {
          if (!(await freshPicture())) break;
          if (!drawVideoFrame(videoRef.current, grab, MAX_SIDE)) { await sleep(30); continue; }
          const n = ++grabbed;
          const out = await processFrame(await canvasToJpeg(grab), freshSeeds(ops), { fast: true });
          // stopped, or a newer picture is already shown: drop this one
          if (!alive || n < onScreen) { out.close(); continue; }
          onScreen = n;
          const view = viewRef.current;
          if (view) {
            if (view.width !== out.width) view.width = out.width;
            if (view.height !== out.height) view.height = out.height;
            view.getContext("2d").drawImage(out, 0, 0);
          }
          out.close();
          counted(false);
          if (failing) { failing = false; setError(""); }
        } catch (e) {
          if (!alive) break;
          failing = true;
          setError(e.message);
          await sleep(800);  // do not hammer the backend with a request that keeps failing
        }
      }
    }

    for (let i = 0; i < IN_FLIGHT; i++) lane(i);
    return () => { alive = false; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [running]);

  function openGroup(id) {
    setNavDir("forward");
    setGroup(id);
    setTool(null);
  }

  // back to the categories; the open tool closes, the chain stays
  function backToGroups() {
    setNavDir("back");
    setGroup(null);
    setTool(null);
  }

  function chooseTool(t) {
    setTool(t);
    setParams(defaultParams(t, null));
  }

  function addToChain() {
    if (live.current.neutral) return;
    setChain((c) => frameOps(c, tool, params, false, makeOp));
    setParams(defaultParams(tool, null));
  }

  // Ask AI: the frame of the moment of the question, as the window shows it
  // (after the chain) or as the camera gives it
  async function frameForAi(kind) {
    if (!running) throw new Error("Start the camera first, then ask about the live picture.");
    let canvas = viewRef.current;
    if (kind === "raw") {
      canvas = document.createElement("canvas");
      if (!drawVideoFrame(videoRef.current, canvas, MAX_SIDE)) throw new Error("The camera has no picture yet.");
    }
    if (!canvas || canvas.width < 2) throw new Error("The camera has no picture yet.");
    const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.9));
    const s = live.current;
    const steps = frameOps(s.chain, s.tool, s.params, s.neutral, makeOp);
    const imageLabel = kind === "raw" || !steps.length
      ? "Live camera frame, raw (no tools applied)"
      : `Live camera frame, processed with: ${steps.map((op) => plain(opLabel(op))).join(" → ")}`.slice(0, 300);
    return { attach: "file", file: new File([blob], "camera-frame.jpg", { type: "image/jpeg" }), imageLabel, thumb: thumbnail(canvas) };
  }

  const askSources = [
    { kind: "live", label: "Live frame", thumb: () => thumbnail(viewRef.current), build: () => frameForAi("live") },
    {
      kind: "raw", label: "Raw camera (no tools)",
      thumb: () => {
        const c = document.createElement("canvas");
        return drawVideoFrame(videoRef.current, c, 160) ? thumbnail(c) : null;
      },
      build: () => frameForAi("raw"),
    },
  ];

  // "Try on camera" on an AI suggestion: the tool opens in the tools panel
  // with the suggested values and runs on the live picture at once
  async function openSuggestion(s) {
    const grp = CAMERA_GROUPS.find((x) => x.tools.includes(s.type));
    if (!grp || !tools[s.type]) return "This tool is not in the Camera tab.";
    const p = await suggestionParams(s, null);
    if (typeof p.size === "number") p.size = Math.min(p.size, WINDOW_LIMIT);
    setToolsOpen(true);
    if (group !== grp.id) setNavDir("forward");
    setGroup(grp.id);
    setTool(s.type);
    setParams(p);
    return running ? undefined : "Opened in the tools panel. Start the camera to see it live.";
  }

  const g = CAMERA_GROUPS.find((x) => x.id === group);
  const t = tool ? tools[tool] : null;
  const limits = { size: WINDOW_LIMIT };

  return (
    <div className={"camera-page work" + (toolsOpen ? "" : " tools-closed") + (aiOpen ? " ai-open" : "")}>
      <aside ref={panelRef} className={"tools panel camera-tools" + (toolsOpen ? "" : " closed")} aria-label="Camera and tools">
        {/* the same sliding drawer as the Edit view, open or closed in both */}
        <div className="tools-head">
          <button type="button" className="icon-btn" onClick={() => setToolsOpen((o) => !o)}
            aria-expanded={toolsOpen} aria-controls="camera-tools-body"
            aria-label={toolsOpen ? "Hide tools" : "Show tools"} title={toolsOpen ? "Hide tools" : "Show tools"}>
            {icons.menu}
          </button>
          <h3 className="tools-title">{g ? g.label : "Tools"}</h3>
          {g && (
            <button type="button" className="icon-btn back" onClick={backToGroups}
              aria-label="Back to categories" title="Back to categories">
              {icons.back}
            </button>
          )}
        </div>
        <span className="tools-rail" aria-hidden="true">Tools</span>

        <div className="tools-body" id="camera-tools-body" inert={toolsOpen ? undefined : ""}>
          {/* the camera first, then the tools menu, in the same panel */}
          <div className="camera-device">
            <h3>Camera</h3>
            <label className="select">
              <span>Device</span>
              <select value={deviceId} disabled={starting || !devices.length}
                onChange={(e) => { setDeviceId(e.target.value); if (running) start(e.target.value); }}>
                {/* the browser lists the cameras only after camera permission */}
                {!devices.length && <option value="">Default camera</option>}
                {devices.map((d, i) => <option key={d.deviceId || i} value={d.deviceId}>{d.label || `Camera ${i + 1}`}</option>)}
              </select>
            </label>
            <div className="row">
              {running
                ? <button onClick={stop}>Stop camera</button>
                : <button className="primary" onClick={() => start()} disabled={starting || backend !== "server"}>
                    {starting ? "Starting…" : "Start camera"}
                  </button>}
            </div>
            {backend !== "server" && <p className="hint">The camera needs the backend.</p>}
            {error && <p className="error" role="alert">{error}</p>}
          </div>

          <div key={g ? g.id : "root"} className={"tools-view " + navDir}>
            {!g ? (
              <div className="category-list">
                {CAMERA_GROUPS.map((c) => (
                  <button key={c.id} type="button" className="category" onClick={() => openGroup(c.id)}>
                    <span className="category-icon">{icons[c.id]}</span>
                    <span className="category-label">{c.label}</span>
                    <span className="category-chevron">{icons.chevron}</span>
                  </button>
                ))}
              </div>
            ) : (
              <>
                <div className="tool-list" role="tablist" aria-label={g.label}>
                  {g.tools.map((k) => (
                    <button key={k} role="tab" aria-selected={tool === k}
                      className={"tool" + (tool === k ? " on" : "")} onClick={() => chooseTool(k)}>{tools[k].label}</button>
                  ))}
                </div>

                {t ? (
                  <>
                    <div className="formula">
                      {/* the frame size: the SHT vote threshold is a fraction of it */}
                      <Formula tool={tool} params={params} img={frameSize} />
                      {t.eq && <span className="eqno">({t.eq})</span>}
                    </div>
                    <p className="hint"><TexBits text={t.describe} /></p>
                    <ToolControls tool={tool} params={params} setParams={setParams} img={null} limits={limits} camera />
                    <p className="hint">The camera shows this tool live. Add it to keep it while you try another one.</p>
                    <div className="row">
                      <button className="primary" onClick={addToChain} disabled={live.current.neutral}>Add to chain</button>
                      <button onClick={() => setTool(null)}>Close tool</button>
                    </div>
                  </>
                ) : (
                  <p className="hint">Choose a tool to see its effect on the camera picture.</p>
                )}
              </>
            )}
          </div>


          <h3 className="gap">Chain</h3>
          {chain.length === 0 ? (
            <p className="hint">No steps yet. Added tools run on every frame, in this order.</p>
          ) : (
            <ol className="history camera-chain">
              {chain.map((op, i) => (
                <li key={i}>
                  <span><TexBits text={opLabel(op)} /></span>
                  <button type="button" className="icon-btn" aria-label={`Remove step ${i + 1}`} title="Remove"
                    onClick={() => setChain((c) => c.filter((_, j) => j !== i))}>×</button>
                </li>
              ))}
            </ol>
          )}
          <div className="row">
            <button onClick={() => setChain([])} disabled={!chain.length}>Clear chain</button>
          </div>
        </div>
      </aside>

      <section className="camera-stage">
        <figure className="frame camera-frame">
          <div className="camera-view">
            {/* the wrapper hugs the picture, so the frame rate sits on its corner */}
            <div className="camera-picture" hidden={!running}>
              <canvas ref={viewRef} aria-label="Processed camera picture" />
              <span className="fps" aria-live="off"
                title={direct ? "No tool in the chain: the camera picture, not sent to the backend" : "Processed frames shown per second"}>
                {fps === null ? "– FPS" : `${fps.toFixed(1)} FPS`}{direct && <span className="fps-note"> · camera</span>}
              </span>
            </div>
            {!running && (
              <div className="camera-empty">
                <p>Choose a camera and press Start camera.</p>
                <p className="hint">Frames are processed at up to {MAX_SIDE} px on the backend; the frame rate is the number of processed frames shown per second. With no tool chosen, the camera picture is shown as it is, without the backend.</p>
              </div>
            )}
          </div>
        </figure>
      </section>

      <AssistantPanel
        open={aiOpen}
        onClose={onCloseAi}
        view="camera"
        chatKey="camera"
        sources={askSources}
        thumbKey={running}
        tools={tools}
        onOpenTool={openSuggestion}
        backend={backend}
      />

      {/* the camera feed; drawn from here onto a canvas, never shown itself */}
      <video ref={videoRef} muted playsInline aria-hidden="true"
        style={{ position: "fixed", width: 1, height: 1, opacity: 0, pointerEvents: "none" }} />
    </div>
  );
}
