# Image Lab — frontend prototype

React (Vite) prototype of the Interactive Web-Based Image Processing Platform.

## Run

```bash
npm install
npm run dev
```

Then open http://localhost:5173 in the browser.

To use the app from a phone on the same Wi-Fi, open the **Network** URL that
Vite prints (for example `http://192.168.1.20:5173`). Vite listens on all
interfaces (`host: true`); start the backend with `python run.py` so it does
too. If the phone cannot connect, allow ports 5173 and 8000 for private
networks in Windows Firewall.

## Structure

| File | Role |
|------|------|
| `src/App.jsx` | UI: upload, tools, original/processed view, history. An Edit / Compare / Camera switch sits above the samples: Compare shows the base image plus up to five tools (A–E), each applied to that image on its own |
| `src/imageOps.js` | Operations for instant previews: crop (4), resize (5), grayscale (6), brightness (8), contrast stretching, Gaussian blur (10), median (33); histogram statistics (12–14). Same results as the backend |
| `src/api.js` | API layer. Talks to the FastAPI backend; simulates it in the browser if the backend is not running |
| `src/recipe.js` | Creates and validates portable JSON experiment recipes: ordered operations and settings, never the image |
| `src/SiftScaleSpacePanel.jsx` | On-demand educational first-octave Gaussian/DoG sheet; separate from the SIFT detector result and History |
| `src/App.jsx` (backend-only tools) | Salt & pepper (18), quantization (22), Rayleigh (24), uniform (25), exponential (26), gamma / speckle (20)–(21) and Poisson (19) noise; a Denoise category for salt & pepper, Poisson, quantization and uniform; sharpen (unsharp mask); arithmetic (27), geometric (28) and harmonic (29) mean filters; min (31), max (32), midpoint (34), alpha-trimmed mean (35) and adaptive median (5.4.3) filters; band-reject (40), band-pass (41), Wiener (44) and a 1-D Kalman smoother; an Advanced tools category with line detection (six classic methods chosen from a menu: G&W masks, SHT with a Hough-space view, PHT, LSD, EDLines, Hessian ridges; no ML) and edge detection with five methods chosen from buttons (Sobel, Prewitt, Roberts, LoG, Canny), lane detection (the five steps of Bayındır 2025, §2.6.1, chosen with Show: HSV yellow/white threshold, Gaussian + Canny, trapezoid ROI, probabilistic Hough, slope filter with one least-squares line per lane), Harris–Stephens corner detection and keypoint detection with five methods chosen from buttons (KAZE, AKAZE, ORB — Oriented FAST and Rotated BRIEF, SIFT — Scale-Invariant Feature Transform, SURF; circles show scale, orientation and octave). ORB exposes its pyramid and FAST/score controls; SIFT exposes contrast, edge, sigma and its own three-layer octave default. Line, edge, corner and keypoint detection update the image only when Apply is pressed; Apply again replaces that step. Preview and apply always run on the FastAPI backend — these tools are disabled ("needs backend") when the backend is not connected. Hovering the processed image reads the pixel coordinate and its value. |
| `src/persist.js` | Keeps the latest uploaded file in IndexedDB, so a session can be restored after a backend restart |
| `src/styles.css` | Styles (light/dark theme) |

## Experiment recipes

History's **Export recipe** downloads the applied steps and their settings as JSON;
the image itself is not included. **Import recipe…** validates the file and runs its
steps through the existing `/process` endpoint before replacing History, so a rejected
recipe leaves the current History unchanged. Steps that refer to another uploaded
image are rejected on both export and import because that image is not portable.

## SIFT scale-space preview

With **Advanced tools → Keypoint detection → SIFT** open, **Show scales** requests an
educational first-octave Gaussian/DoG sheet based on IPOL-SIFT Sections 2 and 3.1.
It is explicitly not OpenCV SIFT's internal pyramid. The preview runs only on demand,
does not add a History step, and does not change the detector result.

## Colour

Basic tools has **Color spaces**: one channel of HSV or YCbCr as a gray image, in false
colour (H, Cb, Cr) or as its Fourier spectrum, with the conversion formula. Most intensity
tools, filters, noise, denoisers and frequency filters have an **Apply to** switch: RGB
(each channel), Y (YCbCr luma) or V (HSV value). On Y or V the tool changes the brightness
and keeps the colour; the formula panel shows how the colour is put back, the history marks
the step "on Y" / "on V", and the preview of such a step always comes from the backend.
The Camera tab offers both as well.

## Frequency

The Frequency category has the Fourier spectrum, low-pass, high-pass, high-boost and
high-frequency emphasis (G&W 4.9, which add the high frequencies back so the tones stay),
band-reject, band-pass, notch, Wiener and Kalman. The low-pass, high-pass, high-boost,
high-frequency emphasis and notch tools can show the filtered spectrum or the transfer
function H(u,v), and the notch can reject or pass. Noise also has periodic noise (a sine
interference pattern); the notch filter removes it with the same default settings. The
spectrum, low-pass, high-pass, high-boost, high-frequency emphasis, notch and periodic
noise tools are in the Edit view only, not in the camera.

## Histograms

Basic tools has **Histogram equalization** and **Histogram matching** (to a Gaussian with
μ and σ, or to a reference image: the original before the steps, or a built-in sample). While one of them is open, or right
after one was applied, the histogram of the original appears under the original and the
histogram of the result under the result: luma, R/G/B lines for colour images, the
cumulative histogram dashed and, for matching, the wanted histogram dashed in orange. Both
tools have the Apply to switch, so equalizing Y or V keeps the colours. Ask AI can suggest
both; a matching suggestion names its reference ("Lenna", "Original image"), and Open tool
uploads it.

## Ask AI

The Ask AI button opens the same chat panel in all three views (`src/Assistant.jsx`), each
with its own conversation:
- **Edit**: attaches the current result or the original; Open tool opens a suggestion in the
  tools panel.
- **Camera**: attaches the live frame at the moment of the question (as shown, after the
  chain, or the raw camera picture); it suggests only the Camera tab's tools, and Try on
  camera opens one on the live picture. Nothing is sent while you do not ask.
- **Compare**: attaches the base image and every card, which the backend computes and
  measures one by one, so the answer can compare them; Add as a card puts a suggestion into
  the next free card.

A file from the computer can be attached in every view.

## Session

The tab keeps its session in sessionStorage: the image, the applied steps and redo list, the
open tool with its unapplied values, the Ask AI panel and the conversation of each view (`src/Assistant.jsx`).
When the browser reloads the tab (Edge and Chrome put background tabs to sleep and reload
them on return), all of it comes back. If the backend restarted meanwhile and lost the image,
it is uploaded again: a built-in sample from its file, an uploaded file from IndexedDB
(`src/persist.js`, the latest image only), and the matching references with it.

## Camera

The Camera tab (Edit / Compare / Camera) processes a live camera picture. Choose the camera
in the Device menu (the browser lists the cameras by name once camera permission is given)
and press Start camera. One window shows the processed picture, with the frame rate (the
processed frames shown per second) in its top-left corner. `src/Camera.jsx`.

Only tools that keep up with a live picture are offered: Basic tools (grayscale,
brightness, contrast, Gaussian blur, sharpen), Noise (all seven models; random noise draws
a new pattern on every frame), Filters (mean, geometric, harmonic, median, min, max,
midpoint, window up to 7 x 7), Frequency (band-reject, band-pass, Wiener and Kalman),
Denoise (all eight noise-removal tools, with windows up to 7 x 7) and Advanced tools
(line, lane, edge, corner and keypoint detection with all their methods and views, including the Hough
space). The open tool runs live; Add to chain
keeps it while another tool is tried, and the chain runs on every frame in order. A
detection tool replaces detection steps at the end of the chain, so it never runs on another
detector's drawing.

With no tool in the chain, the camera picture is drawn directly at the camera's own frame
rate, without the backend; the frame rate then reads "· camera". With a tool, frames go to
the backend's `/process-frame` with `fast=true` at up to 640 px on the longest side. Two
frames are on their way at once, so the backend computes one while the browser encodes the
next and draws the previous; each new camera picture is sent once, a result older than the
one on screen is dropped, and no frame waits in a queue, so a slow filter lowers the frame
rate instead of building up a delay. With `fast` the window filters use OpenCV versions of
the same formulas (`backend/app/imaging/ops/fast.py`), and on a machine with a GPU and
PyTorch the FFT filters run on the GPU (`backend/app/imaging/ops/gpu.py`). The
camera needs the backend, and a secure page: `http://localhost` works, a LAN address such
as `http://192.168.1.20:5173` is blocked by the browser unless it is served over https.

## Backend

Start the backend first (see `../backend/README.md`). The status badge in
the top right shows "Backend connected" when the frontend reaches it.
If the backend is not running, the app still works: requests are simulated
in the browser and the badge says so.

The backend address defaults to port 8000 on the host the page was opened
with (`http://localhost:8000`, or `http://192.168.1.20:8000` from a phone).
To force a fixed address, copy `.env.example` to `.env.local` and set
`VITE_API_URL`.
