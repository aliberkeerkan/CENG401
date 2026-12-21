# Image Lab — backend

FastAPI service that stores uploaded images and applies image processing
operations with NumPy and Pillow. Formulas follow Section 5 of the project plan.

## Setup (once)

```bash
cd backend
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

For the Ask AI assistant (optional), copy `.env.example` to `.env` and put
your own free Gemini API key in it (Google AI Studio, API keys; no billing).
`.env` is ignored by git: never commit a key. Without a key the assistant
still works, answering from the image measurements only.

## Run

```bash
.venv\Scripts\activate
python run.py
```

`run.py` is the same as `uvicorn app.main:app --reload --host 0.0.0.0 --port 8000`.
`--host 0.0.0.0` lets phones and other PCs on the same network reach the API.

- API: http://localhost:8000 (on another device: `http://<this-pc-ip>:8000`)
- Interactive docs: http://localhost:8000/docs

## Test

```bash
pytest
```

## Endpoints

| Method | Path | Body | Returns |
|--------|------|------|---------|
| GET | `/health` | – | `{ status, operations }` |
| POST | `/upload` | multipart `file` (JPEG, PNG, TIFF; max 20 MB) | `{ image_id, width, height, scaled, source_format }` |
| GET | `/images/{image_id}/original` | – | `image/png` |
| POST | `/process` | `{ image_id, operations: [{ type, params }] }` | `image/png` |
| POST | `/sift/scale-space` | `{ image_id, operations, sigma: 0.5–5, layers: 1–8 }` | Educational first-octave Gaussian/DoG contact sheet as `image/png` |
| POST | `/process-frame` | multipart `file` (one camera frame, JPEG or PNG; max 8 MB) + `operations` (the same list as `/process`, as a JSON string) + optional `fast` (true: window filters use their OpenCV versions in `ops/fast.py`, same formulas, equal up to rounding) | `image/jpeg` |
| POST | `/export` | `{ image_id, operations, format: png \| jpeg \| tiff, quality }` | file download |
| POST | `/assistant/chat` | multipart `payload` (JSON: `{ messages: [{ role: user \| assistant, text }], attach: result \| original \| file \| none, image_id, operations }`) + optional `file` (when `attach` is `file`) | `{ mode: gemini \| fallback, model, reply, suggestions: [{ type, params, reason }], measurements, notice }` |

`/sift/scale-space` is a separate educational preview based on IPOL-SIFT
Sections 2 and 3.1. It is not OpenCV SIFT's internal pyramid, is not registered
in `OPERATIONS`, and does not change `keypoint_detection` or its result.

| Group | Operation types and parameters |
|-------|--------------------------------|
| Basic | `crop` {x, y, width, height}, `resize` {width, height, method}, `grayscale`, `brightness` {beta}, `contrast` {r_min, r_max: 0–255, r_min < r_max}, `sharpen` {amount, sigma} |
| Filters | `gaussian_blur` {sigma}, `median`, `arithmetic_mean`, `geometric_mean`, `harmonic_mean`, `minimum`, `maximum`, `midpoint` {size: odd, 3–15}, `alpha_trimmed_mean` (35) {size, d: even, d < size²}, `adaptive_median` (5.4.3) {s_max: odd, 3–15} |
| Frequency | `band_reject` (40) / `band_pass` (41) {c0, width: fractions of D_max, kind: ideal \| butterworth \| gaussian, n}, `wiener` (44) {noise_std}, `kalman` {q, r}: 1-D Kalman smoother on rows, then columns |
| Noise | `salt_pepper_noise` {p_pepper, p_salt, seed}, `quantization_noise` {bits: 1–8}, `rayleigh_noise` {a, b, zero_mean, seed}, `uniform_noise` {a, b, seed}, `exponential_noise` (26) {a, zero_mean, seed}, `gamma_noise` (20)-(21) {nu, seed}, `poisson_noise` (19) {kappa, seed} |
| Denoise | `denoise_salt_pepper` and `denoise_uniform` {size: odd, 3–15}; `denoise_poisson` and `denoise_quantization` {sigma} |
| Histogram | `histogram_equalization` (G&W 3.3.1, no params): s_k = (L−1)·Σ p_r(r_j), rounded half up. `histogram_matching` (G&W 3.3.2) {target: gaussian \| image, mean, std (Gaussian p_z), reference_id (an image_id from `/upload`, for image)}: r → G⁻¹(T(r)), the z whose G(z) is closest to s (smallest on a tie). A gray input is matched to the reference's luma, a colour input channel by channel. Both take `apply_to`. `ops/histogram.py` |
| Colour | `color_space` (G&W Ch. 6) {space: hsv \| ycbcr, channel: h \| s \| v (HSV) or y \| cb \| cr (YCbCr), view: channel \| false_color \| spectrum}: one channel as a gray image (H spread over 0–255, S times 255), in false colour (H at full S and V; Cb or Cr with the other two neutral), or its centred Fourier magnitude 255·log(1+\|F\|)/max. YCbCr is ITU-R BT.601 full range (JPEG); `ops/color.py` |
| Advanced | `line_detection` {method: masks \| sht \| pht \| lsd \| edlines \| hessian, show: image \| response \| hough (SHT only), plus the chosen method's parameters; all have defaults}: classic detectors, no ML. G&W line masks; standard Hough transform on Canny edges (own accumulator); OpenCV's probabilistic Hough, LSD and EDLines; Steger's Hessian ridge detector. `edge_detection` {method: sobel \| prewitt \| roberts \| log \| canny, show: edges \| response \| image, sigma, threshold, and for Canny canny_low < canny_high}: Sobel, Prewitt and Roberts threshold the gradient magnitude; LoG (Marr–Hildreth) keeps zero crossings whose slope reaches the threshold; Canny is the project Gaussian plus OpenCV Sobel, non-maximum suppression and hysteresis. `lane_detection` {show: image \| threshold \| edges \| roi \| hough, yellow, white, yellow_h_min/h_max (degrees), yellow_s_min, yellow_v_min, white_s_max, white_v_min, sigma, canny_low < canny_high, roi_top, roi_top_width, roi_bottom_width, roi_center, votes, min_length, max_gap, min_slope < max_slope; all have defaults}: road lane detection after Bayındır (2025, Comput. Appl. Eng. Educ. 34:e70121, Sec. 2.6.1), five steps: (1) HSV yellow / white threshold, the matching pixels keep their gray level; (2) the project's Gaussian + Canny; (3) a centred trapezoid ROI; (4) OpenCV's probabilistic Hough; (5) slope filter (m = dy/dx, y down: m < 0 left lane, m > 0 right lane, \|m\| outside [min_slope, max_slope] dropped) and a least-squares line x = a y + b per lane through the segment end points, drawn in red on the original from the bottom row to the ROI top. `show` picks the output of one step. Only steps 1, 3 and 5 are new code; steps 2 and 4 reuse `canny_edges` and `cv2.HoughLinesP` of line detection. `corner_detection` {show: image \| response, sigma, k, quality, nms_size: odd, max_corners}: Harris–Stephens response with relative thresholding and non-maximum suppression, computed with NumPy and SciPy. Canny comes from OpenCV. `keypoint_detection` {method: kaze \| akaze \| orb \| sift \| surf, show: image \| response (SURF only), style: rich \| points, threshold, octave_layers, diffusivity: pm_g1 \| pm_g2 \| weickert \| charbonnier (KAZE/AKAZE), scale_factor, n_levels, fast_threshold, score_type: harris \| fast (ORB), contrast_threshold, edge_threshold, sift_sigma, sift_octave_layers (SIFT; default 3), hessian_threshold, surf_layers (SURF), octaves (KAZE/AKAZE/SURF), upright (KAZE/AKAZE/SURF), max_keypoints; all have defaults}: classical keypoints drawn as circles (radius = size/2, red line = orientation, colour = octave). KAZE, AKAZE, ORB and SIFT come from OpenCV; SIFT derives its octave count from the image size, and its contrast threshold is divided by sift_octave_layers during filtering. For ORB/SIFT, max_keypoints is also OpenCV's nfeatures limit. SURF's Fast-Hessian detector and Haar orientation are written in `ops/features.py` with NumPy, because OpenCV's SURF is patented and not in the pip builds |

Limits are listed in `app/schemas.py` and on the `/docs` page.

Every step also takes `apply_to`, next to `type` and `params`: `rgb` (the
default: each of R, G, B), `y` (the YCbCr luma only) or `v` (the HSV value
only). On `y` the tool runs on Y and R, G, B all move by Y' − Y, so Cb and Cr
stay; on `v` R, G, B are scaled by V'/V, so H and S stay. Values outside
0–255 are clipped. It is accepted by the intensity tools, filters, noise,
denoisers and frequency filters (`CHANNEL_OPS` in `app/schemas.py`), and
refused (422) by geometry, grayscale, `color_space` and the detectors.

Random noise uses `seed` (default 0). `/process` re-applies the whole list
on every change, so keep the seed of a noise step fixed to keep the same
noise pattern across previews, undo/redo and `/export`; send a new seed to
draw a new pattern. With `rayleigh_noise`, `zero_mean: true` removes the
mean, so `a` then has no effect.

`/process` always applies the full operation list to the stored original,
so undo/redo only changes the list on the client.

`/assistant/chat` (the Ask AI panel of the Edit, Compare and Camera views) first measures the attached
image in `assistant/diagnostics.py`: isolated black/white pixels
(salt-and-pepper), the additive noise std (Immerkær's estimate in the flat
areas, per channel), the Laplacian variance (blur), luma percentiles
(contrast) and the most prominent Fourier peak (periodic stripes, with its
D/D_max for `band_reject`). The image (at most 768 px) and these numbers go to
Gemini, which may suggest only the tools above; every suggestion is checked
against `schemas.py` and dropped if invalid. The models in `GEMINI_MODELS`
are tried in order (rate limit, overload or timeout: the next one); when
every model was only overloaded (503), the chain is tried once more after
2 s. If none answers, or no key is set, `assistant/fallback.py` answers from
the measurements with fixed rules, marked as not AI; a tool named in the
question ("histogram matching", "eşitleme") comes first there. Histogram
matching to an image is suggested with a reference name (`original` or a
built-in sample id, `catalog.REFERENCES`) instead of an `image_id`, which
the model cannot know; the browser uploads that image when the suggestion
is opened. Nothing is stored; the browser sends the whole conversation each
time, with the tools each earlier answer suggested, so the model knows what
it proposed. The prompt treats the measurement thresholds as hints, not rules.
`view` (edit, camera, compare) sets the tools it may suggest and what the
model is told: the Camera sends the frame of the moment of the question as a
file and gets only the Camera tab's tools (windows up to 7 x 7,
`catalog.CAMERA_TOOLS`); Compare sends `attach: "compare"` with `panels`
(the base image and each card as operation lists), which the backend computes
from the stored image, measures one by one and sends to the model together,
each with its label. Without the model, Compare gets the measurements side by
side with the change against the base.

## Structure

```
app/
  main.py            endpoints, CORS
  schemas.py         request/response models (validation)
  storage.py         in-memory image store (prototype)
  imaging/
    accel.py         GPU choice for the camera path: CUDA or XPU through PyTorch, CPU otherwise
    io.py            decode uploads (incl. 16-bit TIFF), encode PNG
    ops/
      __init__.py    operation registry and pipeline
      basic.py       grayscale (6), brightness (8), contrast stretching (r_min, r_max)
      geometry.py    crop (4), resize: nearest / bilinear (5)
      filters.py     Gaussian blur (10), unsharp mask, mean filters (27)-(29), order statistics (31)-(34), alpha-trimmed mean (35), adaptive median (5.4.3), denoise helpers
      frequency.py   band-reject (40), band-pass (41), Wiener (44), Kalman smoother
      noise.py       salt-and-pepper (18), Poisson (19), gamma/speckle (20)-(21), quantization (22), Rayleigh (24), uniform (25), exponential (26)
      detection.py   line detection: G&W masks, SHT, PHT, LSD, EDLines, Hessian (Steger); edge detection (Sobel, Prewitt, Roberts, LoG, Canny); Harris corner detection; lane detection (HSV threshold, ROI, slope filter, per-lane regression)
      features.py    keypoint detection: KAZE, AKAZE, ORB and SIFT (OpenCV), SURF Fast-Hessian + orientation (own, integral image)
      sift_preview.py separate educational first-octave Gaussian/DoG contact sheet (IPOL-SIFT)
      fast.py        float32 / OpenCV versions of the window and FFT filters for the live camera
      gpu.py         the camera's FFT filters through PyTorch on a GPU (optional)
  assistant/         Ask AI: POST /assistant/chat
    api.py           the endpoint: attached image, measurements, Gemini or fallback
    diagnostics.py   noise, impulse, blur, contrast and periodic-pattern measurements
    catalog.py       the tool list for the prompt and the validation of suggestions, from schemas.py
    gemini.py        Gemini client: model chain, system prompt, JSON answer
    fallback.py      rule-based suggestions when no model answers
tests/               unit and API tests
```

## Adding an operation

1. Write the function in `app/imaging/ops/` (input and output: float array of shape (H, W, C), 0–255).
2. Add its parameter model and an `...Op` class in `app/schemas.py`, and add it to `Operation`.
3. Register it in `OPERATIONS` in `app/imaging/ops/__init__.py`. Use `geometric=True` if it changes the image size, so the alpha channel is transformed too.
4. Add a test in `tests/`.

## Configuration

- `CORS_ORIGINS`: comma-separated list of allowed frontend origins.
  Default: `http://localhost:5173,http://127.0.0.1:5173`.
  Private network origins (`192.168.x.x`, `10.x.x.x`, `172.16–31.x.x`, any
  port) are always allowed, so a new DHCP address needs no change here.
- `GEMINI_API_KEY`: the Gemini key for Ask AI (in `backend/.env`).
- `GEMINI_MODELS`: the model chain, tried in order.
  Default: `gemini-3.6-flash,gemini-3.5-flash-lite`.
- `GEMINI_TIMEOUT_S`: seconds to wait for one model. Default: 60.
- `IMAGELAB_ACCEL`: hardware for the live camera: `auto` (default), `cuda`, `xpu` or `cpu`.
  With PyTorch installed (optional, `requirements-gpu.txt`), `auto` uses an NVIDIA GPU
  (CUDA), else an Intel GPU (XPU), else the CPU; without PyTorch it is always the CPU.
  On a GPU, the camera's FFT filters (band-reject, band-pass, Wiener) run there
  (`imaging/ops/gpu.py`, same results as the CPU up to rare one-level rounding); every
  other tool and the Edit view stay on the CPU. `GET /health` shows the choice under `accel`.
  OpenCL is not used: it helped only the median and the mean, by about a millisecond,
  and some of OpenCV's OpenCL functions did not match the CPU.
