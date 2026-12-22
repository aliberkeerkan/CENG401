"""Advanced tools: classic feature detectors, no ML or deep learning.

Line detection offers six methods, chosen with `method`:

  masks    Gonzalez & Woods line-detection masks (Sec. 10.2): four 3x3
           kernels, one per direction, thresholded response.
  sht      Standard Hough transform (G&W Sec. 10.2) on Canny edges:
           rho = x cos(theta) + y sin(theta), accumulator, peaks -> lines.
  pht      Progressive probabilistic Hough (Matas et al. 2000, OpenCV
           HoughLinesP): votes from random edge points, returns segments.
  lsd      Line Segment Detector (von Gioi et al. 2010, OpenCV): gradient
           regions validated by the number of false alarms.
  edlines  EDLines (Akinlar & Topal 2011, OpenCV contrib): Edge Drawing
           chains, least-squares segments, NFA validation.
  hessian  Steger's ridge detector: Hessian of the Gaussian-smoothed image,
           line points where the derivative along the normal vanishes.

Edge detection offers five classical methods, chosen with `method`:

  sobel    3x3 gradient, the centre pixel weighted twice.
  prewitt  the same 3x3 gradient without that extra weight.
  roberts  2x2 diagonal differences, the simplest and the noisiest.
  log      Laplacian of a Gaussian; an edge is a zero crossing whose
           slope reaches the threshold (Marr-Hildreth).
  canny    the project's own Gaussian, then OpenCV's Sobel, non-maximum
           suppression and hysteresis.

show="edges" is the white edge map, show="response" is what the detector
measures (normalised), show="image" draws the edges in red on the dimmed
colour image.

Corner detection implements Harris & Stephens (1988): Sobel derivatives,
a Gaussian-windowed second-moment matrix M, the response
R = det(M) - k tr(M)^2, relative thresholding and non-maximum suppression.

Lane detection follows the case study of Bayindir (2025, Comput. Appl. Eng.
Educ. 34:e70121, Sec. 2.6.1) in five steps. Gaussian smoothing, Canny and the
probabilistic Hough transform are the project's existing ones; the new parts
are the HSV yellow/white threshold, the trapezoid region of interest, the
slope filter and the least-squares fit of one line per lane:

  1. HSV threshold  yellow (H, S, V ranges) or white (low S, high V) pixels
                    keep their gray level, everything else becomes 0
  2. Gaussian + Canny on that gray image
  3. ROI mask       a centred trapezoid over the road, edges outside dropped
  4. PHT            OpenCV HoughLinesP on the masked edges
  5. slope filter   m = dy/dx (y points down): m < 0 left lane, m > 0 right
                    lane, |m| outside [min_slope, max_slope] dropped; then
                    x = a y + b by least squares over the segment end points

Canny comes from OpenCV; the Harris response is computed here with NumPy
and SciPy. The methods work on the luma of the image; the lines/corners
are drawn over the colour image (dimmed) or over what the detector sees
(show="response"), or the Hough accumulator is shown (show="hough",
SHT only).

Inputs and outputs are float64 RGB arrays of shape (H, W, 3) in [0, 255].
"""

from functools import lru_cache

import cv2
import numpy as np
from scipy.ndimage import convolve as _convolve
from scipy.ndimage import correlate as _correlate
from scipy.ndimage import gaussian_filter as _gaussian
from scipy.ndimage import gaussian_laplace as _gaussian_laplace
from scipy.ndimage import maximum_filter as _max_filter

from .basic import L, luma
from .color import rgb_to_hsv
from .fast import gaussian_blur as fast_gaussian_blur
from .geometry import OperationError

_SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
_SOBEL_Y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)
_PREWITT_X = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float64)
_PREWITT_Y = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=np.float64)
# 2x2 diagonal differences. For an even kernel SciPy puts the origin on the
# pixel just below and to the right of the true centre.
_ROBERTS_X = np.array([[1, 0], [0, -1]], dtype=np.float64)
_ROBERTS_Y = np.array([[0, 1], [-1, 0]], dtype=np.float64)
GRADIENT_KERNELS = {
    "sobel": (_SOBEL_X, _SOBEL_Y),
    "prewitt": (_PREWITT_X, _PREWITT_Y),
    "roberts": (_ROBERTS_X, _ROBERTS_Y),
}
EDGE_METHODS = ("sobel", "prewitt", "roberts", "log", "canny")

# G&W line-detection masks. The image y axis points down, so the "+45"
# mask (rising line, /) has its 2s on the anti-diagonal.
LINE_MASKS = {
    "horizontal": np.array([[-1, -1, -1], [2, 2, 2], [-1, -1, -1]], dtype=np.float64),
    "plus45": np.array([[-1, -1, 2], [-1, 2, -1], [2, -1, -1]], dtype=np.float64),
    "vertical": np.array([[-1, 2, -1], [-1, 2, -1], [-1, 2, -1]], dtype=np.float64),
    "minus45": np.array([[2, -1, -1], [-1, 2, -1], [-1, -1, 2]], dtype=np.float64),
}
MASK_COLORS = {
    "horizontal": (255, 64, 64),
    "plus45": (80, 220, 100),
    "vertical": (70, 160, 255),
    "minus45": (255, 200, 40),
}
LINE_COLOR = (255, 40, 40)
PEAK_COLOR = (60, 230, 90)
CORNER_COLOR = (60, 230, 90)
DIM = 0.6  # the image under the drawn features is dimmed to 60%


# ---------- shared helpers ----------

def sobel_gradients(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Horizontal and vertical Sobel responses (reflection border)."""
    gx = _convolve(gray, _SOBEL_X, mode="mirror")
    gy = _convolve(gray, _SOBEL_Y, mode="mirror")
    return gx, gy


def sobel_magnitude(gray: np.ndarray) -> np.ndarray:
    """|gradient| from the two 3x3 Sobel kernels."""
    gx, gy = sobel_gradients(gray)
    return np.hypot(gx, gy)


def _to_u8(gray: np.ndarray) -> np.ndarray:
    return np.clip(np.floor(gray + 0.5), 0, L - 1).astype(np.uint8)


def _smooth(gray: np.ndarray, sigma: float) -> np.ndarray:
    # the project's Gaussian kernel (Eq. 10) and border, applied with OpenCV:
    # equal to filters.gaussian_blur up to rounding, several times faster
    # (it runs on every camera frame for the edge and Hough tools)
    return fast_gaussian_blur(gray, sigma) if sigma > 0 else gray


def gradient_magnitude(gray: np.ndarray, kx: np.ndarray, ky: np.ndarray) -> np.ndarray:
    """sqrt(gx^2 + gy^2) for one pair of derivative masks (reflection border)."""
    return np.hypot(_convolve(gray, kx, mode="mirror"), _convolve(gray, ky, mode="mirror"))


def gradient_edges(gray: np.ndarray, method: str, threshold: float, sigma: float):
    """First-derivative edges: optional Gaussian, then M = |gradient| >= T.
    Returns (edge map, magnitude). Sobel, Prewitt and Roberts differ only
    in the masks, so the same threshold means different things for each."""
    mag = gradient_magnitude(_smooth(gray, sigma), *GRADIENT_KERNELS[method])
    return mag >= threshold, mag


def log_edges(gray: np.ndarray, sigma: float, threshold: float):
    """Marr-Hildreth: r = laplacian of a Gaussian. A pixel is an edge where r
    changes sign between it and a 4-neighbour and the slope |r_a - r_b|
    reaches the threshold, so a flat zero crossing from noise is dropped.
    Returns (edge map, |r|)."""
    response = _gaussian_laplace(gray, max(sigma, 1e-3), mode="mirror")
    edges = np.zeros(gray.shape, dtype=bool)
    # no wrap-around: a sign change is checked only against the real neighbour
    pairs = ((response[:, 1:], response[:, :-1], (slice(None), slice(1, None)), (slice(None), slice(None, -1))),
             (response[1:, :], response[:-1, :], (slice(1, None), slice(None)), (slice(None, -1), slice(None))))
    for a, b, at_a, at_b in pairs:
        crosses = (a * b < 0) & (np.abs(a - b) >= threshold)
        edges[at_a] |= crosses
        edges[at_b] |= crosses
    return edges, np.abs(response)


def canny_edges(gray: np.ndarray, sigma: float, low: float, high: float) -> np.ndarray:
    """Canny edge map (G&W Sec. 10.2): Gaussian smoothing with sigma (the
    project's own kernel), then OpenCV's Canny: Sobel gradient with the
    exact magnitude sqrt(gx^2 + gy^2), non-maximum suppression and
    hysteresis thresholding with T_L = low, T_H = high."""
    return cv2.Canny(_to_u8(_smooth(gray, sigma)), low, high, L2gradient=True) > 0


def harris_response(gray: np.ndarray, sigma: float = 1.0, k: float = 0.04) -> np.ndarray:
    """Harris-Stephens corner response (Harris & Stephens, 1988).

    Sobel gradients give I_x and I_y. A Gaussian window of scale sigma
    integrates their products into M = [[A, C], [C, B]], where
    A = G_sigma * I_x^2, B = G_sigma * I_y^2 and C = G_sigma * (I_x I_y).
    The response R = det(M) - k tr(M)^2 = AB - C^2 - k(A + B)^2
    avoids an explicit eigenvalue decomposition. Borders use the project's
    reflection-without-repetition rule throughout.
    """
    gx, gy = sobel_gradients(gray)
    a = _gaussian(gx * gx, sigma, mode="mirror")
    b = _gaussian(gy * gy, sigma, mode="mirror")
    c = _gaussian(gx * gy, sigma, mode="mirror")
    return a * b - c * c - k * (a + b) ** 2


def _normalised(x: np.ndarray) -> np.ndarray:
    top = float(x.max())
    return x * ((L - 1) / top) if top > 0 else np.zeros_like(x)


def _as_rgb_u8(gray: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.repeat(_to_u8(gray)[..., None], 3, axis=2))


def _thickness(h: int, w: int) -> int:
    # about 3 px on a 1000 px image, never thinner than 2 px
    return max(2, round(max(h, w) / 350))


def _draw_segments(canvas: np.ndarray, segments: np.ndarray, color, thickness: int) -> None:
    for x1, y1, x2, y2 in np.asarray(segments, dtype=np.float64).reshape(-1, 4):
        cv2.line(canvas, (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2))),
                 color, thickness, cv2.LINE_AA)


def _segment_lengths(segments: np.ndarray) -> np.ndarray:
    s = np.asarray(segments, dtype=np.float64).reshape(-1, 4)
    return np.hypot(s[:, 2] - s[:, 0], s[:, 3] - s[:, 1])


# ---------- G&W line masks ----------

def line_mask_responses(gray: np.ndarray) -> dict[str, np.ndarray]:
    """R = sum_k w_k z_k for each of the four G&W masks (reflection border)."""
    return {name: _correlate(gray, w, mode="mirror") for name, w in LINE_MASKS.items()}


def _masks(gray, direction, polarity, threshold):
    """Line pixels and their direction. Bright lines need R >= T, dark
    lines -R >= T. With direction="all" each pixel takes the mask with
    the largest response, as G&W suggest for finding the direction."""
    sign = 1.0 if polarity == "bright" else -1.0
    responses = {k: sign * r for k, r in line_mask_responses(gray).items()}
    names = list(LINE_MASKS) if direction == "all" else [direction]
    stack = np.stack([responses[n] for n in names])
    best = stack.argmax(axis=0)
    value = stack.max(axis=0)
    return names, best, value, value >= threshold


# ---------- standard Hough transform ----------

def hough_accumulator(edges: np.ndarray):
    """A(rho, theta) of G&W's normal representation rho = x cos(theta) + y sin(theta).

    theta runs over -90 <= theta < 90 degrees in 1 degree steps, rho over
    -D..D in 1 pixel steps (D = image diagonal). Every edge pixel adds one
    vote to every (rho, theta) whose line passes through it.
    """
    h, w = edges.shape
    ys, xs = np.nonzero(edges)
    thetas = np.deg2rad(np.arange(-90, 90, 1.0))
    diag = int(np.ceil(np.hypot(h, w)))
    acc = np.zeros((2 * diag + 1, thetas.size), dtype=np.int64)
    if xs.size:
        for j, t in enumerate(thetas):
            rho = np.round(xs * np.cos(t) + ys * np.sin(t)).astype(np.int64) + diag
            acc[:, j] = np.bincount(rho, minlength=acc.shape[0])
    return acc, thetas, diag


def hough_peaks(acc, thetas, diag, min_votes: int, max_lines: int):
    """The max_lines strongest local maxima with at least min_votes votes,
    at least a few pixels and 5 degrees apart: (rho, theta, votes)."""
    min_rho_gap = max(2.0, 0.02 * diag)
    min_theta_gap = np.deg2rad(5)
    local = acc == _max_filter(acc, size=(2 * int(min_rho_gap) + 1, 5), mode="constant")
    rows, cols = np.nonzero(local & (acc >= max(1, min_votes)))
    order = np.argsort(-acc[rows, cols], kind="stable")
    chosen = []
    for i in order:
        rho, theta = float(rows[i] - diag), float(thetas[cols[i]])
        if any(abs(rho - r) < min_rho_gap and abs(theta - t) < min_theta_gap for r, t, _ in chosen):
            continue
        chosen.append((rho, theta, int(acc[rows[i], cols[i]])))
        if len(chosen) == max_lines:
            break
    return chosen


def _line_endpoints(rho: float, theta: float, h: int, w: int):
    """Two points far outside the image on the line rho = x cos + y sin."""
    x0, y0 = rho * np.cos(theta), rho * np.sin(theta)
    dx, dy = -np.sin(theta), np.cos(theta)
    far = 2.0 * np.hypot(h, w)
    return x0 - far * dx, y0 - far * dy, x0 + far * dx, y0 + far * dy


def _hough_image(acc, peaks, thetas, diag, h, w):
    """The accumulator as an H x W image: theta left to right (-90..90),
    rho top to bottom (-D..D), log(1 + A) for contrast, peaks circled."""
    img = cv2.resize(_to_u8(_normalised(np.log1p(acc.astype(np.float64)))), (w, h),
                     interpolation=cv2.INTER_AREA)
    canvas = np.ascontiguousarray(np.repeat(img[..., None], 3, axis=2))
    r = max(4, round(max(h, w) / 70))
    for rho, theta, _ in peaks:
        j = int(round(np.rad2deg(theta))) + 90
        cx = int((j + 0.5) * w / thetas.size)
        cy = int((rho + diag + 0.5) * h / acc.shape[0])
        cv2.circle(canvas, (cx, cy), r, PEAK_COLOR, max(1, r // 3), cv2.LINE_AA)
    return canvas


# ---------- Steger / Hessian ----------

@lru_cache(maxsize=64)
def _derivative_kernel(sigma: float, order: int) -> np.ndarray:
    """The 1-D Gaussian (derivative) kernel of scipy.ndimage.gaussian_filter,
    truncated at 4 sigma, flipped as scipy applies it (a convolution)."""
    r = int(4.0 * sigma + 0.5)
    x = np.arange(-r, r + 1, dtype=np.float64)
    phi = np.exp(-0.5 * x * x / sigma ** 2)
    phi /= phi.sum()
    if order == 1:
        phi = -x / sigma ** 2 * phi
    elif order == 2:
        phi = (x * x / sigma ** 4 - 1 / sigma ** 2) * phi
    k = phi[::-1].copy()
    k.flags.writeable = False
    return k


def _gaussian_derivative(gray: np.ndarray, sigma: float, oy: int, ox: int) -> np.ndarray:
    """d^(oy+ox) (G_sigma * f) / dy^oy dx^ox with the mirror border, as
    scipy.ndimage.gaussian_filter(gray, sigma, order=(oy, ox), mode="mirror")
    computes it (equal to about 1e-13), but with OpenCV's separable filter,
    about twice as fast."""
    return cv2.sepFilter2D(np.asarray(gray, dtype=np.float64), cv2.CV_64F,
                           _derivative_kernel(float(sigma), ox), _derivative_kernel(float(sigma), oy),
                           borderType=cv2.BORDER_REFLECT_101)


def ridge_points(gray: np.ndarray, sigma: float, polarity: str, threshold: float):
    """Steger's line points. With r = G_sigma * f and its derivatives,
    the Hessian H = [[r_xx, r_xy], [r_xy, r_yy]] has its largest-magnitude
    eigenvalue lambda across the line, with unit eigenvector n (the line
    normal). Along n the profile peaks at offset

        t = -(r_x n_x + r_y n_y) / (r_xx n_x^2 + 2 r_xy n_x n_y + r_yy n_y^2),

    a pixel is a line point if that peak lies inside it (|t n_x|, |t n_y|
    <= 1/2) and the scale-normalised strength sigma^2 |lambda| reaches the
    threshold, with lambda < 0 for bright lines and > 0 for dark ones.
    Returns (points, strength).
    """
    d = lambda oy, ox: _gaussian_derivative(gray, sigma, oy, ox)  # noqa: E731
    rx, ry = d(0, 1), d(1, 0)
    rxx, ryy, rxy = d(0, 2), d(2, 0), d(1, 1)
    mean = (rxx + ryy) / 2
    disc = np.sqrt(((rxx - ryy) / 2) ** 2 + rxy ** 2)
    l1, l2 = mean + disc, mean - disc
    lam = np.where(np.abs(l1) >= np.abs(l2), l1, l2)
    # eigenvector of lam: (r_xy, lam - r_xx) or (lam - r_yy, r_xy), whichever is not ~0
    ax, ay = rxy, lam - rxx
    bx, by = lam - ryy, rxy
    use_a = np.hypot(ax, ay) >= np.hypot(bx, by)
    nx, ny = np.where(use_a, ax, bx), np.where(use_a, ay, by)
    norm = np.hypot(nx, ny)
    flat = norm < 1e-12
    nx = np.where(flat, 1.0, nx / np.where(flat, 1.0, norm))
    ny = np.where(flat, 0.0, ny / np.where(flat, 1.0, norm))
    denom = rxx * nx * nx + 2 * rxy * nx * ny + ryy * ny * ny
    with np.errstate(divide="ignore", invalid="ignore"):
        t = -(rx * nx + ry * ny) / denom
    strength = (-lam if polarity == "bright" else lam) * sigma * sigma
    inside = (np.abs(t * nx) <= 0.5) & (np.abs(t * ny) <= 0.5)
    return inside & (strength >= threshold) & np.isfinite(t), np.maximum(strength, 0)


def _drop_short(points: np.ndarray, min_length: int) -> np.ndarray:
    """Keeps connected curves of at least min_length pixels."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(points.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_length
    return keep[labels]


def _paint_points(canvas, points, color, thickness):
    if thickness > 1:
        points = cv2.dilate(points.astype(np.uint8), np.ones((thickness, thickness), np.uint8)) > 0
    canvas[points] = color


def harris_points(response: np.ndarray, quality: float = 0.01,
                  nms_size: int = 5, max_corners: int = 200) -> np.ndarray:
    """Threshold and non-maximum suppression for a Harris response.

    A corner must be a local maximum in an nms_size x nms_size window and
    have R >= quality * max(R). The relative threshold remains meaningful
    when image contrast changes. At most max_corners strongest peaks are
    returned, with row-major order breaking equal-response ties.
    """
    strongest = float(response.max())
    if strongest <= 0:
        return np.zeros(response.shape, dtype=bool)
    local_max = response == _max_filter(response, size=nms_size, mode="mirror")
    candidates = local_max & (response >= quality * strongest)
    ys, xs = np.nonzero(candidates)
    order = np.argsort(-response[ys, xs], kind="stable")[:max_corners]
    points = np.zeros(response.shape, dtype=bool)
    points[ys[order], xs[order]] = True
    return points


# ---------- the operations ----------

def line_detection(rgb: np.ndarray, method: str = "sht", show: str = "image",
                   sigma: float = 1.4, canny_low: float = 50, canny_high: float = 150,
                   vote_threshold: float = 0.15, max_lines: int = 10,
                   votes: int = 80, min_length: int = 40, max_gap: int = 10,
                   direction: str = "all", polarity: str = "bright", threshold: float = 300,
                   hessian_sigma: float = 2.0, ridge_threshold: float = 8.0) -> np.ndarray:
    """Detects straight lines (or, for hessian, thin curvilinear lines) and
    draws them. See the module docstring for the methods."""
    gray = luma(rgb)
    h, w = gray.shape
    thick = _thickness(h, w)
    if show == "hough" and method != "sht":
        raise OperationError("The Hough space view is only available for the standard Hough transform.")

    if method in ("sht", "pht"):
        edges = canny_edges(gray, sigma, canny_low, canny_high)
        response = edges * float(L - 1)
    elif method == "masks":
        names, best, value, hits = _masks(gray, direction, polarity, threshold)
        response = _normalised(np.maximum(value, 0))
    elif method == "hessian":
        hits, strength = ridge_points(gray, hessian_sigma, polarity, ridge_threshold)
        hits = _drop_short(hits, min_length)
        response = _normalised(strength)
    else:  # lsd, edlines: both start from the image gradient
        response = _normalised(sobel_magnitude(gray))

    if show == "response":
        canvas = _as_rgb_u8(response)
    elif show == "image":
        canvas = np.ascontiguousarray(np.clip(np.floor(rgb * DIM + 0.5), 0, L - 1).astype(np.uint8))

    if method == "sht":
        acc, thetas, diag = hough_accumulator(edges)
        peaks = hough_peaks(acc, thetas, diag, round(vote_threshold * max(h, w)), max_lines)
        if show == "hough":
            return _hough_image(acc, peaks, thetas, diag, h, w).astype(np.float64)
        for rho, theta, _ in peaks:
            _draw_segments(canvas, np.array(_line_endpoints(rho, theta, h, w)), LINE_COLOR, thick)
    elif method == "pht":
        segs = cv2.HoughLinesP(edges.astype(np.uint8) * 255, 1, np.pi / 180, int(votes),
                               minLineLength=int(min_length), maxLineGap=int(max_gap))
        if segs is not None:
            _draw_segments(canvas, segs, LINE_COLOR, thick)
    elif method in ("lsd", "edlines"):
        u8 = _to_u8(gray)
        if method == "lsd":
            segs = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(u8)[0]
        else:
            ed = cv2.ximgproc.createEdgeDrawing()
            ed.detectEdges(u8)
            segs = ed.detectLines()
        if segs is not None and len(segs):
            segs = np.asarray(segs).reshape(-1, 4)
            _draw_segments(canvas, segs[_segment_lengths(segs) >= min_length], LINE_COLOR, thick)
    elif method == "masks":
        if len(names) == 1:
            _paint_points(canvas, hits, LINE_COLOR, thick - 1)
        else:
            for i, name in enumerate(names):
                _paint_points(canvas, hits & (best == i), MASK_COLORS[name], thick - 1)
    elif method == "hessian":
        _paint_points(canvas, hits, LINE_COLOR, thick - 1)
    else:
        raise OperationError(f"Unknown line detection method: {method}")
    return canvas.astype(np.float64)


def edge_detection(rgb: np.ndarray, method: str = "canny", show: str = "edges",
                   sigma: float = 1.4, canny_low: float = 50, canny_high: float = 150,
                   threshold: float = 80) -> np.ndarray:
    """Classical edges, no learning. See the module docstring for the methods.

    show="edges" is white on black, show="response" is the normalised
    strength the method measures, show="image" draws the edges in red on
    the dimmed colour image."""
    if method not in EDGE_METHODS:
        raise OperationError(f"Unknown edge detection method: {method}")
    if show not in ("edges", "response", "image"):
        raise OperationError(f"Unknown edge detection view: {show}")
    gray = luma(rgb)
    if method == "canny":
        edges = canny_edges(gray, sigma, canny_low, canny_high)
        strength = sobel_magnitude(_smooth(gray, sigma))
    elif method == "log":
        edges, strength = log_edges(gray, sigma, threshold)
    else:
        edges, strength = gradient_edges(gray, method, threshold, sigma)
    if show == "response":
        return _as_rgb_u8(_normalised(strength)).astype(np.float64)
    if show == "edges":
        return _as_rgb_u8(edges * float(L - 1)).astype(np.float64)
    canvas = np.ascontiguousarray(np.clip(np.floor(rgb * DIM + 0.5), 0, L - 1).astype(np.uint8))
    canvas[edges] = LINE_COLOR
    return canvas.astype(np.float64)


def corner_detection(rgb: np.ndarray, show: str = "image", sigma: float = 1.0,
                     k: float = 0.04, quality: float = 0.01,
                     nms_size: int = 5, max_corners: int = 200) -> np.ndarray:
    """Mark Harris-Stephens corners with green circles.

    show="image" draws over the dimmed colour image; show="response"
    draws over the positive Harris response, normalized for display.
    """
    gray = luma(rgb)
    response = harris_response(gray, sigma, k)
    points = harris_points(response, quality, nms_size, max_corners)
    if show == "response":
        canvas = _as_rgb_u8(_normalised(np.maximum(response, 0)))
    elif show == "image":
        canvas = np.ascontiguousarray(
            np.clip(np.floor(rgb * DIM + 0.5), 0, L - 1).astype(np.uint8)
        )
    else:
        raise OperationError(f"Unknown corner detection view: {show}")
    thick = _thickness(*gray.shape)
    radius = max(3, 2 * thick)
    for y, x in zip(*np.nonzero(points)):
        cv2.circle(canvas, (int(x), int(y)), radius, CORNER_COLOR, thick, cv2.LINE_AA)
    return canvas.astype(np.float64)


# ---------- lane detection (Bayindir 2025, Sec. 2.6.1) ----------

LANE_COLOR = (255, 40, 40)
ROI_COLOR = (60, 230, 90)


def lane_color_mask(rgb: np.ndarray, yellow: bool = True, white: bool = True,
                    yellow_h_min: float = 30, yellow_h_max: float = 70,
                    yellow_s_min: float = 0.35, yellow_v_min: float = 100,
                    white_s_max: float = 0.2, white_v_min: float = 200) -> np.ndarray:
    """Step 1: boolean mask of yellow and/or white pixels in HSV.
    Yellow: H in [h_min, h_max] degrees, S >= s_min, V >= v_min.
    White: S <= s_max and V >= v_min (low saturation, bright)."""
    hsv = rgb_to_hsv(rgb)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    mask = np.zeros(h.shape, dtype=bool)
    if yellow:
        mask |= (h >= yellow_h_min) & (h <= yellow_h_max) & (s >= yellow_s_min) & (v >= yellow_v_min)
    if white:
        mask |= (s <= white_s_max) & (v >= white_v_min)
    return mask


def lane_roi_polygon(h: int, w: int, top: float, top_width: float,
                     bottom_width: float, center: float) -> np.ndarray:
    """Step 3: the trapezoid (x, y) corners, bottom left first. `top` is the
    height of its upper side as a fraction of H, the widths are fractions of W
    and `center` is its middle as a fraction of W."""
    cx, y_top, y_bot = center * (w - 1), top * (h - 1), h - 1
    half_t, half_b = top_width * w / 2, bottom_width * w / 2
    return np.array([[cx - half_b, y_bot], [cx - half_t, y_top],
                     [cx + half_t, y_top], [cx + half_b, y_bot]], dtype=np.float64)


def fit_lane(segments: np.ndarray) -> tuple[float, float] | None:
    """Step 5: least-squares line x = a y + b through the end points of the
    segments of one lane. The lanes are steep, so x as a function of y never
    has an infinite slope. None when the points do not span two rows."""
    pts = np.asarray(segments, dtype=np.float64).reshape(-1, 2, 2)  # (segment, end, x/y)
    xs, ys = pts[..., 0].ravel(), pts[..., 1].ravel()
    if len(ys) < 2 or np.ptp(ys) < 1e-9:
        return None
    a, b = np.polyfit(ys, xs, 1)
    return float(a), float(b)


def split_lanes(segs: np.ndarray, min_slope: float, max_slope: float):
    """Step 5: slope filter and left/right split. In image coordinates (y down)
    the left lane rises to the right, m = dy/dx < 0, and the right lane has
    m > 0. Segments with |m| outside [min_slope, max_slope] are dropped, a
    vertical one (dx = 0) counting as infinitely steep."""
    segs = np.asarray(segs, dtype=np.float64).reshape(-1, 4)
    dx, dy = segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = np.where(dx != 0, dy / dx, np.inf * np.where(dy >= 0, 1.0, -1.0))
    keep = (np.abs(slope) >= min_slope) & (np.abs(slope) <= max_slope)
    return segs[keep & (slope < 0)], segs[keep & (slope > 0)]


def lane_detection(rgb: np.ndarray, show: str = "image",
                   yellow: bool = True, white: bool = True,
                   yellow_h_min: float = 30, yellow_h_max: float = 70,
                   yellow_s_min: float = 0.35, yellow_v_min: float = 100,
                   white_s_max: float = 0.2, white_v_min: float = 200,
                   sigma: float = 1.4, canny_low: float = 50, canny_high: float = 150,
                   roi_top: float = 0.6, roi_top_width: float = 0.2,
                   roi_bottom_width: float = 1.0, roi_center: float = 0.5,
                   votes: int = 30, min_length: int = 30, max_gap: int = 20,
                   min_slope: float = 0.4, max_slope: float = 3.0) -> np.ndarray:
    """Road lane detection in five steps; see the module docstring.

    show: "threshold" (1, the gray levels of the yellow/white pixels),
    "edges" (2, Canny of that), "roi" (3, the edges inside the trapezoid, its
    outline in green), "hough" (4, the PHT segments in red on black), "image"
    (5, the two fitted lanes in red on the original)."""
    if show not in ("image", "threshold", "edges", "roi", "hough"):
        raise OperationError(f"Unknown lane detection view: {show}")
    if not (yellow or white):
        raise OperationError("Lane detection needs yellow, white or both.")
    h, w = rgb.shape[:2]
    thick = _thickness(h, w)

    mask = lane_color_mask(rgb, yellow, white, yellow_h_min, yellow_h_max, yellow_s_min,
                           yellow_v_min, white_s_max, white_v_min)
    gray = luma(rgb) * mask
    if show == "threshold":
        return _as_rgb_u8(gray).astype(np.float64)

    edges = canny_edges(gray, sigma, canny_low, canny_high)
    if show == "edges":
        return _as_rgb_u8(edges * float(L - 1)).astype(np.float64)

    poly = lane_roi_polygon(h, w, roi_top, roi_top_width, roi_bottom_width, roi_center)
    inside = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(inside, [np.round(poly).astype(np.int32)], 1)
    masked = edges & (inside > 0)
    if show == "roi":
        canvas = _as_rgb_u8(masked * float(L - 1))
        cv2.polylines(canvas, [np.round(poly).astype(np.int32)], True, ROI_COLOR, max(1, thick - 1), cv2.LINE_AA)
        return canvas.astype(np.float64)

    segs = cv2.HoughLinesP(masked.astype(np.uint8) * 255, 1, np.pi / 180, int(votes),
                           minLineLength=int(min_length), maxLineGap=int(max_gap))
    segs = np.zeros((0, 4)) if segs is None else segs.reshape(-1, 4).astype(np.float64)
    if show == "hough":
        canvas = np.zeros((h, w, 3), dtype=np.uint8)
        _draw_segments(canvas, segs, LANE_COLOR, thick)
        return canvas.astype(np.float64)

    canvas = np.ascontiguousarray(_to_u8(rgb))
    y_bottom, y_top = h - 1, int(round(roi_top * (h - 1)))
    for lane in split_lanes(segs, min_slope, max_slope):
        fit = fit_lane(lane) if len(lane) else None
        if fit is None:
            continue
        a, b = fit
        _draw_segments(canvas, np.array([a * y_bottom + b, y_bottom, a * y_top + b, y_top]),
                       LANE_COLOR, thick + 2)
    return canvas.astype(np.float64)
