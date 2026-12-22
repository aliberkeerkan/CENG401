"""Request and response models: the contract between frontend and backend."""

from typing import Annotated, Literal, Union

from pydantic import BaseModel, Field, field_validator, model_validator


class EmptyParams(BaseModel):
    pass


class BrightnessParams(BaseModel):
    beta: float = Field(ge=-255, le=255, description="Additive offset β, Eq. (8)")


class ContrastParams(BaseModel):
    r_min: float = Field(ge=0, le=254, description="Input level mapped to 0")
    r_max: float = Field(ge=1, le=255, description="Input level mapped to L-1 = 255")

    @model_validator(mode="after")
    def min_below_max(self):
        if self.r_min >= self.r_max:
            raise ValueError("r_min must be smaller than r_max.")
        return self


class CropParams(BaseModel):
    x: int = Field(ge=0, description="Left edge x_c, Eq. (4)")
    y: int = Field(ge=0, description="Top edge y_c, Eq. (4)")
    width: int = Field(ge=1, description="Output width M'")
    height: int = Field(ge=1, description="Output height N'")


class ResizeParams(BaseModel):
    width: int = Field(ge=1, le=4000)
    height: int = Field(ge=1, le=4000)
    method: Literal["nearest", "bilinear"] = "bilinear"


class GaussianBlurParams(BaseModel):
    sigma: float = Field(ge=0.3, le=15, description="Blur scale sigma_b, Eq. (10)")


class SharpenParams(BaseModel):
    amount: float = Field(ge=0, le=5, description="Unsharp-mask strength k; 0 leaves the image unchanged")
    sigma: float = Field(default=1.5, ge=0.5, le=4, description="Gaussian radius of the mask")


class WindowParams(BaseModel):
    """Spatial filters over an m x n = size x size window S_xy (Section 5.4)."""

    size: int = Field(ge=3, le=15, description="Window size m = n")

    @field_validator("size")
    @classmethod
    def must_be_odd(cls, v: int) -> int:
        if v % 2 == 0:
            raise ValueError("Window size must be odd.")
        return v


class AlphaTrimmedParams(WindowParams):
    d: int = Field(ge=0, le=224, description="Number of sorted samples discarded, d/2 from each end, Eq. (35)")

    @model_validator(mode="after")
    def d_even_and_below_mn(self):
        if self.d % 2:
            raise ValueError("d must be even (d/2 values are dropped from each end).")
        if self.d >= self.size * self.size:
            raise ValueError(f"d must be smaller than mn = {self.size * self.size}.")
        return self


class AdaptiveMedianParams(BaseModel):
    s_max: int = Field(ge=3, le=15, description="Largest window size S_max (Section 5.4.3)")

    @field_validator("s_max")
    @classmethod
    def must_be_odd(cls, v: int) -> int:
        if v % 2 == 0:
            raise ValueError("S_max must be odd.")
        return v


# Noise is random, and /process re-runs the whole list on every change, so a
# fixed seed keeps the same noise pattern across previews, undo/redo and
# /export. Send a new seed to draw a new pattern.
Seed = Field(default=0, ge=0, le=2**32 - 1, description="Random seed")


class SaltPepperParams(BaseModel):
    p_pepper: float = Field(ge=0, le=1, description="Pepper probability P_p, Eq. (18)")
    p_salt: float = Field(ge=0, le=1, description="Salt probability P_s, Eq. (18)")
    seed: int = Seed

    @model_validator(mode="after")
    def probabilities_sum_at_most_one(self):
        if self.p_pepper + self.p_salt > 1:
            raise ValueError("P_p + P_s must not exceed 1.")
        return self


class QuantizationParams(BaseModel):
    bits: int = Field(ge=1, le=8, description="Bit depth B (2^B levels), Eq. (22)")


class RayleighParams(BaseModel):
    a: float = Field(ge=-255, le=255, description="Location a_R, Eq. (24)")
    b: float = Field(gt=0, le=65025, description="Spread b_R = 2 sigma_R^2, Eq. (24)")
    zero_mean: bool = Field(
        default=False,
        description="Subtract the mean a_R + sqrt(pi b_R / 4); a_R then has no effect",
    )
    seed: int = Seed


class ExponentialParams(BaseModel):
    a: float = Field(gt=0, le=10, description="Rate a_E, Eq. (26); mean and std are 1 / a_E")
    zero_mean: bool = Field(default=False, description="Subtract the mean 1 / a_E (no brightening)")
    seed: int = Seed


class PoissonParams(BaseModel):
    kappa: float = Field(
        ge=0.1, le=100000,
        description="Photon-count scale kappa, Eq. (19): lambda = kappa f / (L-1); larger kappa, weaker noise",
    )
    seed: int = Seed


class GammaSpeckleParams(BaseModel):
    nu: float = Field(gt=0, le=100, description="Shape nu of the unit-mean gain S, Eq. (21); Var(S) = 1 / nu")
    seed: int = Seed


class UniformParams(BaseModel):
    a: float = Field(ge=-255, le=255, description="Lower bound a_U, Eq. (25)")
    b: float = Field(ge=-255, le=255, description="Upper bound b_U, Eq. (25)")
    seed: int = Seed

    @model_validator(mode="after")
    def lower_below_upper(self):
        if self.a >= self.b:
            raise ValueError("a_U must be smaller than b_U.")
        return self


class BandFilterParams(BaseModel):
    """Eqs. (40)-(41) and Table 4.7. c0 and width are fractions of D_max."""

    c0: float = Field(gt=0, le=1, description="Band centre D_0 / D_max, Eq. (40)")
    width: float = Field(gt=0, le=1, description="Band width W / D_max, Eq. (40)")
    kind: Literal["ideal", "butterworth", "gaussian"] = "butterworth"
    n: int = Field(default=2, ge=1, le=8, description="Butterworth order n")


class LowHighPassParams(BaseModel):
    """Eqs. (4-111), (4-116), (4-117) and H_HP = 1 - H_LP (Table 4.6). d0 is a fraction of D_max."""

    d0: float = Field(default=0.1, gt=0, le=1, description="Cutoff D_0 / D_max, Eqs. (4-111), (4-116), (4-117)")
    kind: Literal["ideal", "butterworth", "gaussian"] = "butterworth"
    n: int = Field(default=2, ge=1, le=8, description="Butterworth order n")
    show: Literal["image", "spectrum", "transfer"] = Field(
        default="image",
        description="The filtered image, the filtered spectrum log(1 + |H F|), or the transfer function H(u, v)",
    )


class NotchParams(BaseModel):
    """Notch reject / pass, Eqs. (4-151), (4-152). freq_x and freq_y are offsets from the
    centre of the centred spectrum, in DFT samples (cycles per image)."""

    freq_x: int = Field(default=20, ge=-256, le=256, description="Notch column offset u0, DFT samples")
    freq_y: int = Field(default=0, ge=-256, le=256, description="Notch row offset v0, DFT samples")
    radius: float = Field(default=4, gt=0, le=60, description="Notch radius D_0, DFT samples")
    kind: Literal["ideal", "butterworth", "gaussian"] = "butterworth"
    n: int = Field(default=2, ge=1, le=8, description="Butterworth order n")
    mode: Literal["reject", "pass"] = Field(default="reject", description="Notch reject H_NR or notch pass H_NP")
    show: Literal["image", "spectrum", "transfer"] = Field(
        default="image",
        description="The filtered image, the filtered spectrum, or the notch transfer function",
    )

    @model_validator(mode="after")
    def not_dc(self):
        if self.freq_x == 0 and self.freq_y == 0:
            raise ValueError("The notch cannot sit on the DC term.")
        return self


class HighBoostParams(BaseModel):
    """High-boost filter, G&W 4.9, Eqs. (4-131), (4-132): H = 1 + k H_HP. k = 1 is unsharp masking."""

    d0: float = Field(default=0.05, gt=0, le=1, description="Cutoff D_0 / D_max of H_HP")
    k: float = Field(default=1.5, ge=0, le=10, description="Boost k: the share of the high frequencies added back")
    kind: Literal["ideal", "butterworth", "gaussian"] = "gaussian"
    n: int = Field(default=2, ge=1, le=8, description="Butterworth order n")
    show: Literal["image", "spectrum", "transfer"] = Field(
        default="image",
        description="The filtered image, the filtered spectrum log(1 + |H F|), or the transfer function H(u, v)",
    )


class HighFreqEmphasisParams(BaseModel):
    """High-frequency emphasis, G&W 4.9, Eq. (4-133): H = k1 + k2 H_HP."""

    d0: float = Field(default=0.05, gt=0, le=1, description="Cutoff D_0 / D_max of H_HP")
    k1: float = Field(default=0.5, ge=0, le=2, description="Low-frequency gain k1 (keeps some low frequencies)")
    k2: float = Field(default=0.75, ge=0, le=5, description="High-frequency gain k2")
    kind: Literal["ideal", "butterworth", "gaussian"] = "gaussian"
    n: int = Field(default=2, ge=1, le=8, description="Butterworth order n")
    show: Literal["image", "spectrum", "transfer"] = Field(
        default="image",
        description="The filtered image, the filtered spectrum log(1 + |H F|), or the transfer function H(u, v)",
    )


class SpectrumParams(BaseModel):
    """Fourier spectrum (magnitude, log scale) and phase angle, G&W 4.6, Eqs. (4-86), (4-87)."""

    view: Literal["magnitude", "phase"] = Field(default="magnitude", description="log(1 + |F|) or the phase angle")


class PeriodicNoiseParams(BaseModel):
    """Sinusoidal interference, G&W 5.2: eta = A sin(2 pi (u0 x / N + v0 y / M) + phase)."""

    amplitude: float = Field(default=30, ge=0, le=128, description="Amplitude A of the sinusoid")
    freq_x: int = Field(default=20, ge=-256, le=256, description="Cycles across the width, u0")
    freq_y: int = Field(default=0, ge=-256, le=256, description="Cycles down the height, v0")
    phase: float = Field(default=0, ge=-6.2832, le=6.2832, description="Phase offset, radians")

    @model_validator(mode="after")
    def non_zero_frequency(self):
        if self.freq_x == 0 and self.freq_y == 0:
            raise ValueError("Give a non-zero frequency.")
        return self


class WienerParams(BaseModel):
    noise_std: float = Field(
        ge=0, le=128,
        description="Standard deviation sigma_eta of the additive noise; S_eta = MN sigma_eta^2, Eq. (44)",
    )


class DenoiseAdditiveParams(BaseModel):
    """Local Wiener denoising for additive noise: known noise std + window."""

    noise_std: float = Field(
        ge=0, le=128,
        description="Standard deviation of the additive noise",
    )
    size: int = Field(ge=3, le=15, description="Window size m = n")

    @field_validator("size")
    @classmethod
    def must_be_odd(cls, v: int) -> int:
        if v % 2 == 0:
            raise ValueError("Window size must be odd.")
        return v



class KalmanParams(BaseModel):
    q: float = Field(gt=0, le=1000, description="Process variance q")
    r: float = Field(gt=0, le=10000, description="Measurement noise variance r")


class LineDetectionParams(BaseModel):
    """Line detection, classic methods only (no ML or deep learning).

    Every field has a default; each method reads only its own fields.
    """

    method: Literal["masks", "sht", "pht", "lsd", "edlines", "hessian"] = "sht"
    show: Literal["image", "response", "hough"] = Field(
        default="image",
        description="Lines over the image, over what the detector sees, or the Hough accumulator (SHT only)",
    )
    # Canny edge map for SHT and PHT
    sigma: float = Field(default=1.4, ge=0, le=5, description="Gaussian sigma before Canny")
    canny_low: float = Field(default=50, ge=0, le=1000, description="Canny low threshold T_L")
    canny_high: float = Field(default=150, ge=1, le=1000, description="Canny high threshold T_H")
    # SHT
    vote_threshold: float = Field(default=0.15, ge=0.02, le=0.95, description="Votes a line needs, as a fraction of max(H, W)")
    max_lines: int = Field(default=10, ge=1, le=50, description="Strongest lines to draw")
    # PHT
    votes: int = Field(default=80, ge=1, le=2000, description="Accumulator threshold of the probabilistic Hough")
    max_gap: int = Field(default=10, ge=0, le=500, description="Largest gap joined inside one segment, px")
    # PHT, LSD, EDLines, Hessian
    min_length: int = Field(default=40, ge=1, le=4000, description="Shortest segment or curve kept, px")
    # G&W masks
    direction: Literal["all", "horizontal", "vertical", "plus45", "minus45"] = "all"
    threshold: float = Field(default=300, ge=0, le=1530, description="Mask response threshold T")
    # masks and Hessian
    polarity: Literal["bright", "dark"] = "bright"
    # Hessian (Steger)
    hessian_sigma: float = Field(default=2.0, ge=0.5, le=10, description="Gaussian scale sigma of the Hessian")
    ridge_threshold: float = Field(default=8.0, ge=0, le=500, description="Threshold on sigma^2 |lambda|")

    @model_validator(mode="after")
    def consistent(self):
        if self.canny_low >= self.canny_high:
            raise ValueError("Canny T_L must be smaller than T_H.")
        if self.show == "hough" and self.method != "sht":
            raise ValueError("The Hough space view is only available for the standard Hough transform.")
        return self


class EdgeDetectionParams(BaseModel):
    """Classical edge detection, no ML. Canny reads T_L and T_H; the other
    methods read the single threshold (a magnitude, or the zero-crossing
    slope for LoG)."""

    method: Literal["sobel", "prewitt", "roberts", "log", "canny"] = "canny"
    show: Literal["edges", "response", "image"] = Field(
        default="edges",
        description="White edges on black, the normalised detector response, or red edges on the dimmed colour image",
    )
    sigma: float = Field(default=1.4, ge=0, le=5, description="Gaussian sigma (0 skips the smoothing; LoG needs it above 0)")
    canny_low: float = Field(default=50, ge=0, le=1000, description="Canny low threshold T_L")
    canny_high: float = Field(default=150, ge=1, le=1000, description="Canny high threshold T_H")
    threshold: float = Field(default=80, ge=0, le=4000, description="Gradient magnitude, or the zero-crossing slope for LoG")

    @model_validator(mode="after")
    def consistent(self):
        if self.method == "canny" and self.canny_low >= self.canny_high:
            raise ValueError("Canny T_L must be smaller than T_H.")
        if self.method == "log" and self.sigma <= 0:
            raise ValueError("LoG needs a Gaussian sigma above 0.")
        return self


class CornerDetectionParams(BaseModel):
    """Harris-Stephens response, relative threshold and local-maximum selection."""

    show: Literal["image", "response"] = "image"
    sigma: float = Field(default=1.0, ge=0.3, le=5, description="Gaussian integration scale sigma")
    k: float = Field(default=0.04, ge=0.01, le=0.2, description="Harris sensitivity constant k")
    quality: float = Field(
        default=0.01, gt=0, le=1,
        description="Minimum accepted R as a fraction of the strongest positive response",
    )
    nms_size: int = Field(default=5, ge=3, le=31, description="Odd non-maximum-suppression window")
    max_corners: int = Field(default=200, ge=1, le=2000, description="Maximum number of strongest corners drawn")

    @field_validator("nms_size")
    @classmethod
    def nms_window_must_be_odd(cls, v: int) -> int:
        if v % 2 == 0:
            raise ValueError("The non-maximum-suppression window must be odd.")
        return v


class LaneDetectionParams(BaseModel):
    """Road lane detection (Bayindir 2025, Sec. 2.6.1), classic methods only.

    HSV yellow/white threshold, Gaussian + Canny, trapezoid ROI, probabilistic
    Hough, slope filter and a least-squares line per lane. Every field has a
    default."""

    show: Literal["image", "threshold", "edges", "roi", "hough"] = Field(
        default="image",
        description="The result of step 5 (lanes on the image), or the output of step 1 to 4",
    )
    # 1: HSV threshold
    yellow: bool = Field(default=True, description="Keep yellow pixels")
    white: bool = Field(default=True, description="Keep white pixels")
    yellow_h_min: float = Field(default=30, ge=0, le=360, description="Yellow: lowest hue, degrees")
    yellow_h_max: float = Field(default=70, ge=0, le=360, description="Yellow: highest hue, degrees")
    yellow_s_min: float = Field(default=0.35, ge=0, le=1, description="Yellow: lowest saturation")
    yellow_v_min: float = Field(default=100, ge=0, le=255, description="Yellow: lowest value")
    white_s_max: float = Field(default=0.2, ge=0, le=1, description="White: highest saturation")
    white_v_min: float = Field(default=200, ge=0, le=255, description="White: lowest value")
    # 2: Gaussian + Canny
    sigma: float = Field(default=1.4, ge=0, le=5, description="Gaussian sigma before Canny")
    canny_low: float = Field(default=50, ge=0, le=1000, description="Canny low threshold T_L")
    canny_high: float = Field(default=150, ge=1, le=1000, description="Canny high threshold T_H")
    # 3: region of interest, a trapezoid
    roi_top: float = Field(default=0.6, ge=0, le=0.95, description="Height of the trapezoid's top side, fraction of H from the top")
    roi_top_width: float = Field(default=0.2, ge=0.01, le=1, description="Width of the top side, fraction of W")
    roi_bottom_width: float = Field(default=1.0, ge=0.05, le=1, description="Width of the bottom side, fraction of W")
    roi_center: float = Field(default=0.5, ge=0, le=1, description="Horizontal middle of the trapezoid, fraction of W")
    # 4: probabilistic Hough
    votes: int = Field(default=30, ge=1, le=2000, description="Accumulator threshold of the probabilistic Hough")
    min_length: int = Field(default=30, ge=1, le=4000, description="Shortest segment kept, px")
    max_gap: int = Field(default=20, ge=0, le=500, description="Largest gap joined inside one segment, px")
    # 5: slope filter
    min_slope: float = Field(default=0.4, ge=0, le=20, description="Segments flatter than |dy/dx| = this are dropped")
    max_slope: float = Field(default=3.0, ge=0.1, le=1000, description="Segments steeper than |dy/dx| = this are dropped")

    @model_validator(mode="after")
    def consistent(self):
        if not (self.yellow or self.white):
            raise ValueError("Lane detection needs yellow, white or both.")
        if self.yellow_h_min > self.yellow_h_max:
            raise ValueError("The lowest yellow hue must not exceed the highest.")
        if self.canny_low >= self.canny_high:
            raise ValueError("Canny T_L must be smaller than T_H.")
        if self.min_slope >= self.max_slope:
            raise ValueError("min_slope must be smaller than max_slope.")
        return self


class KeypointDetectionParams(BaseModel):
    """Classical keypoints: KAZE, AKAZE, ORB, SIFT (OpenCV) or SURF (own Fast-Hessian), no ML.

    Every field has a default; each method reads only its own fields.
    """

    method: Literal["kaze", "akaze", "orb", "sift", "surf"] = "akaze"
    show: Literal["image", "response"] = Field(
        default="image",
        description="Keypoints over the dimmed image, or over SURF's det(H) map (SURF only)",
    )
    style: Literal["rich", "points"] = Field(
        default="rich", description="Circles sized by scale with an orientation line, or dots",
    )
    # KAZE and AKAZE
    threshold: float = Field(default=0.001, gt=0, le=0.1, description="Detector response threshold (KAZE / AKAZE)")
    octave_layers: int = Field(default=4, ge=1, le=8, description="Sub-levels per octave (KAZE / AKAZE)")
    diffusivity: Literal["pm_g1", "pm_g2", "weickert", "charbonnier"] = Field(
        default="pm_g2", description="Conductance function g of the nonlinear diffusion (KAZE / AKAZE)",
    )
    # ORB
    scale_factor: float = Field(default=1.2, gt=1, le=2, description="Pyramid decimation ratio (ORB)")
    n_levels: int = Field(default=8, ge=1, le=16, description="Pyramid levels (ORB)")
    fast_threshold: int = Field(default=20, ge=0, le=255, description="FAST intensity threshold (ORB)")
    score_type: Literal["harris", "fast"] = Field(
        default="harris", description="Response used to rank keypoints (ORB)",
    )
    # SIFT; three layers per octave is Lowe's default, unlike KAZE / AKAZE above
    contrast_threshold: float = Field(default=0.04, gt=0, le=1, description="Weak-keypoint filter (SIFT)")
    edge_threshold: float = Field(default=10, gt=0, le=100, description="Edge-like keypoint filter; larger keeps more (SIFT)")
    sift_sigma: float = Field(default=1.6, ge=0.5, le=5, description="Gaussian sigma at octave 0 (SIFT)")
    sift_octave_layers: int = Field(default=3, ge=1, le=8, description="Layers per octave (SIFT)")
    # SURF
    hessian_threshold: float = Field(default=400, ge=0, le=100000, description="Minimum det(H_approx) (SURF)")
    surf_layers: int = Field(default=2, ge=1, le=6, description="Searched filter sizes per octave (SURF)")
    # KAZE, AKAZE and SURF only; SIFT derives its octave count from the image size
    octaves: int = Field(default=4, ge=1, le=6, description="Number of octaves (KAZE / AKAZE / SURF)")
    upright: bool = Field(default=False, description="Skip the orientation (U-SURF, upright KAZE / AKAZE only)")
    # Also passed as OpenCV nfeatures for ORB / SIFT, so there is one maximum control
    max_keypoints: int = Field(default=500, ge=1, le=5000, description="Strongest keypoints drawn")

    @model_validator(mode="after")
    def consistent(self):
        if self.show == "response" and self.method != "surf":
            raise ValueError("The det(H) view is only available for SURF.")
        if self.upright and self.method in ("orb", "sift"):
            raise ValueError(f"upright is not supported for {self.method.upper()}; its orientation is always computed.")
        return self


class HistogramMatchingParams(BaseModel):
    """Histogram specification (G&W 3.3.2): r -> G^{-1}(T(r)) for a wanted histogram p_z."""

    target: Literal["gaussian", "image"] = Field(
        default="gaussian", description="The wanted histogram: a Gaussian, or the histogram of a reference image",
    )
    mean: float = Field(default=128, ge=0, le=255, description="Mean mu of the Gaussian p_z")
    std: float = Field(default=40, ge=1, le=128, description="Standard deviation sigma of the Gaussian p_z")
    reference_id: str | None = Field(
        default=None, max_length=64, pattern=r"^[A-Za-z0-9_-]+$",
        description="image_id of the reference image (from /upload) when target is image",
    )

    @model_validator(mode="after")
    def reference_given(self):
        if self.target == "image" and not self.reference_id:
            raise ValueError("Choose a reference image for histogram matching.")
        return self


class ColorSpaceParams(BaseModel):
    """The Color spaces tool: one channel of HSV or YCbCr (Gonzalez & Woods, Ch. 6)."""

    space: Literal["hsv", "ycbcr"] = "ycbcr"
    channel: Literal["h", "s", "v", "y", "cb", "cr"] = "y"
    view: Literal["channel", "false_color", "spectrum"] = Field(
        default="channel",
        description="The channel as a gray image, in false colour (H, Cb, Cr), or its Fourier spectrum log(1 + |F|)",
    )

    @model_validator(mode="after")
    def channel_in_space(self):
        allowed = {"hsv": ("h", "s", "v"), "ycbcr": ("y", "cb", "cr")}[self.space]
        if self.channel not in allowed:
            raise ValueError(f"{self.space.upper()} has the channels {', '.join(c.upper() for c in allowed)}.")
        return self


# Tools that may work on one channel only ("Apply to"): the intensity tools,
# filters, noise, denoisers and frequency filters. Geometry, grayscale, the
# colour tool itself and the detectors (which draw on the image) always see RGB.
CHANNEL_OPS = frozenset({
    "brightness", "contrast", "gaussian_blur", "sharpen",
    "histogram_equalization", "histogram_matching",
    "median", "arithmetic_mean", "geometric_mean", "harmonic_mean", "minimum", "maximum",
    "midpoint", "alpha_trimmed_mean", "adaptive_median",
    "salt_pepper_noise", "quantization_noise", "rayleigh_noise", "uniform_noise",
    "exponential_noise", "gamma_noise", "poisson_noise",
    "band_reject", "band_pass", "wiener", "kalman",
    "lowpass", "highpass", "notch", "periodic_noise", "high_boost", "high_freq_emphasis",
    "denoise_salt_pepper", "denoise_uniform", "denoise_quantization", "denoise_poisson",
    "denoise_gaussian", "denoise_rayleigh", "denoise_exponential", "denoise_gamma",
})


class OpBase(BaseModel):
    """Fields shared by every step. apply_to: rgb (each channel, the default),
    y (the luma of YCbCr only) or v (the value of HSV only); see ops/color.py."""

    apply_to: Literal["rgb", "y", "v"] = "rgb"

    @model_validator(mode="after")
    def channel_tool(self):
        if self.apply_to != "rgb" and getattr(self, "type", None) not in CHANNEL_OPS:
            raise ValueError(f"{self.type} always works on RGB; apply_to must be rgb.")
        return self


class HistogramEqualizationOp(OpBase):
    type: Literal["histogram_equalization"]
    params: EmptyParams | None = None


class HistogramMatchingOp(OpBase):
    type: Literal["histogram_matching"]
    params: HistogramMatchingParams


class ColorSpaceOp(OpBase):
    type: Literal["color_space"]
    params: ColorSpaceParams


class CropOp(OpBase):
    type: Literal["crop"]
    params: CropParams


class ResizeOp(OpBase):
    type: Literal["resize"]
    params: ResizeParams


class GaussianBlurOp(OpBase):
    type: Literal["gaussian_blur"]
    params: GaussianBlurParams


class MedianOp(OpBase):
    type: Literal["median"]
    params: WindowParams


class ArithmeticMeanOp(OpBase):
    type: Literal["arithmetic_mean"]
    params: WindowParams


class GeometricMeanOp(OpBase):
    type: Literal["geometric_mean"]
    params: WindowParams


class HarmonicMeanOp(OpBase):
    type: Literal["harmonic_mean"]
    params: WindowParams


class MinimumOp(OpBase):
    type: Literal["minimum"]
    params: WindowParams


class MaximumOp(OpBase):
    type: Literal["maximum"]
    params: WindowParams


class MidpointOp(OpBase):
    type: Literal["midpoint"]
    params: WindowParams


class AlphaTrimmedMeanOp(OpBase):
    type: Literal["alpha_trimmed_mean"]
    params: AlphaTrimmedParams


class AdaptiveMedianOp(OpBase):
    type: Literal["adaptive_median"]
    params: AdaptiveMedianParams


class SaltPepperNoiseOp(OpBase):
    type: Literal["salt_pepper_noise"]
    params: SaltPepperParams


class QuantizationNoiseOp(OpBase):
    type: Literal["quantization_noise"]
    params: QuantizationParams


class RayleighNoiseOp(OpBase):
    type: Literal["rayleigh_noise"]
    params: RayleighParams


class ExponentialNoiseOp(OpBase):
    type: Literal["exponential_noise"]
    params: ExponentialParams


class PoissonNoiseOp(OpBase):
    type: Literal["poisson_noise"]
    params: PoissonParams


class GammaNoiseOp(OpBase):
    type: Literal["gamma_noise"]
    params: GammaSpeckleParams


class UniformNoiseOp(OpBase):
    type: Literal["uniform_noise"]
    params: UniformParams


class BandRejectOp(OpBase):
    type: Literal["band_reject"]
    params: BandFilterParams


class BandPassOp(OpBase):
    type: Literal["band_pass"]
    params: BandFilterParams


class WienerOp(OpBase):
    type: Literal["wiener"]
    params: WienerParams


class KalmanOp(OpBase):
    type: Literal["kalman"]
    params: KalmanParams


def _rgb_only_for_views(apply_to: str, show: str) -> None:
    if apply_to != "rgb" and show != "image":
        raise ValueError("The spectrum and transfer views work on RGB only.")


class LowpassOp(OpBase):
    type: Literal["lowpass"]
    params: LowHighPassParams

    @model_validator(mode="after")
    def views_on_rgb(self):
        _rgb_only_for_views(self.apply_to, self.params.show)
        return self


class HighpassOp(OpBase):
    type: Literal["highpass"]
    params: LowHighPassParams

    @model_validator(mode="after")
    def views_on_rgb(self):
        _rgb_only_for_views(self.apply_to, self.params.show)
        return self


class NotchOp(OpBase):
    type: Literal["notch"]
    params: NotchParams

    @model_validator(mode="after")
    def views_on_rgb(self):
        _rgb_only_for_views(self.apply_to, self.params.show)
        return self


class HighBoostOp(OpBase):
    type: Literal["high_boost"]
    params: HighBoostParams

    @model_validator(mode="after")
    def views_on_rgb(self):
        _rgb_only_for_views(self.apply_to, self.params.show)
        return self


class HighFreqEmphasisOp(OpBase):
    type: Literal["high_freq_emphasis"]
    params: HighFreqEmphasisParams

    @model_validator(mode="after")
    def views_on_rgb(self):
        _rgb_only_for_views(self.apply_to, self.params.show)
        return self


class SpectrumOp(OpBase):
    type: Literal["spectrum"]
    params: SpectrumParams


class PeriodicNoiseOp(OpBase):
    type: Literal["periodic_noise"]
    params: PeriodicNoiseParams


class SharpenOp(OpBase):
    type: Literal["sharpen"]
    params: SharpenParams


class DenoiseSaltPepperOp(OpBase):
    type: Literal["denoise_salt_pepper"]
    params: WindowParams


class DenoiseUniformOp(OpBase):
    type: Literal["denoise_uniform"]
    params: WindowParams


class DenoiseQuantizationOp(OpBase):
    type: Literal["denoise_quantization"]
    params: GaussianBlurParams


class DenoisePoissonOp(OpBase):
    type: Literal["denoise_poisson"]
    params: GaussianBlurParams


class DenoiseGaussianOp(OpBase):
    type: Literal["denoise_gaussian"]
    params: DenoiseAdditiveParams


class DenoiseRayleighOp(OpBase):
    type: Literal["denoise_rayleigh"]
    params: DenoiseAdditiveParams


class DenoiseExponentialOp(OpBase):
    type: Literal["denoise_exponential"]
    params: DenoiseAdditiveParams


class DenoiseGammaOp(OpBase):
    type: Literal["denoise_gamma"]
    params: WindowParams


class LineDetectionOp(OpBase):
    type: Literal["line_detection"]
    params: LineDetectionParams


class EdgeDetectionOp(OpBase):
    type: Literal["edge_detection"]
    params: EdgeDetectionParams


class CornerDetectionOp(OpBase):
    type: Literal["corner_detection"]
    params: CornerDetectionParams


class KeypointDetectionOp(OpBase):
    type: Literal["keypoint_detection"]
    params: KeypointDetectionParams


class LaneDetectionOp(OpBase):
    type: Literal["lane_detection"]
    params: LaneDetectionParams


class GrayscaleOp(OpBase):
    type: Literal["grayscale"]
    params: EmptyParams | None = None


class BrightnessOp(OpBase):
    type: Literal["brightness"]
    params: BrightnessParams


class ContrastOp(OpBase):
    type: Literal["contrast"]
    params: ContrastParams


Operation = Annotated[
    Union[
        CropOp, ResizeOp, GrayscaleOp, BrightnessOp, ContrastOp,
        GaussianBlurOp, SharpenOp, MedianOp, ArithmeticMeanOp, GeometricMeanOp, HarmonicMeanOp,
        MinimumOp, MaximumOp, MidpointOp, AlphaTrimmedMeanOp, AdaptiveMedianOp,
        SaltPepperNoiseOp, QuantizationNoiseOp, RayleighNoiseOp, UniformNoiseOp,
        ExponentialNoiseOp, GammaNoiseOp, PoissonNoiseOp,
        BandRejectOp, BandPassOp, WienerOp, KalmanOp,
        DenoiseSaltPepperOp, DenoiseUniformOp, DenoiseQuantizationOp, DenoisePoissonOp,
        DenoiseGaussianOp, DenoiseRayleighOp, DenoiseExponentialOp, DenoiseGammaOp,
        LineDetectionOp, EdgeDetectionOp, CornerDetectionOp, KeypointDetectionOp, LaneDetectionOp,
        ColorSpaceOp, HistogramEqualizationOp, HistogramMatchingOp,
        LowpassOp, HighpassOp, NotchOp, SpectrumOp, PeriodicNoiseOp,
        HighBoostOp, HighFreqEmphasisOp,
    ],
    Field(discriminator="type"),
]


class ProcessRequest(BaseModel):
    image_id: str
    operations: list[Operation] = Field(default_factory=list, max_length=50)


class SiftScaleSpaceRequest(ProcessRequest):
    """Optional educational Gaussian/DoG preview; separate from /process."""

    sigma: float = Field(default=1.6, ge=0.5, le=5)
    layers: int = Field(default=3, ge=1, le=8)


class FrameOperations(BaseModel):
    """The operation list of /process-frame, sent as a JSON string next to the frame."""

    operations: list[Operation] = Field(default_factory=list, max_length=50)


class UploadResponse(BaseModel):
    image_id: str
    width: int
    height: int
    scaled: bool
    source_format: str


class ExportRequest(ProcessRequest):
    format: Literal["png", "jpeg", "tiff"] = "png"
    quality: int = Field(default=92, ge=1, le=100, description="JPEG quality (ignored for PNG/TIFF)")
