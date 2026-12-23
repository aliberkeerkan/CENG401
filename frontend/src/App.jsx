import React, { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import katex from "katex";
import "katex/dist/katex.min.css";
import {
  upload, uploadSample, uploadFromUrl, processImage, fetchOriginal, exportImage, saveBlob, EXPORT_FORMATS,
  onStatus, checkBackend, getBackendOperations, API_URL,
} from "./api.js";
import { BUILTIN_SAMPLES } from "./builtinSamples.js";
import { keepOriginalFile, keptOriginalFile } from "./persist.js";
import { applyOp, sampleImage, gaussianKernel, rgbRange } from "./imageOps.js";
import ComparePanel from "./Compare.jsx";
import CameraPanel from "./Camera.jsx";
import AssistantPanel, { SparkleIcon, thumbnail } from "./Assistant.jsx";
import SiftScaleSpacePanel from "./SiftScaleSpacePanel.jsx";
import SliderField from "./SliderField.jsx";
import { createRecipe, parseRecipe, MAX_RECIPE_BYTES } from "./recipe.js";

// Tool definitions. `heavy` tools get a short delay before the preview is
// computed so dragging a slider stays smooth. `backendOnly` tools are not
// implemented in imageOps.js: their preview comes from the backend via
// processImage, and they are disabled while the backend is offline.
const TOOLS = {
  crop: {
    label: "Crop", eq: "4",
    describe: "Keeps a rectangular region without resampling. Drag on the processed image or type the values.",
  },
  resize: {
    label: "Resize", eq: "5", heavy: true,
    describe: "Resamples the image to a new size. Bilinear blends the four nearest pixels; nearest copies one.",
  },
  grayscale: {
    label: "Grayscale", eq: "6",
    describe: "Maps the three colour channels to one luma channel. Not reversible.",
  },
  brightness: {
    label: "Brightness", eq: "8",
    sliders: [{ key: "beta", min: -100, max: 100, step: 1, name: "β (offset)" }],
    describe: "Adds the same offset to every pixel. Values past 0 or 255 are clipped.",
  },
  contrast: {
    label: "Contrast", eq: "9",
    sliders: [
      { key: "r_min", min: 0, max: 254, step: 1, name: "r_min (maps to 0)" },
      { key: "r_max", min: 1, max: 255, step: 1, name: "r_max (maps to 255)" },
    ],
    describe: "Maps the input range [r_min, r_max] linearly onto [0, 255]. The sliders start at the image's darkest and brightest values, so applying stretches it to the full range. Values outside the range are clipped.",
  },
  gaussian_blur: {
    label: "Gaussian blur", eq: "10", heavy: true,
    sliders: [{ key: "sigma", min: 0.5, max: 10, step: 0.1, name: "σ (blur scale)" }],
    describe: "Averages each pixel with its neighbours using Gaussian weights. Larger σ blurs more.",
  },
  sharpen: {
    label: "Sharpen", eq: "UM", heavy: true, backendOnly: true,
    sliders: [
      { key: "amount", min: 0, max: 3, step: 0.1, name: "k (strength)" },
      { key: "sigma", min: 0.5, max: 4, step: 0.1, name: "σ (edge width)" },
    ],
    describe: "Unsharp mask. k sets how much darker and lighter a letter edge becomes. σ is how wide that edge is: match it to the blur of the text. k = 0 leaves the image unchanged.",
  },
  median: {
    label: "Median filter", eq: "33", heavy: true,
    sliders: [{ key: "size", min: 3, max: 15, step: 2, name: "Window size" }],
    describe: "Replaces each pixel with the median of its window. Removes salt-and-pepper noise and keeps edges.",
  },
  arithmetic_mean: {
    label: "Mean filter", eq: "27", heavy: true, backendOnly: true,
    sliders: [{ key: "size", min: 3, max: 15, step: 2, name: "Window size" }],
    describe: "Softens additive noise such as Gaussian or uniform noise, but blurs the edges too.",
  },
  geometric_mean: {
    label: "Geometric mean", eq: "28", heavy: true, backendOnly: true,
    sliders: [{ key: "size", min: 3, max: 15, step: 2, name: "Window size" }],
    describe: "Like the mean filter, but preserves detail slightly better. A single 0 (pepper) pixel in the window darkens the result.",
  },
  harmonic_mean: {
    label: "Harmonic mean", eq: "29", heavy: true, backendOnly: true,
    sliders: [{ key: "size", min: 3, max: 15, step: 2, name: "Window size" }],
    describe: "Cleans salt noise well. With pepper noise the window is pulled towards zero and the image darkens.",
  },
  minimum: {
    label: "Min filter", eq: "31", heavy: true, backendOnly: true,
    sliders: [{ key: "size", min: 3, max: 15, step: 2, name: "Window size" }],
    describe: "Takes the darkest pixel of each window. Suppresses isolated bright (salt) impulses; the image darkens overall.",
  },
  maximum: {
    label: "Max filter", eq: "32", heavy: true, backendOnly: true,
    sliders: [{ key: "size", min: 3, max: 15, step: 2, name: "Window size" }],
    describe: "Takes the brightest pixel of each window. Suppresses isolated dark (pepper) impulses; the image brightens overall.",
  },
  midpoint: {
    label: "Midpoint filter", eq: "34", heavy: true, backendOnly: true,
    sliders: [{ key: "size", min: 3, max: 15, step: 2, name: "Window size" }],
    describe: "Averages the darkest and brightest pixel of each window. Best suited to bounded random noise such as uniform noise, not salt & pepper.",
  },
  alpha_trimmed_mean: {
    label: "Alpha-trimmed mean", eq: "35", heavy: true, backendOnly: true,
    sliders: [
      { key: "size", min: 3, max: 15, step: 2, name: "Window size" },
      { key: "d", min: 0, max: 224, step: 2, name: "d (values dropped, d/2 from each end)" },
    ],
    describe: "Sorts each window, drops the d/2 darkest and d/2 brightest values and averages the rest. d = 0 is the mean filter, the largest d is the median. Good when Gaussian-like noise and outliers are mixed.",
  },
  adaptive_median: {
    // the plan describes it in Section 5.4.3 but gives it no equation number
    label: "Adaptive median", heavy: true, backendOnly: true,
    sliders: [{ key: "s_max", min: 3, max: 15, step: 2, name: "S_max (largest window)" }],
    describe: "Grows the window from 3 × 3 until its median is not an impulse, then replaces only pixels that are impulses themselves. Removes dense salt & pepper noise and keeps the other pixels unchanged.",
  },
  salt_pepper_noise: {
    label: "Salt & pepper", eq: "18", heavy: true, backendOnly: true,
    sliders: [
      { key: "p_pepper", min: 0, max: 0.5, step: 0.01, name: "Pₚ (pepper)" },
      { key: "p_salt", min: 0, max: 0.5, step: 0.01, name: "Pₛ (salt)" },
    ],
    describe: "Sets random pixels to black (pepper) or white (salt). Other pixels keep their value.",
  },
  quantization_noise: {
    label: "Quantization noise", eq: "22", backendOnly: true,
    sliders: [{ key: "bits", min: 1, max: 8, step: 1, name: "Bit depth B" }],
    describe: "Not random: reduces the number of gray levels to 2^B, so low B shows banding. Filters can soften banding but cannot restore the lost levels.",
  },
  rayleigh_noise: {
    label: "Rayleigh noise", eq: "24", heavy: true, backendOnly: true,
    sliders: [
      { key: "a", min: -100, max: 100, step: 1, name: "a (location)" },
      { key: "b", min: 1, max: 2000, step: 10, name: "b (spread, = 2σ²)" },
    ],
    describe: "Its mean is positive, so it brightens the image. The zero-mean option removes that shift.",
  },
  uniform_noise: {
    label: "Uniform noise", eq: "25", heavy: true, backendOnly: true,
    sliders: [
      { key: "a", min: -100, max: 100, step: 1, name: "a (lower bound)" },
      { key: "b", min: -100, max: 100, step: 1, name: "b (upper bound)" },
    ],
    describe: "Adds noise drawn uniformly from [a, b]. A range symmetric around 0 adds no brightness shift.",
  },
  exponential_noise: {
    label: "Exponential noise", eq: "26", heavy: true, backendOnly: true,
    sliders: [{ key: "a", min: 0.01, max: 1, step: 0.01, name: "a (rate)" }],
    describe: "Adds noise with mean and std 1/a: smaller a, stronger noise. Like Rayleigh, its mean is positive and brightens the image; the zero-mean option removes that shift.",
  },
  gamma_noise: {
    label: "Gamma / speckle noise", eq: "20–21", heavy: true, backendOnly: true,
    sliders: [{ key: "nu", min: 0.5, max: 50, step: 0.5, name: "ν (shape)" }],
    describe: "Multiplies each pixel by a random gain S with mean 1 and variance 1/ν: smaller ν, stronger speckle. Bright areas fluctuate more than dark ones, and black stays black.",
  },
  poisson_noise: {
    label: "Poisson noise", eq: "19", heavy: true, backendOnly: true,
    // one custom slider (noise strength, inverse and logarithmic in κ)
    sliders: [],
    describe: "Photon-counting noise: each pixel is a random photon count with mean κ·f/255. Brighter pixels get more noise, black stays black. Fewer photons (smaller κ) means stronger noise.",
  },
  band_reject: {
    label: "Band-reject filter", eq: "40", heavy: true, backendOnly: true,
    sliders: [
      { key: "c0", min: 0.04, max: 0.80, step: 0.01, name: "D₀ (band centre / Dmax)" },
      { key: "width", min: 0.02, max: 0.50, step: 0.01, name: "W (band width / Dmax)" },
      { key: "n", min: 1, max: 8, step: 1, name: "n (Butterworth order)" },
    ],
    describe: "Removes a ring of frequencies of radius D₀ and width W from the spectrum. Ideal has a hard edge and rings; Butterworth and Gaussian (Gonzalez–Woods Table 4.7) are smoother.",
  },
  band_pass: {
    label: "Band-pass filter", eq: "41", heavy: true, backendOnly: true,
    sliders: [
      { key: "c0", min: 0.04, max: 0.80, step: 0.01, name: "D₀ (band centre / Dmax)" },
      { key: "width", min: 0.02, max: 0.50, step: 0.01, name: "W (band width / Dmax)" },
      { key: "n", min: 1, max: 8, step: 1, name: "n (Butterworth order)" },
    ],
    describe: "Keeps only the ring that the band-reject filter removes, to show what it takes away, e.g. a periodic pattern. Shown around mid-gray (128 = 0), since the result has no mean.",
  },
  lowpass: {
    label: "Low-pass filter", eq: "4.8", heavy: true, backendOnly: true,
    sliders: [
      { key: "d0", min: 0.01, max: 0.6, step: 0.01, name: "D₀ (cutoff / Dmax)" },
      { key: "n", min: 1, max: 8, step: 1, name: "n (Butterworth order)" },
    ],
    describe: "Keeps the frequencies inside radius D₀ and removes the rest, so the image gets smoother. Ideal has a hard edge and rings; Butterworth and Gaussian are smoother.",
  },
  highpass: {
    label: "High-pass filter", eq: "4.9", heavy: true, backendOnly: true,
    sliders: [
      { key: "d0", min: 0.01, max: 0.6, step: 0.01, name: "D₀ (cutoff / Dmax)" },
      { key: "n", min: 1, max: 8, step: 1, name: "n (Butterworth order)" },
    ],
    describe: "Removes the low frequencies inside D₀, so edges and fine detail stand out. The result has no mean, so it is shown around mid-gray (128 = 0). Ideal rings; Butterworth and Gaussian are smoother.",
  },
  high_boost: {
    label: "High-boost filter", eq: "4.9", heavy: true, backendOnly: true,
    sliders: [
      { key: "d0", min: 0.01, max: 0.6, step: 0.01, name: "D₀ (cutoff / Dmax)" },
      { key: "k", min: 0, max: 5, step: 0.1, name: "k (boost)" },
      { key: "n", min: 1, max: 8, step: 1, name: "n (Butterworth order)" },
    ],
    describe: "Adds k times the high frequencies back to the image, so edges get sharper while the tones stay. k = 1 is unsharp masking; k above 1 is high-boost.",
  },
  high_freq_emphasis: {
    label: "High-frequency emphasis", eq: "4.9", heavy: true, backendOnly: true,
    sliders: [
      { key: "d0", min: 0.01, max: 0.6, step: 0.01, name: "D₀ (cutoff / Dmax)" },
      { key: "k1", min: 0, max: 2, step: 0.05, name: "k₁ (low-frequency gain)" },
      { key: "k2", min: 0, max: 5, step: 0.05, name: "k₂ (high-frequency gain)" },
      { key: "n", min: 1, max: 8, step: 1, name: "n (Butterworth order)" },
    ],
    describe: "Keeps k₁ of the low frequencies and boosts the high ones by k₂. Unlike the high-pass, the image keeps its tones; the book follows it with histogram equalization.",
  },
  notch: {
    label: "Notch filter", eq: "4.10", heavy: true, backendOnly: true,
    sliders: [
      { key: "freq_x", min: -128, max: 128, step: 1, name: "u₀ (horizontal cycles)" },
      { key: "freq_y", min: -128, max: 128, step: 1, name: "v₀ (vertical cycles)" },
      { key: "radius", min: 1, max: 30, step: 1, name: "D₀ (notch radius)" },
      { key: "n", min: 1, max: 8, step: 1, name: "n (Butterworth order)" },
    ],
    describe: "Removes (reject) or keeps (pass) the frequencies around a pair of points (u₀, v₀) and their mirror image. Periodic noise makes two bright dots in the spectrum; the notch removes them. Its default settings match Periodic noise, so adding the noise and then the notch removes it.",
  },
  spectrum: {
    label: "Fourier spectrum", eq: "4.6", heavy: true, backendOnly: true,
    sliders: [],
    describe: "Shows the Fourier spectrum of the image's luma, centred: log(1+|F|) for the magnitude, or the phase angle. Bright points are strong periodic patterns; the centre is the average (DC) term.",
  },
  periodic_noise: {
    label: "Periodic noise", eq: "5.2", heavy: true, backendOnly: true,
    sliders: [
      { key: "amplitude", min: 0, max: 100, step: 1, name: "A (amplitude)" },
      { key: "freq_x", min: -128, max: 128, step: 1, name: "u₀ (horizontal cycles)" },
      { key: "freq_y", min: -128, max: 128, step: 1, name: "v₀ (vertical cycles)" },
      { key: "phase", min: 0, max: 6.28, step: 0.01, name: "φ (phase)" },
    ],
    describe: "Adds a sine wave interference pattern to the image, the same in all colour channels. It shows as a pair of bright dots in the spectrum. Deterministic: there is no seed.",
  },
  wiener: {
    label: "Wiener filter", eq: "44", heavy: true, backendOnly: true,
    sliders: [{ key: "noise_std", min: 0, max: 60, step: 1, name: "σ_η (noise std)" }],
    describe: "Keeps each frequency in proportion to how much of it is signal rather than noise. Set σ_η to the noise level; the uniform and Rayleigh tools show the std of the noise they add.",
  },
  kalman: {
    label: "Kalman filter", eq: "45–51", heavy: true, backendOnly: true,
    sliders: [
      { key: "q", min: 0.5, max: 40, step: 0.5, name: "q (process variance)" },
      { key: "r", min: 1, max: 800, step: 1, name: "r (measurement variance)" },
    ],
    describe: "Not a Gonzalez–Woods formula: a 1-D Kalman smoother. Every row, then every column, is a 1-D signal; R, G and B are processed separately. A larger r/q smooths more; a constant image is unchanged.",
  },
  denoise_salt_pepper: {
    label: "Remove salt & pepper", eq: "33", heavy: true, backendOnly: true,
    sliders: [{ key: "size", min: 3, max: 15, step: 2, name: "Window size" }],
    describe: "Median of the window. A lone black or white speck is not the middle value, so it drops out and the edge stays.",
  },
  denoise_poisson: {
    label: "Remove Poisson", eq: "A", heavy: true, backendOnly: true,
    sliders: [{ key: "sigma", min: 0.5, max: 5, step: 0.1, name: "σ (smooth scale)" }],
    describe: "Anscombe transform 2√(f+3/8) makes the grain additive, a Gaussian blur smooths it, then the square brings the levels back.",
  },
  denoise_quantization: {
    label: "Remove quantization", eq: "10", heavy: true, backendOnly: true,
    sliders: [{ key: "sigma", min: 0.5, max: 5, step: 0.1, name: "σ (smooth scale)" }],
    describe: "Blurs the hard steps of banding. The gray levels that quantization threw away are not restored.",
  },
  denoise_uniform: {
    label: "Remove uniform", eq: "34", heavy: true, backendOnly: true,
    sliders: [{ key: "size", min: 3, max: 15, step: 2, name: "Window size" }],
    describe: "Midpoint of the window, (darkest + brightest) / 2. Uniform noise is bounded, so that average sits near the original value.",
  },
  denoise_gaussian: {
    label: "Remove Gaussian", eq: "5.85", heavy: true, backendOnly: true,
    sliders: [
      { key: "noise_std", min: 1, max: 60, step: 1, name: "σ_η (noise std)" },
      { key: "size", min: 3, max: 15, step: 2, name: "Window size" },
    ],
    describe: "Local Wiener estimate: keeps the window mean, shrinks deviations by how much of the local variance is noise. Set σ_η to the strength of the added noise.",
  },
  denoise_rayleigh: {
    label: "Remove Rayleigh", eq: "5.85", heavy: true, backendOnly: true,
    sliders: [
      { key: "noise_std", min: 1, max: 60, step: 1, name: "σ_η (noise std)" },
      { key: "size", min: 3, max: 15, step: 2, name: "Window size" },
    ],
    describe: "Rayleigh noise brightens (its mean is positive), so the expected shift is subtracted first, then the local Wiener estimator smooths the rest.",
  },
  denoise_exponential: {
    label: "Remove exponential", eq: "5.85", heavy: true, backendOnly: true,
    sliders: [
      { key: "noise_std", min: 1, max: 60, step: 1, name: "σ_η (noise std)" },
      { key: "size", min: 3, max: 15, step: 2, name: "Window size" },
    ],
    describe: "Exponential noise also brightens (mean = 1/a_E = its std). The shift is subtracted, then local Wiener smoothing is applied.",
  },
  denoise_gamma: {
    label: "Remove Gamma", eq: "28", heavy: true, backendOnly: true,
    sliders: [{ key: "size", min: 3, max: 15, step: 2, name: "Window size" }],
    describe: "Speckle is multiplicative (g = f·S). Averaging in the log domain turns it additive; exp brings the levels back. This is the geometric-mean core.",
  },
  line_detection: {
    label: "Line detection", heavy: true, backendOnly: true,
    // each slider belongs to the methods listed in `methods`
    sliders: [
      { key: "threshold", min: 0, max: 1530, step: 10, name: "T (mask response)", methods: ["masks"] },
      { key: "sigma", min: 0, max: 4, step: 0.1, name: "σ (Gaussian before Canny)", methods: ["sht", "pht"] },
      { key: "canny_low", min: 0, max: 495, step: 5, name: "$T_{L}$ (Canny low)", methods: ["sht", "pht"] },
      { key: "canny_high", min: 5, max: 500, step: 5, name: "$T_{H}$ (Canny high)", methods: ["sht", "pht"] },
      { key: "vote_threshold", min: 0.05, max: 0.9, step: 0.01, name: "Votes needed (× max(W, H))", methods: ["sht"] },
      { key: "max_lines", min: 1, max: 50, step: 1, name: "Lines to draw", methods: ["sht"] },
      { key: "votes", min: 5, max: 500, step: 5, name: "Votes needed", methods: ["pht"] },
      { key: "max_gap", min: 0, max: 100, step: 1, name: "Max gap (px)", methods: ["pht"] },
      { key: "hessian_sigma", min: 0.5, max: 8, step: 0.1, name: "σ (about the line half-width)", methods: ["hessian"] },
      { key: "ridge_threshold", min: 0.5, max: 60, step: 0.5, name: "T (σ²|λ|)", methods: ["hessian"] },
      { key: "min_length", min: 5, max: 400, step: 5, name: "Min length (px)", methods: ["pht", "lsd", "edlines", "hessian"] },
    ],
    describe: "Classic line detectors, no machine learning. The method works on the gray levels; the lines are drawn in red over the dimmed colour image, or over what the detector sees.",
  },
  lane_detection: {
    label: "Lane detection", heavy: true, backendOnly: true,
    // `when`: the slider belongs to a colour that is switched on
    sliders: [
      { key: "yellow_h_min", min: 0, max: 360, step: 1, name: "$H_{\\min}$ (yellow hue, °)", when: "yellow" },
      { key: "yellow_h_max", min: 0, max: 360, step: 1, name: "$H_{\\max}$ (yellow hue, °)", when: "yellow" },
      { key: "yellow_s_min", min: 0, max: 1, step: 0.01, name: "$S_{\\min}$ (yellow)", when: "yellow" },
      { key: "yellow_v_min", min: 0, max: 255, step: 1, name: "$V_{\\min}$ (yellow)", when: "yellow" },
      { key: "white_s_max", min: 0, max: 1, step: 0.01, name: "$S_{\\max}$ (white)", when: "white" },
      { key: "white_v_min", min: 0, max: 255, step: 1, name: "$V_{\\min}$ (white)", when: "white" },
      { key: "sigma", min: 0, max: 4, step: 0.1, name: "σ (Gaussian before Canny)" },
      { key: "canny_low", min: 0, max: 495, step: 5, name: "$T_{L}$ (Canny low)" },
      { key: "canny_high", min: 5, max: 500, step: 5, name: "$T_{H}$ (Canny high)" },
      { key: "roi_top", min: 0, max: 0.9, step: 0.01, name: "ROI top (× H from the top)" },
      { key: "roi_top_width", min: 0.02, max: 1, step: 0.01, name: "ROI top width (× W)" },
      { key: "roi_bottom_width", min: 0.1, max: 1, step: 0.01, name: "ROI bottom width (× W)" },
      { key: "roi_center", min: 0, max: 1, step: 0.01, name: "ROI centre (× W)" },
      { key: "votes", min: 5, max: 300, step: 5, name: "Votes needed (PHT)" },
      { key: "min_length", min: 5, max: 300, step: 5, name: "Min length (px)" },
      { key: "max_gap", min: 0, max: 200, step: 1, name: "Max gap (px)" },
      { key: "min_slope", min: 0, max: 5, step: 0.05, name: "$|m|_{\\min}$ (flatter is dropped)" },
      { key: "max_slope", min: 0.5, max: 10, step: 0.1, name: "$|m|_{\\max}$ (steeper is dropped)" },
    ],
    describe: "Road lane detection in five steps (Bayındır 2025, §2.6.1): HSV yellow/white threshold, Gaussian + Canny, a trapezoid region of interest, the probabilistic Hough transform, then a slope filter and a least-squares line for the left and the right lane. Use Show to look at each step.",
  },
  histogram_equalization: {
    label: "Histogram equalization", heavy: true, backendOnly: true,
    sliders: [],
    describe: "Maps each level through the cumulative histogram, so the levels spread over 0–255 and the cumulative histogram of the result is close to a straight line (Gonzalez–Woods 3.3.1). The histograms appear under the images.",
  },
  histogram_matching: {
    label: "Histogram matching", heavy: true, backendOnly: true,
    sliders: [
      { key: "mean", min: 0, max: 255, step: 1, name: "μ (mean of the wanted histogram)" },
      { key: "std", min: 1, max: 128, step: 1, name: "σ (spread of the wanted histogram)" },
    ],
    describe: "Histogram specification (Gonzalez–Woods 3.3.2): equalize the input, then map back through the inverse of the wanted histogram's cumulative sum. The wanted histogram is a Gaussian or the histogram of a reference image; it is drawn dashed under the result.",
  },
  color_space: {
    label: "Color spaces", heavy: true, backendOnly: true,
    sliders: [],
    describe: "Shows one channel of HSV or YCbCr (Gonzalez–Woods, Ch. 6): as a gray image, in false colour (H, Cb, Cr), or as its Fourier spectrum. Y carries the detail; Cb and Cr are smooth, which is why JPEG stores them at half resolution.",
  },
  edge_detection: {
    label: "Edge detection", heavy: true, backendOnly: true,
    sliders: [
      { key: "sigma", min: 0, max: 4, step: 0.1, name: "σ (Gaussian)", methods: ["sobel", "prewitt", "roberts", "log", "canny"] },
      { key: "threshold", min: 1, max: 600, step: 1, name: "$T$ (threshold)", methods: ["sobel", "prewitt", "roberts", "log"] },
      { key: "canny_low", min: 0, max: 495, step: 5, name: "$T_{L}$ (Canny low)", methods: ["canny"] },
      { key: "canny_high", min: 5, max: 500, step: 5, name: "$T_{H}$ (Canny high)", methods: ["canny"] },
    ],
    describe: "Five classical edge detectors, no learning. The buttons pick the method; the formula and the sliders follow it.",
  },
  corner_detection: {
    label: "Corner detection", heavy: true, backendOnly: true,
    sliders: [
      { key: "sigma", min: 0.5, max: 4, step: 0.1, name: "σ (Gaussian window)" },
      { key: "k", min: 0.01, max: 0.1, step: 0.01, name: "k (Harris constant)" },
      { key: "quality", min: 0.01, max: 0.5, step: 0.01, name: "Quality (× strongest response)" },
      { key: "nms_size", min: 3, max: 21, step: 2, name: "NMS window" },
      { key: "max_corners", min: 10, max: 500, step: 10, name: "Maximum corners" },
    ],
    describe: "Harris–Stephens corner detector. Sobel gradients form a Gaussian-smoothed 2 × 2 matrix; positive local maxima of R are marked in green. Quality is relative to the strongest response, so it adapts to image contrast.",
  },
  keypoint_detection: {
    label: "Keypoint detection", heavy: true, backendOnly: true,
    sliders: [
      { key: "threshold", min: 0.0001, max: 0.01, step: 0.0001, digits: 4, name: "T (detector response)", methods: ["kaze", "akaze"] },
      { key: "hessian_threshold", min: 10, max: 5000, step: 10, name: "T (det H)", methods: ["surf"] },
      { key: "octaves", min: 1, max: 6, step: 1, name: "Octaves", methods: ["kaze", "akaze", "surf"] },
      { key: "octave_layers", min: 1, max: 8, step: 1, name: "Sub-levels per octave", methods: ["kaze", "akaze"] },
      { key: "surf_layers", min: 1, max: 6, step: 1, name: "Searched filter sizes per octave", methods: ["surf"] },
      { key: "scale_factor", min: 1.01, max: 2, step: 0.01, digits: 2, name: "Pyramid scale factor", methods: ["orb"] },
      { key: "n_levels", min: 1, max: 16, step: 1, name: "Pyramid levels", methods: ["orb"] },
      { key: "fast_threshold", min: 0, max: 255, step: 1, name: "FAST intensity threshold", methods: ["orb"] },
      { key: "contrast_threshold", min: 0.001, max: 0.2, step: 0.001, digits: 3, name: "C (contrast threshold)", methods: ["sift"] },
      { key: "edge_threshold", min: 1, max: 100, step: 1, name: "r (edge threshold; larger keeps more)", methods: ["sift"] },
      { key: "sift_sigma", min: 0.5, max: 5, step: 0.1, name: "σ₀ (Gaussian at octave 0)", methods: ["sift"] },
      { key: "sift_octave_layers", min: 1, max: 8, step: 1, name: "Layers per octave (SIFT)", methods: ["sift"] },
      { key: "max_keypoints", min: 10, max: 2000, step: 10, name: "Keypoints to draw (strongest)", methods: ["kaze", "akaze", "orb", "sift", "surf"] },
    ],
    describe: "Classical keypoint detectors, no machine learning. Each circle is one keypoint: its radius follows the scale, the red line its orientation, and the colour the octave (green, blue, yellow, magenta, cyan, orange).",
  },
};

// The tools panel first lists these groups (the plan's feature groups,
// Table 1); choosing one shows its tools.
const CATEGORIES = [
  {
    id: "basic", label: "Basic tools",
    tools: ["crop", "resize", "grayscale", "color_space", "brightness", "contrast",
      "histogram_equalization", "histogram_matching", "gaussian_blur", "sharpen"],
  },
  {
    id: "noise", label: "Noise",
    tools: [
      "salt_pepper_noise", "quantization_noise", "rayleigh_noise", "uniform_noise",
      "exponential_noise", "gamma_noise", "poisson_noise", "periodic_noise",
    ],
  },
  {
    id: "filters", label: "Filters",
    tools: [
      "arithmetic_mean", "geometric_mean", "harmonic_mean",
      "median", "minimum", "maximum", "midpoint", "alpha_trimmed_mean", "adaptive_median",
    ],
  },
  {
    id: "frequency", label: "Frequency domain",
    tools: ["spectrum", "lowpass", "highpass", "high_boost", "high_freq_emphasis", "band_reject", "band_pass", "notch", "wiener", "kalman"],
  },
  {
    id: "denoise", label: "Denoise",
    tools: ["denoise_salt_pepper", "denoise_poisson", "denoise_quantization", "denoise_uniform",
      "denoise_gaussian", "denoise_rayleigh", "denoise_exponential", "denoise_gamma"],
  },
  {
    id: "advanced", label: "Advanced tools",
    tools: ["line_detection", "lane_detection", "edge_detection", "corner_detection", "keypoint_detection"],
  },
];

// 20 x 20 line icons drawn with currentColor
const svgProps = {
  width: 20, height: 20, viewBox: "0 0 20 20", fill: "none", stroke: "currentColor",
  strokeWidth: 1.6, strokeLinecap: "round", strokeLinejoin: "round", "aria-hidden": true,
};
const ICONS = {
  // three sliders
  basic: (
    <svg {...svgProps}>
      <path d="M3 5h14M3 10h14M3 15h14" />
      <circle cx="7" cy="5" r="1.8" fill="var(--panel)" />
      <circle cx="13" cy="10" r="1.8" fill="var(--panel)" />
      <circle cx="9" cy="15" r="1.8" fill="var(--panel)" />
    </svg>
  ),
  // scattered pixels
  noise: (
    <svg {...svgProps}>
      <rect x="3" y="3" width="14" height="14" rx="2.5" />
      <path d="M7 7h.01M12 6.5h.01M9.5 10h.01M6.5 13h.01M13 13.5h.01M14 9.5h.01" strokeWidth="2.4" />
    </svg>
  ),
  // funnel
  filters: (
    <svg {...svgProps}>
      <path d="M3.5 4h13l-5 6.2V16l-3-1.5v-4.3z" />
    </svg>
  ),
  // a sine wave
  frequency: (
    <svg {...svgProps}>
      <path d="M2.5 10c1.6-5 3.4-5 5 0s3.4 5 5 0 3.4-5 5 0" />
    </svg>
  ),
  denoise: (
    <svg {...svgProps}>
      <path d="M4 10h12M10 4v12" />
      <circle cx="10" cy="10" r="6.5" />
    </svg>
  ),
  // a line through two corner points
  advanced: (
    <svg {...svgProps}>
      <path d="M3.5 16.5L16.5 3.5" />
      <circle cx="3.5" cy="16.5" r="1.8" fill="var(--panel)" />
      <circle cx="16.5" cy="3.5" r="1.8" fill="var(--panel)" />
    </svg>
  ),
  menu: (
    <svg {...svgProps}>
      <path d="M3.5 5.5h13M3.5 10h13M3.5 14.5h13" />
    </svg>
  ),
  back: (
    <svg {...svgProps}>
      <path d="M16 10H4.5M9 5l-5 5 5 5" />
    </svg>
  ),
  chevron: (
    <svg {...svgProps} width={16} height={16}>
      <path d="M8 5l5 5-5 5" />
    </svg>
  ),
};

// Line detection methods: name in the menu, what the response view shows,
// and a short explanation under the menu.
const LINE_METHODS = {
  masks: {
    label: "G&W line masks", short: "masks", response: "Mask response",
    hint: "Four 3×3 masks from Gonzalez–Woods, one per direction. A pixel is on a line if its mask response R reaches T. With all directions, the colour shows which mask won.",
  },
  sht: {
    label: "Standard Hough (SHT)", short: "SHT", response: "Canny edges",
    hint: "Every Canny edge pixel votes for all lines through it in (ρ, θ) space; the strongest peaks are drawn as infinite lines. The Hough space view shows the votes.",
  },
  pht: {
    label: "Probabilistic Hough (PHT)", short: "PHT", response: "Canny edges",
    hint: "OpenCV's progressive probabilistic Hough: random edge points vote, and only the segments the edges cover are returned. The classic lane-detection method.",
  },
  lsd: {
    label: "Line Segment Detector (LSD)", short: "LSD", response: "Gradient magnitude",
    hint: "OpenCV's LSD: grows regions of pixels whose gradient has the same direction and keeps only segments that are unlikely to occur by chance (NFA ≤ 1). Needs no thresholds.",
  },
  edlines: {
    label: "EDLines", short: "EDLines", response: "Gradient magnitude",
    hint: "OpenCV contrib's EDLines: links edge chains from anchor points, fits segments by least squares and validates them like LSD. Fast; used in robotics and SLAM.",
  },
  hessian: {
    label: "Hessian ridges (Steger)", short: "Hessian", response: "Ridge strength",
    hint: "Steger's method: the Hessian of the smoothed image finds thin bright or dark lines, curved ones too, at their sub-pixel centre. Set σ to about the line half-width.",
  },
};

// G&W masks as TeX matrices; y points down, so +45° (/) has 2s on the anti-diagonal
const LINE_MASKS_TEX = {
  horizontal: "-1&-1&-1\\\\ 2&2&2\\\\ -1&-1&-1",
  vertical: "-1&2&-1\\\\ -1&2&-1\\\\ -1&2&-1",
  plus45: "-1&-1&2\\\\ -1&2&-1\\\\ 2&-1&-1",
  minus45: "2&-1&-1\\\\ -1&2&-1\\\\ -1&-1&2",
};

// Lane detection: the five steps of Bayındır (2025), Sec. 2.6.1, as Show options
const LANE_VIEWS = {
  image: { label: "5 · Lanes on the image", hint: "Slope filter and regression: segments with m < 0 form the left lane, m > 0 the right lane, flat and vertical ones are dropped, and one line x = ay + b per lane is fitted to the rest." },
  threshold: { label: "1 · Yellow / white threshold", hint: "HSV mask: yellow (hue range, enough saturation and value) or white (little saturation, bright). Only these pixels keep their gray level." },
  edges: { label: "2 · Gaussian + Canny edges", hint: "The thresholded gray image is smoothed with a Gaussian and its edges are found with Canny." },
  roi: { label: "3 · Edges inside the ROI", hint: "Lane lines lie in the lower part of the picture: only edges inside the green trapezoid are kept." },
  hough: { label: "4 · Hough segments", hint: "OpenCV's probabilistic Hough transform on those edges; the segments are drawn in red, before any slope filtering." },
};

const EDGE_METHODS = {
  sobel: {
    short: "Sobel", response: "Gradient magnitude",
    hint: "A 3×3 gradient. The centre pixel is weighted twice, which smooths a little. A pixel is an edge where the magnitude M reaches T. Nothing thins the result, so an edge stays a few pixels wide.",
  },
  prewitt: {
    short: "Prewitt", response: "Gradient magnitude",
    hint: "The same 3×3 gradient as Sobel, but every neighbour counts the same. A little more sensitive to noise; useful next to Sobel to see what the extra centre weight does.",
  },
  roberts: {
    short: "Roberts", response: "Gradient magnitude",
    hint: "2×2 diagonal differences, the smallest mask there is. Fast, and the most sensitive to noise: compare it with Sobel on a noisy picture, with σ at 0.",
  },
  log: {
    short: "LoG", response: "Laplacian magnitude",
    hint: "Laplacian of a Gaussian (Marr–Hildreth). An edge is a zero crossing of that result whose slope reaches T. It uses the second derivative, not the gradient, so it behaves differently from the three above.",
  },
  canny: {
    short: "Canny", response: "Gradient magnitude",
    hint: "Canny’s detector. A Gaussian attenuates noise, Sobel supplies the magnitude M and the direction α, non-maximum suppression keeps M only at a local maximum along α, and hysteresis accepts $M \\ge T_{H}$ outright while keeping $T_{L} \\le M < T_{H}$ only when it connects to a strong edge.",
  },
};

// Keypoint detectors: button label, the full name and a short explanation.
const KEYPOINT_METHODS = {
  kaze: {
    short: "KAZE", label: "KAZE",
    hint: "Alcantarilla et al. (2012), OpenCV. Builds a nonlinear scale space: diffusion smooths inside regions but stops at edges, so detail is kept at coarse scales. Keypoints are maxima of the scale-normalised determinant of the Hessian. Accurate, but computationally expensive.",
  },
  akaze: {
    short: "AKAZE", label: "Accelerated-KAZE",
    hint: "Alcantarilla et al. (2013), OpenCV. The same nonlinear scale space as KAZE, solved with Fast Explicit Diffusion, and the same Hessian detector: similar keypoints, many times faster. A common choice for real-time matching.",
  },
  orb: {
    short: "ORB", label: "Oriented FAST and Rotated BRIEF",
    hint: "Rublee et al. (2011), OpenCV. Detects FAST corners in an image pyramid, ranks them by Harris or FAST response and finds orientation from intensity-centroid moments. A fast multiscale detector, but not the same scale-space model as SIFT. Usually the lighter choice for Camera.",
  },
  sift: {
    short: "SIFT", label: "Scale-Invariant Feature Transform",
    hint: "Lowe (2004), OpenCV. Finds 3-D extrema of a Difference-of-Gaussian scale space, removes weak and edge-like responses and assigns a dominant gradient orientation. OpenCV chooses the octave count from the image size. More computationally demanding than ORB on live frames.",
  },
  surf: {
    short: "SURF", label: "SURF (Fast-Hessian)",
    hint: "Bay et al. (2008), written in this project with NumPy (OpenCV's SURF is patented and missing from its pip builds). Box filters on an integral image approximate the Hessian at any scale for the same cost; maxima of det H over x, y and scale are refined to sub-pixel. Orientation from Haar wavelets in a sliding 60° window.",
  },
};

// tools not implemented in imageOps.js: preview comes from the backend and
// the tool is disabled while the backend is offline
const BACKEND_ONLY = new Set(
  Object.entries(TOOLS).filter(([, v]) => v.backendOnly).map(([k]) => k)
);

// noise tools whose params carry a seed
const NOISE_TOOLS = new Set([
  "salt_pepper_noise", "rayleigh_noise", "uniform_noise", "exponential_noise", "gamma_noise",
  "poisson_noise",
]);

const newSeed = () => Math.floor(Math.random() * 2 ** 32);

// The working session (image id, applied steps, the open tool with its
// unapplied values, the Ask AI panel) is kept in this tab's sessionStorage.
// When the browser reloads the tab, for example after Edge put it to sleep,
// the image is fetched from the backend again and the steps are re-applied;
// if the backend restarted meanwhile, the image is uploaded again (see
// uploadAgain). The Ask AI conversation is kept by Assistant.jsx. Storage
// can be unavailable; then nothing is saved and the app works as before.
const SESSION_KEY = "imagelab-session";

function readSession() {
  try {
    return JSON.parse(sessionStorage.getItem(SESSION_KEY) || "null");
  } catch {
    return null;
  }
}

function writeSession(value) {
  try {
    if (value) sessionStorage.setItem(SESSION_KEY, JSON.stringify(value));
    else sessionStorage.removeItem(SESSION_KEY);
  } catch { /* storage unavailable */ }
}

const newChatKey = () => Math.random().toString(36).slice(2, 10);

// The image of a saved session uploaded again (the backend forgot it):
// a built-in sample from its file, the synthetic sample by drawing it
// again, a user's file from IndexedDB. null if there is no way.
async function uploadAgain(saved) {
  if (saved.origin === "synthetic") return uploadSample(sampleImage());
  const sample = BUILTIN_SAMPLES.find((x) => x.id === saved.sampleId);
  if (sample) return uploadFromUrl(sample.url, sample.file);
  const file = await keptOriginalFile();
  return file ? upload(file) : null;
}

// Bring back the reference images of histogram matching after a reload:
// fetch them from the backend, or upload a built-in sample again (adding
// old id -> new id to ids). Returns the ids that could not be restored.
async function restoreReferences(saved, ids, original) {
  const labels = saved.refLabels || {};
  const wanted = new Set();
  for (const op of [...(saved.ops || []), ...(saved.redo || []), { type: saved.tool, params: saved.params }]) {
    if (op?.type === "histogram_matching" && op.params?.target === "image" && op.params.reference_id) {
      wanted.add(op.params.reference_id);
    }
  }
  const missing = new Set();
  for (const ref of wanted) {
    const label = labels[ref] || "reference image";
    if (ids.has(ref)) { // the image being edited, uploaded again
      referenceImages.set(ids.get(ref), { image: original, label });
      continue;
    }
    const image = await fetchOriginal(ref);
    if (image) {
      referenceImages.set(ref, { image, label });
      continue;
    }
    const sample = BUILTIN_SAMPLES.find((x) => x.label === label);
    if (sample) {
      const again = await uploadFromUrl(sample.url, sample.file);
      ids.set(ref, again.imageId);
      referenceImages.set(again.imageId, { image: again.image, label });
    } else {
      missing.add(ref);
    }
  }
  return missing;
}

// The params of an Ask AI suggestion, ready for a tool's controls: the tool's
// defaults, then the suggested values kept inside the sliders' range and step.
// A matching reference given by name is uploaded first, or is the image being
// edited (source). Used by Edit, Compare and Camera; throws if the reference
// cannot be loaded.
async function suggestionParams(s, img, source = null) {
  const spec = TOOLS[s.type];
  const { reference, ...suggested } = s.params || {};
  const p = { ...defaultParams(s.type, img), ...suggested };
  if (s.type === "histogram_matching" && p.target === "image") {
    Object.assign(p, await referenceParams(reference, source));
  }
  for (const sl of spec?.sliders || []) {
    if (typeof p[sl.key] !== "number") continue;
    const stepped = Math.round((p[sl.key] - sl.min) / sl.step) * sl.step + sl.min;
    p[sl.key] = Math.min(sl.max, Math.max(sl.min, +stepped.toFixed(6)));
  }
  return p;
}

function remapReference(op, ids) {
  const ref = op.params?.reference_id;
  if (op.type !== "histogram_matching" || !ids.has(ref)) return op;
  return { ...op, params: { ...op.params, reference_id: ids.get(ref) } };
}

// tools that have no "do nothing" value: show their default effect on open
const PREVIEW_ON_OPEN = new Set([
  "color_space", "histogram_equalization", "histogram_matching", "gaussian_blur", "sharpen", "median",
  "arithmetic_mean", "geometric_mean", "harmonic_mean",
  "minimum", "maximum", "midpoint", "alpha_trimmed_mean", "adaptive_median",
  "salt_pepper_noise", "quantization_noise", "rayleigh_noise", "uniform_noise",
  "exponential_noise", "gamma_noise", "poisson_noise",
  "band_reject", "band_pass", "wiener", "kalman",
  "lowpass", "highpass", "high_boost", "high_freq_emphasis", "notch", "spectrum", "periodic_noise",
  "denoise_salt_pepper", "denoise_poisson", "denoise_quantization", "denoise_uniform",
  "denoise_gaussian", "denoise_rayleigh", "denoise_exponential", "denoise_gamma",
]);

// "Apply to": these tools can work on the YCbCr luma Y or the HSV value V
// only, keeping the colour (the same list as CHANNEL_OPS in backend/app/schemas.py)
const CHANNEL_TOOLS = new Set([
  "brightness", "contrast", "gaussian_blur", "sharpen",
  "histogram_equalization", "histogram_matching",
  "median", "arithmetic_mean", "geometric_mean", "harmonic_mean", "minimum", "maximum",
  "midpoint", "alpha_trimmed_mean", "adaptive_median",
  "salt_pepper_noise", "quantization_noise", "rayleigh_noise", "uniform_noise",
  "exponential_noise", "gamma_noise", "poisson_noise",
  "band_reject", "band_pass", "wiener", "kalman",
  // spectrum is not here: it has no "apply to" (it works on the luma only)
  "lowpass", "highpass", "high_boost", "high_freq_emphasis", "notch", "periodic_noise",
  "denoise_salt_pepper", "denoise_uniform", "denoise_quantization", "denoise_poisson",
  "denoise_gaussian", "denoise_rayleigh", "denoise_exponential", "denoise_gamma",
]);
const APPLY_TO = {
  rgb: { label: "RGB", long: "each of R, G, B" },
  y: { label: "Y (YCbCr)", long: "the luma Y only" },
  v: { label: "V (HSV)", long: "the value V only" },
};
const COLOR_CHANNELS = {
  hsv: [["h", "H (hue)"], ["s", "S (saturation)"], ["v", "V (value)"]],
  ycbcr: [["y", "Y (luma)"], ["cb", "Cb (blue difference)"], ["cr", "Cr (red difference)"]],
};

// the tools that show histograms under the images
const HIST_TOOLS = new Set(["histogram_equalization", "histogram_matching"]);

// the tooltip of the Ask AI button, per view
const ASK_AI_TITLE = {
  edit: "Ask AI which tool fits this image",
  compare: "Ask AI which card works best",
  camera: "Ask AI about your live picture",
};

// Reference images of histogram matching, by their image_id on the backend:
// { image, label }, kept for this page so the wanted histogram can be drawn.
const referenceImages = new Map();
const ORIGINAL_REFERENCE = "Original image";

// The params of a matching reference given by name: "original" (the image
// being edited) or a built-in sample's id, as the Ask AI suggestions and the
// reference menu name it. A sample is uploaded like any image.
async function referenceParams(name, source) {
  if (name === "original") {
    if (!source?.imageId) throw new Error("There is no original image to use as the reference.");
    referenceImages.set(source.imageId, { image: source.image, label: ORIGINAL_REFERENCE });
    return { target: "image", reference_id: source.imageId, reference_label: ORIGINAL_REFERENCE };
  }
  const sample = BUILTIN_SAMPLES.find((x) => x.id === name);
  if (!sample) throw new Error(`Unknown reference image "${name}".`);
  const { imageId, image } = await uploadFromUrl(sample.url, sample.file);
  referenceImages.set(imageId, { image, label: sample.label });
  return { target: "image", reference_id: imageId, reference_label: sample.label };
}

// these recompute only when Apply is pressed, never on a slider change.
// Applying the same one again replaces the last step instead of stacking.
const APPLY_ONLY = new Set(["line_detection", "lane_detection", "edge_detection", "corner_detection", "keypoint_detection"]);

function defaultParams(tool, img) {
  const w = img ? img.width : 1, h = img ? img.height : 1;
  switch (tool) {
    case "color_space": return { space: "ycbcr", channel: "y", view: "channel" };
    case "histogram_equalization": return {};
    case "histogram_matching": return { target: "gaussian", mean: 128, std: 40 };
    case "crop":
      return { x: Math.round(w * 0.1), y: Math.round(h * 0.1), width: Math.max(1, Math.round(w * 0.8)), height: Math.max(1, Math.round(h * 0.8)) };
    case "resize": return { width: w, height: h, method: "bilinear", lock: true };
    case "brightness": return { beta: 0 };
    // start at the image's own range: applying stretches it to [0, 255]
    case "contrast": {
      const [r_min, r_max] = img ? rgbRange(img) : [0, 255];
      return { r_min, r_max };
    }
    case "gaussian_blur": return { sigma: 1.5 };
    case "sharpen": return { amount: 1, sigma: 1.5 };
    case "median": return { size: 3 };
    case "arithmetic_mean":
    case "geometric_mean":
    case "harmonic_mean":
    case "minimum":
    case "maximum":
    case "midpoint": return { size: 3 };
    case "alpha_trimmed_mean": return { size: 3, d: 2 };
    case "adaptive_median": return { s_max: 7 };
    // every noise step gets its own random seed when the tool is selected;
    // the seed stays fixed while the user adjusts the other parameters
    case "salt_pepper_noise": return { p_pepper: 0.05, p_salt: 0.05, seed: newSeed() };
    case "quantization_noise": return { bits: 4 };
    case "rayleigh_noise": return { a: 0, b: 400, zero_mean: false, seed: newSeed() };
    case "exponential_noise": return { a: 0.05, zero_mean: false, seed: newSeed() };
    case "gamma_noise": return { nu: 10, seed: newSeed() };
    case "poisson_noise": return { kappa: 100, seed: newSeed() };
    case "uniform_noise": return { a: -20, b: 20, seed: newSeed() };
    case "band_reject":
    case "band_pass": return { c0: 0.25, width: 0.12, kind: "butterworth", n: 2 };
    case "lowpass":
    case "highpass": return { d0: 0.1, kind: "butterworth", n: 2, show: "image" };
    case "high_boost": return { d0: 0.05, k: 1.5, kind: "gaussian", n: 2, show: "image" };
    case "high_freq_emphasis": return { d0: 0.05, k1: 0.5, k2: 0.75, kind: "gaussian", n: 2, show: "image" };
    case "notch": return { freq_x: 20, freq_y: 0, radius: 4, kind: "butterworth", n: 2, mode: "reject", show: "image" };
    case "spectrum": return { view: "magnitude" };
    case "periodic_noise": return { amplitude: 30, freq_x: 20, freq_y: 0, phase: 0 };
    case "wiener": return { noise_std: 20 };
    case "kalman": return { q: 4, r: 80 };
    case "denoise_salt_pepper":
    case "denoise_uniform":
    case "denoise_gamma": return { size: 3 };
    case "denoise_gaussian":
    case "denoise_rayleigh":
    case "denoise_exponential": return { noise_std: 15, size: 3 };
    case "denoise_poisson":
    case "denoise_quantization": return { sigma: 1 };
    case "corner_detection": return {
      show: "image", sigma: 1, k: 0.04, quality: 0.01, nms_size: 5, max_corners: 200,
    };
    case "keypoint_detection": return {
      method: "akaze", show: "image", style: "rich",
      threshold: 0.001, octave_layers: 4, diffusivity: "pm_g2",
      scale_factor: 1.2, n_levels: 8, fast_threshold: 20, score_type: "harris",
      contrast_threshold: 0.04, edge_threshold: 10, sift_sigma: 1.6, sift_octave_layers: 3,
      hessian_threshold: 400, surf_layers: 2,
      octaves: 4, upright: false, max_keypoints: 500,
    };
    case "line_detection": return {
      method: "sht", show: "image",
      sigma: 1.4, canny_low: 50, canny_high: 150, vote_threshold: 0.15, max_lines: 10,
      votes: 80, max_gap: 10, min_length: 40,
      direction: "all", polarity: "bright", threshold: 300,
      hessian_sigma: 2, ridge_threshold: 8,
    };
    case "edge_detection": return {
      method: "canny", show: "edges", sigma: 1.4, canny_low: 50, canny_high: 150, threshold: 80,
    };
    case "lane_detection": return {
      show: "image", yellow: true, white: true,
      yellow_h_min: 30, yellow_h_max: 70, yellow_s_min: 0.35, yellow_v_min: 100,
      white_s_max: 0.2, white_v_min: 200,
      sigma: 1.4, canny_low: 50, canny_high: 150,
      roi_top: 0.6, roi_top_width: 0.2, roi_bottom_width: 1, roi_center: 0.5,
      votes: 30, min_length: 30, max_gap: 20, min_slope: 0.4, max_slope: 3,
    };
    default: return {};
  }
}

function isNeutral(tool, p, img) {
  if (!img) return true;
  if (tool === "brightness") return p.beta === 0;
  if (tool === "contrast") return p.r_min === 0 && p.r_max === 255;
  if (tool === "resize") return p.width === img.width && p.height === img.height;
  if (tool === "crop") return p.x === 0 && p.y === 0 && p.width === img.width && p.height === img.height;
  if (tool === "salt_pepper_noise") return p.p_pepper === 0 && p.p_salt === 0;
  if (tool === "quantization_noise") return p.bits === 8;
  if (tool === "wiener") return p.noise_std === 0;
  if (tool === "sharpen") return p.amount === 0;
  return false;
}

// parameters sent to the backend (UI-only fields removed)
function opParams(tool, p) {
  if (tool === "resize") return { width: p.width, height: p.height, method: p.method };
  const { apply_to: _target, reference_label: _label, ...rest } = p;
  if (tool === "histogram_matching" && rest.target !== "image") delete rest.reference_id;
  return rest;
}

// one step of the operation list; apply_to sits next to params, not in them
function makeOp(tool, p) {
  const op = { type: tool, params: opParams(tool, p) };
  if (CHANNEL_TOOLS.has(tool) && p.apply_to && p.apply_to !== "rgb") op.apply_to = p.apply_to;
  return op;
}

const fmt = (v, d = 2) => Number(v).toFixed(d);
const clampInt = (v, lo, hi) => Math.min(Math.max(Math.round(Number(v) || 0), lo), hi);

function MathTex({ tex, display = false, inline = false }) {
  const ref = useRef(null);
  const html = useMemo(
    () => katex.renderToString(tex, { throwOnError: false, displayMode: display, strict: "ignore" }),
    [tex, display],
  );
  // The tools panel is narrow: shrink a long formula until it fits,
  // down to 60% of the normal size, before the browser paints it.
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el || inline) return;
    el.style.fontSize = "";
    const scale = el.clientWidth / el.scrollWidth;
    if (scale < 1) el.style.fontSize = `${Math.max(0.6, scale * 0.98)}em`;
  }, [html, inline]);
  return <span ref={ref} className={inline ? "math-inline" : "math"} dangerouslySetInnerHTML={{ __html: html }} />;
}

// Plain sentences may contain $...$ fragments, rendered as inline math.
function TexBits({ text }) {
  const parts = String(text).split(/(\$[^$]+\$)/g);
  return parts.map((part, i) => (
    part.startsWith("$") && part.endsWith("$")
      ? <MathTex key={i} tex={part.slice(1, -1)} inline />
      : <span key={i}>{part}</span>
  ));
}

// The plan's equation for each tool, with the current parameter values.
function formulaTex(tool, params, img) {
  const W = img ? img.width : 0, H = img ? img.height : 0;
  const win = `${params.size}\\times${params.size}`;
  switch (tool) {
    case "crop":
      return `g(x,y)=f(x+${params.x},\\,y+${params.y}),\\quad 0\\le x<${params.width},\\; 0\\le y<${params.height}`;
    case "resize":
      return params.method === "nearest"
        ? `\\begin{aligned} g(x',y')&=f(\\mathrm{round}(x),\\mathrm{round}(y))\\\\ x&=(x'+\\tfrac12)\\cdot\\frac{${W}}{${params.width}}-\\tfrac12 \\end{aligned}`
        : `\\begin{aligned} x&=(x'+\\tfrac12)\\cdot\\frac{${W}}{${params.width}}-\\tfrac12\\\\ y&=(y'+\\tfrac12)\\cdot\\frac{${H}}{${params.height}}-\\tfrac12 \\end{aligned}`;
    case "grayscale":
      return `Y=0.299R+0.587G+0.114B`;
    case "brightness": {
      const sign = params.beta < 0 ? "-" : "+";
      return `g(x,y)=\\mathrm{clip}\\bigl(f(x,y)${sign}${Math.abs(params.beta)}\\bigr)`;
    }
    // the output range is the full scale: s_min = 0, s_max = 255
    case "contrast":
      return `\\begin{aligned} s=T(r)&=\\frac{s_{\\max}-s_{\\min}}{r_{\\max}-r_{\\min}}\\cdot(r-r_{\\min})+s_{\\min}\\\\ r_{\\min}&=${params.r_min},\\; r_{\\max}=${params.r_max}\\\\ s_{\\min}&=0,\\; s_{\\max}=255 \\end{aligned}`;
    case "gaussian_blur": {
      const n = gaussianKernel(params.sigma).length;
      return `\\begin{aligned} w(s,t)&\\propto\\exp\\!\\left(-\\frac{s^{2}+t^{2}}{2\\sigma^{2}}\\right)\\\\ \\sigma&=${fmt(params.sigma, 1)},\\;\\text{window }${n}\\times${n} \\end{aligned}`;
    }
    case "sharpen":
      return `\\begin{aligned} g&=\\mathrm{clip}\\bigl(f+k(f-f\\ast G_{\\sigma})\\bigr)\\\\ k&=${fmt(params.amount, 1)},\\;\\sigma=${fmt(params.sigma, 1)} \\end{aligned}`;
    case "median":
      return `\\hat{f}(x,y)=\\mathrm{median}\\{g(s,t)\\},\\; S_{xy}=${win}`;
    case "arithmetic_mean":
      return `\\begin{aligned} \\hat{f}(x,y)&=\\frac{1}{mn}\\sum_{(s,t)\\in S_{xy}} g(s,t)\\\\ S_{xy}&=${win} \\end{aligned}`;
    case "geometric_mean":
      return `\\begin{aligned} \\hat{f}(x,y)&=\\exp\\!\\Bigl(\\frac{1}{mn}\\sum_{(s,t)\\in S_{xy}}\\ln\\bigl(g(s,t)+\\varepsilon\\bigr)\\Bigr)\\\\ S_{xy}&=${win} \\end{aligned}`;
    case "harmonic_mean":
      return `\\begin{aligned} \\hat{f}(x,y)&=\\frac{mn}{\\sum_{(s,t)\\in S_{xy}} 1/\\bigl(g(s,t)+\\varepsilon\\bigr)}\\\\ S_{xy}&=${win} \\end{aligned}`;
    case "minimum":
      return `\\hat{f}(x,y)=\\min_{(s,t)\\in S_{xy}} g(s,t),\\; S_{xy}=${win}`;
    case "maximum":
      return `\\hat{f}(x,y)=\\max_{(s,t)\\in S_{xy}} g(s,t),\\; S_{xy}=${win}`;
    case "midpoint":
      return `\\hat{f}(x,y)=\\tfrac{1}{2}\\Bigl[\\max_{(s,t)\\in S_{xy}} g(s,t)+\\min_{(s,t)\\in S_{xy}} g(s,t)\\Bigr],\\; S_{xy}=${win}`;
    case "alpha_trimmed_mean": {
      const mn = params.size * params.size;
      return `\\begin{aligned} \\hat{f}(x,y)&=\\frac{1}{mn-d}\\sum_{r=d/2+1}^{mn-d/2} g_{(r)}\\\\ mn&=${mn},\\; d=${params.d},\\; \\text{averaged: } ${mn - params.d} \\end{aligned}`;
    }
    case "adaptive_median":
      return `\\begin{aligned} &\\text{A: } z_{\\min}<z_{\\mathrm{med}}<z_{\\max}\\;\\Rightarrow\\;\\text{B}\\\\ &\\quad\\text{else grow the window, up to } S_{\\max}=${params.s_max}\\\\ &\\text{B: } z_{\\min}<z_{xy}<z_{\\max}\\;\\Rightarrow\\; z_{xy},\\;\\text{else } z_{\\mathrm{med}} \\end{aligned}`;
    case "salt_pepper_noise":
      return `\\begin{aligned} p(z)&=\\begin{cases} P_p=${fmt(params.p_pepper)} & z=0 \\\\ P_s=${fmt(params.p_salt)} & z=255 \\\\ 1-P_p-P_s & \\text{else}\\end{cases}\\\\ g&=\\begin{cases} 0 & u<P_p \\\\ 255 & P_p\\le u<P_p+P_s \\\\ f & \\text{else}\\end{cases}\\end{aligned}`;
    case "quantization_noise": {
      const delta = 255 / (2 ** params.bits - 1);
      return `\\begin{aligned} \\Delta&=\\dfrac{255}{2^{${params.bits}}-1}=${fmt(delta, 2)}\\\\ q(f)&=\\Delta\\cdot\\mathrm{round}(f/\\Delta)\\\\ \\sigma_e^{2}&\\approx\\Delta^{2}/12 \\end{aligned}`;
    }
    case "rayleigh_noise": {
      // plan 5.3.6: the positive noise mean brightens the image, the UI
      // must say so — show the live mean and standard deviation
      const mean = params.zero_mean ? 0 : params.a + Math.sqrt((Math.PI * params.b) / 4);
      const std = Math.sqrt((params.b * (4 - Math.PI)) / 4);
      const note = params.zero_mean ? "\\;\\text{(mean subtracted)}" : "";
      return `\\begin{aligned} p(z)&=\\frac{2}{b}(z-a)\\,e^{-(z-a)^{2}/b},\\; z\\ge a\\\\ g&=\\mathrm{clip}(f+z)\\\\ \\text{mean}&=${fmt(mean, 1)},\\;\\text{std}=${fmt(std, 1)}${note} \\end{aligned}`;
    }
    case "exponential_noise": {
      // plan 5.3.6: show the mean (1/a) that brightens the image
      const note = params.zero_mean ? "\\;\\text{(mean subtracted)}" : "";
      return `\\begin{aligned} p(z)&=a\\,e^{-az},\\; z\\ge 0\\\\ g&=\\mathrm{clip}(f+z)\\\\ \\text{mean}&=${fmt(params.zero_mean ? 0 : 1 / params.a, 1)},\\;\\text{std}=${fmt(1 / params.a, 1)}${note} \\end{aligned}`;
    }
    case "gamma_noise":
      return `\\begin{aligned} g&=f\\cdot S\\\\ p_S(s)&=\\frac{\\nu^{\\nu}}{\\Gamma(\\nu)}\\,s^{\\nu-1}e^{-\\nu s},\\; s\\ge 0\\\\ E[S]&=1,\\;\\mathrm{Var}(S)=1/\\nu=${fmt(1 / params.nu, 3)} \\end{aligned}`;
    case "poisson_noise": {
      // Var(g) = (L-1) f / κ: show the std it gives at mid-gray
      const std = Math.sqrt((255 * 128) / params.kappa);
      return `\\begin{aligned} K&\\sim\\mathrm{Poisson}(\\lambda),\\; P(K=k)=\\frac{e^{-\\lambda}\\lambda^{k}}{k!}\\\\ \\lambda&=\\kappa\\,\\frac{f}{L-1},\\quad g=(L-1)\\,\\frac{K}{\\kappa}\\\\ \\kappa&=${params.kappa},\\;\\text{std at } f=128\\text{: } ${fmt(std, 1)} \\end{aligned}`;
    }
    case "uniform_noise": {
      const std = (params.b - params.a) / Math.sqrt(12);
      return `\\begin{aligned} p(z)&=\\frac{1}{b-a},\\; ${params.a}\\le z\\le ${params.b}\\\\ g&=\\mathrm{clip}(f+z)\\\\ \\text{mean}&=${fmt((params.a + params.b) / 2, 1)},\\;\\text{std}=${fmt(std, 1)} \\end{aligned}`;
    }
    case "band_reject":
    case "band_pass": {
      const c0 = fmt(params.c0, 2);
      const w = fmt(params.width, 2);
      const prefix = tool === "band_pass"
        ? `H_{\\mathrm{BP}}&=1-H_{\\mathrm{BR}}\\\\ `
        : "";
      let hbr;
      if (params.kind === "ideal") {
        hbr = `H_{\\mathrm{BR}}&=\\begin{cases}0&D_0-W/2\\le D\\le D_0+W/2\\\\ 1&\\text{else}\\end{cases}`;
      } else if (params.kind === "gaussian") {
        hbr = `H_{\\mathrm{BR}}&=1-\\exp\\!\\Bigl(-\\tfrac12\\bigl[(D^{2}-D_0^{2})/(DW)\\bigr]^{2}\\Bigr)`;
      } else {
        hbr = `H_{\\mathrm{BR}}&=\\bigl(1+[DW/(D^{2}-D_0^{2})]^{2n}\\bigr)^{-1}`;
      }
      const extra = params.kind === "butterworth" ? `,\\; n=${params.n}` : "";
      return `\\begin{aligned} ${prefix}${hbr}\\\\ D_0&=${c0}\\,D_{\\max},\\; W=${w}\\,D_{\\max}${extra} \\end{aligned}`;
    }
    case "lowpass":
    case "highpass": {
      const prefix = tool === "highpass"
        ? `H_{\\mathrm{HP}}&=1-H_{\\mathrm{LP}}\\\\ `
        : "";
      let hlp;
      if (params.kind === "ideal") {
        hlp = `H_{\\mathrm{LP}}&=\\begin{cases}1&D\\le D_0\\\\ 0&D>D_0\\end{cases}`;
      } else if (params.kind === "gaussian") {
        hlp = `H_{\\mathrm{LP}}&=\\exp\\!\\bigl(-D^{2}/(2D_0^{2})\\bigr)`;
      } else {
        hlp = `H_{\\mathrm{LP}}&=\\bigl(1+(D/D_0)^{2n}\\bigr)^{-1}`;
      }
      const extra = params.kind === "butterworth" ? `,\\; n=${params.n}` : "";
      return `\\begin{aligned} ${prefix}${hlp}\\\\ D_0&=${fmt(params.d0, 2)}\\,D_{\\max}${extra} \\end{aligned}`;
    }
    case "high_boost":
    case "high_freq_emphasis": {
      // H_LP of the chosen kind (Tables 4.4-4.6), the H_HP = 1 - H_LP that the boost uses
      const hlp = params.kind === "ideal"
        ? `H_{\\mathrm{LP}}&=\\begin{cases}1&D\\le D_0\\\\ 0&D>D_0\\end{cases}`
        : params.kind === "gaussian"
          ? `H_{\\mathrm{LP}}&=\\exp\\!\\bigl(-D^{2}/(2D_0^{2})\\bigr)`
          : `H_{\\mathrm{LP}}&=\\bigl(1+(D/D_0)^{2n}\\bigr)^{-1}`;
      const extra = params.kind === "butterworth" ? `,\\; n=${params.n}` : "";
      const head = tool === "high_boost"
        ? `H&=1+k\\,H_{\\mathrm{HP}},\\quad k=${fmt(params.k, 1)}`
        : `H&=k_1+k_2\\,H_{\\mathrm{HP}},\\quad k_1=${fmt(params.k1, 2)},\\; k_2=${fmt(params.k2, 2)}`;
      return `\\begin{aligned} ${head}\\\\ H_{\\mathrm{HP}}&=1-H_{\\mathrm{LP}}\\\\ ${hlp}\\\\ D_0&=${fmt(params.d0, 2)}\\,D_{\\max}${extra} \\end{aligned}`;
    }
    case "notch": {
      let hk;
      if (params.kind === "ideal") {
        hk = `H_k&=\\begin{cases}0&D_k\\le D_0\\\\ 1&\\text{else}\\end{cases}`;
      } else if (params.kind === "gaussian") {
        hk = `H_k&=1-\\exp\\!\\bigl(-D_k^{2}/(2D_0^{2})\\bigr)`;
      } else {
        hk = `H_k&=\\bigl(1+(D_0/D_k)^{2n}\\bigr)^{-1}`;
      }
      const pass = params.mode === "pass"
        ? `\\\\ H_{\\mathrm{NP}}&=1-H_{\\mathrm{NR}}`
        : "";
      const extra = params.kind === "butterworth" ? `,\\; n=${params.n}` : "";
      return `\\begin{aligned} ${hk}\\\\ H_{\\mathrm{NR}}&=H_k\\,H_{-k}${pass}\\\\ D_{\\pm k}&=\\sqrt{(u\\mp u_0)^{2}+(v\\mp v_0)^{2}},\\; u_0=${params.freq_x},\\; v_0=${params.freq_y},\\; D_0=${fmt(params.radius, 0)}${extra} \\end{aligned}`;
    }
    case "spectrum":
      return params.view === "phase"
        ? `\\begin{aligned} R&=\\mathrm{Re}\\,F,\\quad I=\\mathrm{Im}\\,F\\\\ \\varphi&=\\operatorname{atan2}(I,R)\\in[-\\pi,\\pi] \\end{aligned}`
        : `\\begin{aligned} |F|&=\\sqrt{R^{2}+I^{2}}\\\\ \\text{shown as }&\\log(1+|F|) \\end{aligned}`;
    case "periodic_noise":
      return `\\begin{aligned} \\eta(x,y)&=A\\sin\\!\\bigl(2\\pi(u_0x/N+v_0y/M)+\\varphi\\bigr)\\\\ g&=\\mathrm{clip}(f+\\eta)\\\\ A&=${params.amplitude},\\; u_0=${params.freq_x},\\; v_0=${params.freq_y},\\; \\varphi=${fmt(params.phase, 2)} \\end{aligned}`;
    case "wiener":
      return `\\begin{aligned} H_W&=\\frac{S_f}{S_f+S_\\eta},\\quad S_f\\approx\\max\\bigl(|G|^{2}-S_\\eta,0\\bigr)\\\\ S_\\eta&=MN\\sigma_\\eta^{2},\\; \\sigma_\\eta=${params.noise_std} \\end{aligned}`;
    case "kalman":
      return `\\begin{aligned} x_i&=x_{i-1}+w,\\; z_i=x_i+v\\\\ \\mathrm{Var}(w)&=q=${fmt(params.q, 1)},\\; \\mathrm{Var}(v)=r=${params.r} \\end{aligned}`;
    case "denoise_salt_pepper":
      return `\\hat{f}(x,y)=\\mathrm{median}\\{g(s,t)\\},\\; S_{xy}=${win}`;
    case "denoise_uniform":
      return `\\hat{f}(x,y)=\\tfrac12\\bigl(\\max g+\\min g\\bigr),\\; S_{xy}=${win}`;
    case "denoise_quantization":
      return `g=f\\ast G_{\\sigma},\\;\\sigma=${fmt(params.sigma, 1)}`;
    case "denoise_poisson":
      return `\\begin{aligned} v&=2\\sqrt{f+3/8}\\\\ g&=\\mathrm{clip}\\bigl((v\\ast G_{\\sigma})^{2}/4-3/8\\bigr)\\\\ \\sigma&=${fmt(params.sigma, 1)} \\end{aligned}`;
    case "denoise_gaussian": {
      const v = fmt(params.noise_std, 0);
      return `\\begin{aligned} \\hat{f}&=m_L+\\frac{\\max(\\sigma_L^{2}-\\sigma_\\eta^{2},0)}{\\sigma_L^{2}}\\,(g-m_L)\\\\ \\sigma_\\eta&=${v},\\; S_{xy}=${win} \\end{aligned}`;
    }
    case "denoise_rayleigh":
      return `\\begin{aligned} g'&=g-\\sigma_\\eta\\sqrt{\\pi/(4-\\pi)}\\\\ \\hat{f}&=\\mathrm{Wiener}(g',\\,\\sigma_\\eta),\\; S_{xy}=${win} \\end{aligned}`;
    case "denoise_exponential":
      return `\\begin{aligned} g'&=g-\\sigma_\\eta\\\\ \\hat{f}&=\\mathrm{Wiener}(g',\\,\\sigma_\\eta),\\; S_{xy}=${win} \\end{aligned}`;
    case "denoise_gamma":
      return `\\begin{aligned} \\hat{f}&=\\exp\\!\\Bigl(\\frac{1}{mn}\\sum_{S_{xy}}\\ln\\bigl(g+\\varepsilon\\bigr)\\Bigr)\\\\ S_{xy}&=${win} \\end{aligned}`;
    case "corner_detection":
      return `\\begin{aligned} M&=G_${fmt(params.sigma, 1)}*\\begin{bmatrix}I_x^2&I_xI_y\\\\I_xI_y&I_y^2\\end{bmatrix}\\\\ R&=\\det(M)-${fmt(params.k, 2)}\\,\\operatorname{tr}(M)^2\\\\ R&\\ge ${fmt(params.quality, 2)}\\max(R_+),\\quad \\mathrm{NMS}:\\ ${params.nms_size}\\times${params.nms_size} \\end{aligned}`;
    case "keypoint_detection": {
      if (params.method === "surf") {
        // octave 0's filter sizes; the outer two only bound the search
        const sizes = Array.from({ length: params.surf_layers + 2 }, (_, i) => 3 * (2 * (i + 1) + 1)).join(",\\,");
        return `\\begin{aligned} \\det H&=D_{xx}D_{yy}-(0.9\\,D_{xy})^{2}\\ge ${params.hessian_threshold}\\\\ L&=${sizes},\\ldots,\\quad s=1.2\\,L/9\\\\ &\\text{max of its 26 neighbours in }(x,y,L) \\end{aligned}`;
      }
      if (params.method === "orb") {
        const score = params.score_type === "harris" ? "Harris" : "FAST";
        return `\\begin{aligned} I_l&:\\ \\text{scale }${fmt(params.scale_factor, 2)}^{-l},\\quad l=0,\\ldots,${params.n_levels - 1}\\\\ \\mathrm{FAST}(I_l)&:\\ T_F=${params.fast_threshold},\\quad \\mathrm{score}=\\text{${score}}\\\\ m_{pq}&=\\sum_{x,y}x^p y^q I(x,y),\\quad \\theta=\\operatorname{atan2}(m_{01},m_{10}) \\end{aligned}`;
      }
      if (params.method === "sift") {
        const c = Number(params.contrast_threshold), layers = params.sift_octave_layers;
        return `\\begin{aligned} D(x,y,\\sigma)&=L(x,y,k\\sigma)-L(x,y,\\sigma),\\quad \\text{3-D extrema}\\\\ C_{\\mathrm{eff}}&=C/s=${fmt(c, 3)}/${layers}=${fmt(c / layers, 4)},\\quad |D(\\hat{x})|\\ge C_{\\mathrm{eff}}\\\\ \\frac{\\operatorname{tr}(H)^2}{\\det H}&<\\frac{(r+1)^2}{r},\\quad r=${params.edge_threshold},\\ \\sigma_0=${fmt(params.sift_sigma, 1)} \\end{aligned}`;
      }
      const g = {
        pm_g1: "g=\\exp\\bigl(-|\\nabla L_\\sigma|^{2}/k^{2}\\bigr)",
        pm_g2: "g=1/\\bigl(1+|\\nabla L_\\sigma|^{2}/k^{2}\\bigr)",
        weickert: "g=1-\\exp\\bigl(-3.315\\,k^{8}/|\\nabla L_\\sigma|^{8}\\bigr)",
        charbonnier: "g=1/\\sqrt{1+|\\nabla L_\\sigma|^{2}/k^{2}}",
      }[params.diffusivity];
      const solver = params.method === "kaze" ? "AOS" : "FED";
      return `\\begin{aligned} \\partial_t L&=\\operatorname{div}(g\\,\\nabla L)\\quad\\text{(${solver})}\\\\ ${g.replace("=", "&=")}\\\\ \\sigma^{2}(L_{xx}L_{yy}-L_{xy}^{2})&\\ge T=${fmt(params.threshold, 4)} \\end{aligned}`;
    }
    case "line_detection": {
      const canny = `\\text{edges}&=\\mathrm{Canny}\\bigl(G_{${fmt(params.sigma, 1)}}*f,\\;T_{L}=${params.canny_low},\\;T_{H}=${params.canny_high}\\bigr)`;
      switch (params.method) {
        case "masks": {
          const sign = params.polarity === "dark" ? "-" : "";
          const w = params.direction === "all"
            ? `&\\text{4 masks; the largest } ${sign}R \\text{ wins}`
            : `w&=\\begin{bmatrix}${LINE_MASKS_TEX[params.direction]}\\end{bmatrix}`;
          return `\\begin{aligned} R&=\\sum_{k=1}^{9} w_k z_k,\\quad \\text{line if } ${sign}R\\ge T=${params.threshold}\\\\ ${w} \\end{aligned}`;
        }
        case "sht": {
          const minVotes = Math.round(params.vote_threshold * Math.max(W, H));
          return `\\begin{aligned} \\rho&=x\\cos\\theta+y\\sin\\theta,\\quad -90^{\\circ}\\le\\theta<90^{\\circ}\\\\ A(\\rho,\\theta)&\\ge ${minVotes}\\;\\text{votes, up to ${params.max_lines} peaks}\\\\ ${canny} \\end{aligned}`;
        }
        case "pht":
          return `\\begin{aligned} \\rho&=x\\cos\\theta+y\\sin\\theta,\\quad \\text{random edge points vote}\\\\ A&\\ge ${params.votes},\\;\\ell\\ge ${params.min_length},\\;\\text{gap}\\le ${params.max_gap}\\;\\text{px}\\\\ ${canny} \\end{aligned}`;
        case "lsd":
          return `\\begin{aligned} \\theta&=\\arctan\\bigl(g_x/(-g_y)\\bigr),\\quad \\tau=22.5^{\\circ},\\; p=\\tau/\\pi\\\\ \\mathrm{NFA}&=(NM)^{5/2}\\,\\gamma\\sum_{j=k}^{n}\\binom{n}{j}p^{j}(1-p)^{n-j}\\le 1\\\\ \\ell&\\ge ${params.min_length}\\;\\text{px} \\end{aligned}`;
        case "edlines":
          return `\\begin{aligned} &\\text{anchors: peaks of } |\\nabla f|,\\ \\text{linked into chains}\\\\ &\\min_{a,b}\\textstyle\\sum_i (y_i-a x_i-b)^2,\\ \\text{error}\\le 1\\,\\text{px}\\\\ &\\mathrm{NFA}\\le 1,\\quad \\ell\\ge ${params.min_length}\\;\\text{px} \\end{aligned}`;
        case "hessian": {
          const cmp = params.polarity === "dark" ? "\\lambda>0" : "\\lambda<0";
          return `\\begin{aligned} H&=\\begin{bmatrix}r_{xx}&r_{xy}\\\\ r_{xy}&r_{yy}\\end{bmatrix},\\quad r=G_{${fmt(params.hessian_sigma, 1)}}*f\\\\ t&=-\\frac{r_x n_x+r_y n_y}{r_{xx}n_x^2+2r_{xy}n_xn_y+r_{yy}n_y^2}\\\\ |t\\,n_x|,|t\\,n_y|&\\le\\tfrac12,\\; ${cmp},\\; \\sigma^2|\\lambda|\\ge ${params.ridge_threshold} \\end{aligned}`;
        }
        default:
          return null;
      }
    }
    case "lane_detection": {
      const colours = [];
      if (params.yellow) {
        colours.push(`\\text{yellow: }&${params.yellow_h_min}^{\\circ}\\le H\\le ${params.yellow_h_max}^{\\circ},\\;S\\ge ${fmt(params.yellow_s_min, 2)},\\;V\\ge ${params.yellow_v_min}`);
      }
      if (params.white) {
        colours.push(`\\text{white: }&S\\le ${fmt(params.white_s_max, 2)},\\;V\\ge ${params.white_v_min}`);
      }
      return `\\begin{aligned} ${colours.join("\\\\ ")}\\\\ \\text{edges}&=\\mathrm{Canny}\\bigl(G_{${fmt(params.sigma, 1)}}*f_{\\text{mask}},\\;T_{L}=${params.canny_low},\\;T_{H}=${params.canny_high}\\bigr)\\\\ \\text{ROI}&:\\ \\text{trapezoid, top at }${fmt(params.roi_top, 2)}H\\\\ m&=\\frac{y_2-y_1}{x_2-x_1},\\;${fmt(params.min_slope, 2)}\\le|m|\\le ${fmt(params.max_slope, 1)},\\;\\text{left }m<0,\\text{ right }m>0\\\\ x&=a\\,y+b\\ \\text{(least squares per lane)} \\end{aligned}`;
    }
    case "histogram_equalization":
      return "s_k=T(r_k)=(L-1)\\sum_{j=0}^{k}p_r(r_j)=\\frac{255}{MN}\\sum_{j=0}^{k}n_j";
    case "histogram_matching": {
      const wanted = params.target === "image"
        ? "p_z=p_{\\text{ref}}"
        : `p_z(z)\\propto e^{-(z-${fmt(params.mean, 0)})^2/(2\\cdot ${fmt(params.std, 0)}^2)}`;
      return `\\begin{aligned} s_k&=T(r_k)=(L-1)\\textstyle\\sum_{j=0}^{k}p_r(r_j)\\\\ G(z_q)&=(L-1)\\textstyle\\sum_{i=0}^{q}p_z(z_i),\\quad ${wanted}\\\\ z_q&=G^{-1}(s_k)\\ \\text{(closest }G(z_q)\\text{)} \\end{aligned}`;
    }
    case "color_space": {
      if (params.view === "spectrum") {
        const c = { h: "H", s: "S", v: "V", y: "Y", cb: "C_b", cr: "C_r" }[params.channel];
        return `\\begin{aligned} F(u,v)&=\\sum_{x=0}^{M-1}\\sum_{y=0}^{N-1} f(x,y)\\,e^{-j2\\pi(ux/M+vy/N)},\\quad f=${c}\\\\ s(u,v)&=255\\,\\frac{\\log\\bigl(1+|F(u,v)|\\bigr)}{\\max \\log\\bigl(1+|F|\\bigr)} \\end{aligned}`;
      }
      if (params.space === "hsv") {
        if (params.channel === "h") {
          return "\\begin{aligned} C&=V-\\min(R,G,B),\\quad V=\\max(R,G,B)\\\\ H&=60^{\\circ}\\times\\begin{cases}\\frac{G-B}{C}\\bmod 6 & V=R\\\\ \\frac{B-R}{C}+2 & V=G\\\\ \\frac{R-G}{C}+4 & V=B\\end{cases} \\end{aligned}";
        }
        if (params.channel === "s") return "S=\\frac{V-\\min(R,G,B)}{V},\\quad V=\\max(R,G,B)";
        return "V=\\max(R,G,B)";
      }
      if (params.channel === "cb") return "C_b=128-0.168736\\,R-0.331264\\,G+0.5\\,B";
      if (params.channel === "cr") return "C_r=128+0.5\\,R-0.418688\\,G-0.081312\\,B";
      return "Y=0.299\\,R+0.587\\,G+0.114\\,B";
    }
    case "edge_detection": {
      const s = fmt(params.sigma, 1);
      const mask = (rows) => `\\begin{bmatrix}${rows}\\end{bmatrix}`;
      if (params.method === "prewitt") {
        return `\\begin{aligned} M&=|\\nabla(G_{${s}}*f)|,\\quad \\text{edge if }M\\ge T=${params.threshold}\\\\ w_x&=${mask("-1&0&1\\\\ -1&0&1\\\\ -1&0&1")},\\; w_y=${mask("-1&-1&-1\\\\ 0&0&0\\\\ 1&1&1")} \\end{aligned}`;
      }
      if (params.method === "roberts") {
        return `\\begin{aligned} M&=|\\nabla(G_{${s}}*f)|,\\quad \\text{edge if }M\\ge T=${params.threshold}\\\\ w_x&=${mask("1&0\\\\ 0&-1")},\\; w_y=${mask("0&1\\\\ -1&0")} \\end{aligned}`;
      }
      if (params.method === "log") {
        return `\\begin{aligned} r&=\\nabla^{2}(G_{${s}}*f)\\\\ \\text{edge if }&r\\text{ changes sign and }|r_a-r_b|\\ge T=${params.threshold} \\end{aligned}`;
      }
      if (params.method === "sobel") {
        return `\\begin{aligned} M&=|\\nabla(G_{${s}}*f)|,\\quad \\text{edge if }M\\ge T=${params.threshold}\\\\ w_x&=${mask("-1&0&1\\\\ -2&0&2\\\\ -1&0&1")},\\; w_y=${mask("-1&-2&-1\\\\ 0&0&0\\\\ 1&2&1")} \\end{aligned}`;
      }
      return `\\begin{aligned} M&=|\\nabla(G_{${s}}*f)|,\\quad \\alpha=\\angle\\nabla f\\\\ \\text{NMS: keep }M&\\text{ only at a local max along }\\alpha\\\\ M\\ge T_{H}=${params.canny_high}&\\ \\text{ or }\\ (T_{L}=${params.canny_low}\\le M<T_{H}\\ \\text{ and linked to a strong edge}) \\end{aligned}`;
    }
    default:
      return null;
  }
}

// how a step on Y or V puts the colour back (ops/color.py, apply_on_channel)
const APPLY_TO_TEX = {
  y: "\\begin{aligned} Y&=0.299R+0.587G+0.114B\\\\ Y'&=T(Y)\\\\ (R',G',B')&=(R,G,B)+(Y'-Y) \\end{aligned}",
  v: "\\begin{aligned} V&=\\max(R,G,B)\\\\ V'&=T(V)\\\\ (R',G',B')&=(R,G,B)\\,V'/V \\end{aligned}",
};

function Formula({ tool, params, img }) {
  const tex = formulaTex(tool, params, img);
  const extra = CHANNEL_TOOLS.has(tool) ? APPLY_TO_TEX[params?.apply_to] : null;
  if (!tex && !extra) return null;
  return (
    <>
      {tex && <MathTex tex={tex} display={tex.startsWith("\\begin")} />}
      {extra && <span className="formula-apply-to"><MathTex tex={extra} display /></span>}
    </>
  );
}

function SampleCarousel({ index, onIndexChange, onSelect, loading, selectedId, feature }) {
  const n = BUILTIN_SAMPLES.length;
  const slots = [-2, -1, 0, 1, 2].map((offset) => {
    const i = (index + offset + n) % n;
    return { offset, i, sample: BUILTIN_SAMPLES[i] };
  });
  const current = BUILTIN_SAMPLES[index];
  // In Compare the large photo is the open eye, so the arrows have to load the
  // next sample themselves. In Edit they only bring a sample forward.
  function step(delta) {
    const next = (index + delta + n) % n;
    onIndexChange(next);
    if (feature) onSelect(BUILTIN_SAMPLES[next]);
  }

  return (
    <section className="sample-carousel" aria-label="Built-in sample images">
      <div className="sample-carousel-head">
        <h3>Sample images</h3>
        <p className="hint">
          {feature
            ? "Use the arrows or click a square to change the sample. The large photo is the one with the open eye."
            : "Click a square to bring it forward. Click the large photo to load it."}
        </p>
      </div>
      <div className="carousel">
        <button type="button" className="carousel-nav" aria-label="Previous sample"
          onClick={() => step(-1)} disabled={loading}>
          ‹
        </button>
        <div className="carousel-stage">
          {slots.map(({ offset, i, sample }) => {
            const center = offset === 0;
            if (center && feature) {
              return (
                <div key="compare-feature" className="carousel-card center feature" aria-label={feature.title}>
                  {feature.image
                    ? <ImageCanvas image={feature.image} bare />
                    : <p className="hint compare-feature-wait">{feature.detail || "Computing…"}</p>}
                </div>
              );
            }
            return (
              <button
                key={sample.id}
                type="button"
                className={
                  "carousel-card" +
                  (center ? " center" : offset === -1 || offset === 1 ? " near" : " far") +
                  (selectedId === sample.id ? " loaded" : "")
                }
                aria-label={center || feature ? `Load ${sample.label}` : `Show ${sample.label}`}
                onClick={() => {
                  if (feature) {
                    onIndexChange(i);
                    onSelect(sample);
                    return;
                  }
                  if (center) onSelect(sample);
                  else onIndexChange(i);
                }}
                disabled={loading}
              >
                <img src={sample.url} alt={center ? sample.label : ""} draggable={false} />
              </button>
            );
          })}
        </div>
        <button type="button" className="carousel-nav" aria-label="Next sample"
          onClick={() => step(1)} disabled={loading}>
          ›
        </button>
      </div>
      <div className="carousel-caption">
        <strong>{feature ? feature.title : current.label}</strong>
        <span>{feature ? feature.detail : loading ? "Loading…" : current.hint}</span>
      </div>
    </section>
  );
}

function CropOverlay({ img, rect, onChange }) {
  const ref = useRef(null);
  const start = useRef(null);

  function toImage(e) {
    const b = ref.current.getBoundingClientRect();
    return {
      x: clampInt(((e.clientX - b.left) / b.width) * img.width, 0, img.width),
      y: clampInt(((e.clientY - b.top) / b.height) * img.height, 0, img.height),
    };
  }
  function update(e) {
    const p = toImage(e), s = start.current;
    const x = Math.min(s.x, p.x), y = Math.min(s.y, p.y);
    onChange({
      x: Math.min(x, img.width - 1), y: Math.min(y, img.height - 1),
      width: Math.max(1, Math.abs(p.x - s.x)), height: Math.max(1, Math.abs(p.y - s.y)),
    });
  }
  return (
    <div
      ref={ref}
      className="crop-overlay"
      onPointerDown={(e) => { e.currentTarget.setPointerCapture(e.pointerId); start.current = toImage(e); update(e); }}
      onPointerMove={(e) => { if (start.current) update(e); }}
      onPointerUp={() => { start.current = null; }}
    >
      <div
        className="crop-rect"
        style={{
          left: `${(rect.x / img.width) * 100}%`,
          top: `${(rect.y / img.height) * 100}%`,
          width: `${(rect.width / img.width) * 100}%`,
          height: `${(rect.height / img.height) * 100}%`,
        }}
      />
    </div>
  );
}

function pixelChannels(img, x, y) {
  const i = (y * img.width + x) * 4;
  const d = img.data;
  return [d[i], d[i + 1], d[i + 2]];
}

function ImageCanvas({ image, label, note, overlay, footer, probeBefore, bare }) {
  const ref = useRef(null);
  const [hit, setHit] = useState(null);
  useEffect(() => {
    if (!image || !ref.current) return;
    const c = ref.current;
    c.width = image.width;
    c.height = image.height;
    c.getContext("2d").putImageData(image, 0, 0);
  }, [image]);

  function locate(e) {
    if (!image) return;
    const b = e.currentTarget.getBoundingClientRect();
    if (b.width === 0 || b.height === 0) return;
    const x = clampInt(((e.clientX - b.left) / b.width) * image.width, 0, image.width - 1);
    const y = clampInt(((e.clientY - b.top) / b.height) * image.height, 0, image.height - 1);
    setHit({ x, y, rgb: pixelChannels(image, x, y) });
  }

  const probeText = !hit
    ? "Hover a pixel to read its coordinates."
    : `(${hit.x}, ${hit.y})  ${hit.rgb.join(", ")}`;

  return (
    <figure className={"frame" + (bare ? " bare" : "")}>
      {!bare && (
        <figcaption>
          <span>{label}</span>
          {note && <span className="note">{note}</span>}
        </figcaption>
      )}
      <div className="frame-body">
        <div
          className={"canvas-wrap" + (probeBefore ? " probe" : "")}
          onPointerMove={probeBefore ? locate : undefined}
          onPointerLeave={probeBefore ? () => setHit(null) : undefined}
        >
          <canvas ref={ref} aria-label={label} />
          {overlay}
        </div>
      </div>
      {!bare && probeBefore && <p className="pixel-probe">{probeText}</p>}
      {!bare && footer && <div className="frame-foot">{footer}</div>}
    </figure>
  );
}

function opLabel(op) {
  const target = op.apply_to || op.params?.apply_to;
  const base = baseLabel(op);
  return target && target !== "rgb" && CHANNEL_TOOLS.has(op.type) ? `${base} · on ${target === "y" ? "Y" : "V"}` : base;
}

function baseLabel(op) {
  const p = op.params || {};
  switch (op.type) {
    case "histogram_equalization": return "Histogram equalization";
    case "histogram_matching": {
      if (p.target === "image") {
        const ref = p.reference_label || referenceImages.get(p.reference_id)?.label || "reference image";
        return `Histogram matching → ${ref}`;
      }
      return `Histogram matching → Gaussian μ = ${fmt(p.mean, 0)}, σ = ${fmt(p.std, 0)}`;
    }
    case "color_space": {
      const name = (COLOR_CHANNELS[p.space] || []).find(([k]) => k === p.channel)?.[1] || p.channel;
      const view = p.view === "spectrum" ? " spectrum" : p.view === "false_color" ? " (false colour)" : "";
      return `${p.space === "hsv" ? "HSV" : "YCbCr"}: ${name}${view}`;
    }
    case "crop": return `Crop ${p.width}×${p.height} at (${p.x}, ${p.y})`;
    case "resize": return `Resize to ${p.width}×${p.height} (${p.method})`;
    case "grayscale": return "Grayscale";
    case "brightness": return `Brightness β = ${p.beta > 0 ? "+" : ""}${p.beta}`;
    case "contrast": return `Contrast stretch [${p.r_min}, ${p.r_max}] → [0, 255]`;
    case "gaussian_blur": return `Gaussian blur σ = ${fmt(p.sigma, 1)}`;
    case "median": return `Median filter ${p.size}×${p.size}`;
    case "arithmetic_mean": return `Mean filter ${p.size}×${p.size}`;
    case "geometric_mean": return `Geometric mean ${p.size}×${p.size}`;
    case "harmonic_mean": return `Harmonic mean ${p.size}×${p.size}`;
    case "minimum": return `Min filter ${p.size}×${p.size}`;
    case "maximum": return `Max filter ${p.size}×${p.size}`;
    case "midpoint": return `Midpoint filter ${p.size}×${p.size}`;
    case "alpha_trimmed_mean": return `Alpha-trimmed mean ${p.size}×${p.size}, d = ${p.d}`;
    case "adaptive_median": return `Adaptive median, S_max = ${p.s_max}`;
    case "salt_pepper_noise": return `Salt & pepper Pₚ = ${fmt(p.p_pepper, 2)}, Pₛ = ${fmt(p.p_salt, 2)}`;
    case "quantization_noise": return `Quantization noise B = ${p.bits} (${2 ** p.bits} levels)`;
    case "rayleigh_noise": return `Rayleigh noise a = ${p.a}, b = ${p.b}${p.zero_mean ? ", zero-mean" : ""}`;
    case "uniform_noise": return `Uniform noise [${p.a}, ${p.b}]`;
    case "exponential_noise": return `Exponential noise a = ${fmt(p.a, 2)}${p.zero_mean ? ", zero-mean" : ""}`;
    case "gamma_noise": return `Gamma / speckle noise ν = ${fmt(p.nu, 1)}`;
    case "poisson_noise": return `Poisson noise κ = ${p.kappa}`;
    case "band_reject": return `Band-reject filter (${p.kind}) D₀ = ${fmt(p.c0, 2)}, W = ${fmt(p.width, 2)}`;
    case "band_pass": return `Band-pass filter (${p.kind}) D₀ = ${fmt(p.c0, 2)}, W = ${fmt(p.width, 2)}`;
    case "lowpass":
    case "highpass": {
      const view = p.show && p.show !== "image" ? `, ${p.show} view` : "";
      return `${op.type === "lowpass" ? "Low-pass" : "High-pass"} filter (${p.kind}) D₀ = ${fmt(p.d0, 2)}${view}`;
    }
    case "high_boost":
    case "high_freq_emphasis": {
      const view = p.show && p.show !== "image" ? `, ${p.show} view` : "";
      return op.type === "high_boost"
        ? `High-boost filter (${p.kind}) k = ${fmt(p.k, 1)}, D₀ = ${fmt(p.d0, 2)}${view}`
        : `High-frequency emphasis (${p.kind}) k₁ = ${fmt(p.k1, 2)}, k₂ = ${fmt(p.k2, 2)}, D₀ = ${fmt(p.d0, 2)}${view}`;
    }
    case "notch": {
      const view = p.show && p.show !== "image" ? `, ${p.show} view` : "";
      return `Notch ${p.mode === "pass" ? "pass" : "reject"} (${p.kind}) u₀ = ${p.freq_x}, v₀ = ${p.freq_y}, D₀ = ${fmt(p.radius, 0)}${view}`;
    }
    case "spectrum": return `Fourier spectrum (${p.view === "phase" ? "phase" : "magnitude"})`;
    case "periodic_noise": return `Periodic noise A = ${p.amplitude}, u₀ = ${p.freq_x}, v₀ = ${p.freq_y}`;
    case "wiener": return `Wiener filter σ_η = ${p.noise_std}`;
    case "kalman": return `Kalman filter q = ${fmt(p.q, 1)}, r = ${p.r}`;
    case "sharpen": return `Sharpen k = ${fmt(p.amount, 1)}, σ = ${fmt(p.sigma, 1)}`;
    case "denoise_salt_pepper": return `Remove salt & pepper, median ${p.size}×${p.size}`;
    case "denoise_poisson": return `Remove Poisson, σ = ${fmt(p.sigma, 1)}`;
    case "denoise_quantization": return `Remove quantization, σ = ${fmt(p.sigma, 1)}`;
    case "denoise_uniform": return `Remove uniform, midpoint ${p.size}×${p.size}`;
    case "denoise_gaussian": return `Remove Gaussian, σ_η = ${fmt(p.noise_std, 0)}, ${p.size}×${p.size}`;
    case "denoise_rayleigh": return `Remove Rayleigh, σ_η = ${fmt(p.noise_std, 0)}, ${p.size}×${p.size}`;
    case "denoise_exponential": return `Remove exponential, σ_η = ${fmt(p.noise_std, 0)}, ${p.size}×${p.size}`;
    case "denoise_gamma": return `Remove Gamma, ${p.size}×${p.size}`;
    case "corner_detection": return `Corner detection (Harris)${p.show === "response" ? ", response map" : ""}`;
    case "keypoint_detection": return `Keypoints (${KEYPOINT_METHODS[p.method]?.short || p.method})${p.upright && !["orb", "sift"].includes(p.method) ? ", upright" : ""}${p.show === "response" ? ", det H map" : ""}`;
    case "line_detection": return `Line detection (${LINE_METHODS[p.method]?.short || p.method})${p.show === "hough" ? ", Hough space" : ""}`;
    case "lane_detection": return `Lane detection${p.show && p.show !== "image" ? `, step ${LANE_VIEWS[p.show]?.label.split(" ")[0] || ""} view` : ""}`;
    case "edge_detection": {
      const name = EDGE_METHODS[p.method]?.short || "Canny";
      return p.method && p.method !== "canny"
        ? `${name} edges, σ = ${fmt(p.sigma, 1)}, $T$ = ${p.threshold}`
        : `Canny edges, σ = ${fmt(p.sigma, 1)}, $T_{L}$ = ${p.canny_low}, $T_{H}$ = ${p.canny_high}`;
    }
    default: return op.type;
  }
}

function NumberField({ label, value, min, max, onChange }) {
  return (
    <label className="field">
      <span>{label}</span>
      <input type="number" value={value} min={min} max={max}
        onChange={(e) => onChange(clampInt(e.target.value, min, max))} />
    </label>
  );
}

// Histogram matching: pick the original or one of the built-in samples as
// the reference. A sample is uploaded like any image; its image_id goes into
// the step. source is the image being edited ({ imageId, image }), absent
// in the camera view.
function ReferencePicker({ params, setParams, source }) {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const chosen = params.reference_label === ORIGINAL_REFERENCE ? "original"
    : BUILTIN_SAMPLES.find((x) => x.label === params.reference_label)?.id || "";
  async function choose(id) {
    setLoading(true);
    setError("");
    try {
      setParams({ ...params, ...(await referenceParams(id, source)) });
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  }
  return (
    <>
      <label className="select inline">
        <span>Reference</span>
        <select value={chosen} disabled={loading} onChange={(e) => choose(e.target.value)}>
          <option value="" disabled>Choose a reference image…</option>
          {source?.imageId && <option value="original">{ORIGINAL_REFERENCE} (before the steps)</option>}
          {BUILTIN_SAMPLES.map((x) => <option key={x.id} value={x.id}>{x.label}</option>)}
        </select>
      </label>
      {loading && <p className="hint">Uploading the reference…</p>}
      {error && <p className="error" role="alert">{error}</p>}
      {!params.reference_id && !loading && <p className="hint">The result takes on the brightness distribution of the reference.</p>}
    </>
  );
}

// 256-bin histograms of an ImageData: luma (Eq. 6) and R, G, B
function histograms(img) {
  const y = new Float64Array(256), r = new Float64Array(256), g = new Float64Array(256), b = new Float64Array(256);
  const d = img.data;
  let gray = true;
  for (let i = 0; i < d.length; i += 4) {
    r[d[i]]++; g[d[i + 1]]++; b[d[i + 2]]++;
    y[Math.min(255, Math.floor(0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2] + 0.5))]++;
    if (gray && (d[i] !== d[i + 1] || d[i + 1] !== d[i + 2])) gray = false;
  }
  const n = d.length / 4;
  let mean = 0;
  for (let k = 0; k < 256; k++) mean += k * y[k] / n;
  let v = 0;
  for (let k = 0; k < 256; k++) v += (k - mean) ** 2 * y[k] / n;
  return { y, r, g, b, n, gray, mean, std: Math.sqrt(v) };
}

// the wanted histogram of matching, scaled to n pixels (luma of a reference)
function wantedHistogram(params, n) {
  if (!params) return null;
  if (params.target === "image") {
    const ref = referenceImages.get(params.reference_id);
    if (!ref) return null;
    const h = histograms(ref.image).y;
    const scale = n / ref.image.width / ref.image.height;
    return Array.from(h, (x) => x * scale);
  }
  const w = Array.from({ length: 256 }, (_, z) => Math.exp(-((z - params.mean) ** 2) / (2 * params.std ** 2)));
  const sum = w.reduce((a, x) => a + x, 0) || 1;
  return w.map((x) => x * n / sum);
}

const HW = 256, HH = 110;

function HistogramChart({ image, title, wanted }) {
  const h = useMemo(() => (image ? histograms(image) : null), [image]);
  if (!h) return null;
  // the height scale ignores the single tallest bin, so one spike
  // (pure black, say) does not flatten everything else
  const sorted = Array.from(h.y).sort((a, c) => c - a);
  const top = Math.max(sorted[1] || sorted[0] || 1, ...(wanted || [0]).map((x) => x * 0.9), 1);
  const yOf = (v) => HH - Math.min(1, v / top) * (HH - 4);
  const area = `0,${HH} ` + Array.from(h.y, (v, k) => `${k + 0.5},${yOf(v).toFixed(1)}`).join(" ") + ` ${HW},${HH}`;
  const line = (arr) => Array.from(arr, (v, k) => `${k + 0.5},${yOf(v).toFixed(1)}`).join(" ");
  let cum = 0;
  const cdf = Array.from(h.y, (v, k) => { cum += v; return `${k + 0.5},${(HH - (cum / h.n) * (HH - 4)).toFixed(1)}`; }).join(" ");
  return (
    <figure className="frame hist-frame">
      <figcaption>
        <span>{title}</span>
        <span className="note">mean {h.mean.toFixed(1)} · σ {h.std.toFixed(1)}</span>
      </figcaption>
      <svg className="hist-chart" viewBox={`0 0 ${HW} ${HH}`} preserveAspectRatio="none" role="img"
        aria-label={`${title}: mean ${h.mean.toFixed(1)}, standard deviation ${h.std.toFixed(1)}`}>
        <polygon className="hist-area" points={area} />
        {!h.gray && (
          <>
            <polyline className="hist-r" points={line(h.r)} />
            <polyline className="hist-g" points={line(h.g)} />
            <polyline className="hist-b" points={line(h.b)} />
          </>
        )}
        {wanted && <polyline className="hist-wanted" points={line(wanted)} />}
        <polyline className="hist-cdf" points={cdf} />
      </svg>
      <div className="hist-axis"><span>0</span><span>128</span><span>255</span></div>
      <div className="hist-legend">
        <span><i className="sw area" />{h.gray ? "histogram" : "luma Y"}</span>
        {!h.gray && <span><i className="sw rgb" />R, G, B</span>}
        <span><i className="sw cdf" />cumulative</span>
        {wanted && <span><i className="sw wanted" />wanted p_z</span>}
      </div>
    </figure>
  );
}

// limits: largest slider values by key (the camera caps the window);
// camera: hides the noise-pattern button, the camera draws a new one per frame
function ToolControls({ tool, params, setParams, img, limits = {}, camera = false, source = null }) {
  const t = TOOLS[tool];
  if (tool === "crop") {
    const set = (k, v) => {
      const p = { ...params, [k]: v };
      p.x = Math.min(p.x, img.width - 1);
      p.y = Math.min(p.y, img.height - 1);
      p.width = Math.min(Math.max(1, p.width), img.width - p.x);
      p.height = Math.min(Math.max(1, p.height), img.height - p.y);
      setParams(p);
    };
    return (
      <div className="fields">
        <NumberField label="X" value={params.x} min={0} max={img.width - 1} onChange={(v) => set("x", v)} />
        <NumberField label="Y" value={params.y} min={0} max={img.height - 1} onChange={(v) => set("y", v)} />
        <NumberField label="Width" value={params.width} min={1} max={img.width} onChange={(v) => set("width", v)} />
        <NumberField label="Height" value={params.height} min={1} max={img.height} onChange={(v) => set("height", v)} />
      </div>
    );
  }
  if (tool === "resize") {
    const ratio = img.height / img.width;
    const setW = (v) => setParams({ ...params, width: v, height: params.lock ? clampInt(v * ratio, 1, 4000) : params.height });
    const setH = (v) => setParams({ ...params, height: v, width: params.lock ? clampInt(v / ratio, 1, 4000) : params.width });
    return (
      <>
        <div className="fields">
          <NumberField label="Width" value={params.width} min={1} max={4000} onChange={setW} />
          <NumberField label="Height" value={params.height} min={1} max={4000} onChange={setH} />
        </div>
        <label className="check">
          <input type="checkbox" checked={params.lock} onChange={(e) => setParams({ ...params, lock: e.target.checked })} />
          Keep aspect ratio
        </label>
        <label className="select inline">
          <span>Interpolation</span>
          <select value={params.method} onChange={(e) => setParams({ ...params, method: e.target.value })}>
            <option value="bilinear">Bilinear</option>
            <option value="nearest">Nearest neighbour</option>
          </select>
        </label>
      </>
    );
  }
  if (!t.sliders) return null;

  // keep invalid values out of the UI so the user never hits a 422:
  // Pp + Ps <= 1, a < b for uniform noise, b >= 1 for Rayleigh
  const setParam = (key, value) => {
    const p = { ...params, [key]: value };
    if (tool === "salt_pepper_noise") {
      const other = key === "p_pepper" ? "p_salt" : "p_pepper";
      p[key] = Math.min(value, 1 - params[other]);
    }
    if (tool === "lane_detection") {
      if (key === "yellow_h_min") p.yellow_h_min = Math.min(value, params.yellow_h_max);
      if (key === "yellow_h_max") p.yellow_h_max = Math.max(value, params.yellow_h_min);
      if (key === "min_slope") p.min_slope = Math.min(value, params.max_slope - 0.1);
      if (key === "max_slope") p.max_slope = Math.max(value, params.min_slope + 0.1);
    }
    if (tool === "line_detection" || tool === "edge_detection" || tool === "lane_detection") {
      if (key === "canny_low") p.canny_low = Math.min(value, params.canny_high - 5);
      if (key === "canny_high") p.canny_high = Math.max(value, params.canny_low + 5);
    }
    if (tool === "alpha_trimmed_mean") {
      p.d = Math.min(p.d, p.size * p.size - 1);
    }
    if (tool === "contrast") {
      if (key === "r_min") p.r_min = Math.min(value, params.r_max - 1);
      if (key === "r_max") p.r_max = Math.max(value, params.r_min + 1);
    }
    if (tool === "uniform_noise") {
      if (key === "a") p.a = Math.min(value, params.b - 1);
      if (key === "b") p.b = Math.max(value, params.a + 1);
    }
    setParams(p);
  };

  const formatSlider = (s, value) =>
    s.digits != null ? fmt(value, s.digits) :
    s.key === "size" || s.key === "s_max" ? `${value} × ${value}` : s.step < 1 ? fmt(value, s.step < 0.1 ? 2 : 1) : value;
  // the largest d depends on the window: d < mn
  const sliderMax = (s) => (tool === "alpha_trimmed_mean" && s.key === "d"
    ? params.size * params.size - 1
    : Math.min(s.max, limits[s.key] ?? Infinity));

  return (
    <>
      {tool === "corner_detection" && (
        <label className="select inline">
          <span>Show</span>
          <select value={params.show} onChange={(e) => setParams({ ...params, show: e.target.value })}>
            <option value="image">Corners on the image</option>
            <option value="response">Corners on positive Harris response</option>
          </select>
        </label>
      )}
      {tool === "line_detection" && (
        <>
          <label className="select inline">
            <span>Method</span>
            <select value={params.method}
              onChange={(e) => {
                const method = e.target.value;
                // the Hough space exists only for the standard Hough transform
                setParams({ ...params, method, show: params.show === "hough" && method !== "sht" ? "image" : params.show });
              }}>
              {Object.entries(LINE_METHODS).map(([k, m]) => <option key={k} value={k}>{m.label}</option>)}
            </select>
          </label>
          <p className="hint">{LINE_METHODS[params.method].hint}</p>
          <label className="select inline">
            <span>Show</span>
            <select value={params.show} onChange={(e) => setParams({ ...params, show: e.target.value })}>
              <option value="image">Lines on the image</option>
              <option value="response">Lines on: {LINE_METHODS[params.method].response.toLowerCase()}</option>
              {params.method === "sht" && <option value="hough">Hough space (ρ, θ)</option>}
            </select>
          </label>
          {params.show === "hough" && (
            <p className="hint">θ runs left to right from −90° to 90°, ρ top to bottom from −D to D. Green circles mark the lines found.</p>
          )}
          {params.method === "masks" && (
            <label className="select inline">
              <span>Direction</span>
              <select value={params.direction} onChange={(e) => setParams({ ...params, direction: e.target.value })}>
                <option value="all">All four (colour = direction)</option>
                <option value="horizontal">Horizontal</option>
                <option value="vertical">Vertical</option>
                <option value="plus45">+45° (/)</option>
                <option value="minus45">−45° (\)</option>
              </select>
            </label>
          )}
          {(params.method === "masks" || params.method === "hessian") && (
            <label className="select inline">
              <span>Lines are</span>
              <select value={params.polarity} onChange={(e) => setParams({ ...params, polarity: e.target.value })}>
                <option value="bright">Brighter than the background</option>
                <option value="dark">Darker than the background</option>
              </select>
            </label>
          )}
        </>
      )}
      {tool === "lane_detection" && (
        <>
          <label className="select inline">
            <span>Show</span>
            <select value={params.show} onChange={(e) => setParams({ ...params, show: e.target.value })}>
              {Object.entries(LANE_VIEWS).map(([k, v]) => <option key={k} value={k}>{v.label}</option>)}
            </select>
          </label>
          <p className="hint">{LANE_VIEWS[params.show]?.hint}</p>
          <label className="check">
            <input type="checkbox" checked={params.yellow}
              onChange={(e) => setParams({ ...params, yellow: e.target.checked, white: e.target.checked ? params.white : true })} />
            Yellow lane lines
          </label>
          <label className="check">
            <input type="checkbox" checked={params.white}
              onChange={(e) => setParams({ ...params, white: e.target.checked, yellow: e.target.checked ? params.yellow : true })} />
            White lane lines
          </label>
        </>
      )}
      {tool === "keypoint_detection" && (
        <>
          <div className="mode-row" role="tablist" aria-label="Keypoint detection method">
            {Object.entries(KEYPOINT_METHODS).map(([k, m]) => (
              <button key={k} type="button" role="tab" aria-selected={params.method === k}
                className={"mode" + (params.method === k ? " on" : "")}
                // det H is SURF-only; ORB and SIFT always compute orientation
                onClick={() => setParams({
                  ...params, method: k, show: k === "surf" ? params.show : "image",
                  upright: ["orb", "sift"].includes(k) ? false : params.upright,
                })}>
                {m.short}
              </button>
            ))}
          </div>
          <p className="hint">{KEYPOINT_METHODS[params.method].hint}</p>
          <label className="select inline">
            <span>Show</span>
            <select value={params.show} onChange={(e) => setParams({ ...params, show: e.target.value })}>
              <option value="image">Keypoints on the image</option>
              {params.method === "surf" && <option value="response">Keypoints on det H (first octave)</option>}
            </select>
          </label>
          <label className="select inline">
            <span>Draw as</span>
            <select value={params.style} onChange={(e) => setParams({ ...params, style: e.target.value })}>
              <option value="rich">Circles: scale and orientation</option>
              <option value="points">Dots</option>
            </select>
          </label>
          {params.method === "orb" && (
            <label className="select inline">
              <span>Keypoint score</span>
              <select value={params.score_type} onChange={(e) => setParams({ ...params, score_type: e.target.value })}>
                <option value="harris">Harris response (default)</option>
                <option value="fast">FAST response (faster)</option>
              </select>
            </label>
          )}
          {["kaze", "akaze"].includes(params.method) && (
            <label className="select inline">
              <span>Diffusivity g</span>
              <select value={params.diffusivity} onChange={(e) => setParams({ ...params, diffusivity: e.target.value })}>
                <option value="pm_g1">Perona–Malik g₁</option>
                <option value="pm_g2">Perona–Malik g₂</option>
                <option value="weickert">Weickert</option>
                <option value="charbonnier">Charbonnier</option>
              </select>
            </label>
          )}
          {!["orb", "sift"].includes(params.method) && (
            <label className="check">
              <input type="checkbox" checked={params.upright}
                onChange={(e) => setParams({ ...params, upright: e.target.checked })} />
              Upright: skip the orientation{params.method === "surf" ? " (U-SURF)" : ""}, faster
            </label>
          )}
        </>
      )}
      {tool === "histogram_matching" && (
        <>
          <div className="mode-row" role="tablist" aria-label="Wanted histogram">
            {[["gaussian", "Gaussian"], ["image", "Reference image"]].map(([k, name]) => (
              <button key={k} type="button" role="tab" aria-selected={params.target === k}
                className={"mode" + (params.target === k ? " on" : "")}
                onClick={() => setParams({ ...params, target: k })}>
                {name}
              </button>
            ))}
          </div>
          {params.target === "image" && <ReferencePicker params={params} setParams={setParams} source={source} />}
        </>
      )}
      {tool === "color_space" && (
        <>
          <div className="mode-row" role="tablist" aria-label="Color space">
            {[["ycbcr", "YCbCr"], ["hsv", "HSV"]].map(([k, name]) => (
              <button key={k} type="button" role="tab" aria-selected={params.space === k}
                className={"mode" + (params.space === k ? " on" : "")}
                onClick={() => setParams({ ...params, space: k, channel: COLOR_CHANNELS[k][0][0] })}>
                {name}
              </button>
            ))}
          </div>
          <div className="mode-row" role="tablist" aria-label="Channel">
            {COLOR_CHANNELS[params.space].map(([k, name]) => (
              <button key={k} type="button" role="tab" aria-selected={params.channel === k}
                className={"mode" + (params.channel === k ? " on" : "")}
                onClick={() => setParams({ ...params, channel: k })}>
                {name}
              </button>
            ))}
          </div>
          <label className="select inline">
            <span>Show</span>
            <select value={params.view} onChange={(e) => setParams({ ...params, view: e.target.value })}>
              <option value="channel">Channel (gray)</option>
              <option value="false_color">False colour (H, Cb, Cr)</option>
              <option value="spectrum">Fourier spectrum</option>
            </select>
          </label>
          {params.view === "false_color" && !["h", "cb", "cr"].includes(params.channel) && (
            <p className="hint">S, V and Y have no colour of their own and stay gray.</p>
          )}
          {params.view === "spectrum" && (
            <p className="hint">Low frequencies are in the centre. Compare Y with Cb and Cr: the chroma spectra are concentrated near the centre.</p>
          )}
        </>
      )}
      {tool === "edge_detection" && (
        <>
          <div className="mode-row" role="tablist" aria-label="Edge detection method">
            {Object.entries(EDGE_METHODS).map(([k, m]) => (
              <button key={k} type="button" role="tab" aria-selected={params.method === k}
                className={"mode" + (params.method === k ? " on" : "")}
                onClick={() => setParams({
                  ...params, method: k,
                  // LoG is undefined at sigma 0
                  sigma: k === "log" && params.sigma <= 0 ? 1 : params.sigma,
                })}>
                {m.short}
              </button>
            ))}
          </div>
          <p className="hint"><TexBits text={EDGE_METHODS[params.method]?.hint || ""} /></p>
          <label className="select inline">
            <span>Show</span>
            <select value={params.show} onChange={(e) => setParams({ ...params, show: e.target.value })}>
              <option value="edges">Edge map (white on black)</option>
              <option value="response">{EDGE_METHODS[params.method]?.response || "Response"}</option>
              <option value="image">Edges on the image</option>
            </select>
          </label>
        </>
      )}
      {(tool === "band_reject" || tool === "band_pass" || tool === "lowpass" || tool === "highpass" || tool === "high_boost" || tool === "high_freq_emphasis" || tool === "notch") && (
        <label className="select inline">
          <span>Transfer function ({tool.startsWith("band") ? "Table 4.7" : tool === "notch" ? "Eq. 4-151" : "Tables 4.4–4.6"})</span>
          <select value={params.kind} onChange={(e) => setParams({ ...params, kind: e.target.value })}>
            <option value="ideal">Ideal</option>
            <option value="butterworth">Butterworth</option>
            <option value="gaussian">Gaussian</option>
          </select>
        </label>
      )}
      {(tool === "lowpass" || tool === "highpass" || tool === "high_boost" || tool === "high_freq_emphasis" || tool === "notch") && (params.apply_to || "rgb") === "rgb" && (
        <label className="select inline">
          <span>Show</span>
          <select value={params.show} onChange={(e) => setParams({ ...params, show: e.target.value })}>
            <option value="image">Filtered image</option>
            <option value="spectrum">Filtered spectrum log(1+|HF|)</option>
            <option value="transfer">Transfer function H(u,v)</option>
          </select>
        </label>
      )}
      {(tool === "lowpass" || tool === "highpass" || tool === "high_boost" || tool === "high_freq_emphasis" || tool === "notch") && (params.apply_to || "rgb") !== "rgb" && (
        // the backend takes only show "image" when the filter works on Y or V
        <p className="hint">Spectrum and transfer views work on RGB only, so the filtered image is shown.</p>
      )}
      {tool === "notch" && (
        <label className="select inline">
          <span>Mode</span>
          <select value={params.mode} onChange={(e) => setParams({ ...params, mode: e.target.value })}>
            <option value="reject">Notch reject (remove)</option>
            <option value="pass">Notch pass (show the interference)</option>
          </select>
        </label>
      )}
      {tool === "spectrum" && (
        <label className="select inline">
          <span>View</span>
          <select value={params.view} onChange={(e) => setParams({ ...params, view: e.target.value })}>
            <option value="magnitude">Magnitude log(1+|F|)</option>
            <option value="phase">Phase angle</option>
          </select>
        </label>
      )}
      {tool === "poisson_noise" && (
        // plan 5.3.3: the user-facing strength is inverse to κ; the slider
        // moves log10(κ) from 3 (κ = 1000, weak) down to 0 (κ = 1, strong)
        <label className="slider">
          <span>Noise strength<output>κ = {params.kappa}</output></span>
          <input type="range" min={0} max={3} step={0.05} value={3 - Math.log10(params.kappa)}
            onChange={(e) => setParams({ ...params, kappa: Number((10 ** (3 - Number(e.target.value))).toPrecision(3)) })} />
        </label>
      )}
      {t.sliders.map((s) => {
        if (s.key === "n" && params.kind !== "butterworth") return null;
        if (tool === "histogram_matching" && params.target === "image") return null;
        if (s.methods && !s.methods.includes(params.method)) return null;
        if (s.when && !params[s.when]) return null;
        // with zero_mean on, the mean a + √(πb/4) is subtracted, so a has
        // no effect at all — disable the slider and say why
        const disabled = tool === "rayleigh_noise" && s.key === "a" && params.zero_mean;
        return (
          <SliderField key={s.key} name={<TexBits text={s.name} />}
            value={params[s.key]}
            min={tool === "edge_detection" && s.key === "sigma" && params.method === "log" ? 0.1 : s.min}
            max={sliderMax(s)} step={s.step}
            display={formatSlider(s, params[s.key])}
            disabled={disabled}
            onChange={(v) => setParam(s.key, v)} />
        );
      })}
      {(tool === "rayleigh_noise" || tool === "exponential_noise") && (
        <>
          <label className="check">
            <input type="checkbox" checked={params.zero_mean}
              onChange={(e) => setParams({ ...params, zero_mean: e.target.checked })} />
            Subtract the mean (no brightening)
          </label>
          {params.zero_mean && tool === "rayleigh_noise" && <p className="hint">Zero-mean mode: a has no effect.</p>}
        </>
      )}
      {CHANNEL_TOOLS.has(tool) && (
        <div className="apply-to">
          <span className="apply-to-label">Apply to</span>
          {/* switching to Y or V on lowpass/highpass/high-boost/HFE/notch resets show to the image: the spectrum and transfer views are RGB only */}
          <div className="mode-row" role="radiogroup" aria-label="Apply to">
            {Object.entries(APPLY_TO).map(([k, m]) => {
              const on = (params.apply_to || "rgb") === k;
              return (
                <button key={k} type="button" role="radio" aria-checked={on}
                  className={"mode" + (on ? " on" : "")}
                  onClick={() => setParams({ ...params, apply_to: k, ...(k !== "rgb" && ["lowpass", "highpass", "high_boost", "high_freq_emphasis", "notch"].includes(tool) ? { show: "image" } : {}) })}>
                  {m.label}
                </button>
              );
            })}
          </div>
          {(params.apply_to || "rgb") !== "rgb" && (
            <p className="hint">The tool works on {APPLY_TO[params.apply_to].long}; the colour is kept.</p>
          )}
        </div>
      )}
      {NOISE_TOOLS.has(tool) && !camera && (
        <div className="row">
          <button onClick={() => setParams({ ...params, seed: newSeed() })}>New noise pattern</button>
        </div>
      )}
      {tool === "salt_pepper_noise" && (
        <p className="hint">Total corrupted pixels: {fmt((params.p_pepper + params.p_salt) * 100, 1)}%.</p>
      )}
    </>
  );
}

export default function App() {
  const [imageId, setImageId] = useState(null);
  const [origin, setOrigin] = useState("file");
  const [chatKey, setChatKey] = useState(null);
  const [original, setOriginal] = useState(null);
  const [committed, setCommitted] = useState(null);
  const [ops, setOps] = useState([]);
  const [redo, setRedo] = useState([]);
  const [category, setCategory] = useState(null);
  // direction of the last move in the tools panel, for the slide animation
  const [navDir, setNavDir] = useState("");
  const [toolsOpen, setToolsOpen] = useState(true);
  // the "Ask AI" chat, sliding in from the right of the Edit view
  const [aiOpen, setAiOpen] = useState(false);
  const [tool, setTool] = useState(null);
  const [params, setParams] = useState({});
  const [preview, setPreview] = useState(null);
  const [computing, setComputing] = useState(false);
  // true once the user has changed the controls (or opened a filter tool)
  const [dirty, setDirty] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [dragging, setDragging] = useState(false);
  const [backend, setBackend] = useState("checking");
  const [busy, setBusy] = useState(false);
  const [fileName, setFileName] = useState("image");
  const [exportFormat, setExportFormat] = useState("png");
  const [exported, setExported] = useState("");
  const [sampleIndex, setSampleIndex] = useState(0);
  const [selectedSampleId, setSelectedSampleId] = useState("");
  const [sampleLoading, setSampleLoading] = useState(false);
  // "edit" stacks tools on one image; "compare" tries up to five tools side by side
  const [view, setView] = useState("edit");
  const [compareFeature, setCompareFeature] = useState(null);
  const onCompareFeature = useCallback((feature) => setCompareFeature(feature), []);
  const fileRef = useRef(null);
  const recipeRef = useRef(null);
  const timer = useRef(0);
  const toolsRef = useRef(null);
  const previewReq = useRef(0);
  // the result image whose Apply should leave the sliders alone (detection tools)
  const keepFor = useRef(null);

  useEffect(() => onStatus(setBackend), []);
  // the operations the running backend reports: a backend started before the
  // code was updated is "connected" but lacks the newer tools
  const [backendOps, setBackendOps] = useState(null);
  const recheckBackend = useCallback(async () => {
    await checkBackend();
    setBackendOps(getBackendOperations());
  }, []);
  useEffect(() => { recheckBackend(); }, [recheckBackend]);
  // The backend may still be starting when the page opens (python main.py
  // opens the browser right away): keep asking every 3 s until it answers.
  useEffect(() => {
    if (backend === "server") return undefined;
    const t = setInterval(recheckBackend, 3000);
    return () => clearInterval(t);
  }, [backend, recheckBackend]);
  const outdatedTools = backend === "server" && backendOps
    ? Object.entries(TOOLS).filter(([k, v]) => v.backendOnly && !backendOps.includes(k)).map(([k]) => k)
    : [];

  // keep the session up to date; only images stored on the backend can be
  // restored (in the offline mode they live in this page only). Nothing is
  // written while a restore is running, so a second reload in the middle
  // still finds the whole session.
  const restoring = useRef(false);
  useEffect(() => {
    if (!imageId || backend !== "server" || restoring.current) return;
    const refLabels = {};
    for (const [id, r] of referenceImages) refLabels[id] = r.label;
    writeSession({
      imageId, fileName, sampleId: selectedSampleId, origin, chatKey, ops, redo, category, toolsOpen, aiOpen,
      tool, params: tool ? params : null, dirty, refLabels,
    });
  }, [imageId, fileName, selectedSampleId, origin, chatKey, ops, redo, category, toolsOpen, aiOpen,
    tool, params, dirty, backend]);

  // after a reload, bring the last session back once the backend answers
  const restoreTried = useRef(false);
  useEffect(() => {
    if (backend !== "server" || restoreTried.current) return;
    restoreTried.current = true;
    const saved = readSession();
    if (!saved || original) return;
    restoring.current = true;
    (async () => {
      setBusy(true);
      try {
        // old image_id -> new one, for images uploaded again below
        const ids = new Map();
        let id = saved.imageId;
        let img = await fetchOriginal(id);
        let note = "Restored your last session.";
        if (!img) {
          // the backend restarted and forgot it: upload the same image again
          const again = await uploadAgain(saved);
          if (!again) {
            writeSession(null);
            setError("The backend was restarted, so your last image is gone. Load it again to continue.");
            return;
          }
          ids.set(id, again.imageId);
          id = again.imageId;
          img = again.image;
          note = "Restored your last session. The backend had restarted, so the image was uploaded again.";
        }
        const missing = await restoreReferences(saved, ids, img);
        const fix = (op) => remapReference(op, ids);
        let ops = (saved.ops || []).map(fix);
        let redo = (saved.redo || []).map(fix);
        // a step whose reference image is gone cannot run: keep the steps before it
        const cut = ops.findIndex((op) => missing.has(op.params?.reference_id));
        if (cut >= 0) {
          ops = ops.slice(0, cut);
          redo = [];
          note += ` The steps from step ${cut + 1} on were dropped: their reference image is gone.`;
        }
        start(id, img, note, saved.fileName, saved.sampleId, { origin: saved.origin, chatKey: saved.chatKey });
        let out = img;
        if (ops.length) {
          out = await processImage(id, ops);
          setCommitted(out);
          setOps(ops);
        }
        setRedo(redo);
        setCategory(saved.category ?? null);
        setToolsOpen(saved.toolsOpen ?? true);
        setAiOpen(!!saved.aiOpen);
        // the tool that was open, with its unapplied values
        const p = saved.params && remapReference({ type: saved.tool, params: saved.params }, ids).params;
        if (saved.tool && TOOLS[saved.tool] && p && !missing.has(p.reference_id)) {
          keepFor.current = out; // the new-result effect must not reset these values
          setTool(saved.tool);
          setParams(p);
          setDirty(!!saved.dirty);
        }
      } catch (e) {
        setError(e.message);
      } finally {
        restoring.current = false;
        setBusy(false);
      }
    })();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [backend]);

  // Scrolling down over the tools panel moves the page first, until the
  // panel reaches its sticky position and is fully on screen; only then
  // does the panel scroll its own content. Scrolling up empties the
  // panel first, then the page follows (normal scroll chaining).
  useEffect(() => {
    const panel = toolsRef.current;
    if (!panel) return;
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
  }, [original]);

  // new result (apply, undo, redo, reset, new image): reset the tool's controls.
  // Detection tools are the exception: Apply replaces their step and the
  // sliders stay, so the same values can be adjusted and applied again.
  useEffect(() => {
    // same image object that Apply just produced: leave the controls as they are
    if (committed && committed === keepFor.current) return;
    if (committed) setParams(defaultParams(tool, committed));
    setDirty(false);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [committed]);

  function editParams(p) {
    setParams(p);
    setDirty(true);
  }

  const neutral = isNeutral(tool, params, committed);

  // live preview of the tool being adjusted
  useEffect(() => {
    if (!committed) return;
    clearTimeout(timer.current);
    // line, edge, corner and keypoint detection run only from Apply, not from the sliders
    if (APPLY_ONLY.has(tool)) {
      previewReq.current += 1;
      setPreview(null);
      setComputing(false);
      return;
    }
    if (!tool || tool === "crop" || tool === "grayscale" || neutral || !dirty) {
      setPreview(null); setComputing(false); return;
    }
    // backend-only tools are not in imageOps.js: their preview is computed
    // by the backend with the applied steps plus the step being edited.
    // The slider fires many requests, so debounce; replies can arrive out
    // of order, so only the latest request may update the state.
    // on Y or V the preview needs the backend too (imageOps.js works on RGB)
    const onChannel = CHANNEL_TOOLS.has(tool) && params.apply_to && params.apply_to !== "rgb";
    if (BACKEND_ONLY.has(tool) || onChannel) {
      if (backend !== "server") { setPreview(null); setComputing(false); return; }
      const id = ++previewReq.current;
      setComputing(true);
      timer.current = setTimeout(async () => {
        try {
          const out = await processImage(imageId, [...ops, makeOp(tool, params)]);
          if (id === previewReq.current) setPreview(out);
        } catch (e) {
          if (id === previewReq.current) { setPreview(null); setError(e.message); }
        } finally {
          if (id === previewReq.current) setComputing(false);
        }
      }, 300);
      return () => clearTimeout(timer.current);
    }
    // local preview with applyOp (same result as the backend for these ops)
    const run = () => {
      try {
        setPreview(applyOp(committed, makeOp(tool, params)));
      } catch {
        setPreview(null);
      }
      setComputing(false);
    };
    if (TOOLS[tool].heavy) {
      setComputing(true);
      timer.current = setTimeout(run, 150);
    } else {
      timer.current = setTimeout(run, 0);
    }
    return () => clearTimeout(timer.current);
  }, [committed, tool, params, neutral, dirty, backend, imageId, ops]);

  // origin: how the image was loaded ("file", "sample", "synthetic"), so a
  // restore can upload it again; chatKey: the Ask AI conversation of this image
  function start(id, img, note = "", name = "image", sampleId = "", { origin = "file", chatKey = newChatKey() } = {}) {
    setImageId(id);
    setOrigin(origin);
    setChatKey(chatKey);
    setFileName(name.replace(/\.[^.]+$/, "") || "image");
    setExported("");
    setOriginal(img);
    setCommitted(img);
    setOps([]);
    setRedo([]);
    setError("");
    setNotice(note);
    setSelectedSampleId(sampleId);
  }

  async function handleFile(file) {
    if (!file) return;
    try {
      const { imageId: id, image, scaled } = await upload(file);
      start(id, image, scaled ? "Large image: reduced to 1600 px on the longest side." : "", file.name);
      keepOriginalFile(file);
    } catch (e) {
      setError(e.message);
    }
  }

  async function loadBuiltin(sample) {
    setSampleLoading(true);
    setError("");
    try {
      const { imageId: id, image, scaled } = await uploadFromUrl(sample.url, sample.file);
      start(id, image, scaled ? "Large image: reduced to 1600 px on the longest side." : "", sample.file, sample.id,
        { origin: "sample" });
    } catch (e) {
      setError(e.message);
    } finally {
      setSampleLoading(false);
    }
  }

  async function loadSample() {
    try {
      const { imageId: id, image } = await uploadSample(sampleImage());
      start(id, image, "", "sample", "", { origin: "synthetic" });
    } catch (e) {
      setError(e.message);
    }
  }

  // Closing the tool discards its unapplied change, like Cancel.
  function closeTool() {
    setTool(null);
    setParams({});
    setDirty(false);
  }

  function openCategory(id) {
    setNavDir("forward");
    setCategory(id);
    closeTool();
  }

  function backToCategories() {
    setNavDir("back");
    setCategory(null);
    closeTool();
  }

  // what Ask AI can attach in the Edit view
  const editSources = useMemo(() => [
    {
      kind: "result", label: "Current result", thumb: () => thumbnail(committed),
      build: async () => ({ attach: "result", imageId, operations: ops, imageLabel: "Current result (after the applied steps)" }),
    },
    {
      kind: "original", label: "Original image", thumb: () => thumbnail(original),
      build: async () => ({ attach: "original", imageId, imageLabel: "Original image" }),
    },
  ], [committed, original, imageId, ops]);

  // "Open tool" on an AI suggestion: open the tool in the tools panel with the
  // suggested values (kept inside the sliders' range and step); the user
  // sees the formula and the preview, and applies it or not
  async function openSuggestion(s) {
    const cat = CATEGORIES.find((c) => c.tools.includes(s.type));
    if (!cat || !TOOLS[s.type]) return "This tool is not available here.";
    let p;
    setBusy(true);
    try {
      // a matching reference is uploaded (or the original taken) first
      p = await suggestionParams(s, committed, { imageId, image: original });
    } catch (e) {
      return e.message;
    } finally {
      setBusy(false);
    }
    setToolsOpen(true);
    if (category !== cat.id) setNavDir("forward");
    setCategory(cat.id);
    setTool(s.type);
    setParams(p);
    setDirty(true);
  }

  function selectTool(t) {
    setTool(t);
    setParams(defaultParams(t, committed));
    // these tools have no "do nothing" value, so show their default effect right away
    setDirty(PREVIEW_ON_OPEN.has(t));
  }

  // Returns true when the backend accepted the new operation list.
  // keepControls: this result should not reset the open tool's sliders.
  async function commit(nextOps, keepControls = false) {
    setBusy(true);
    try {
      const out = await processImage(imageId, nextOps);
      if (keepControls) keepFor.current = out;
      setOps(nextOps);
      setCommitted(out);
      setError("");
      setExported("");
      return true;
    } catch (e) {
      setError(e.message);
      return false;
    } finally {
      setBusy(false);
    }
  }

  async function apply() {
    if (neutral) return;
    const op = makeOp(tool, params);
    const last = ops[ops.length - 1];
    // the same detection tool again replaces its step, so it still sees the
    // image underneath rather than its own previous drawing. Line detection
    // replaces every detection step at the end of the list (line, edge or
    // corner): their red lines, edges and green circles would otherwise be
    // detected as lines.
    let base = ops;
    if (tool === "line_detection" || tool === "lane_detection") {
      while (base.length && APPLY_ONLY.has(base[base.length - 1].type)) base = base.slice(0, -1);
    } else if (APPLY_ONLY.has(tool) && last?.type === tool) {
      base = ops.slice(0, -1);
    }
    const nextOps = [...base, op];
    if (await commit(nextOps, APPLY_ONLY.has(tool))) setRedo([]);
  }

  async function undo() {
    if (!ops.length) return;
    const last = ops[ops.length - 1];
    if (await commit(ops.slice(0, -1))) setRedo((r) => [last, ...r]);
  }

  async function redoOp() {
    if (!redo.length) return;
    const [first, ...rest] = redo;
    if (await commit([...ops, first])) setRedo(rest);
  }

  function reset() {
    setRedo([]);
    setOps([]);
    setCommitted(original);
  }

  async function handleExport() {
    setBusy(true);
    setExported("");
    try {
      const blob = await exportImage(imageId, ops, exportFormat);
      const name = `${fileName}_processed.${EXPORT_FORMATS[exportFormat].ext}`;
      saveBlob(blob, name);
      setExported(`Downloaded ${name}`);
      setError("");
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }

  function exportRecipe() {
    try {
      const recipe = createRecipe(ops, {
        name: fileName, width: original?.width, height: original?.height,
      });
      const blob = new Blob([JSON.stringify(recipe, null, 2)], { type: "application/json" });
      const name = `${fileName}_recipe.json`;
      saveBlob(blob, name);
      setNotice(`Recipe downloaded: ${name}. It contains steps and settings, not the image.`);
      setError("");
    } catch (e) {
      setError(e.message);
    }
  }

  async function importRecipe(file) {
    if (!file) return;
    if (file.size > MAX_RECIPE_BYTES) {
      setError("The recipe is larger than 256 KB.");
      return;
    }
    try {
      const recipe = parseRecipe(await file.text());
      if (ops.length && !window.confirm(
        `Replace the current ${ops.length} step${ops.length === 1 ? "" : "s"} with the ${recipe.operations.length} step${recipe.operations.length === 1 ? "" : "s"} from this recipe?`,
      )) return;
      // commit is atomic: the current history stays in place if /process
      // rejects any imported operation or parameter.
      if (await commit(recipe.operations)) {
        setRedo([]);
        closeTool();
        const source = recipe.source || {};
        const different = source.width && source.height
          && (source.width !== original.width || source.height !== original.height);
        setNotice(
          `Recipe applied: ${recipe.operations.length} step${recipe.operations.length === 1 ? "" : "s"}.`
          + (different ? " The recipe's original image dimensions were different; check geometric steps." : ""),
        );
      }
    } catch (e) {
      setError(e.message);
    }
  }

  const t = tool ? TOOLS[tool] : null;
  const siftBaseOps = useMemo(() => ops.filter((op) => !APPLY_ONLY.has(op.type)), [ops]);
  const cat = CATEGORIES.find((c) => c.id === category);
  const shown = preview || committed;
  const processedNote = computing
    ? "Computing preview…"
    : preview
      ? `Preview ${preview.width}×${preview.height}, not applied`
      : committed ? `${committed.width}×${committed.height} · ${ops.length} step${ops.length === 1 ? "" : "s"}` : "";

  const exportFooter = committed && (
    <>
      <div className="export-row">
        <label className="select">
          <span>Format</span>
          <select value={exportFormat} onChange={(e) => setExportFormat(e.target.value)}>
            {Object.entries(EXPORT_FORMATS).map(([k, v]) => (
              <option key={k} value={k} disabled={k === "tiff" && backend !== "server"}>
                {v.label}{k === "tiff" && backend !== "server" ? " (needs backend)" : ""}
              </option>
            ))}
          </select>
        </label>
        <button className="primary grow" onClick={handleExport} disabled={busy}>Download result</button>
      </div>
      <p className="hint">
        {preview || (tool === "crop" && !neutral)
          ? "Downloads the applied steps only. Apply or cancel the current change first."
          : exported || `Saves the result of ${ops.length} applied step${ops.length === 1 ? "" : "s"}.`}
      </p>
    </>
  );

  return (
    <div className="app">
      <header className="top">
        <div>
          <h1>Image Lab</h1>
          <p className="sub">Prototype of the interactive web-based image processing platform</p>
        </div>
        <button
          type="button"
          className={"status " + backend + (outdatedTools.length ? " outdated" : "")}
          onClick={recheckBackend}
          title={
            outdatedTools.length
              ? `Connected to ${API_URL}, but this backend does not know: ${outdatedTools.map((k) => TOOLS[k].label).join(", ")}. It was probably started before the code was updated: stop it and run it again. Click to check again.`
              : backend === "server"
                ? `Connected to ${API_URL} (${backendOps ? backendOps.length : "?"} operations). Click to check again.`
                : `No backend at ${API_URL}; requests are simulated in the browser. Start it, then click here to check again.`
          }
        >
          <span className="dot" aria-hidden="true" />
          {outdatedTools.length
            ? `Backend is outdated: restart it (${outdatedTools.length} tool${outdatedTools.length > 1 ? "s" : ""} missing)`
            : backend === "server" ? "Backend connected" : backend === "checking" ? "Checking backend…" : "Backend offline: simulated in browser"}
        </button>
      </header>

      <div className="view-row">
        <div className="view-switch" role="tablist" aria-label="View">
          <button type="button" role="tab" aria-selected={view === "edit"}
            className={view === "edit" ? "on" : ""} onClick={() => setView("edit")}>Edit</button>
          <button type="button" role="tab" aria-selected={view === "compare"}
            className={view === "compare" ? "on" : ""}
            onClick={() => setView("compare")}>Compare</button>
          <button type="button" role="tab" aria-selected={view === "camera"}
            className={view === "camera" ? "on" : ""} onClick={() => setView("camera")}>Camera</button>
        </div>
        {(view === "camera" || original) && (
          <button type="button" className={"ask-ai" + (aiOpen ? " on" : "")} onClick={() => setAiOpen((o) => !o)}
            aria-expanded={aiOpen} title={aiOpen ? "Close Ask AI" : ASK_AI_TITLE[view]}>
            <SparkleIcon size={17} className="gradient" /> Ask AI
          </button>
        )}
      </div>

      {view !== "camera" && <SampleCarousel
        index={sampleIndex}
        onIndexChange={setSampleIndex}
        onSelect={loadBuiltin}
        loading={sampleLoading}
        selectedId={selectedSampleId}
        feature={view === "compare" && committed ? (compareFeature || {
          title: "Base Image",
          detail: `${committed.width}×${committed.height}`,
          image: committed,
        }) : null}
      />}

      {view === "camera" ? (
        <main>
          <CameraPanel
            tools={TOOLS}
            defaultParams={defaultParams}
            opParams={opParams}
            makeOp={makeOp}
            isNeutral={isNeutral}
            opLabel={opLabel}
            ToolControls={ToolControls}
            Formula={Formula}
            TexBits={TexBits}
            icons={ICONS}
            toolsOpen={toolsOpen}
            setToolsOpen={setToolsOpen}
            backend={backend}
            aiOpen={aiOpen}
            onCloseAi={() => setAiOpen(false)}
            suggestionParams={suggestionParams}
          />
        </main>
      ) : !original ? (
        <main className="empty">
          <div
            className={"drop" + (dragging ? " over" : "")}
            onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
            onDragLeave={() => setDragging(false)}
            onDrop={(e) => { e.preventDefault(); setDragging(false); handleFile(e.dataTransfer.files[0]); }}
          >
            <h2>Load an image to start</h2>
            <p>Pick a sample above, drop a JPEG, PNG or TIFF here, or choose a file from your computer.</p>
            <div className="row">
              <button className="primary" onClick={() => fileRef.current.click()}>Choose image</button>
              <button onClick={loadSample}>Use generated test image</button>
              <button onClick={() => setView("camera")}>Use camera</button>
            </div>
            {error && <p className="error" role="alert">{error}</p>}
          </div>
        </main>
      ) : view === "compare" ? (
        <main className="compare-page">
          {notice && <p className="notice">{notice}</p>}
          <div className="row">
            <button onClick={() => fileRef.current.click()}>Load another image</button>
          </div>
          {error && <p className="error" role="alert">{error}</p>}
          <ComparePanel
            imageId={imageId}
            baseImage={committed}
            ops={ops}
            backend={backend}
            tools={TOOLS}
            categories={CATEGORIES}
            defaultParams={defaultParams}
            opParams={opParams}
            makeOp={makeOp}
            ToolControls={ToolControls}
            opLabel={opLabel}
            ImageCanvas={ImageCanvas}
            onFeature={onCompareFeature}
            aiOpen={aiOpen}
            onCloseAi={() => setAiOpen(false)}
            chatKey={chatKey}
            suggestionParams={suggestionParams}
          />
        </main>
      ) : (
        <main className={"work" + (toolsOpen ? "" : " tools-closed") + (aiOpen ? " ai-open" : "")}>
          <aside ref={toolsRef} className={"tools panel" + (toolsOpen ? "" : " closed")} aria-label="Tools">
            <div className="tools-head">
              <button type="button" className="icon-btn" onClick={() => setToolsOpen((o) => !o)}
                aria-expanded={toolsOpen} aria-controls="tools-body"
                aria-label={toolsOpen ? "Hide tools" : "Show tools"} title={toolsOpen ? "Hide tools" : "Show tools"}>
                {ICONS.menu}
              </button>
              <h3 className="tools-title">{cat ? cat.label : "Tools"}</h3>
              {cat && (
                <button type="button" className="icon-btn back" onClick={backToCategories}
                  aria-label="Back to categories" title="Back to categories">
                  {ICONS.back}
                </button>
              )}
            </div>
            <span className="tools-rail" aria-hidden="true">Tools</span>

            <div className="tools-body" id="tools-body" inert={toolsOpen ? undefined : ""}>
              <div key={cat ? cat.id : "root"} className={"tools-view " + navDir}>
                {!cat ? (
                  <div className="category-list">
                    {CATEGORIES.map((c) => (
                      <button key={c.id} type="button" className="category" onClick={() => openCategory(c.id)}>
                        <span className="category-icon">{ICONS[c.id]}</span>
                        <span className="category-label">{c.label}</span>
                        <span className="category-chevron">{ICONS.chevron}</span>
                      </button>
                    ))}
                  </div>
                ) : (
                  <>
                    <div className="tool-list" role="tablist" aria-label={cat.label}>
                      {cat.tools.map((k) => {
                        const v = TOOLS[k];
                        const stale = outdatedTools.includes(k);
                        const offline = (v.backendOnly && backend !== "server") || stale;
                        const note = v.comingSoon ? null : stale ? "restart the backend" : offline ? "needs backend" : null;
                        return (
                          <button key={k} role="tab" aria-selected={tool === k}
                            disabled={v.comingSoon || offline}
                            title={note ? note[0].toUpperCase() + note.slice(1) : undefined}
                            className={"tool" + (tool === k ? " on" : "")} onClick={() => selectTool(k)}>
                            {v.label}
                            {note && <span className="note"> ({note})</span>}
                          </button>
                        );
                      })}
                    </div>

                    {!t ? (
                      <p className="hint">Choose a tool to see its formula and controls.</p>
                    ) : (
                      <>
                        <div className="formula">
                          <Formula tool={tool} params={params} img={committed} />
                          {t.eq && <span className="eqno">({t.eq})</span>}
                        </div>
                        <p className="hint"><TexBits text={t.describe} /></p>

                        <ToolControls tool={tool} params={params} setParams={editParams} img={committed}
                          source={imageId ? { imageId, image: original } : null} />

                        {APPLY_ONLY.has(tool) && (
                          <p className="hint">The image updates only when you press Apply. Pressing Apply again replaces this step.</p>
                        )}
                        <div className="row">
                          <button className="primary" onClick={apply} disabled={neutral || busy}>Apply {t.label.toLowerCase()}</button>
                          {tool !== "grayscale" && (
                            <button onClick={() => { setParams(defaultParams(tool, committed)); setDirty(false); }} disabled={busy}>Cancel</button>
                          )}
                        </div>
                      </>
                    )}
                  </>
                )}
              </div>

              <h3 className="gap">History</h3>
              {ops.length === 0 ? (
                <p className="hint">No operations yet. Applied steps appear here in order.</p>
              ) : (
                <ol className="history">{ops.map((op, i) => <li key={i}><TexBits text={opLabel(op)} /></li>)}</ol>
              )}
              <div className="row">
                <button onClick={undo} disabled={!ops.length || busy}>Undo</button>
                <button onClick={redoOp} disabled={!redo.length || busy}>Redo</button>
                <button onClick={reset} disabled={!ops.length || busy}>Reset</button>
              </div>
              <div className="row">
                <button onClick={exportRecipe} disabled={!ops.length || busy}>Export recipe</button>
                <button onClick={() => recipeRef.current.click()} disabled={backend !== "server" || busy}
                  title={backend !== "server" ? "Recipe import needs backend validation" : undefined}>
                  Import recipe…
                </button>
              </div>
              <p className="hint">Recipes reproduce the applied steps and settings on a loaded image; they do not include the image.</p>

              <h3 className="gap">Image</h3>
              <div className="row">
                <button onClick={() => fileRef.current.click()}>Load another image</button>
              </div>
              {error && <p className="error" role="alert">{error}</p>}
            </div>
          </aside>

          <div className="stage">
            <section className="canvases">
              {notice && <p className="notice">{notice}</p>}
              <div className="pair">
                <ImageCanvas
                  image={original}
                  label="Original"
                  note={`${original.width}×${original.height}`}
                />
                <ImageCanvas
                  image={shown}
                  label="Processed"
                  note={processedNote}
                  probeBefore={tool !== "crop" ? committed : null}
                  overlay={tool === "crop" && committed && (
                    <CropOverlay img={committed} rect={params} onChange={editParams} />
                  )}
                  footer={exportFooter}
                />
              </div>
              {tool === "keypoint_detection" && params.method === "sift" && (
                <SiftScaleSpacePanel
                  imageId={imageId}
                  operations={siftBaseOps}
                  sigma={params.sift_sigma}
                  layers={params.sift_octave_layers}
                  backend={backend}
                  ImageCanvas={ImageCanvas}
                />
              )}
              {tool === "crop" && <p className="hint">Drag on the processed image to select the area to keep.</p>}
              {(HIST_TOOLS.has(tool) || (!tool && HIST_TOOLS.has(ops[ops.length - 1]?.type))) && (
                <div className="pair hist-pair">
                  <HistogramChart image={original} title="Original histogram" />
                  <HistogramChart
                    image={shown}
                    title={preview ? "Result histogram (preview)" : "Result histogram"}
                    wanted={tool === "histogram_matching" && preview
                      ? wantedHistogram(params, shown.width * shown.height) : null}
                  />
                </div>
              )}
            </section>

          </div>

          <AssistantPanel
            open={aiOpen}
            onClose={() => setAiOpen(false)}
            view="edit"
            chatKey={chatKey}
            sources={editSources}
            thumbKey={committed}
            tools={TOOLS}
            onOpenTool={openSuggestion}
            backend={backend}
          />
        </main>
      )}

      <input ref={fileRef} type="file" accept="image/jpeg,image/png,image/tiff,.tif,.tiff" hidden
        onChange={(e) => { handleFile(e.target.files[0]); e.target.value = ""; }} />
      <input ref={recipeRef} type="file" accept="application/json,.json" hidden
        onChange={(e) => { importRecipe(e.target.files[0]); e.target.value = ""; }} />
    </div>
  );
}
