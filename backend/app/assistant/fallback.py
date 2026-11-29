"""Rule-based suggestions from the measurements, with no AI involved.

Used when the model cannot answer: no API key, quota exhausted, every model
busy, or no internet. It only diagnoses degradations; it cannot answer free
questions about the picture. The thresholds were set on the built-in sample
images with known added noise (clean images vs. noisy ones):

  impulse_ratio >= 0.005   clean images 0.0001 at most, 5 % salt-and-pepper 0.03-0.05
  periodic_peak >= 25      clean images 10 at most, sine interference 70 and above,
  and amplitude >= 2       and a spike worth at least 2 gray levels (stripes of 20-30
                           levels measured 18-28; a noise-free synthetic image can
                           have a prominent but invisible spike of 0.02)
  noise_sigma   >= 6       clean photos mostly 0.5-3, added std 10-13 measured 10-13.5
  blur_score    <  100     clean images 267 and above, Gaussian blur sigma 3 gave 2-27
  p99 - p1      <  150     a narrow luma range: low contrast
"""

from .catalog import validate_suggestion

IMPULSE_MIN = 0.005
PERIODIC_MIN = 25.0
PERIODIC_AMPLITUDE_MIN = 2.0
NOISE_MIN = 6.0
BLUR_MAX = 100.0
RANGE_MIN = 150.0


def _odd(x: float, low: int = 3, high: int = 15) -> int:
    n = int(round(x))
    n = n if n % 2 else n + 1
    return max(low, min(high, n))


def suggest(m: dict) -> tuple[list[str], list[dict]]:
    """(findings as sentences, suggested operations with a reason each)."""
    findings: list[str] = []
    raw: list[tuple[str, dict, str]] = []

    if m["impulse_ratio"] >= IMPULSE_MIN:
        pct = m["impulse_ratio"] * 100
        findings.append(f"{pct:.1f}% of the pixels are isolated pure black or white dots: salt-and-pepper (impulse) noise.")
        size = 3 if pct < 10 else 5
        raw.append(("median", {"size": size},
                    "The median ignores the extreme values in each window, so isolated black and white dots disappear while edges stay sharp."))
        raw.append(("adaptive_median", {"s_max": 7},
                    "Replaces only the pixels detected as impulses and grows the window where the noise is dense, keeping more detail."))

    if m["periodic_peak"] >= PERIODIC_MIN and m["periodic_amplitude"] >= PERIODIC_AMPLITUDE_MIN:
        c0 = round(min(max(m["periodic_peak_radius"], 0.01), 0.99), 3)
        findings.append(
            f"The Fourier spectrum has a sharp isolated peak (prominence {m['periodic_peak']:.0f}, "
            f"about {m['periodic_amplitude']:.0f} gray levels) "
            f"at D/D_max = {c0}: a periodic pattern such as stripes."
        )
        raw.append(("band_reject", {"c0": c0, "width": 0.05, "kind": "butterworth", "n": 2},
                    f"A band-reject filter centred at c0 = {c0} removes the ring of frequencies holding the stripes and keeps the rest."))

    if m["noise_sigma"] >= NOISE_MIN and m["impulse_ratio"] < IMPULSE_MIN:
        s = m["noise_sigma"]
        findings.append(f"The flat areas vary by about sigma = {s:.1f} gray levels: additive random noise.")
        raw.append(("denoise_gaussian", {"noise_std": round(min(s, 128), 1), "size": 5},
                    f"Local Wiener filtering with the measured noise std ({s:.1f}) smooths flat areas strongly and edges weakly."))
        raw.append(("gaussian_blur", {"sigma": 1.0},
                    "A light Gaussian blur averages the noise away; simpler, but it also softens edges."))

    if m["blur_score"] < BLUR_MAX and m["noise_sigma"] < NOISE_MIN and m["impulse_ratio"] < IMPULSE_MIN:
        findings.append(f"Few sharp edges (Laplacian variance {m['blur_score']:.0f}): the image looks blurred.")
        raw.append(("sharpen", {"amount": 1.5, "sigma": 1.5},
                    "Unsharp masking adds back the difference between the image and its blurred copy, which strengthens edges."))

    if m["p99"] - m["p1"] < RANGE_MIN:
        lo, hi = round(m["p1"]), round(m["p99"])
        if hi > lo:
            findings.append(f"Most pixels lie between {lo} and {hi}, a narrow part of 0-255: low contrast.")
            raw.append(("contrast", {"r_min": lo, "r_max": hi},
                        f"Contrast stretching maps [{lo}, {hi}] onto the full range [0, 255]."))

    suggestions = []
    for op_type, params, reason in raw:
        op = validate_suggestion(op_type, params)
        if op is not None:
            suggestions.append({**op, "reason": reason})
    if not findings:
        findings.append("No strong noise, blur, periodic pattern or contrast problem was measured.")
    return findings, suggestions[:4]
