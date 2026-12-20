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

A tool named in the question ("histogram matching", "eşitleme", "median")
is suggested first, with values taken from the measurements where it has
any, so the answer follows what the user asked for.
"""

import re
import unicodedata

from .catalog import tools, validate_suggestion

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


# Other names users write for a tool (English and Turkish), besides the
# tool's own name with spaces ("gaussian blur"). Compared without accents
# and case, so "eşleme" also matches "esleme".
ALIASES = {
    "histogram_matching": ["histogram matching", "matching", "histogram specification", "specification",
                           "eslestirme", "esleme", "eslestir", "histogram esle"],
    "histogram_equalization": ["equalization", "equalisation", "equalize", "equalise", "esitleme", "esitle"],
    "contrast": ["contrast stretching", "kontrast"],
    "gaussian_blur": ["gaussian blur", "gauss blur", "bulaniklastir"],
    "sharpen": ["unsharp", "keskinlestir", "netlestir"],
    "median": ["median filter", "medyan"],
    "grayscale": ["gray scale", "griye", "gri ton", "siyah beyaz"],
}


# histogram tools reshape each channel's histogram on its own on RGB, which
# moves the colours; on a colour image they are suggested on Y instead
LUMA_TOOLS = {"histogram_matching", "histogram_equalization"}


def _plain(text: str) -> str:
    text = text.lower().replace("ı", "i")
    text = unicodedata.normalize("NFKD", text)
    return "".join(c for c in text if not unicodedata.combining(c))


def requested_tools(question: str, view: str = "edit") -> list[str]:
    """Tools of the view that the question names, in the order they appear."""
    q = _plain(question or "")
    found: list[tuple[int, str]] = []
    for op_type in tools(view):
        names = [op_type.replace("_", " ")] + ALIASES.get(op_type, [])
        hits = [m.start() for n in names for m in re.finditer(r"\b" + re.escape(n), q)]
        if hits:
            found.append((min(hits), op_type))
    # "histogram matching" also contains "histogram", never "equalization",
    # so the two do not collide; keep each tool once, first mention first
    return [t for _, t in sorted(found)]


def _requested(op_type: str, m: dict | None) -> tuple[dict, str]:
    """Parameters and reason for a tool the user asked for by name."""
    if op_type == "histogram_matching":
        mean, std = 128, 50
        if m is not None:
            # a dark or bright image moves to mid-gray; a narrow range gets a wide Gaussian
            spread = m["p99"] - m["p1"]
            std = 55 if spread < 150 else 45
            now = f"now mean {m['mean']:.0f}, std {m['std']:.0f}, most levels in [{m['p1']:.0f}, {m['p99']:.0f}]"
        else:
            now = "no image attached, so general values"
        return ({"target": "gaussian", "mean": mean, "std": std},
                f"You asked for histogram matching ({now}). A Gaussian target with mu = {mean} puts the "
                f"brightness at mid-gray and sigma = {std} spreads the levels over most of 0-255. Raise mu "
                "for a brighter result, lower sigma for a softer one.")
    if op_type == "histogram_equalization":
        return ({}, "You asked for histogram equalization: s_k = (L-1) * CDF(r_k) spreads the gray levels "
                    "so the histogram becomes as flat as possible. It has no parameters.")
    if op_type == "contrast" and m is not None and m["p99"] > m["p1"]:
        lo, hi = round(m["p1"]), round(m["p99"])
        return ({"r_min": lo, "r_max": hi}, f"You asked for contrast stretching: [{lo}, {hi}] is mapped onto [0, 255].")
    return (_starting_values(op_type), "You asked for this tool; it opens with starting values, adjust them with the sliders.")


# starting values for required parameters of tools asked for by name
STARTING = {"size": 3, "sigma": 1.0, "noise_std": 10.0, "c0": 0.3, "width": 0.05, "q": 1.0, "r": 10.0,
            "r_min": 0, "r_max": 255, "amount": 1.0}


# tools whose required parameters depend on each other
STARTING_BY_TOOL = {
    "uniform_noise": {"a": -20, "b": 20},
    "rayleigh_noise": {"a": 0, "b": 400},
    "exponential_noise": {"a": 0.1},
    "gamma_noise": {"nu": 4},
}


def _starting_values(op_type: str) -> dict:
    """Values for the parameters a tool requires (the others have defaults)."""
    if op_type in STARTING_BY_TOOL:
        return dict(STARTING_BY_TOOL[op_type])
    schema = tools()[op_type].model_json_schema()
    out = {}
    for name in schema.get("required", []):
        prop = schema["properties"].get(name, {})
        if name in STARTING:
            out[name] = STARTING[name]
        elif "enum" in prop:
            out[name] = prop["enum"][0]
        elif "minimum" in prop:
            out[name] = prop["minimum"]
    return out


def suggest(m: dict | None, question: str = "", view: str = "edit") -> tuple[list[str], list[dict]]:
    """(findings as sentences, suggested operations with a reason each)."""
    findings: list[str] = []
    raw: list[tuple[str, dict, str]] = []
    for op_type in requested_tools(question, view):
        params, reason = _requested(op_type, m)
        # on a colour image the histogram tools work on the luma, so the colours stay
        if op_type in LUMA_TOOLS and m is not None and not m["grayscale"]:
            params = {**params, "apply_to": "y"}
            reason += " Applied to Y (YCbCr luma), so only the brightness changes and the colours stay."
        raw.append((op_type, params, reason))
    if m is None:
        return findings, _valid(raw, view)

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

    if not findings:
        findings.append("No strong noise, blur, periodic pattern or contrast problem was measured.")
    return findings, _valid(raw, view)


def _valid(raw: list[tuple[str, dict, str]], view: str = "edit") -> list[dict]:
    """The valid suggestions in the view, each tool once, at most four."""
    suggestions, seen = [], set()
    for op_type, params, reason in raw:
        if op_type in seen:
            continue
        op = validate_suggestion(op_type, params, view)
        if op is not None:
            seen.add(op_type)
            suggestions.append({**op, "reason": reason})
    return suggestions[:4]


def _change(new: float, old: float) -> str:
    if abs(old) < 1e-9:
        return ""
    pct = (new - old) / old * 100
    return f" ({pct:+.0f}%)"


def compare(panels: list[dict], question: str = "") -> tuple[list[str], list[dict]]:
    """The Compare view without AI: the measurements of the base image and of
    each card side by side, the change against the base, and which card is
    lowest in noise and highest in sharpness. It cannot judge the picture
    itself, so it names the numbers and leaves the choice to the user."""
    base, cards = panels[0], panels[1:]
    findings = [
        f"{base['label']}: noise sigma {base['noise_sigma']:.1f}, sharpness (Laplacian variance) "
        f"{base['blur_score']:.0f}, most levels in [{base['p1']:.0f}, {base['p99']:.0f}], mean {base['mean']:.0f}"
        + (f", {base['impulse_ratio'] * 100:.1f}% impulses" if base["impulse_ratio"] >= IMPULSE_MIN else "") + "."
    ]
    for c in cards:
        findings.append(
            f"{c['label']}: noise sigma {c['noise_sigma']:.1f}{_change(c['noise_sigma'], base['noise_sigma'])}, "
            f"sharpness {c['blur_score']:.0f}{_change(c['blur_score'], base['blur_score'])}, "
            f"levels [{c['p1']:.0f}, {c['p99']:.0f}], mean {c['mean']:.0f}"
            + (f", {c['impulse_ratio'] * 100:.1f}% impulses" if c["impulse_ratio"] >= IMPULSE_MIN else "") + ".")
    if len(cards) > 1:
        quiet = min(cards, key=lambda c: c["noise_sigma"])
        text = f"Least noise: {quiet['label']}."
        # noise raises the Laplacian variance too, so sharpness is only
        # compared among the cards that did not add noise
        calm = [c for c in cards if c["noise_sigma"] <= base["noise_sigma"] * 1.1]
        if len(calm) > 1:
            sharp = max(calm, key=lambda c: c["blur_score"])
            if sharp is not quiet:
                text += f" Sharpest of those that did not add noise: {sharp['label']}."
        louder = [c["label"] for c in cards if c["noise_sigma"] > base["noise_sigma"] * 1.5]
        if louder:
            text += f" More noise than the base: {', '.join(louder)}."
        findings.append(text + " Less noise usually comes with softer edges: choose by what the image needs.")
    findings.append("Lower noise sigma means less noise; a higher Laplacian variance means sharper edges and "
                    "detail (noise raises it too); a wider level range means more contrast.")
    raw = [(t, *_requested(t, base)) for t in requested_tools(question, "compare")]
    return findings, _valid(raw, "compare")
