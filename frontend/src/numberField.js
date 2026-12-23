// Helpers for the slider's number box: reading what the user typed, and the
// size of the + / - buttons. Pure functions, no React.

const DECIMAL = /^[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:e[+-]?\d+)?$/i;

const clean = (v) => Number(v.toFixed(6)); // 0.1 + 0.2 -> 0.3

function parseDecimal(part) {
  // a decimal comma ("2,5") is a decimal point; only one comma is allowed
  const t = part.replace(",", ".");
  return DECIMAL.test(t) ? Number(t) : null;
}

/**
 * "2.5", "2,5", "5/2", "-3/4", " 1,25 " -> a number; anything else -> null.
 * A fraction is a / b with plain decimals on both sides; b = 0 is refused.
 */
export function parseNumber(text) {
  if (text == null) return null;
  const t = String(text)
    .trim()
    .replace(/[\u2212\u2012\u2013]/g, "-") // typographic minus signs
    .replace(/\s*[/\u00f7]\s*/g, "/");     // "5 / 2", "5 ÷ 2"
  if (!t || /\s/.test(t)) return null;     // "2 1/2" would be ambiguous
  const parts = t.split("/");
  if (parts.length > 2) return null;
  const nums = parts.map(parseDecimal);
  if (nums.some((n) => n === null || !Number.isFinite(n))) return null;
  if (nums.length === 1) return nums[0];
  if (nums[1] === 0) return null;
  const v = nums[0] / nums[1];
  return Number.isFinite(v) ? clean(v) : null;
}

/**
 * Put a typed or stepped value into the slider's range and grid.
 *  - step 2 (window sizes 3, 5, 7 ...): stays on the min, min + 2, ... grid
 *  - any other step >= 1: a whole number
 *  - step < 1: free, rounded to 6 decimals (the number box shows what was typed)
 */
export function snapValue(v, { min, max, step }) {
  let x = Math.min(Math.max(v, min), max);
  if (step === 2) {
    x = min + Math.round((x - min) / 2) * 2;
    if (x > max) x = min + Math.floor((max - min) / 2) * 2;
  } else if (step >= 1) {
    x = Math.round(x);
    if (x > max) x = Math.floor(max);
    if (x < min) x = Math.ceil(min);
  } else {
    x = clean(x);
  }
  return x;
}

/**
 * How far + and - move the value: 0.1 for fractional sliders (a multiple of the
 * slider's step, and at most a fifth of the range so a tiny range still works),
 * the slider's own step when that is 1 or more (window sizes stay odd).
 */
export function bumpFor(min, max, step) {
  if (step >= 1) return step;
  const target = Math.min(0.1, (max - min) / 5);
  return Math.max(step, clean(Math.round(target / step) * step));
}

/** The value one + or - press gives; fine = use the slider's own step. */
export function nudge(value, dir, { min, max, step }, fine = false) {
  const by = fine ? step : bumpFor(min, max, step);
  return snapValue(clean(value + dir * by), { min, max, step });
}

/** Is the value on the slider's step grid (so the usual formatting is right)? */
export function onGrid(value, step) {
  return step >= 1 || Math.abs(value / step - Math.round(value / step)) < 1e-6;
}
