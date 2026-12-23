import React, { useEffect, useId, useRef, useState } from "react";
import { bumpFor, nudge, onGrid, parseNumber, snapValue } from "./numberField.js";

/**
 * A parameter slider with a - button on the left, a + button on the right and a
 * number box: click the number to type a value. The box reads "2.5", "2,5" and
 * "5/2" the same way; Enter or leaving the box applies it, Esc cancels, the
 * arrow keys step. + and - move by 0.1 (Shift: by the slider's own step).
 */
export default function SliderField({ name, value, min, max, step, display, disabled = false, onChange }) {
  const id = useId();
  const [draft, setDraft] = useState(null); // text while the box is being edited
  const [bad, setBad] = useState(false);
  const cancelled = useRef(false);
  const timer = useRef(null);
  const range = { min, max, step };
  useEffect(() => () => clearTimeout(timer.current), []);

  const shown = onGrid(value, step) ? display : String(Number(value.toFixed(4)));
  const by = bumpFor(min, max, step);
  const set = (v) => { if (v !== value) onChange(v); };

  const commit = () => {
    if (cancelled.current) { cancelled.current = false; setDraft(null); return; }
    if (draft === null) return;
    const parsed = parseNumber(draft);
    setDraft(null);
    if (parsed === null) {
      setBad(true);
      clearTimeout(timer.current);
      timer.current = setTimeout(() => setBad(false), 1200);
      return;
    }
    if (parsed === value) return; // nothing typed: leave the value alone
    set(snapValue(parsed, range));
  };

  const onKeyDown = (e) => {
    if (e.key === "Enter") e.currentTarget.blur();
    else if (e.key === "Escape") { cancelled.current = true; e.currentTarget.blur(); }
    else if (e.key === "ArrowUp" || e.key === "ArrowDown") {
      e.preventDefault();
      const base = parseNumber(draft ?? "") ?? value;
      const next = nudge(base, e.key === "ArrowUp" ? 1 : -1, range, e.shiftKey);
      setDraft(String(next));
      set(next);
    }
  };

  const fmtBy = Number(by.toFixed(4));
  return (
    <div className="slider">
      <div className="slider-head">
        <label htmlFor={id} className="slider-name">{name}</label>
        <input
          type="text" className={"slider-number" + (bad ? " bad" : "")} inputMode="text" enterKeyHint="done"
          autoComplete="off" spellCheck={false} disabled={disabled}
          aria-label="Value: type 2.5, 2,5 or 5/2" aria-invalid={bad || undefined}
          title="Click and type a value (2.5, 2,5 or 5/2), then press Enter"
          value={draft ?? shown}
          onFocus={(e) => { cancelled.current = false; setDraft(String(Number(value.toFixed(6)))); e.currentTarget.select(); }}
          onChange={(e) => setDraft(e.target.value)}
          onBlur={commit}
          onKeyDown={onKeyDown}
        />
      </div>
      <div className="slider-row">
        <button type="button" className="step-btn" disabled={disabled || value <= min}
          aria-label="Decrease" title={`−${fmtBy} (Shift: −${step})`}
          onClick={(e) => set(nudge(value, -1, range, e.shiftKey))}>−</button>
        <input id={id} type="range" min={min} max={max} step={step} value={value} disabled={disabled}
          onChange={(e) => onChange(Number(e.target.value))} />
        <button type="button" className="step-btn" disabled={disabled || value >= max}
          aria-label="Increase" title={`+${fmtBy} (Shift: +${step})`}
          onClick={(e) => set(nudge(value, 1, range, e.shiftKey))}>+</button>
      </div>
    </div>
  );
}
