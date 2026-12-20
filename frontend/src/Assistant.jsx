// "Ask AI" panel of the Edit view: a chat with Gemini about the image.
//
// The backend (POST /assistant/chat) measures the attached image (noise,
// impulses, blur, contrast, Fourier peaks) and sends it with the
// measurements to Gemini, which may only suggest the platform's own tools.
// When Gemini cannot answer, the backend answers from the measurements alone
// (marked "not AI"). Each suggestion has an "Open tool" button that opens the
// tool in the tools panel with the suggested values; the user applies it.
//
// The same panel serves the Edit, Compare and Camera views (view): each
// tells it what can be attached (sources) and has its own conversation.
//
// The conversation lives in this component and is sent in full with every
// question; the panel stays mounted while closed, so it is kept. It is also
// written to this tab's sessionStorage under the image's chatKey, so a
// reload (Edge putting the tab to sleep, say) brings it back; a new image
// gets a new key and starts a new conversation.

import React, { useEffect, useId, useMemo, useRef, useState } from "react";
import { askAssistant } from "./api.js";
import { BUILTIN_SAMPLES } from "./builtinSamples.js";

const CHAT_KEY = "imagelab-chat"; // one saved conversation per view: imagelab-chat-edit, ...
const NOT_WRITTEN = Symbol("not written");

function readChat(view, key) {
  try {
    const saved = JSON.parse(sessionStorage.getItem(`${CHAT_KEY}-${view}`) || "null");
    return saved && saved.key === key && Array.isArray(saved.messages) ? saved.messages : [];
  } catch {
    return [];
  }
}

function writeChat(view, key, messages) {
  try {
    sessionStorage.setItem(`${CHAT_KEY}-${view}`, JSON.stringify({ key, messages }));
  } catch { /* storage unavailable or full: the chat still works, it is just not kept */ }
}

const svg = {
  width: 18, height: 18, viewBox: "0 0 20 20", fill: "none", stroke: "currentColor",
  strokeWidth: 1.7, strokeLinecap: "round", strokeLinejoin: "round", "aria-hidden": true,
};

// the four-pointed AI sparkle; className "gradient" fills it blue-violet-teal
export function SparkleIcon({ size = 18, className = "" }) {
  const id = "sparkle-" + useId().replace(/:/g, "");
  const gradient = className.split(" ").includes("gradient");
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" aria-hidden="true" className={"sparkle " + className}>
      {gradient && (
        <defs>
          <linearGradient id={id} x1="3" y1="21" x2="21" y2="3" gradientUnits="userSpaceOnUse">
            <stop offset="0" stopColor="#4f8df7" />
            <stop offset="0.55" stopColor="#9b72f2" />
            <stop offset="1" stopColor="#3fc1b0" />
          </linearGradient>
        </defs>
      )}
      <path fill={gradient ? `url(#${id})` : "currentColor"}
        d="M12 2.5c.5 4.9 4.6 9 9.5 9.5-4.9.5-9 4.6-9.5 9.5-.5-4.9-4.6-9-9.5-9.5 4.9-.5 9-4.6 9.5-9.5z" />
    </svg>
  );
}

const PlusIcon = () => <svg {...svg}><path d="M10 4v12M4 10h12" /></svg>;
const SendIcon = () => <svg {...svg}><path d="M10 16V4M5 9l5-5 5 5" /></svg>;
const CloseIcon = () => <svg {...svg}><path d="M5 5l10 10M15 5L5 15" /></svg>;
const NewChatIcon = () => <svg {...svg}><path d="M4 16l1-3.5L13.5 4a1.4 1.4 0 012 2L7 14.5 4 16z" /></svg>;
const ImageIcon = () => (
  <svg {...svg}><rect x="3" y="4" width="14" height="12" rx="2" /><circle cx="7.5" cy="8.5" r="1.3" /><path d="M17 13l-4-4-6 7" /></svg>
);
const FileIcon = () => <svg {...svg}><path d="M10 13V4M6 8l4-4 4 4M4 16h12" /></svg>;

// What each view offers before the first question
const INTRO = {
  edit: {
    text: "Ask which tool fits this image. The answer is based on measurements of the image (noise, impulses, blur, contrast, periodic patterns) and suggests only Image Lab tools.",
    starters: [
      "Which filter should I use to enhance this image?",
      "What kind of noise does this image have?",
      "Bu görseldeki gürültüyü nasıl temizlerim?",
    ],
    openLabel: "Open tool",
  },
  camera: {
    text: "Ask about your live picture. The frame at the moment of your question is measured and sent; suggestions are tools that run live, and Try on camera shows them on the live picture at once.",
    starters: [
      "Which tool would improve my live picture?",
      "Is my camera picture noisy or blurred?",
      "Kenarları en iyi hangi araçla görürüm?",
    ],
    openLabel: "Try on camera",
  },
  compare: {
    text: "Ask which card works best. The base image and every card are measured and sent together; Add as a card puts a suggestion into the next free card.",
    starters: [
      "Which card works best, and why?",
      "Compare the noise and sharpness of the cards.",
      "Bu görsel için başka hangi aracı denemeliyim?",
    ],
    openLabel: "Add as a card",
  },
};

// a small preview of an ImageData or a canvas, as a data URL
export function thumbnail(img, side = 96) {
  if (!img || !img.width) return null;
  let src = img;
  if (!(img instanceof HTMLCanvasElement)) {
    src = document.createElement("canvas");
    src.width = img.width;
    src.height = img.height;
    src.getContext("2d").putImageData(img, 0, 0);
  }
  const s = Math.min(1, side / Math.max(img.width, img.height));
  const c = document.createElement("canvas");
  c.width = Math.max(1, Math.round(img.width * s));
  c.height = Math.max(1, Math.round(img.height * s));
  c.getContext("2d").drawImage(src, 0, 0, c.width, c.height);
  return c.toDataURL("image/jpeg", 0.8);
}

// Light Markdown of the replies: paragraphs, "- " and "1. " lists, **bold**,
// *italic* and `code`. Built as React elements, never as raw HTML.
function inline(text, key) {
  const parts = String(text).split(/(\*\*[^*]+\*\*|`[^`]+`|\*[^*\s][^*]*\*)/g);
  return parts.map((p, i) => {
    if (p.startsWith("**") && p.endsWith("**") && p.length > 4) return <strong key={`${key}-${i}`}>{p.slice(2, -2)}</strong>;
    if (p.startsWith("`") && p.endsWith("`") && p.length > 2) return <code key={`${key}-${i}`}>{p.slice(1, -1)}</code>;
    if (p.startsWith("*") && p.endsWith("*") && p.length > 2) return <em key={`${key}-${i}`}>{p.slice(1, -1)}</em>;
    return p;
  });
}

function Markdown({ text }) {
  const blocks = [];
  let list = null;
  String(text || "").split(/\r?\n/).forEach((raw, i) => {
    const line = raw.trimEnd();
    const bullet = line.match(/^\s*[-*•]\s+(.*)$/);
    const numbered = line.match(/^\s*\d+[.)]\s+(.*)$/);
    if (bullet || numbered) {
      const kind = bullet ? "ul" : "ol";
      if (!list || list.kind !== kind) {
        list = { kind, items: [] };
        blocks.push(list);
      }
      list.items.push(inline((bullet || numbered)[1], `li${i}`));
      return;
    }
    list = null;
    if (line.trim()) blocks.push({ kind: "p", content: inline(line.replace(/^#+\s*/, ""), `p${i}`) });
  });
  return blocks.map((b, i) => {
    if (b.kind === "p") return <p key={i}>{b.content}</p>;
    const List = b.kind;
    return <List key={i}>{b.items.map((item, j) => <li key={j}>{item}</li>)}</List>;
  });
}

const REFERENCE_LABEL = { original: "Original image", ...Object.fromEntries(BUILTIN_SAMPLES.map((x) => [x.id, x.label])) };

function paramSummary(params) {
  return Object.entries(params || {})
    .map(([k, v]) => {
      if (k === "reference") return `reference = ${REFERENCE_LABEL[v] || v}`;
      if (k === "apply_to") return v === "y" ? "on Y (luma, colours kept)" : v === "v" ? "on V (value, colours kept)" : "on RGB";
      return `${k} = ${typeof v === "number" ? +v.toFixed(3) : v}`;
    })
    .join(", ");
}

// onOpenTool may return a message (or fail) when the tool cannot be opened,
// for example when all Compare cards are in use; it is shown under the button
function Suggestion({ s, tools, onOpenTool, openLabel }) {
  const label = tools[s.type]?.label || s.type;
  const [note, setNote] = useState("");
  const [opening, setOpening] = useState(false);
  async function open() {
    setNote("");
    setOpening(true);
    try {
      const result = await onOpenTool(s);
      if (typeof result === "string") setNote(result);
    } catch (e) {
      setNote(e.message || "The tool could not be opened.");
    } finally {
      setOpening(false);
    }
  }
  return (
    <div className="ai-suggestion">
      <div className="ai-suggestion-head">
        <strong>{label}</strong>
        {Object.keys(s.params || {}).length > 0 && <span className="ai-params">{paramSummary(s.params)}</span>}
      </div>
      <p>{s.reason}</p>
      <button type="button" className="ai-open-tool" onClick={open} disabled={!tools[s.type] || opening}>
        {opening ? "Opening…" : openLabel}
      </button>
      {note && <p className="ai-open-note" role="alert">{note}</p>}
    </div>
  );
}

function Message({ m, tools, onOpenTool, openLabel }) {
  if (m.role === "user") {
    return (
      <div className="ai-msg user">
        {m.thumb && <img className="ai-msg-thumb" src={m.thumb} alt={m.attachLabel || "Attached image"} />}
        <div className="ai-bubble">{m.text}</div>
      </div>
    );
  }
  return (
    <div className={"ai-msg assistant" + (m.error ? " error" : "")}>
      <span className="ai-avatar"><SparkleIcon size={16} /></span>
      <div className="ai-answer">
        {m.error ? <p role="alert">{m.error}</p> : <Markdown text={m.text} />}
        {m.suggestions?.length > 0 && (
          <div className="ai-suggestions">
            {m.suggestions.map((s, i) => <Suggestion key={i} s={s} tools={tools} onOpenTool={onOpenTool} openLabel={openLabel} />)}
          </div>
        )}
        {!m.error && (
          <p className="ai-source">
            {m.mode === "gemini" ? `Gemini · ${m.model}` : "Automatic measurements (not AI)"}
            {m.notice && <span className="ai-notice"> · {m.notice}</span>}
          </p>
        )}
      </div>
    </div>
  );
}

function Thinking({ since }) {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    const t = setInterval(() => setNow(Date.now()), 500);
    return () => clearInterval(t);
  }, []);
  const s = Math.floor((now - since) / 1000);
  return (
    <div className="ai-msg assistant thinking" aria-live="polite">
      <span className="ai-avatar spinning"><SparkleIcon size={16} /></span>
      <div className="ai-answer">
        <p className="ai-thinking-text">
          Thinking<span className="ai-dots"><span>.</span><span>.</span><span>.</span></span>
          {s >= 3 && <span className="ai-elapsed"> {s} s</span>}
        </p>
        {s >= 20 && <p className="ai-source">The model is looking at the image and the measurements; this can take up to a minute.</p>}
      </div>
    </div>
  );
}

// sources: what can go with a question in this view, besides a file from the
// computer: [{ kind, label, thumb() -> data URL | null, build() -> Promise of
// { attach, imageId, operations, panels, file, imageLabel, thumb } }], the
// first one attached by default. build runs when the question is sent, so
// the camera sends the frame of that moment. thumbKey changes when the
// previews should be drawn again (a new result, say).
export default function AssistantPanel({
  open, onClose, view = "edit", chatKey, sources = [], thumbKey, tools, onOpenTool, backend,
}) {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const firstKind = sources[0]?.kind;
  // what goes with the next question: { kind } of a source, { kind: "file", file, url }, or null
  const [attach, setAttach] = useState(firstKind ? { kind: firstKind } : null);
  const [menuOpen, setMenuOpen] = useState(false);
  const [pending, setPending] = useState(null); // start time while waiting for an answer
  const listRef = useRef(null);
  const inputRef = useRef(null);
  const fileRef = useRef(null);
  const menuRef = useRef(null);
  const intro = INTRO[view] || INTRO.edit;

  const source = attach && attach.kind !== "file" ? sources.find((x) => x.kind === attach.kind) : null;
  // preview of the image that would be attached
  const sourceThumb = useMemo(() => (source && open ? source.thumb?.() ?? null : null),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [attach?.kind, thumbKey, open]);
  const attachThumb = attach?.kind === "file" ? attach.url : sourceThumb;
  const attachName = attach?.kind === "file" ? attach.file.name : source?.label;

  // a new image starts a new conversation about it; after a reload the
  // saved conversation of the same image comes back
  useEffect(() => {
    const saved = chatKey ? readChat(view, chatKey) : [];
    // a question the reload cut off before its answer arrived
    if (saved.length && saved[saved.length - 1].role === "user") {
      saved.push({ role: "assistant", error: "The page reloaded before the answer arrived. Ask again." });
    }
    setMessages(saved);
    setAttach(firstKind ? { kind: firstKind } : null);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [chatKey]);

  // the attached source went away (Compare with no cards, say): attach the first one
  useEffect(() => {
    if (attach && attach.kind !== "file" && !source) setAttach(firstKind ? { kind: firstKind } : null);
  }, [attach, source, firstKind]);

  // keep the conversation; skipped on mount and in the render where chatKey
  // changes, whose messages are not yet the loaded ones (writing them would
  // wipe the saved conversation before it is read back)
  const writtenKey = useRef(NOT_WRITTEN);
  useEffect(() => {
    if (writtenKey.current !== chatKey) {
      writtenKey.current = chatKey;
      return;
    }
    if (chatKey) writeChat(view, chatKey, messages);
  }, [messages, chatKey, view]);

  useEffect(() => {
    const el = listRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [messages, pending]);

  useEffect(() => {
    if (open) setTimeout(() => inputRef.current?.focus(), 250);
  }, [open]);

  // close the + menu on an outside click or Escape
  useEffect(() => {
    if (!menuOpen) return undefined;
    const onDown = (e) => { if (!menuRef.current?.contains(e.target)) setMenuOpen(false); };
    const onKey = (e) => { if (e.key === "Escape") setMenuOpen(false); };
    document.addEventListener("mousedown", onDown);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [menuOpen]);

  // grow the input with its text, up to a few lines
  useEffect(() => {
    const el = inputRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 140)}px`;
  }, [input]);

  function pick(kind) {
    setMenuOpen(false);
    if (kind === "file") {
      fileRef.current?.click();
      return;
    }
    setAttach({ kind });
  }

  function onFile(file) {
    if (!file) return;
    if (attach?.url) URL.revokeObjectURL(attach.url);
    setAttach({ kind: "file", file, url: URL.createObjectURL(file) });
  }

  async function send(text) {
    const question = (text ?? input).trim();
    if (!question || pending) return;
    setInput("");
    setPending(Date.now());
    let asked = false; // the question is in the list
    try {
      // the image of this moment: the camera frame, the cards, the current result
      let request = { attach: "none" };
      let thumb = null;
      if (attach?.kind === "file") {
        request = { attach: "file", file: attach.file, imageLabel: attach.file.name };
        thumb = attach.url;
      } else if (source) {
        request = await source.build();
        thumb = request.thumb ?? attachThumb;
      }
      const userMsg = { role: "user", text: question, thumb, attachLabel: attach ? attachName : null };
      const history = [...messages, userMsg];
      setMessages(history);
      asked = true;
      const answer = await askAssistant({
        // earlier suggestions go along, so the model knows what it proposed
        messages: history.filter((m) => !m.error).map((m) => ({
          role: m.role, text: m.text,
          ...(m.suggestions?.length ? { suggestions: m.suggestions.slice(0, 4).map(({ type, params }) => ({ type, params })) } : {}),
        })),
        view,
        ...request,
      });
      setMessages((prev) => [...prev, {
        role: "assistant", text: answer.reply, suggestions: answer.suggestions,
        mode: answer.mode, model: answer.model, notice: answer.notice,
      }]);
    } catch (e) {
      // preparing the image can fail too (the camera stopped): show the question with the error
      setMessages((prev) => [
        ...prev, ...(asked ? [] : [{ role: "user", text: question }]),
        { role: "assistant", error: e.message || "The assistant did not answer." },
      ]);
    } finally {
      setPending(null);
    }
  }

  function newChat() {
    setMessages([]);
    setInput("");
    inputRef.current?.focus();
  }

  const offline = backend !== "server";

  return (
    <aside className={"ai-panel" + (open ? " open" : "")} aria-label="Ask AI" aria-hidden={!open} inert={open ? undefined : ""}>
      <div className="ai-inner panel">
        <div className="ai-head">
          <span className="ai-title"><SparkleIcon size={18} className="gradient" /> Ask AI</span>
          <button type="button" className="icon-btn" onClick={newChat} disabled={!messages.length || !!pending}
            title="New chat" aria-label="New chat"><NewChatIcon /></button>
          <button type="button" className="icon-btn" onClick={onClose} title="Close" aria-label="Close Ask AI"><CloseIcon /></button>
        </div>

        <div className="ai-messages" ref={listRef}>
          {messages.length === 0 && !pending ? (
            <div className="ai-empty">
              <SparkleIcon size={34} className="gradient" />
              <h3>Where should we start?</h3>
              <p className="hint">{intro.text}</p>
              <div className="ai-starters">
                {intro.starters.map((s) => (
                  <button key={s} type="button" onClick={() => send(s)} disabled={offline}>{s}</button>
                ))}
              </div>
            </div>
          ) : (
            messages.map((m, i) => <Message key={i} m={m} tools={tools} onOpenTool={onOpenTool} openLabel={intro.openLabel} />)
          )}
          {pending && <Thinking since={pending} />}
        </div>

        <form className="ai-composer" onSubmit={(e) => { e.preventDefault(); send(); }}>
          {attach && (
            <div className="ai-attachment">
              {attachThumb ? <img src={attachThumb} alt="" /> : <span className="ai-attachment-icon"><ImageIcon /></span>}
              <span className="ai-attachment-name">{attachName}</span>
              <button type="button" className="ai-attachment-x" onClick={() => setAttach(null)}
                aria-label="Remove the attached image" title="Remove">×</button>
            </div>
          )}
          <div className="ai-bar">
            <div className="ai-plus-wrap" ref={menuRef}>
              <button type="button" className="ai-plus" onClick={() => setMenuOpen((o) => !o)}
                aria-haspopup="menu" aria-expanded={menuOpen} aria-label="Attach an image" title="Attach an image">
                <PlusIcon />
              </button>
              {menuOpen && (
                <div className="ai-menu" role="menu">
                  {sources.map((x) => (
                    <button key={x.kind} type="button" role="menuitem" onClick={() => pick(x.kind)}><ImageIcon /> {x.label}</button>
                  ))}
                  <button type="button" role="menuitem" onClick={() => pick("file")}><FileIcon /> From computer…</button>
                </div>
              )}
            </div>
            <textarea
              ref={inputRef}
              rows={1}
              value={input}
              placeholder={offline ? "Ask AI needs the backend" : "Ask Gemini"}
              disabled={offline}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
                  e.preventDefault();
                  send();
                }
              }}
            />
            <button type="submit" className="ai-send" disabled={!input.trim() || !!pending || offline}
              aria-label="Send" title="Send"><SendIcon /></button>
          </div>
          <p className="ai-privacy">Attached images are sent to Google Gemini (free tier), where they may be reviewed. Do not attach personal photos.</p>
        </form>
        <input ref={fileRef} type="file" accept="image/jpeg,image/png,image/tiff,.tif,.tiff" hidden
          onChange={(e) => { onFile(e.target.files[0]); e.target.value = ""; }} />
      </div>
    </aside>
  );
}
