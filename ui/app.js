const inputAr = document.querySelector("#input-ar");
const inputEn = document.querySelector("#input-en");
const speakBus = document.querySelector("#speak-bus");
const waveform = document.querySelector("#waveform");
const notesWrapper = document.querySelector(".notes-wrapper");
const hint = document.querySelector("#hint");
const modelStatus = document.querySelector("#model-status");
const dirToggle = document.querySelector("#dir-toggle");
const dirFrom = document.querySelector("#dir-from");
const dirTo = document.querySelector("#dir-to");
const btnAr = document.querySelector("#btn-ar");
const btnEn = document.querySelector("#btn-en");

let speaking = false;
let audio = null;
let direction = "ar2en"; // "ar2en" (Masri->English) or "en2ar" (English->Masri)
let translating = false;

function autoGrow(el) {
  if (!el) return;
  el.style.height = "auto";
  el.style.height = `${el.scrollHeight}px`;
}

function setHint(msg, kind = "") {
  hint.textContent = msg;
  hint.className = "hint" + (kind ? ` is-${kind}` : "");
}

function setModelStatus(text, kind) {
  modelStatus.textContent = text;
  modelStatus.className = "model-status " + (kind || "");
}

function syncBoxHeight(el) {
  autoGrow(el);
}

function getOutputInput() {
  return direction === "ar2en" ? inputEn : inputAr;
}

function getSourceInput() {
  return direction === "ar2en" ? inputAr : inputEn;
}

function getActiveBadge() {
  return direction === "ar2en" ? btnAr : btnEn;
}

function setTranslating(isTranslating) {
  translating = isTranslating;
  const active = getActiveBadge();
  const inactive = direction === "ar2en" ? btnEn : btnAr;
  active.classList.toggle("is-loading", isTranslating);
  inactive.classList.remove("is-loading");
  // Prevent double-submission while keeping direction logic clear.
  btnAr.disabled = isTranslating ? true : direction !== "ar2en";
  btnEn.disabled = isTranslating ? true : direction !== "en2ar";
  dirToggle.disabled = isTranslating;
  const out = getOutputInput();
  out.classList.toggle("is-loading", isTranslating);
}

function applyDirection() {
  const isAr2En = direction === "ar2en";
  dirFrom.textContent = isAr2En ? "Masri" : "EN";
  dirTo.textContent = isAr2En ? "EN" : "Masri";
  dirToggle.setAttribute("aria-label", isAr2En ? "Switch to English to Masri" : "Switch to Masri to English");

  // input side is editable, output side is readonly
  inputAr.readOnly = !isAr2En;
  inputEn.readOnly = isAr2En;
  inputAr.placeholder = isAr2En ? "اكتب بالعربي..." : "...";
  inputEn.placeholder = isAr2En ? "..." : "Type English...";

  // visual cue: which badge triggers translate
  btnAr.classList.toggle("action", isAr2En);
  btnEn.classList.toggle("action", !isAr2En);
  btnAr.disabled = !isAr2En;
  btnEn.disabled = isAr2En;
  btnAr.classList.remove("is-loading");
  btnEn.classList.remove("is-loading");
  inputAr.classList.remove("is-loading");
  inputEn.classList.remove("is-loading");

  // swap badge + input positions to match direction
  const topRow = document.querySelector(".pill-ar");
  const bottomRow = document.querySelector(".pill-en");
  if (isAr2En) {
    // star badge on top-left (Arabic input), Words on bottom-right (English output)
    topRow.classList.remove("swap-badges");
    bottomRow.classList.remove("swap-badges");
    btnAr.classList.add("badge-left"); btnAr.classList.remove("badge-right");
    btnEn.classList.add("badge-right"); btnEn.classList.remove("badge-left");
    topRow.innerHTML = "";
    topRow.appendChild(btnAr);
    topRow.appendChild(inputAr);
    bottomRow.innerHTML = "";
    bottomRow.appendChild(inputEn);
    bottomRow.appendChild(btnEn);
  } else {
    // EN->Masri: Words on top-left (English input), star on bottom-right (Arabic output)
    topRow.classList.add("swap-badges");
    bottomRow.classList.add("swap-badges");
    btnEn.classList.remove("badge-right"); btnEn.classList.add("badge-left");
    btnAr.classList.remove("badge-left"); btnAr.classList.add("badge-right");
    topRow.innerHTML = "";
    topRow.appendChild(btnEn);
    topRow.appendChild(inputEn);
    bottomRow.innerHTML = "";
    bottomRow.appendChild(inputAr);
    bottomRow.appendChild(btnAr);
  }

  syncBoxHeight(inputAr);
  syncBoxHeight(inputEn);
  setHint(isAr2En ? "Type Arabic, then press the star to translate." : "Type English, then press Words to translate.");
}

dirToggle.addEventListener("click", () => {
  if (translating) return;
  const arVal = inputAr.value;
  const enVal = inputEn.value;
  const wasAr2En = direction === "ar2en";
  direction = wasAr2En ? "en2ar" : "ar2en";

  // Swap output -> new input when toggling, so the user can translate back/edit.
  // ar2en: top=Arabic(input), bottom=English(output)
  // en2ar: top=English(input), bottom=Arabic(output)
  if (wasAr2En) {
    // moving to EN->Masri: English output becomes the new English input
    inputEn.value = enVal.trim() ? enVal : "";
    inputAr.value = "";
  } else {
    // moving to Masri->EN: Arabic output becomes the new Arabic input
    inputAr.value = arVal.trim() ? arVal : "";
    inputEn.value = "";
  }
  applyDirection();
  syncBoxHeight(inputAr);
  syncBoxHeight(inputEn);
});

async function translate() {
  if (translating) return;
  const isAr2En = direction === "ar2en";
  const source = getSourceInput();
  const output = getOutputInput();
  const text = source.value.trim();
  if (!text) {
    output.value = "";
    syncBoxHeight(output);
    setHint("Type something first.", "error");
    source.focus();
    return;
  }

  const loadingMsg = isAr2En ? "Translating..." : "جاري الترجمة...";
  output.value = loadingMsg;
  syncBoxHeight(output);
  setTranslating(true);
  setHint("⏳ Translating... (waiting for model)", "loading");

  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 120000);

  try {
    const res = await fetch("/translate", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ text, direction }),
      signal: controller.signal,
    });

    let data = null;
    try { data = await res.json(); } catch { data = null; }

    if (!res.ok) {
      const detail = data && typeof data.detail === "string" ? data.detail : `HTTP ${res.status}`;
      if (res.status === 503) {
        throw new Error("Backend/Model is offline or still loading (HTTP 503).");
      }
      throw new Error(detail);
    }

    const out = (data && data.translation) ? String(data.translation) : "";
    output.value = out;
    syncBoxHeight(output);
    setHint("✅ Translation ready.", "success");
  } catch (err) {
    console.error("translate error:", err);
    output.value = "";
    syncBoxHeight(output);
    if (err.name === "AbortError") {
      setHint("⚠️ Translation timed out. The model may be loading or unreachable.", "error");
    } else {
      setHint(`⚠️ ${err.message || "Translation failed."}`, "error");
    }
  } finally {
    clearTimeout(timeout);
    setTranslating(false);
  }
}

// The star (btnAr) triggers Masri->EN; Words (btnEn) triggers EN->Masri.
btnAr.addEventListener("click", (e) => {
  e.preventDefault();
  if (direction === "ar2en") translate();
});
btnEn.addEventListener("click", (e) => {
  e.preventDefault();
  if (direction === "en2ar") translate();
});

// Allow Enter to translate from the active input (Shift+Enter inserts a newline)
inputAr.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && direction === "ar2en") { e.preventDefault(); translate(); }
});
inputEn.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && direction === "en2ar") { e.preventDefault(); translate(); }
});

function bindAutoGrow(el) {
  const handler = () => autoGrow(el);
  el.addEventListener("input", handler);
  el.addEventListener("change", handler);
}

bindAutoGrow(inputAr);
bindAutoGrow(inputEn);

/* ---------- Voice / TTS ---------- */
function setSpeaking(isSpeaking) {
  speaking = isSpeaking;
  speakBus.classList.toggle("speaking", isSpeaking);
  waveform.classList.toggle("active", isSpeaking);
  notesWrapper.classList.toggle("active", isSpeaking);
  speakBus.setAttribute("aria-pressed", String(isSpeaking));
}

function stopAudio() {
  if (audio) {
    try { audio.pause(); } catch {}
    audio = null;
  }
  try { window.speechSynthesis && window.speechSynthesis.cancel(); } catch {}
  setSpeaking(false);
}

async function speak(text) {
  if (!text) return;
  stopAudio();
  setSpeaking(true);
  setHint("🔊 Speaking...", "loading");

  try {
    const res = await fetch("/speak", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ text }),
    });

    if (!res.ok) {
      let detail = `HTTP ${res.status}`;
      try { const d = await res.json(); if (d && d.detail) detail = d.detail; } catch {}
      throw new Error(detail);
    }

    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    audio = new Audio(url);

    audio.onended = () => {
      URL.revokeObjectURL(url);
      stopAudio();
      setHint("Ready.");
    };
    audio.onerror = () => {
      URL.revokeObjectURL(url);
      stopAudio();
      setHint("⚠️ Voice playback failed.", "error");
    };

    await audio.play();
  } catch (err) {
    console.error("tts error:", err);
    try {
      setSpeaking(true);
      const u = new SpeechSynthesisUtterance(text);
      // Speak output in the right language
      u.lang = direction === "ar2en" ? "en-US" : "ar-EG";
      u.onend = () => { setSpeaking(false); setHint("Ready."); };
      u.onerror = () => { setSpeaking(false); setHint("⚠️ Voice unavailable.", "error"); };
      speechSynthesis.speak(u);
    } catch (e) {
      setSpeaking(false);
      setHint("⚠️ Voice unavailable.", "error");
    }
  }
}

speakBus.addEventListener("click", () => {
  if (speaking) {
    stopAudio();
    setHint("Ready.");
  } else {
    // speak the output (the non-editable side)
    const text = (direction === "ar2en" ? inputEn.value : inputAr.value).trim();
    if (!text || text === "Translating..." || text === "جاري الترجمة...") {
      setHint("Nothing to speak yet.", "error");
      return;
    }
    speak(text);
  }
});

document.addEventListener("visibilitychange", () => {
  if (document.hidden) stopAudio();
});

async function checkHealth() {
  setModelStatus("🟡 Checking model...", "is-loading");
  try {
    const res = await fetch("/health", { cache: "no-store" });
    let data = null;
    try { data = await res.json(); } catch { data = null; }
    if (res.ok && data && data.status === "ok") {
      setModelStatus("🟢 Model Ready", "is-ready");
      return;
    }
    const llm = data && data.llm ? data.llm : "offline";
    if (res.status === 503) {
      setModelStatus("🟡 Model Loading / Offline", "is-loading");
      setHint("⚠️ Model is not ready yet (health check failed). You can still try, but it may fail.", "error");
    } else {
      setModelStatus("🔴 Model Offline", "is-offline");
      setHint(`⚠️ Health check failed (${llm}).`, "error");
    }
  } catch (err) {
    console.error("health check error:", err);
    setModelStatus("🔴 Model Offline", "is-offline");
    setHint("⚠️ Could not reach API health endpoint.", "error");
  }
}

window.addEventListener("resize", () => {
  syncBoxHeight(inputAr);
  syncBoxHeight(inputEn);
});

applyDirection();
syncBoxHeight(inputAr);
syncBoxHeight(inputEn);
if (document.fonts && document.fonts.ready) {
  document.fonts.ready.then(() => {
    syncBoxHeight(inputAr);
    syncBoxHeight(inputEn);
  });
}
checkHealth();
