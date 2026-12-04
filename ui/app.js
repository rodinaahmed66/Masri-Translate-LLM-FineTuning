const state = {
  direction: "en2ar",
};

const els = {
  input: document.getElementById("input"),
  output: document.getElementById("output"),
  inputLabel: document.getElementById("input-label"),
  outputLabel: document.getElementById("output-label"),
  swap: document.getElementById("swap"),
  translate: document.getElementById("translate"),
  speak: document.getElementById("speak"),
  status: document.getElementById("status"),
  apiKey: document.getElementById("api-key"),
  player: document.getElementById("player"),
};

const LABELS = {
  en2ar: {
    input: "English",
    output: "Egyptian Arabic",
    inputDir: "ltr",
    outputDir: "rtl",
    placeholder: "Type English text...",
  },
  ar2en: {
    input: "Egyptian Arabic",
    output: "English",
    inputDir: "rtl",
    outputDir: "ltr",
    placeholder: "اكتب بالعربي...",
  },
};

function apiKey() {
  return els.apiKey.value.trim() || localStorage.getItem("apiKey") || "";
}

function headers() {
  const result = { "content-type": "application/json" };
  const key = apiKey();
  if (key) {
    result["x-api-key"] = key;
  }
  return result;
}

function setStatus(text, isError = false) {
  els.status.textContent = text;
  els.status.classList.toggle("error", isError);
}

function setDirection(direction) {
  state.direction = direction;
  const labels = LABELS[direction];

  els.inputLabel.textContent = labels.input;
  els.outputLabel.textContent = labels.output;
  els.input.dir = labels.inputDir;
  els.output.dir = labels.outputDir;
  els.input.placeholder = labels.placeholder;
  els.output.value = "";
  els.speak.disabled = true;
  setStatus("");
}

function setBusy(busy) {
  els.translate.disabled = busy;
  els.translate.textContent = busy ? "Translating..." : "Translate";
}

async function post(path, body) {
  const response = await fetch(path, {
    method: "POST",
    headers: headers(),
    body: JSON.stringify(body),
  });

  if (!response.ok) {
    let detail = `Request failed (${response.status})`;
    try {
      const data = await response.json();
      if (data.detail) {
        detail = data.detail;
      }
    } catch (error) {
      // keep the status text when the body is not JSON
    }
    throw new Error(detail);
  }

  return response;
}

async function translate() {
  const text = els.input.value.trim();
  if (!text) {
    setStatus("Type something first.", true);
    return;
  }

  setBusy(true);
  setStatus("Translating...");

  try {
    const response = await post("/translate", {
      text,
      direction: state.direction,
    });
    const data = await response.json();
    els.output.value = data.translation;
    els.speak.disabled = !data.translation;
    setStatus(
      `Done in ${Math.round(data.latency_ms)} ms · ` +
        `first token ${Math.round(data.ttft_ms)} ms · ` +
        `${data.tokens_per_second.toFixed(1)} tok/s`
    );
  } catch (error) {
    setStatus(error.message, true);
  } finally {
    setBusy(false);
  }
}

async function speak() {
  const text = els.output.value.trim();
  if (!text) {
    return;
  }

  if (state.direction === "ar2en") {
    speakEnglish(text);
    return;
  }

  setStatus("Generating audio...");
  try {
    const response = await post("/speak", { text });
    const blob = await response.blob();
    els.player.src = URL.createObjectURL(blob);
    await els.player.play();
    setStatus("Playing...");
  } catch (error) {
    // NAMAA can still be loading; fall back to the browser voice.
    if (speakText(text, "ar-EG")) {
      setStatus("NAMAA is still loading — using the browser voice.");
    } else {
      setStatus(error.message, true);
    }
  }
}

function speakText(text, lang) {
  if (!("speechSynthesis" in window)) {
    return false;
  }

  const utterance = new SpeechSynthesisUtterance(text);
  utterance.lang = lang;
  window.speechSynthesis.speak(utterance);
  return true;
}

function speakEnglish(text) {
  if (!speakText(text, "en-US")) {
    setStatus("This browser cannot speak English.", true);
  }
}

els.swap.addEventListener("click", () => {
  setDirection(state.direction === "en2ar" ? "ar2en" : "en2ar");
});

els.translate.addEventListener("click", translate);

els.speak.addEventListener("click", speak);

els.input.addEventListener("keydown", (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
    translate();
  }
});

els.apiKey.value = localStorage.getItem("apiKey") || "";
els.apiKey.addEventListener("change", () => {
  localStorage.setItem("apiKey", els.apiKey.value.trim());
});

setDirection("en2ar");
