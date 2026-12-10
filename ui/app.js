const input = document.querySelector("#input");
const output = document.querySelector("#output");
const count = document.querySelector("#count");
const status = document.querySelector("#status");
const translateButton = document.querySelector("#translate");
const speakButton = document.querySelector("#speak");
const swapButton = document.querySelector("#swap");
const directionButtons = document.querySelectorAll(".direction");
const inputLabel = document.querySelector("#input-label");
const outputLabel = document.querySelector("#output-label");

let direction = "en2ar";
// True only when the text currently in the output pane is Arabic (TTS speaks Arabic).
let outputIsArabic = false;

const labels = {
  en2ar: {
    input: "English",
    output: "Egyptian Arabic",
    placeholder: "Type English text...",
  },
  ar2en: {
    input: "Egyptian Arabic",
    output: "English",
    placeholder: "Type Egyptian Arabic text...",
  },
};

function setStatus(text, isError = false) {
  status.textContent = text;
  status.classList.toggle("is-error", isError);
}

function updateSpeakButton() {
  speakButton.disabled = !(outputIsArabic && output.value.trim());
}

function setDirection(next) {
  direction = next;
  inputLabel.textContent = labels[next].input;
  outputLabel.textContent = labels[next].output;
  input.placeholder = labels[next].placeholder;
  directionButtons.forEach((button) => {
    button.classList.toggle("is-active", button.dataset.direction === next);
  });
  updateSpeakButton();
}

function setLoading(isLoading) {
  translateButton.disabled = isLoading;
  translateButton.textContent = isLoading ? "Translating..." : "Translate";
}

function updateCount() {
  count.textContent = input.value.length;
}

async function translate() {
  const text = input.value.trim();
  if (!text) {
    input.focus();
    setStatus("Enter text to translate.", true);
    return;
  }

  setLoading(true);
  setStatus("Translating...");
  output.value = "";
  outputIsArabic = false;
  updateSpeakButton();

  try {
    const response = await fetch("/translate", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ text, direction }),
    });

    let data = null;
    try {
      data = await response.json();
    } catch {
      data = null;
    }

    if (!response.ok) {
      const detail = data && typeof data.detail === "string" ? data.detail : "Translation failed. Please try again.";
      throw new Error(detail);
    }

    output.value = data.translation || "";
    outputIsArabic = direction === "en2ar";
    updateSpeakButton();
    const speed = typeof data.tokens_per_second === "number" ? data.tokens_per_second.toFixed(1) : null;
    const tokens = typeof data.output_tokens === "number" ? data.output_tokens : null;
    const parts = [`Done in ${Math.round(data.latency_ms)} ms`];
    if (tokens !== null) {
      parts.push(`${tokens} tokens`);
    }
    if (speed !== null) {
      parts.push(`${speed} tok/s`);
    }
    setStatus(parts.join(" · "));
  } catch (error) {
    output.value = "";
    setStatus(error.message || "Translation failed. Please try again.", true);
  } finally {
    setLoading(false);
  }
}

async function speak() {
  const text = output.value.trim();
  if (!text) {
    return;
  }

  speakButton.disabled = true;
  setStatus("Generating voice...");

  try {
    const response = await fetch("/speak", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ text }),
    });

    if (!response.ok) {
      throw new Error("Voice generation failed.");
    }

    const audioUrl = URL.createObjectURL(await response.blob());
    const audio = new Audio(audioUrl);
    audio.onended = () => {
      URL.revokeObjectURL(audioUrl);
      updateSpeakButton();
    };
    await audio.play();
    setStatus("");
  } catch (error) {
    setStatus(error.message, true);
    updateSpeakButton();
  }
}

translateButton.addEventListener("click", translate);
speakButton.addEventListener("click", speak);
swapButton.addEventListener("click", () => {
  const previous = input.value;
  input.value = output.value;
  output.value = previous;
  // After swapping, the output holds the old input, so it is Arabic only if the
  // old direction was Masri -> English.
  outputIsArabic = direction === "ar2en";
  setDirection(direction === "en2ar" ? "ar2en" : "en2ar");
  updateCount();
  setStatus("");
});

directionButtons.forEach((button) => {
  button.addEventListener("click", () => {
    setDirection(button.dataset.direction);
    setStatus("");
  });
});

input.addEventListener("input", updateCount);
input.addEventListener("keydown", (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
    translate();
  }
});

updateCount();
setDirection(direction);
setStatus("Ready to translate.");
