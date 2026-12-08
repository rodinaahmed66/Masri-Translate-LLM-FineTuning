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
const apiKeyRow = document.querySelector("#api-key-row");
const apiKeyInput = document.querySelector("#api-key");
const apiKeySave = document.querySelector("#api-key-save");

let direction = "en2ar";
let translated = "";
let apiKey = localStorage.getItem("masri_api_key") || "";

apiKeyInput.value = apiKey;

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

function setDirection(next) {
  direction = next;
  inputLabel.textContent = labels[next].input;
  outputLabel.textContent = labels[next].output;
  input.placeholder = labels[next].placeholder;
  directionButtons.forEach((button) => {
    button.classList.toggle("is-active", button.dataset.direction === next);
  });
  speakButton.disabled = !(next === "en2ar" && translated);
}

function setLoading(isLoading) {
  translateButton.disabled = isLoading;
  translateButton.textContent = isLoading ? "Translating..." : "Translate";
}

function updateCount() {
  count.textContent = input.value.length;
}

function authHeaders() {
  return apiKey ? { "x-api-key": apiKey } : {};
}

function requestKey() {
  apiKeyRow.hidden = false;
  apiKeyInput.focus();
  setStatus("API key required.", true);
}

async function translate() {
  const text = input.value.trim();
  if (!text) {
    input.focus();
    return;
  }

  setLoading(true);
  setStatus("");
  output.value = "";
  translated = "";
  speakButton.disabled = true;

  try {
    const response = await fetch("/translate", {
      method: "POST",
      headers: { "content-type": "application/json", ...authHeaders() },
      body: JSON.stringify({ text, direction }),
    });

    if (response.status === 401) {
      requestKey();
      return;
    }

    if (!response.ok) {
      throw new Error("Translation failed. Please try again.");
    }

    const data = await response.json();
    translated = data.translation;
    output.value = translated;
    setStatus(`${Math.round(data.latency_ms)} ms`);
    speakButton.disabled = !(direction === "en2ar" && translated);
  } catch (error) {
    setStatus(error.message, true);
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
      headers: { "content-type": "application/json", ...authHeaders() },
      body: JSON.stringify({ text }),
    });

    if (response.status === 401) {
      speakButton.disabled = false;
      requestKey();
      return;
    }

    if (!response.ok) {
      throw new Error("Voice generation failed.");
    }

    const audioUrl = URL.createObjectURL(await response.blob());
    const audio = new Audio(audioUrl);
    audio.onended = () => {
      URL.revokeObjectURL(audioUrl);
      speakButton.disabled = false;
    };
    await audio.play();
    setStatus("");
  } catch (error) {
    setStatus(error.message, true);
    speakButton.disabled = false;
  }
}

translateButton.addEventListener("click", translate);
speakButton.addEventListener("click", speak);
swapButton.addEventListener("click", () => {
  const previous = input.value;
  input.value = output.value;
  output.value = previous;
  translated = output.value;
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

apiKeySave.addEventListener("click", () => {
  apiKey = apiKeyInput.value.trim();
  if (apiKey) {
    localStorage.setItem("masri_api_key", apiKey);
  } else {
    localStorage.removeItem("masri_api_key");
  }
  apiKeyRow.hidden = true;
  setStatus("");
});

apiKeyInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter") {
    apiKeySave.click();
  }
});

input.addEventListener("input", updateCount);
input.addEventListener("keydown", (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
    translate();
  }
});

updateCount();
setDirection(direction);
