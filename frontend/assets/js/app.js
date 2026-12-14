const themeToggle = document.querySelector("#theme-toggle");
const themeMeta = document.querySelector('meta[name="theme-color"]');

function applyTheme(theme, save = true) {
  const isDark = theme === "dark";
  document.documentElement.dataset.theme = isDark ? "dark" : "light";
  themeToggle.setAttribute("aria-pressed", String(isDark));
  const label = isDark ? "تفعيل الوضع الفاتح" : "تفعيل الوضع الداكن";
  themeToggle.setAttribute("aria-label", label);
  themeToggle.title = label;
  themeMeta?.setAttribute("content", isDark ? "#101c1e" : "#f5f7f7");
  if (save) {
    try { localStorage.setItem("nlu-theme", isDark ? "dark" : "light"); } catch { /* Storage may be disabled. */ }
  }
}

applyTheme(document.documentElement.dataset.theme || "light", false);
themeToggle.addEventListener("click", () => {
  applyTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
});
const form = document.querySelector("#question-form");
const textarea = document.querySelector("#question");
const counter = document.querySelector("#char-count");
const submitButton = document.querySelector("#submit-button");
const statusEl = document.querySelector("#service-status");
const resultContent = document.querySelector("#result-content");
const topKSelect = document.querySelector("#top-k");
let isBusy = false;

function setServiceStatus(state, message) {
  statusEl.classList.remove("is-ready", "is-error");
  if (state === "ready") statusEl.classList.add("is-ready");
  if (state === "error") statusEl.classList.add("is-error");
  statusEl.querySelector("span").textContent = message;
  submitButton.disabled = state !== "ready" || !textarea.value.trim() || isBusy;
}

async function refreshHealth() {
  if (window.location.protocol === "file:") {
    setServiceStatus("error", "افتح الواجهة من خادم المشروع");
    return;
  }
  try {
    const response = await fetch("/health", { headers: { Accept: "application/json" } });
    if (!response.ok) throw new Error("health request failed");
    const health = await response.json();
    if (health.model_loaded) setServiceStatus("ready", "النموذج جاهز");
    else setServiceStatus("error", "النموذج غير متاح");
  } catch {
    setServiceStatus("error", "تعذر الاتصال بالخدمة");
  }
}

function setLoading(isLoading) {
  isBusy = isLoading;
  submitButton.classList.toggle("is-loading", isLoading);
  submitButton.disabled = isLoading || !textarea.value.trim() || !statusEl.classList.contains("is-ready");
  submitButton.querySelector("span").textContent = isLoading ? "جارٍ تحليل السؤال" : "حلّل السؤال";
  if (isLoading) {
    resultContent.innerHTML = '<div class="loading-state"><span class="loading-spinner" aria-hidden="true"></span><span>يقرأ النموذج السؤال ويقارن احتمالات التصنيف…</span></div>';
  }
}

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function renderPrediction(data) {
  resultContent.replaceChildren();
  const wrapper = element("div", "prediction");
  const badge = element("span", `prediction-badge${data.accepted ? "" : " uncertain"}`);
  badge.append(element("i", "badge-dot"));
  badge.append(document.createTextNode(data.accepted ? "تصنيف مرجّح" : "النتيجة غير مؤكدة"));
  wrapper.append(badge);

  if (data.category_ar) {
    wrapper.append(element("div", "prediction-label", "أقرب فئة للسؤال"));
    wrapper.append(element("h2", "prediction-title", data.category_ar));
    wrapper.append(element("div", "prediction-en", data.category_en || ""));
  } else {
    wrapper.append(element("div", "prediction-label", "لا توجد كلمات كافية للتصنيف"));
    wrapper.append(element("h2", "prediction-title", "جرّب صياغة السؤال من جديد"));
  }

  const metrics = element("div", "metrics-row");
  const confidence = element("div", "metric");
  confidence.append(element("div", "metric-label", "ثقة النموذج"));
  confidence.append(element("div", "metric-value", `${Math.round((data.confidence || 0) * 100)}%`));
  const coverage = element("div", "metric");
  coverage.append(element("div", "metric-label", "كلمات معروفة للنموذج"));
  coverage.append(element("div", "metric-value", `${Math.round((data.known_token_ratio || 0) * 100)}%`));
  metrics.append(confidence, coverage);
  wrapper.append(metrics);

  if (data.top_k?.length) {
    const heading = element("div", "top-results-heading");
    heading.append(element("span", "", "احتمالات التصنيف"));
    heading.append(element("span", "", "ليست درجات دقة"));
    const topResults = element("div", "top-results");
    topResults.append(heading);
    wrapper.append(topResults);
    const list = element("div", "category-list");
    data.top_k.forEach((item) => {
      const row = element("div", "category-row");
      row.append(element("span", "category-name", item.category_ar));
      const track = element("span", "bar-track");
      const bar = element("span", "bar-fill");
      bar.style.width = `${Math.max(0, Math.min(100, item.probability * 100))}%`;
      track.append(bar);
      row.append(track, element("span", "category-percent", `${Math.round(item.probability * 100)}%`));
      list.append(row);
    });
    topResults.append(list);
  }
  resultContent.append(wrapper);
}

function renderError(message) {
  resultContent.replaceChildren(element("div", "error-state", message));
}

textarea.addEventListener("input", () => {
  counter.textContent = `${textarea.value.length.toLocaleString("ar-EG")} / 2000`;
  counter.classList.toggle("is-near-limit", textarea.value.length > 1800);
  submitButton.disabled = !textarea.value.trim() || !statusEl.classList.contains("is-ready") || isBusy;
});

document.querySelectorAll(".example-chip").forEach((button) => {
  button.addEventListener("click", () => {
    textarea.value = button.dataset.example || "";
    textarea.dispatchEvent(new Event("input", { bubbles: true }));
    textarea.focus();
  });
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const text = textarea.value.trim();
  if (!text || !statusEl.classList.contains("is-ready")) return;
  setLoading(true);
  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), 60_000);
  try {
    const response = await fetch("/api/v1/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "application/json" },
      body: JSON.stringify({ text, top_k: Number(topKSelect.value) }),
      signal: controller.signal,
    });
    const payload = await response.json();
    if (!response.ok) {
      const detail = Array.isArray(payload.detail) ? "تحقق من نص السؤال وحاول مرة أخرى." : payload.detail;
      throw new Error(detail || "تعذر تحليل السؤال الآن.");
    }
    renderPrediction(payload);
  } catch (error) {
    const message = error.name === "AbortError" ? "استغرق التحليل وقتاً أطول من المتوقع. حاول مرة أخرى." : error.message;
    renderError(message || "حدث خطأ أثناء الاتصال. حاول مرة أخرى.");
    if (error instanceof TypeError) setServiceStatus("error", "تعذر الاتصال بالخدمة");
  } finally {
    window.clearTimeout(timeout);
    setLoading(false);
  }
});

refreshHealth();
window.setInterval(refreshHealth, 30_000);




