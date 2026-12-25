const elements = {
  apiKey: document.querySelector("#api-key"),
  askButton: document.querySelector("#ask-button"),
  clearChat: document.querySelector("#clear-chat"),
  clearFile: document.querySelector("#clear-file"),
  connection: document.querySelector("#connection-status"),
  documentList: document.querySelector("#document-list"),
  dropZone: document.querySelector("#drop-zone"),
  emptyLibrary: document.querySelector("#empty-library"),
  fileInput: document.querySelector("#pdf-file"),
  fileName: document.querySelector("#file-name"),
  filePreview: document.querySelector("#file-preview"),
  fileSize: document.querySelector("#file-size"),
  messages: document.querySelector("#messages"),
  question: document.querySelector("#question"),
  questionForm: document.querySelector("#question-form"),
  sourceCount: document.querySelector("#source-count"),
  toast: document.querySelector("#toast"),
  toggleKey: document.querySelector("#toggle-key"),
  uploadButton: document.querySelector("#upload-button"),
  uploadForm: document.querySelector("#upload-form"),
  welcome: document.querySelector("#welcome-message"),
};

const state = {
  documents: JSON.parse(sessionStorage.getItem("rag-documents") || "[]"),
  busy: false,
};

elements.apiKey.value = sessionStorage.getItem("rag-api-key") || "";

function escapeHtml(value) {
  const node = document.createElement("div");
  node.textContent = value;
  return node.innerHTML;
}

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function slugify(value) {
  const base = value.replace(/\.pdf$/i, "").normalize("NFKD")
    .replace(/[^a-zA-Z0-9]+/g, "-").replace(/(^-|-$)/g, "").toLowerCase();
  return `${base || "document"}-${Date.now().toString(36)}`;
}

function getApiKey() {
  return elements.apiKey.value.trim();
}

function setBusy(busy) {
  state.busy = busy;
  updateControls();
}

function updateControls() {
  const hasKey = Boolean(getApiKey());
  const hasFile = elements.fileInput.files.length === 1;
  elements.uploadButton.disabled = state.busy || !hasKey || !hasFile;
  elements.askButton.disabled = state.busy || !hasKey || elements.question.value.trim().length < 3;
}

function showToast(message, error = false) {
  elements.toast.textContent = message;
  elements.toast.classList.toggle("error", error);
  elements.toast.hidden = false;
  window.clearTimeout(showToast.timer);
  showToast.timer = window.setTimeout(() => { elements.toast.hidden = true; }, 5200);
}

async function apiFetch(path, options = {}) {
  const response = await fetch(path, {
    ...options,
    headers: { "X-API-Key": getApiKey(), ...(options.headers || {}) },
  });
  const requestId = response.headers.get("X-Request-ID");
  let body;
  try {
    body = await response.json();
  } catch {
    body = {};
  }
  if (!response.ok) {
    const detail = typeof body.detail === "string" ? body.detail : `Request failed (${response.status})`;
    throw new Error(requestId ? `${detail} · request ${requestId}` : detail);
  }
  return { body, requestId };
}

function renderDocuments() {
  elements.sourceCount.textContent = String(state.documents.length);
  elements.emptyLibrary.hidden = state.documents.length > 0;
  elements.documentList.querySelectorAll(".document-item").forEach((node) => node.remove());
  state.documents.forEach((sourceDocument) => {
    const item = document.createElement("div");
    item.className = "document-item";
    item.innerHTML = `
      <span class="document-icon">PDF</span>
      <span><strong>${escapeHtml(sourceDocument.title)}</strong><small>${sourceDocument.chunks} chunks indexed</small></span>`;
    elements.documentList.appendChild(item);
  });
}

function selectFile(file) {
  if (!file) return;
  if (file.type !== "application/pdf" && !file.name.toLowerCase().endsWith(".pdf")) {
    showToast("Please select a PDF file.", true);
    return;
  }
  if (file.size > 10 * 1024 * 1024) {
    showToast("The PDF is larger than the configured 10 MB limit.", true);
    return;
  }
  const transfer = new DataTransfer();
  transfer.items.add(file);
  elements.fileInput.files = transfer.files;
  elements.fileName.textContent = file.name;
  elements.fileSize.textContent = formatBytes(file.size);
  elements.filePreview.hidden = false;
  elements.dropZone.hidden = true;
  updateControls();
}

function clearSelectedFile() {
  elements.fileInput.value = "";
  elements.filePreview.hidden = true;
  elements.dropZone.hidden = false;
  updateControls();
}

function addMessage(role, content, options = {}) {
  elements.welcome.hidden = true;
  const article = document.createElement("article");
  article.className = `message ${role}${options.pending ? " pending" : ""}`;
  const label = role === "user" ? "You" : "Grounded";
  article.innerHTML = `<div class="message-label">${label}</div><div class="message-body"></div>`;
  const body = article.querySelector(".message-body");
  if (options.pending) {
    body.innerHTML = `<span class="thinking-dots" aria-label="Generating answer"><span></span><span></span><span></span></span> Searching sources and generating locally…`;
  } else {
    body.textContent = content;
  }
  elements.messages.appendChild(article);
  elements.messages.scrollTop = elements.messages.scrollHeight;
  return article;
}

function renderAnswer(article, response, requestId) {
  article.classList.remove("pending");
  const body = article.querySelector(".message-body");
  body.textContent = response.answer;

  if (response.sources.length) {
    const citations = document.createElement("div");
    citations.className = "citations";
    response.sources.forEach((source) => {
      const citation = document.createElement("details");
      citation.className = "citation";
      const page = source.page_number == null ? "Page unavailable" : `Page ${source.page_number}`;
      citation.innerHTML = `<summary>${escapeHtml(source.title)} · ${page} · ${(source.similarity * 100).toFixed(1)}% match</summary><p>${escapeHtml(source.content)}</p>`;
      citations.appendChild(citation);
    });
    body.appendChild(citations);
  }

  const meta = document.createElement("div");
  meta.className = "answer-meta";
  meta.textContent = response.abstained ? "Insufficient supporting evidence" : `${response.sources.length} retrieved passage${response.sources.length === 1 ? "" : "s"}`;
  if (requestId) meta.title = `Request ID: ${requestId}`;
  body.appendChild(meta);
}

elements.apiKey.addEventListener("input", () => {
  sessionStorage.setItem("rag-api-key", elements.apiKey.value);
  updateControls();
});

elements.toggleKey.addEventListener("click", () => {
  const revealing = elements.apiKey.type === "password";
  elements.apiKey.type = revealing ? "text" : "password";
  elements.toggleKey.textContent = revealing ? "Hide" : "Show";
  elements.toggleKey.setAttribute("aria-label", `${revealing ? "Hide" : "Show"} API key`);
});

elements.fileInput.addEventListener("change", () => selectFile(elements.fileInput.files[0]));
elements.clearFile.addEventListener("click", clearSelectedFile);
["dragenter", "dragover"].forEach((eventName) => elements.dropZone.addEventListener(eventName, (event) => {
  event.preventDefault();
  elements.dropZone.classList.add("dragging");
}));
["dragleave", "drop"].forEach((eventName) => elements.dropZone.addEventListener(eventName, (event) => {
  event.preventDefault();
  elements.dropZone.classList.remove("dragging");
}));
elements.dropZone.addEventListener("drop", (event) => selectFile(event.dataTransfer.files[0]));

elements.uploadForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const file = elements.fileInput.files[0];
  if (!file) return;
  const form = new FormData();
  const title = file.name.replace(/\.pdf$/i, "");
  form.append("document_id", slugify(file.name));
  form.append("title", title);
  form.append("file", file);
  setBusy(true);
  elements.uploadButton.classList.add("loading");
  try {
    const { body } = await apiFetch("/v1/documents/pdf", { method: "POST", body: form });
    state.documents.unshift({ id: body.document_id, title, chunks: body.chunks_created });
    sessionStorage.setItem("rag-documents", JSON.stringify(state.documents));
    renderDocuments();
    clearSelectedFile();
    showToast(`${title} indexed in ${body.chunks_created} chunks.`);
  } catch (error) {
    showToast(error.message, true);
  } finally {
    elements.uploadButton.classList.remove("loading");
    setBusy(false);
  }
});

elements.question.addEventListener("input", () => {
  elements.question.style.height = "auto";
  elements.question.style.height = `${Math.min(elements.question.scrollHeight, 150)}px`;
  updateControls();
});
elements.question.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    if (!elements.askButton.disabled) elements.questionForm.requestSubmit();
  }
});

elements.questionForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const question = elements.question.value.trim();
  if (question.length < 3) return;
  addMessage("user", question);
  elements.question.value = "";
  elements.question.style.height = "auto";
  const pending = addMessage("assistant", "", { pending: true });
  setBusy(true);
  try {
    const { body, requestId } = await apiFetch("/v1/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, top_k: 5 }),
    });
    renderAnswer(pending, body, requestId);
  } catch (error) {
    pending.remove();
    addMessage("assistant", `I couldn't complete that request. ${error.message}`);
  } finally {
    setBusy(false);
    elements.question.focus();
  }
});

document.querySelectorAll(".suggestions button").forEach((button) => button.addEventListener("click", () => {
  elements.question.value = button.textContent;
  elements.question.dispatchEvent(new Event("input"));
  elements.question.focus();
}));

elements.clearChat.addEventListener("click", () => {
  elements.messages.querySelectorAll(".message").forEach((message) => message.remove());
  elements.welcome.hidden = false;
});

async function checkHealth() {
  try {
    const response = await fetch("/health");
    if (!response.ok) throw new Error();
    elements.connection.className = "connection online";
    elements.connection.lastElementChild.textContent = "Local API online";
  } catch {
    elements.connection.className = "connection offline";
    elements.connection.lastElementChild.textContent = "Local API unavailable";
  }
}

renderDocuments();
updateControls();
checkHealth();
