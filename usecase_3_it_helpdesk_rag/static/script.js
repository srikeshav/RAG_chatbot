const $ = (id) => document.getElementById(id);
const chat = $("chat"), msg = $("msg"), sendBtn = $("sendBtn");
let ready = false;

function add(cls, text) {
  const d = document.createElement("div");
  d.className = "msg " + cls;
  d.textContent = text;
  chat.appendChild(d);
  chat.scrollTop = chat.scrollHeight;
  return d;
}

async function api(url, opts) {
  const r = await fetch(url, opts);
  let data = {};
  try { data = await r.json(); } catch (_) {}
  if (!r.ok) throw new Error(data.detail || ("Request failed (" + r.status + ")"));
  return data;
}

function setDoc(s) {
  ready = !!s.ready;
  $("docStatus").textContent = ready ? `Indexed: ${s.filename} (${s.pages} pages, ${s.chunks} chunks)` : "No document indexed.";
  $("docStatus").className = ready ? "ok" : "muted";
}

$("pdfInput").addEventListener("change", (e) => {
  $("uploadLabel").textContent = e.target.files[0] ? e.target.files[0].name : "Choose a PDF…";
});

$("uploadBtn").addEventListener("click", async () => {
  const f = $("pdfInput").files[0];
  if (!f) return add("error", "Please choose a file first.");
  const fd = new FormData(); fd.append("file", f);
  $("uploadBtn").disabled = true; $("docStatus").textContent = "Extracting, chunking & embedding…";
  try {
    const r = await api("/upload", { method: "POST", body: fd });
    chat.innerHTML = "";
    setDoc({ ready: true, filename: r.filename, pages: r.pages, chunks: r.chunks });
    add("sys", `✓ ${r.message} Ask me anything about the document.`);
  } catch (err) {
    setDoc({ ready: false }); add("error", "Upload failed: " + err.message);
  } finally { $("uploadBtn").disabled = false; }
});

async function send() {
  const text = msg.value.trim();
  if (!text) return;
  if (!ready) return add("error", "Please upload and index a PDF first.");
  msg.value = ""; add("user", text); sendBtn.disabled = true;
  const typing = add("bot", "Thinking…");
  try {
    const r = await api("/chat", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ message: text }) });
    typing.textContent = r.answer_text;
    if (r.sources.length) {
      const s = document.createElement("div"); s.className = "src";
      s.append(r.sources.length > 1 ? "Sources: Pages " : "Source: Page ");
      r.sources.forEach((p) => { const b = document.createElement("span"); b.className = "badge"; b.textContent = p; s.appendChild(b); });
      typing.appendChild(s);
    }
    const det = document.createElement("details");
    const sm = document.createElement("summary"); sm.textContent = "Retrieved chunks (top-" + r.retrieved.length + ")";
    det.appendChild(sm);
    r.retrieved.forEach((h) => { const p = document.createElement("div"); p.textContent = `p.${h.pages.join(",")} · dist ${h.distance} · ${h.preview}…`; det.appendChild(p); });
    typing.appendChild(det);
  } catch (err) { typing.className = "msg error"; typing.textContent = err.message; }
  finally { sendBtn.disabled = false; msg.focus(); chat.scrollTop = chat.scrollHeight; }
}

sendBtn.addEventListener("click", send);
msg.addEventListener("keydown", (e) => { if (e.key === "Enter") send(); });
document.querySelectorAll(".chip").forEach((c) => c.addEventListener("click", () => { msg.value = c.textContent; msg.focus(); }));

$("resetBtn").addEventListener("click", async () => {
  try {
    const r = await api("/chat/reset", { method: "POST" });
    chat.innerHTML = ""; $("pdfInput").value = ""; $("uploadLabel").textContent = "Choose a PDF…";
    setDoc({ ready: false }); add("sys", r.message);
  } catch (err) { add("error", err.message); }
});

(async () => {
  try {
    const s = await api("/status"); setDoc(s);
    s.history.forEach((m) => add(m.role === "user" ? "user" : "bot", m.content));
    if (!s.ready) add("sys", "Upload a PDF to begin.");
  } catch (_) {}
})();
