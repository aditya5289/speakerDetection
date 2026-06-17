const API = "/api";

const $ = (id) => document.getElementById(id);

async function api(path, options = {}) {
  const res = await fetch(API + path, options);
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = body.detail || detail;
    } catch (_) { /* ignore */ }
    throw new Error(detail);
  }
  return res;
}

function confidenceClass(conf) {
  if (["very_high", "high"].includes(conf)) return "ok";
  if (conf === "moderate") return "warn";
  return "bad";
}

function decisionLabel(decision) {
  return {
    likely_same_speaker: "Likely SAME speaker",
    likely_different_speaker: "Likely DIFFERENT speaker",
    inconclusive: "Inconclusive",
    no_enrolled_speakers: "No enrolled speakers",
  }[decision] || decision;
}

// ---------- recording ----------
function attachRecorder(buttonId, onBlob) {
  const btn = $(buttonId);
  let recorder = null;
  let chunks = [];
  btn.addEventListener("click", async () => {
    if (recorder && recorder.state === "recording") {
      recorder.stop();
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      recorder = new MediaRecorder(stream);
      chunks = [];
      recorder.ondataavailable = (e) => chunks.push(e.data);
      recorder.onstop = () => {
        stream.getTracks().forEach((t) => t.stop());
        btn.classList.remove("recording");
        btn.textContent = "● Record";
        onBlob(new Blob(chunks, { type: recorder.mimeType || "audio/webm" }));
      };
      recorder.start();
      btn.classList.add("recording");
      btn.textContent = "■ Stop";
    } catch (err) {
      alert("Microphone access failed: " + err.message);
    }
  });
}

const recorded = {}; // buttonId -> Blob

attachRecorder("enroll-rec", (blob) => { recorded["enroll"] = blob; $("enroll-result").textContent = "Recorded sample ready."; });
attachRecorder("identify-rec", (blob) => { recorded["identify"] = blob; $("identify-result").textContent = "Recorded sample ready."; });

function pickFile(inputId, key) {
  const f = $(inputId).files[0];
  if (f) return f;
  if (recorded[key]) return new File([recorded[key]], "recording.webm", { type: recorded[key].type });
  return null;
}

// ---------- health ----------
async function loadHealth() {
  try {
    const res = await api("/health");
    const h = await res.json();
    const el = $("status");
    el.textContent = `Model: ${h.embedder} · dim ${h.embedding_dim} · ${h.sample_rate} Hz · threshold ${h.match_threshold}`;
    el.classList.add("ok");
  } catch (err) {
    const el = $("status");
    el.textContent = "Backend unavailable: " + err.message;
    el.classList.add("err");
  }
}

// ---------- speakers ----------
async function loadSpeakers() {
  const res = await api("/speakers");
  const speakers = await res.json();
  const tbody = $("speakers-table").querySelector("tbody");
  tbody.innerHTML = "";
  const sel = $("verify-speaker");
  sel.innerHTML = "";
  speakers.forEach((s) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td>${s.name}</td><td>${s.num_utterances}</td><td class="mono">${s.id}</td>`;
    const td = document.createElement("td");
    const del = document.createElement("button");
    del.textContent = "Delete";
    del.className = "danger";
    del.onclick = async () => {
      await api(`/speakers/${s.id}`, { method: "DELETE" });
      loadSpeakers();
    };
    td.appendChild(del);
    tr.appendChild(td);
    tbody.appendChild(tr);

    const opt = document.createElement("option");
    opt.value = s.id;
    opt.textContent = `${s.name} (${s.num_utterances} samples)`;
    sel.appendChild(opt);
  });
  if (!speakers.length) {
    tbody.innerHTML = `<tr><td colspan="4" style="color:var(--muted)">No speakers enrolled yet.</td></tr>`;
  }
}

// ---------- enroll ----------
$("enroll-btn").onclick = async () => {
  const name = $("enroll-name").value.trim();
  const out = $("enroll-result");
  if (!name) { out.innerHTML = `<span class="bad">Enter a speaker name.</span>`; return; }
  const file = pickFile("enroll-file", "enroll");
  if (!file) { out.innerHTML = `<span class="bad">Choose or record an audio sample.</span>`; return; }
  out.textContent = "Enrolling…";
  const fd = new FormData();
  fd.append("name", name);
  fd.append("metadata", $("enroll-meta").value);
  fd.append("file", file);
  try {
    const res = await api("/speakers/enroll", { method: "POST", body: fd });
    const r = await res.json();
    out.innerHTML = `<span class="ok">Enrolled ${r.name}</span> · ${r.num_utterances} sample(s) · ${r.duration_seconds}s · fp ${r.embedding_fingerprint}`;
    recorded["enroll"] = null;
    loadSpeakers();
  } catch (err) {
    out.innerHTML = `<span class="bad">${err.message}</span>`;
  }
};

// ---------- identify ----------
$("identify-btn").onclick = async () => {
  const out = $("identify-result");
  const file = pickFile("identify-file", "identify");
  if (!file) { out.innerHTML = `<span class="bad">Choose or record a questioned sample.</span>`; return; }
  out.textContent = "Analyzing…";
  $("spectrogram").classList.add("hidden");

  const fd = new FormData();
  fd.append("file", file);
  try {
    const res = await api("/identify", { method: "POST", body: fd });
    const r = await res.json();
    const rep = r.report;
    let html = `<div><strong>${decisionLabel(rep.decision)}</strong> ` +
      `<span class="badge ${confidenceClass(rep.confidence)}">${rep.confidence}</span></div>`;
    if (rep.top_match) {
      html += `<div>Top match: <strong>${rep.top_match.name}</strong> (score ${rep.top_match.score})</div>`;
    }
    html += `<div style="margin-top:8px">Candidates:</div>`;
    r.matches.forEach((m) => {
      const pct = Math.max(0, Math.min(100, Math.round(m.score * 100)));
      html += `<div>${m.name} — ${m.score} <span class="badge ${confidenceClass(m.confidence)}">${m.confidence}</span></div>`;
      html += `<div class="bar"><div style="width:${pct}%"></div></div>`;
    });
    if (rep.notes && rep.notes.length) {
      html += `<div class="warn" style="margin-top:8px">${rep.notes.map((n) => "• " + n).join("<br>")}</div>`;
    }
    out.innerHTML = html;

    // spectrogram
    const sfd = new FormData();
    sfd.append("file", file);
    const sres = await api("/spectrogram", { method: "POST", body: sfd });
    const blob = await sres.blob();
    const img = $("spectrogram");
    img.src = URL.createObjectURL(blob);
    img.classList.remove("hidden");
    recorded["identify"] = null;
  } catch (err) {
    out.innerHTML = `<span class="bad">${err.message}</span>`;
  }
};

// ---------- verify ----------
$("verify-btn").onclick = async () => {
  const out = $("verify-result");
  const speakerId = $("verify-speaker").value;
  if (!speakerId) { out.innerHTML = `<span class="bad">No enrolled speaker selected.</span>`; return; }
  const file = $("verify-file").files[0];
  if (!file) { out.innerHTML = `<span class="bad">Choose an audio sample.</span>`; return; }
  out.textContent = "Verifying…";
  const fd = new FormData();
  fd.append("speaker_id", speakerId);
  fd.append("file", file);
  try {
    const res = await api("/verify", { method: "POST", body: fd });
    const r = await res.json();
    out.innerHTML = `<div><strong>${decisionLabel(r.decision)}</strong> ` +
      `<span class="badge ${confidenceClass(r.confidence)}">${r.confidence}</span></div>` +
      `<div>Score ${r.score} vs threshold ${r.threshold} · ${r.name}</div>`;
  } catch (err) {
    out.innerHTML = `<span class="bad">${err.message}</span>`;
  }
};

$("refresh-btn").onclick = loadSpeakers;

loadHealth();
loadSpeakers();
