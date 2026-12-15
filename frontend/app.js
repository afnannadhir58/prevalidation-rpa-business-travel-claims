/* ==========================================================================
   Portal Deklarasi Perjalanan Dinas — Frontend Logic (Vanilla JS)
   Mendukung akses baik lewat http://localhost:8000 maupun Live Server :5500
   ========================================================================== */

const API_BASE =
  window.location.port === "8000" ? "" : "http://127.0.0.1:8000";

const state = {
  llmProvider: "offline_smart",
  llmApiKey: "",
  llmBaseUrl: "http://localhost:11434/v1",
  llmModelName: "llama3",
  threshold: 0.12,
  sampleCases: [],
  currentFilter: "all",
  submissionCounter: 1,
};

// Skenario contoh (bahasa pegawai normal)
const DEMO_PRESETS = {
  lengkap: {
    applicantName: "Siti Rahmawati",
    tripPurpose: "Seminar Nasional Proses Bisnis",
    amount: 85,
    budgetNumber: "BUDGET-86566",
    approvalRoute: "sop_admin",
    hasReceipts: true,
    hasLetter: true,
  },
  kurang_kuitansi: {
    applicantName: "Budi Santoso",
    tripPurpose: "Kunjungan Klien & Rapat Koordinasi",
    amount: 320,
    budgetNumber: "BUDGET-86566",
    approvalRoute: "sop_admin",
    hasReceipts: false,
    hasLetter: true,
  },
  kosong_semua: {
    applicantName: "Andi Pratama",
    tripPurpose: "Audit Lapangan Cabang Bandung",
    amount: 485,
    budgetNumber: "",
    approvalRoute: "sop_admin",
    hasReceipts: false,
    hasLetter: false,
  },
  bypass: {
    applicantName: "Rina Wijaya",
    tripPurpose: "Pertemuan Darurat Mitra Eksternal",
    amount: 540,
    budgetNumber: "BUDGET-90120",
    approvalRoute: "direct_spv",
    hasReceipts: true,
    hasLetter: true,
  },
};

const ICON_OK = `
  <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
    <polyline points="20 6 9 17 4 12"></polyline>
  </svg>
`;

const ICON_WARN = `
  <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
    <line x1="12" y1="8" x2="12" y2="13"></line>
    <circle cx="12" cy="17" r="0.8" fill="currentColor"></circle>
  </svg>
`;

// ---------- STICKY HEADER SCROLL EFFECT ----------
const siteHeader = document.getElementById("siteHeader");
window.addEventListener(
  "scroll",
  () => {
    if (siteHeader) {
      siteHeader.classList.toggle("is-scrolled", window.scrollY > 12);
    }
  },
  { passive: true }
);

// ---------- CEK KONEKSI BACKEND PYTHON ----------
async function checkBackendHealth() {
  const pill = document.getElementById("serverStatusPill");
  const label = pill.querySelector(".conn-label");
  try {
    const resp = await fetch(`${API_BASE}/api/health`);
    if (!resp.ok) throw new Error("not ok");
    pill.className = "conn-status ok";
    label.textContent = "Layanan aktif";
  } catch (_) {
    pill.className = "conn-status err";
    label.textContent = "Server belum aktif";
  }
}

checkBackendHealth();

// ---------- NAVIGASI TAB ----------
document.querySelectorAll(".nav-tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".nav-tab").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".view-section").forEach((s) => s.classList.remove("active"));
    btn.classList.add("active");
    const targetId = btn.dataset.view;
    document.getElementById(targetId).classList.add("active");
    if (targetId === "dataset-view" && state.sampleCases.length === 0) {
      loadSampleCases();
    }
  });
});

// ---------- CONTOH SKENARIO CEPAT ----------
document.querySelectorAll(".preset-btn[data-preset]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const p = DEMO_PRESETS[btn.dataset.preset];
    if (!p) return;
    document.querySelectorAll(".preset-btn").forEach((b) => b.classList.remove("is-selected"));
    btn.classList.add("is-selected");

    document.getElementById("applicantName").value = p.applicantName;
    document.getElementById("tripPurpose").value = p.tripPurpose;
    document.getElementById("amount").value = p.amount;
    document.getElementById("budgetNumber").value = p.budgetNumber;
    document.getElementById("approvalRoute").value = p.approvalRoute;
    document.getElementById("hasReceipts").checked = p.hasReceipts;
    document.getElementById("hasLetter").checked = p.hasLetter;
    submitEmployeeForm();
  });
});

// ---------- SUBMIT FORM PEMOHON ----------
document.getElementById("employeeForm").addEventListener("submit", (e) => {
  e.preventDefault();
  submitEmployeeForm();
});

async function submitEmployeeForm() {
  const submitBtn = document.getElementById("submitBtn");
  const spinner = document.getElementById("loadingSpinner");
  const arrow = submitBtn.querySelector(".submit-btn__arrow");
  submitBtn.disabled = true;
  spinner.classList.remove("hidden");
  if (arrow) arrow.classList.add("hidden");

  const caseNum = String(state.submissionCounter++).padStart(3, "0");
  const payload = {
    case_id: `DECL-2026-${caseNum}`,
    applicant_name: document.getElementById("applicantName").value.trim() || "Pegawai",
    trip_purpose: document.getElementById("tripPurpose").value.trim() || "Perjalanan Dinas",
    amount: parseFloat(document.getElementById("amount").value) || 85,
    budget_number: document.getElementById("budgetNumber").value.trim(),
    approval_route: document.getElementById("approvalRoute").value,
    has_receipts: document.getElementById("hasReceipts").checked,
    has_assignment_letter: document.getElementById("hasLetter").checked,
    threshold: state.threshold,
    llm_provider: state.llmProvider,
    llm_api_key: state.llmApiKey,
    llm_base_url: state.llmBaseUrl,
    llm_model_name: state.llmModelName,
  };

  try {
    const resp = await fetch(`${API_BASE}/api/validate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const text = await resp.text();
    if (!text) {
      throw new Error(
        "Server mengembalikan respons kosong. Pastikan `python web_server.py` sedang berjalan di port 8000."
      );
    }
    const data = JSON.parse(text);
    if (!resp.ok) throw new Error(data.error || "Gagal memproses pengajuan.");

    renderUserWindow(data);
    renderAdminMonitorWindow(data);
    checkBackendHealth();
  } catch (err) {
    alert(
      "Tidak dapat terhubung ke layanan backend (port 8000).\n" +
      "Pastikan `python web_server.py` sedang berjalan di terminal.\n\nDetail: " +
      err.message
    );
  } finally {
    submitBtn.disabled = false;
    spinner.classList.add("hidden");
    if (arrow) arrow.classList.remove("hidden");
  }
}

// ---------- KONVERSI MARKDOWN RINGAN ----------
function simpleMarkdownToHtml(mdText) {
  if (!mdText) return "";
  const lines = mdText.split("\n");
  let html = "";
  let inUl = false;
  let inOl = false;

  const fmt = (t) =>
    t
      .replace(/[\u{1F300}-\u{1FAFF}\u{2600}-\u{27BF}\uFE0F]/gu, "")
      .replace(/\s{2,}/g, " ")
      .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
      .replace(/\*(.+?)\*/g, "<em>$1</em>")
      .replace(/`(.+?)`/g, "<code>$1</code>");

  for (const raw of lines) {
    const line = raw.trim();
    if (!line) {
      if (inUl) { html += "</ul>"; inUl = false; }
      if (inOl) { html += "</ol>"; inOl = false; }
      continue;
    }
    if (line.startsWith("### ")) {
      if (inUl) { html += "</ul>"; inUl = false; }
      if (inOl) { html += "</ol>"; inOl = false; }
      html += `<h4>${fmt(line.slice(4))}</h4>`;
    } else if (line.startsWith("- ")) {
      if (inOl) { html += "</ol>"; inOl = false; }
      if (!inUl) { html += "<ul>"; inUl = true; }
      html += `<li>${fmt(line.slice(2))}</li>`;
    } else if (/^\d+\.\s/.test(line)) {
      if (inUl) { html += "</ul>"; inUl = false; }
      if (!inOl) { html += "<ol>"; inOl = true; }
      html += `<li>${fmt(line.replace(/^\d+\.\s/, ""))}</li>`;
    } else {
      if (inUl) { html += "</ul>"; inUl = false; }
      if (inOl) { html += "</ol>"; inOl = false; }
      html += `<p style="margin-bottom:6px;">${fmt(line)}</p>`;
    }
  }
  if (inUl) html += "</ul>";
  if (inOl) html += "</ol>";
  return html;
}

// ---------- RENDER SISI PEMOHON ----------
function renderUserWindow(data) {
  const area = document.getElementById("userFeedbackArea");
  area.classList.remove("hidden");

  const uv = data.user_view;
  const isBlocked = data.prediction.is_blocked_by_rpa;

  const card = document.getElementById("userStatusCard");
  card.className = "user-status-card " + (isBlocked ? "is-err" : "is-ok");
  document.getElementById("userStatusIcon").innerHTML = isBlocked ? ICON_WARN : ICON_OK;
  document.getElementById("userStatusHeadline").textContent = uv.headline;
  document.getElementById("userStatusMsg").textContent = uv.message;
  document.getElementById("userNextStep").textContent = uv.next_step;

  const fixSec = document.getElementById("userFixSection");
  if (isBlocked) {
    fixSec.classList.remove("hidden");
    const ul = document.getElementById("userFixList");
    ul.innerHTML = (uv.fix_checklist || []).map((item) => `<li>${item}</li>`).join("");
    document.getElementById("userLlmFriendly").innerHTML = simpleMarkdownToHtml(
      data.llm_reasoning.reasoning_markdown
    );
  } else {
    fixSec.classList.add("hidden");
  }
}

// ---------- TOMBOL LENGKAPI & AJUKAN ULANG ----------
document.getElementById("quickFixUserBtn").addEventListener("click", () => {
  if (!document.getElementById("budgetNumber").value.trim()) {
    document.getElementById("budgetNumber").value = "BUDGET-86566";
  }
  document.getElementById("approvalRoute").value = "sop_admin";
  document.getElementById("hasReceipts").checked = true;
  document.getElementById("hasLetter").checked = true;
  document.querySelectorAll(".preset-btn").forEach((b) => b.classList.remove("is-selected"));
  submitEmployeeForm();
});

// ---------- RENDER SHAP BARS ----------
function buildShapBarsHtml(shapDrivers) {
  if (!shapDrivers || shapDrivers.length === 0) {
    return '<p class="muted-meta">Tidak ada kontribusi faktor yang signifikan.</p>';
  }
  const maxAbs = Math.max(...shapDrivers.map((d) => Math.abs(d.shap_value)), 0.1);
  return shapDrivers
    .slice(0, 6)
    .map((d) => {
      const isPos = d.shap_value >= 0;
      const pct = Math.min(100, Math.max(6, (Math.abs(d.shap_value) / maxAbs) * 100));
      return `
        <div class="shap-item">
          <div class="shap-item-top">
            <span class="shap-name">${d.fitur_bahasa_manusia} <span class="shap-sub">(${d.nilai_pada_dokumen})</span></span>
            <span class="shap-val ${isPos ? "pos" : "neg"}">${isPos ? "+" : ""}${d.shap_value.toFixed(3)}</span>
          </div>
          <div class="shap-track">
            <div class="shap-fill ${isPos ? "pos" : "neg"}" style="width:${pct.toFixed(1)}%"></div>
          </div>
        </div>
      `;
    })
    .join("");
}

// ---------- RENDER SISI MONITOR PROSES & ADMINISTRATOR ----------
function renderAdminMonitorWindow(data) {
  document.getElementById("monitorEmpty").classList.add("hidden");
  document.getElementById("monitorContent").classList.remove("hidden");

  // 1. Ringkasan Metrik (Causal-Only SOP Deviation)
  const pred = data.prediction;
  const probPct = (pred.error_probability * 100).toFixed(1) + "%";
  const thPct = Math.round((pred.threshold_used || state.threshold) * 100) + "%";
  document.getElementById("monProb").textContent = probPct;
  document.getElementById("monStation").textContent = thPct;
  document.getElementById("monBnScore").textContent = pred.predicted_pathway_label || "-";
  document.getElementById("monPathway").textContent = pred.predicted_risk_label || "-";

  // 2. Jejak Tahapan Proses (Editorial Numbered Trace)
  const stateLabels = {
    done: "Selesai",
    warn: "Pemeriksaan",
    blocked: "Potensi Deviasi",
  };
  const stepsEl = document.getElementById("pipelineSteps");
  stepsEl.innerHTML = (data.process_trace || [])
    .map((s, idx) => {
      const cleanTitle = s.step.replace(/^\d+\.\s*/, "");
      const numStr = String(idx + 1).padStart(2, "0");
      return `
        <div class="trace-item">
          <span class="trace-num">${numStr}</span>
          <div class="trace-body">
            <strong>${cleanTitle}</strong>
            <span>${s.detail}</span>
          </div>
          <span class="trace-state ${s.status}">${stateLabels[s.status] || "Selesai"}</span>
        </div>
      `;
    })
    .join("");

  // 3. SHAP Bars
  document.getElementById("shapBarsList").innerHTML = buildShapBarsHtml(data.top_shap_drivers);

  // 4. Rincian Reasoning
  document.getElementById("monProviderTag").textContent = data.llm_reasoning.provider_used;
  document.getElementById("monLlmFull").innerHTML = simpleMarkdownToHtml(
    data.llm_reasoning.reasoning_markdown
  );

  // 5. Log Antrean Masuk Administrator
  const qBody = document.getElementById("adminQueueBody");
  qBody.innerHTML = (data.admin_queue || [])
    .map(
      (q) => `
      <tr>
        <td>${q.waktu}</td>
        <td><strong>${q.pemohon}</strong><br><span class="muted-meta">${q.case_id}</span></td>
        <td>${q.stasiun}</td>
        <td>${q.prob_error}</td>
        <td><span class="status-tag ${q.is_blocked ? "tag-err" : "tag-ok"}">${q.status_rpa}</span></td>
      </tr>
    `
    )
    .join("");
}

// ---------- VIEW 2: ARSIP UJI DATA NYATA BPI 2020 ----------
async function loadSampleCases() {
  try {
    const resp = await fetch(`${API_BASE}/api/sample-cases`);
    const data = await resp.json();
    state.sampleCases = data.cases || [];
    renderSampleCasesTable();
  } catch (err) {
    document.getElementById("casesTableBody").innerHTML =
      `<tr><td colspan="6" class="center-cell">Gagal memuat data dari layanan port 8000: ${err.message}</td></tr>`;
  }
}

document.querySelectorAll(".pill[data-filter]").forEach((pill) => {
  pill.addEventListener("click", () => {
    document.querySelectorAll(".pill").forEach((p) => p.classList.remove("active"));
    pill.classList.add("active");
    state.currentFilter = pill.dataset.filter;
    renderSampleCasesTable();
  });
});

function renderSampleCasesTable() {
  const tbody = document.getElementById("casesTableBody");
  let list = state.sampleCases;
  if (state.currentFilter === "error") list = list.filter((c) => c.actual_target === 1);
  if (state.currentFilter === "safe") list = list.filter((c) => c.actual_target === 0);

  document.getElementById("caseCountInfo").textContent = `Menampilkan ${list.length} kasus uji`;
  tbody.innerHTML = list
    .map(
      (c) => `
      <tr>
        <td><strong>${c.case_id}</strong></td>
        <td>${c.station}</td>
        <td>${c.transition_short}</td>
        <td>${c.amount_display}</td>
        <td><span class="status-tag ${c.actual_target === 1 ? "tag-err" : "tag-ok"}">${c.actual_target === 1 ? "Deviasi SOP" : "Patuh SOP"}</span></td>
        <td><button type="button" class="btn-table-action" onclick="evaluateRealCase(${c.row_index})">Evaluasi</button></td>
      </tr>
    `
    )
    .join("");
}

window.evaluateRealCase = async function (rowIndex) {
  const card = document.getElementById("realCaseResultCard");
  const body = document.getElementById("realResultBody");
  card.classList.remove("hidden");
  body.innerHTML = '<p class="muted-meta">Mengevaluasi kasus pada model XGBoost dan SHAP...</p>';
  card.scrollIntoView({ behavior: "smooth", block: "start" });

  try {
    const resp = await fetch(`${API_BASE}/api/validate-real-case`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        row_index: rowIndex,
        threshold: state.threshold,
        llm_provider: state.llmProvider,
        llm_api_key: state.llmApiKey,
        llm_base_url: state.llmBaseUrl,
        llm_model_name: state.llmModelName,
      }),
    });
    const data = await resp.json();
    const pred = data.prediction;
    const isBlocked = pred.is_blocked_by_rpa;
    const probPct = (pred.error_probability * 100).toFixed(1) + "%";

    document.getElementById("realCaseHeading").textContent = `Kasus ${data.case_input.case_id}`;
    const badge = document.getElementById("realActualBadge");
    badge.textContent = data.actual_label;
    badge.className = "status-tag " + (data.actual_target === 1 ? "tag-err" : "tag-ok");

    body.innerHTML = `
      <div class="real-result-grid">
        <div>
          <div class="user-status-card ${isBlocked ? "is-err" : "is-ok"}" style="margin-bottom: 1.1rem;">
            <div class="user-status-top">
              <span class="status-glyph">${isBlocked ? ICON_WARN : ICON_OK}</span>
              <div class="user-status-copy">
                <h3>${isBlocked ? "Potensi Deviasi SOP (" + probPct + ") — Arahkan Pemeriksaan Admin" : "Tidak Terindikasi Deviasi (" + probPct + ") — Lanjut Approval Admin"}</h3>
                <p>Model: <strong>XGBoost Causal-Only (Prefix 1)</strong> &middot; Threshold: <strong>${Math.round(pred.threshold_used * 100)}%</strong></p>
              </div>
            </div>
          </div>
          <div class="advisory-note">
            <span class="advisory-note__label">Rincian Alasan Sistem</span>
            <div class="prose-content">${simpleMarkdownToHtml(data.llm_reasoning.reasoning_markdown)}</div>
          </div>
        </div>
        <div>
          <h4 class="monitor-section__title" style="margin-bottom: 0.75rem;">Kontribusi Faktor (SHAP)</h4>
          <div class="shap-bars-list">${buildShapBarsHtml(data.top_shap_drivers)}</div>
        </div>
      </div>
    `;
  } catch (err) {
    body.innerHTML = `<p style="color:#8F1D1D;">Gagal mengevaluasi kasus: ${err.message}</p>`;
  }
};

// ---------- MODAL PENGATURAN ----------
const modal = document.getElementById("settingsModal");
const providerSel = document.getElementById("llmProvider");
const apiKeyGrp = document.getElementById("apiKeyGroup");
const ollamaGrp = document.getElementById("ollamaGroup");
const thresholdInput = document.getElementById("rpaThreshold");

function syncProviderFields() {
  const v = providerSel.value;
  apiKeyGrp.classList.toggle("hidden", v === "offline_smart");
  ollamaGrp.classList.toggle("hidden", v !== "openai_compat");
}

providerSel.addEventListener("change", syncProviderFields);
thresholdInput.addEventListener("input", () => {
  document.getElementById("thresholdVal").textContent =
    Math.round(parseFloat(thresholdInput.value) * 100) + "%";
});
document.querySelectorAll("[data-th-preset]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const v = parseFloat(btn.dataset.thPreset);
    thresholdInput.value = v.toFixed(2);
    document.getElementById("thresholdVal").textContent = Math.round(v * 100) + "%";
  });
});
document.getElementById("openSettingsBtn").addEventListener("click", () => modal.classList.remove("hidden"));
document.getElementById("closeSettingsBtn").addEventListener("click", () => modal.classList.add("hidden"));
modal.addEventListener("click", (e) => {
  if (e.target === modal) modal.classList.add("hidden");
});

document.getElementById("saveSettingsBtn").addEventListener("click", () => {
  state.llmProvider = providerSel.value;
  state.llmApiKey = document.getElementById("llmApiKey").value.trim();
  state.llmBaseUrl = document.getElementById("llmBaseUrl").value.trim() || "http://localhost:11434/v1";
  state.llmModelName = document.getElementById("llmModelName").value.trim() || "llama3";
  state.threshold = parseFloat(thresholdInput.value);
  modal.classList.add("hidden");
});
