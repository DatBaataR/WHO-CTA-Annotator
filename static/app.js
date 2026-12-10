/**
 * WHO Epidemiological Column Type Annotator & Symptom Extraction Suite — Frontend Controller
 */

let APP_STATE = {
  presets: {},
  allClasses: [],
  session: { loaded: false },
  dismissedRecKey: null,
  activeJobId: null,
  pollTimer: null,
  symptomReview: {
    active: false,
    colIndex: null,
    targetCol: "",
    detectedLanguage: "en",
    extractionMode: "coded_bypass",
    nerLoaded: false,
    nonEmptyRows: 0,
    totalRows: 0,
    unmatchedCount: 0,
    unmatchedPreviewRows: [],
    unmatchedSamples: [],
    showUnmatchedDrawer: false,
    rowFilter: "all", // "all" | "nonempty" | "unmatched"
    dropOriginal: true,
    items: [], // { name, editedName, true_count, total_rows, sample_sources, preview_values, selected, isCustom, customQuery }
  },
};

function clearSymptomReview() {
  APP_STATE.symptomReview = {
    active: false,
    colIndex: null,
    targetCol: "",
    detectedLanguage: "en",
    extractionMode: "coded_bypass",
    nerLoaded: false,
    nonEmptyRows: 0,
    totalRows: 0,
    unmatchedCount: 0,
    unmatchedPreviewRows: [],
    unmatchedSamples: [],
    showUnmatchedDrawer: false,
    rowFilter: "all",
    dropOriginal: true,
    items: [],
  };
}

function showLoading(title = "Processing...", subtitle = "Please wait", opts = {}) {
  document.getElementById("loading-title").textContent = title;
  document.getElementById("loading-subtitle").textContent = subtitle;
  const progWrap = document.getElementById("loading-progress-wrap");
  const progBar = document.getElementById("loading-progress-bar");
  const cancelBtn = document.getElementById("btn-cancel-loading");
  if (opts.showProgress) {
    progWrap.classList.remove("hidden");
    const pct = typeof opts.progressPct === "number" ? Math.max(4, Math.min(100, opts.progressPct)) : 6;
    progBar.style.width = `${pct}%`;
  } else {
    progWrap.classList.add("hidden");
  }
  if (opts.cancellable) {
    cancelBtn.classList.remove("hidden");
    cancelBtn.disabled = false;
    cancelBtn.textContent = "Cancel";
  } else {
    cancelBtn.classList.add("hidden");
  }
  document.getElementById("loading-overlay").classList.remove("hidden");
}

function updateLoadingProgress(subtitle, progressPct = null) {
  if (subtitle) {
    document.getElementById("loading-subtitle").textContent = subtitle;
  }
  if (typeof progressPct === "number") {
    const progWrap = document.getElementById("loading-progress-wrap");
    const progBar = document.getElementById("loading-progress-bar");
    progWrap.classList.remove("hidden");
    progBar.style.width = `${Math.max(4, Math.min(100, progressPct))}%`;
  }
}

function hideLoading() {
  document.getElementById("loading-overlay").classList.add("hidden");
  document.getElementById("loading-progress-wrap").classList.add("hidden");
  document.getElementById("btn-cancel-loading").classList.add("hidden");
}

function stopJobPolling() {
  if (APP_STATE.pollTimer) {
    clearTimeout(APP_STATE.pollTimer);
    APP_STATE.pollTimer = null;
  }
}

async function cancelActiveAnnotationJob() {
  const jobId = APP_STATE.activeJobId;
  if (!jobId) {
    hideLoading();
    return;
  }
  const cancelBtn = document.getElementById("btn-cancel-loading");
  cancelBtn.disabled = true;
  cancelBtn.textContent = "Cancelling...";
  stopJobPolling();
  APP_STATE.activeJobId = null;
  try {
    await apiPost(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, {});
  } catch (_) {
    // Ignore cancellation network errors
  }
  hideLoading();
  showToast("Annotation cancelled");
}

function formatAnnotationSummaryToast(session, elapsedSec) {
  const info = (session && session.annotation_info) || {};
  const engineName = info.backbone_used === "reca" ? "RECA Ensemble" : "Pruned RF";
  const timeTxt = typeof elapsedSec === "number" ? ` in ${elapsedSec.toFixed(1)}s` : "";
  if (info.hybrid_enabled) {
    const llmN = info.routed_llm_count || 0;
    const locN = info.routed_local_count || 0;
    const modelName = info.llm_model || "Gemini";
    return `Annotated with ${engineName} + ${modelName} (${llmN} LLM, ${locN} local)${timeTxt}`;
  }
  return `Annotated with Pure ${engineName}${timeTxt}`;
}

function pollAnnotationJob(jobId) {
  stopJobPolling();
  APP_STATE.activeJobId = jobId;

  const pollOnce = async () => {
    if (APP_STATE.activeJobId !== jobId) return;
    try {
      const res = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`, { cache: "no-store" });
      const data = await res.json();
      if (APP_STATE.activeJobId !== jobId) return;

      if (!res.ok || data.ok === false) {
        APP_STATE.activeJobId = null;
        hideLoading();
        showToast(`Annotation Error: ${data.error || "Job polling failed"}`, 7000);
        return;
      }

      if (data.status === "running") {
        const total = data.progress_total || 0;
        const done = data.progress_done || 0;
        const pct = total > 0 ? Math.round((done / total) * 100) : 12;
        const elapsedTxt = typeof data.elapsed_sec === "number" ? ` (${data.elapsed_sec.toFixed(1)}s)` : "";
        updateLoadingProgress(`${data.message || "Running annotation..."}${elapsedTxt}`, pct);
        APP_STATE.pollTimer = setTimeout(pollOnce, 450);
        return;
      }

      APP_STATE.activeJobId = null;
      hideLoading();

      if (data.status === "done" && data.session) {
        renderSession(data.session);
        showToast(formatAnnotationSummaryToast(data.session, data.elapsed_sec), 5000);
      } else if (data.status === "cancelled") {
        showToast(data.message || "Annotation cancelled");
      } else {
        showToast(`Annotation Error: ${data.error || data.message || "Unknown error"}`, 7000);
      }
    } catch (err) {
      if (APP_STATE.activeJobId !== jobId) return;
      APP_STATE.activeJobId = null;
      hideLoading();
      showToast(`Annotation Error: ${err.message}`, 7000);
    }
  };

  APP_STATE.pollTimer = setTimeout(pollOnce, 250);
}

let toastTimer = null;
function showToast(msg, durationMs = 3600) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.classList.remove("hidden");
  if (toastTimer) clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.add("hidden"), durationMs);
}

async function apiPost(url, payload = {}) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  if (!res.ok || data.ok === false) {
    throw new Error(data.error || `Request failed (${res.status})`);
  }
  return data;
}

function getSelectedRoutingParams() {
  const modelInput = document.getElementById("input-llm-model");
  const thinkSelect = document.getElementById("select-thinking-level");
  return {
    mode: document.getElementById("mode-select").value,
    conf_threshold: parseFloat(document.getElementById("input-thresh").value),
    ensemble_tolerance: parseInt(document.getElementById("input-tol").value, 10),
    use_weak_classes: document.getElementById("chk-weak-classes").checked,
    use_soft_penalty: document.getElementById("chk-soft-penalty").checked,
    auto_apply_predictions: document.getElementById("chk-auto-accept").checked,
    prompt_strategy: document.getElementById("select-prompt-strategy")
      ? document.getElementById("select-prompt-strategy").value
      : "column_wise",
    llm_model: modelInput ? modelInput.value.trim() || null : null,
    thinking_level: thinkSelect ? thinkSelect.value : "medium",
    api_key: document.getElementById("input-api-key").value.trim() || null,
  };
}

function syncPresetControls() {
  const mode = document.getElementById("mode-select").value;
  const preset = APP_STATE.presets[mode];
  if (!preset) return;
  document.getElementById("input-thresh").value = preset.conf_threshold.toFixed(2);
  document.getElementById("input-tol").value = preset.ensemble_tolerance;
  document.getElementById("chk-weak-classes").checked = !!preset.use_weak_classes;
  document.getElementById("chk-soft-penalty").checked = !!preset.use_soft_penalty;
  const descEl = document.getElementById("preset-description");
  if (descEl) {
    descEl.textContent = preset.description || "";
  }
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

async function initStatus() {
  try {
    const res = await fetch("/api/status");
    const data = await res.json();
    APP_STATE.presets = data.presets || {};
    APP_STATE.allClasses = data.all_classes || [];

    // Populate hardware status badges
    const hwContainer = document.getElementById("hw-badges");
    hwContainer.innerHTML = "";
    const recaPill = document.createElement("span");
    if (data.reca_available) {
      recaPill.className = "hw-pill ok";
      recaPill.textContent = `RECA Ensemble: Ready (${data.reca_device.toUpperCase()})`;
    } else {
      recaPill.className = "hw-pill sub";
      recaPill.textContent = "RECA Checkpoints Not Installed (Using RF Substitute)";
      document.getElementById("mode-select").value = "rf_pareto";
    }
    hwContainer.appendChild(recaPill);

    const rfPill = document.createElement("span");
    rfPill.className = "hw-pill ok";
    rfPill.textContent = "RF Substitute: Ready (CPU)";
    hwContainer.appendChild(rfPill);

    const llmPill = document.createElement("span");
    llmPill.className = data.llm_api_configured ? "hw-pill ok" : "hw-pill sub";
    llmPill.textContent = data.llm_api_configured ? "ArcheType-Gemini: API Ready" : "ArcheType-Gemini: No API Key";
    hwContainer.appendChild(llmPill);

    // Populate datalist of WHO classes
    const dl = document.getElementById("who-semantic-classes");
    dl.innerHTML = "";
    APP_STATE.allClasses.forEach((clsName) => {
      const opt = document.createElement("option");
      opt.value = clsName;
      dl.appendChild(opt);
    });

    // Populate suggested Gemini models & default model ID
    const modelDl = document.getElementById("gemini-model-suggestions");
    if (modelDl) {
      modelDl.innerHTML = "";
      (data.suggested_llm_models || []).forEach((mName) => {
        const opt = document.createElement("option");
        opt.value = mName;
        modelDl.appendChild(opt);
      });
    }
    const modelInput = document.getElementById("input-llm-model");
    if (modelInput) {
      const savedModel = window.localStorage ? localStorage.getItem("who_cta_llm_model") : null;
      modelInput.value = savedModel || data.default_llm_model || "gemini-4-argon";
    }

    // Populate sample files dropdown
    const sampleSelect = document.getElementById("sample-select");
    (data.sample_files || []).forEach((sName) => {
      const opt = document.createElement("option");
      opt.value = sName;
      opt.textContent = `Sample: ${sName}`;
      sampleSelect.appendChild(opt);
    });

    syncPresetControls();

    if (data.session && data.session.loaded) {
      renderSession(data.session);
    }
  } catch (err) {
    console.error("Failed to initialize status:", err);
  }
}

function getRecommendationKey(session) {
  const ids = (session.symptoms_candidates || []).map((c) => `${c.col_index}:${c.header}`).join("|");
  return `${session.filename || ""}::${ids}`;
}

function renderRecommendationBar(session) {
  const recBar = document.getElementById("symptom-recommendation-bar");
  const symCandidates = session.symptoms_candidates || [];
  const recKey = getRecommendationKey(session);

  if (APP_STATE.symptomReview.active || symCandidates.length === 0 || APP_STATE.dismissedRecKey === recKey) {
    recBar.classList.add("hidden");
    return;
  }

  const first = symCandidates[0];
  recBar.dataset.colIndex = first.col_index;
  const textEl = document.getElementById("symptom-rec-text");
  const chipsEl = document.getElementById("symptom-rec-chips");
  chipsEl.innerHTML = "";

  if (symCandidates.length === 1) {
    textEl.innerHTML =
      `Column <strong>"${escapeHtml(first.header)}"</strong> (#${first.col_index + 1}, ${first.non_empty_count} non-empty rows) ` +
      `is marked in the table as <code>Symptoms</code> — check out the inline split suggestion to verify &amp; replace it in place.`;
  } else {
    textEl.innerHTML =
      `<strong>${symCandidates.length} Symptoms columns</strong> are marked in the table — select one to locate or preview its split in place:`;
    symCandidates.forEach((cand) => {
      const chip = document.createElement("button");
      chip.className = "rec-col-chip";
      chip.textContent = `"${cand.header}" (#${cand.col_index + 1})`;
      chip.title = `Locate column #${cand.col_index + 1} (${cand.non_empty_count} non-empty rows)`;
      chip.addEventListener("click", () => {
        recBar.dataset.colIndex = cand.col_index;
        scrollToColumn(cand.col_index, true);
      });
      chipsEl.appendChild(chip);
    });
  }

  recBar.classList.remove("hidden");
}

function renderSymptomReviewBar() {
  const rev = APP_STATE.symptomReview;
  const bar = document.getElementById("symptom-review-bar");
  if (!rev.active) {
    bar.classList.add("hidden");
    return;
  }

  const modeLabels = {
    coded_bypass: "Coded-Data Bypass",
    medical_ner: "Medical NER + SpaCy",
    rule_fallback: "Rule/SpaCy Fallback",
  };
  const modeTxt = modeLabels[rev.extractionMode] || rev.extractionMode;

  document.getElementById("review-bar-title").innerHTML =
    `Source: <strong>"${escapeHtml(rev.targetCol)}"</strong> (#${rev.colIndex + 1})`;
  document.getElementById("review-bar-meta").innerHTML =
    `Lang: <code>${escapeHtml(rev.detectedLanguage)}</code> &bull; Pipeline: <strong>${escapeHtml(modeTxt)}</strong> &bull; ` +
    `${rev.nonEmptyRows} non-empty rows`;

  const selectedCount = rev.items.filter((i) => i.selected).length;
  document.getElementById("symptom-count-summary").textContent =
    `${selectedCount} of ${rev.items.length} suggested columns selected`;

  const applyBtn = document.getElementById("btn-apply-symptom-review");
  applyBtn.innerHTML = rev.dropOriginal
    ? `&#10003; Replace in Place (${selectedCount} col${selectedCount === 1 ? "" : "s"})`
    : `&#10003; Insert Next to Source (${selectedCount} col${selectedCount === 1 ? "" : "s"})`;

  document.getElementById("chk-drop-orig-symptoms").checked = !!rev.dropOriginal;

  // Unmatched rows indicator & drawer
  const unmatchedBtn = document.getElementById("btn-toggle-unmatched");
  const unmatchedFilterBtn = document.getElementById("btn-filter-unmatched");
  const drawer = document.getElementById("unmatched-drawer");

  if (rev.unmatchedCount > 0) {
    unmatchedBtn.textContent = `⚠ ${rev.unmatchedCount} row${rev.unmatchedCount === 1 ? "" : "s"} had text with 0 matches`;
    unmatchedBtn.classList.remove("hidden");
    if ((rev.unmatchedPreviewRows || []).length > 0) {
      unmatchedFilterBtn.classList.remove("hidden");
    } else {
      unmatchedFilterBtn.classList.add("hidden");
    }
    if (rev.showUnmatchedDrawer) {
      const sampleHtml = (rev.unmatchedSamples || [])
        .map(
          (s) =>
            `<div class="unmatched-item"><span class="unmatched-rownum">Row #${s.row_num}:</span><span>${escapeHtml(s.text)}</span></div>`
        )
        .join("");
      const moreTxt =
        rev.unmatchedCount > (rev.unmatchedSamples || []).length
          ? `<div style="margin-top:0.3rem;opacity:0.8">Showing first ${rev.unmatchedSamples.length} of ${rev.unmatchedCount} unmatched rows. Add a custom symptom below to capture any missed terms.</div>`
          : "";
      drawer.innerHTML = `<div class="unmatched-drawer-header">Unmatched non-empty source rows (0 extracted symptoms):</div><div class="unmatched-list">${sampleHtml}</div>${moreTxt}`;
      drawer.classList.remove("hidden");
    } else {
      drawer.classList.add("hidden");
    }
  } else {
    unmatchedBtn.classList.add("hidden");
    unmatchedFilterBtn.classList.add("hidden");
    drawer.classList.add("hidden");
  }

  // Row filter chip active states
  document.querySelectorAll(".filter-chip").forEach((chip) => {
    chip.classList.toggle("active", chip.dataset.filter === rev.rowFilter);
  });

  bar.classList.remove("hidden");
}

function renderSession(session) {
  APP_STATE.session = session;

  const btnUndo = document.getElementById("btn-undo");
  const btnRedo = document.getElementById("btn-redo");
  const btnExport = document.getElementById("btn-export");
  const btnAnnotate = document.getElementById("btn-run-annotate");

  btnUndo.disabled = !(session.undo_count > 0);
  if (session.last_undo_label) {
    btnUndo.title = `Revert: ${session.last_undo_label} (Ctrl + Z)`;
  }
  btnRedo.disabled = !(session.redo_count > 0);
  btnExport.disabled = !session.loaded;
  btnAnnotate.disabled = !session.loaded;

  if (!session.loaded) {
    clearSymptomReview();
    document.getElementById("empty-state").classList.remove("hidden");
    document.getElementById("grid-wrapper").classList.add("hidden");
    document.getElementById("table-toolbar").classList.add("hidden");
    document.getElementById("symptom-recommendation-bar").classList.add("hidden");
    document.getElementById("symptom-review-bar").classList.add("hidden");
    return;
  }

  document.getElementById("empty-state").classList.add("hidden");
  document.getElementById("grid-wrapper").classList.remove("hidden");
  document.getElementById("table-toolbar").classList.remove("hidden");

  // Update toolbar stats
  document.getElementById("stat-filename").textContent = `File: ${session.filename}`;
  document.getElementById("stat-dims").textContent = `${session.total_rows} Rows × ${session.total_cols} Columns`;

  const info = session.annotation_info || {};
  const routingEl = document.getElementById("stat-routing");
  if (info.annotated) {
    const engineName = info.backbone_used === "reca" ? "RECA Ensemble" : "Pruned RF";
    let modeTag;
    if (info.hybrid_enabled) {
      const llmN = info.routed_llm_count || 0;
      const locN = info.routed_local_count || 0;
      const strat = info.prompt_strategy === "table_wise" ? "Table-Wise" : "Column-Wise";
      const modelName = info.llm_model || "Gemini";
      modeTag = `${engineName} + ${modelName} (${llmN} LLM / ${locN} Local · ${strat} · θ=${Number(info.conf_threshold).toFixed(2)}, τ=${info.ensemble_tolerance})`;
    } else {
      modeTag = `Pure ${engineName} (${info.routed_local_count || session.total_cols} Local)`;
    }
    routingEl.textContent = modeTag;
    routingEl.classList.remove("hidden");
  } else {
    routingEl.classList.add("hidden");
  }

  // Fallback notice banner
  const fbBanner = document.getElementById("fallback-banner");
  if (info.fallback_notice) {
    document.getElementById("fallback-text").textContent = info.fallback_notice;
    fbBanner.classList.remove("hidden");
  } else {
    fbBanner.classList.add("hidden");
  }

  // Gemini API / model error banner
  const llmErrBanner = document.getElementById("llm-error-banner");
  if (llmErrBanner) {
    if (info.llm_error_notice) {
      document.getElementById("llm-error-text").textContent = info.llm_error_notice;
      llmErrBanner.classList.remove("hidden");
    } else {
      llmErrBanner.classList.add("hidden");
    }
  }

  renderRecommendationBar(session);
  renderSymptomReviewBar();
  renderDataGrid(session);
}

function scrollToColumn(colIndex, pulse = false) {
  const wrapper = document.getElementById("grid-wrapper");
  const targetTh = document.querySelector(`th[data-col-index="${colIndex}"]`);
  if (!wrapper || !targetTh) return;

  const targetLeft = targetTh.offsetLeft;
  const desiredLeft = Math.max(0, targetLeft - 110);
  wrapper.scrollTo({ left: desiredLeft, behavior: "smooth" });

  if (pulse) {
    const cells = document.querySelectorAll(`[data-col-index="${colIndex}"]`);
    cells.forEach((el) => {
      el.classList.remove("col-highlight-pulse");
      void el.offsetWidth;
      el.classList.add("col-highlight-pulse");
    });
  }
}

function buildSuggestedHeaderCell(item, itemIdx) {
  const th = document.createElement("th");
  th.className = `th-suggested-symptom ${item.selected ? "" : "is-excluded"}`;
  th.dataset.suggestedIdx = itemIdx;

  const card = document.createElement("div");
  card.className = "pred-card";

  // Top row: checkbox + badge + quick exclude
  const topRow = document.createElement("div");
  topRow.className = "suggested-col-top";

  const chkLabel = document.createElement("label");
  chkLabel.className = "suggested-chk-label";
  const chk = document.createElement("input");
  chk.type = "checkbox";
  chk.checked = !!item.selected;
  chk.addEventListener("change", () => {
    item.selected = chk.checked;
    renderSymptomReviewBar();
    renderDataGrid(APP_STATE.session);
  });
  chkLabel.appendChild(chk);

  const tagSpan = document.createElement("span");
  tagSpan.className = `suggested-tag ${item.isCustom ? "is-custom" : ""}`;
  tagSpan.textContent = item.isCustom ? "Custom Preview" : "Suggested Split";
  chkLabel.appendChild(tagSpan);
  topRow.appendChild(chkLabel);

  const removeBtn = document.createElement("button");
  removeBtn.className = "col-action-btn";
  removeBtn.title = item.selected ? "Exclude this suggested symptom column" : "Include this suggested symptom column";
  removeBtn.innerHTML = item.selected ? "&times;" : "+";
  removeBtn.addEventListener("click", () => {
    item.selected = !item.selected;
    renderSymptomReviewBar();
    renderDataGrid(APP_STATE.session);
  });
  topRow.appendChild(removeBtn);
  card.appendChild(topRow);

  // Positive count & percentage
  const statsRow = document.createElement("div");
  statsRow.className = "suggested-stats-row";
  const pct = item.total_rows > 0 ? Math.round((item.true_count / item.total_rows) * 100) : 0;
  statsRow.innerHTML = `<span>${item.true_count} / ${item.total_rows} True (${pct}%)</span>`;
  card.appendChild(statsRow);

  // Sample matched source text snippets for immediate verification context
  const examplesDiv = document.createElement("div");
  examplesDiv.className = "suggested-examples";
  const samples = item.sample_sources || [];
  if (samples.length > 0) {
    examplesDiv.textContent = `From: "${samples.slice(0, 2).join('", "')}"`;
    examplesDiv.title = `Sample source values matching this column:\n- ${samples.join("\n- ")}`;
  } else {
    examplesDiv.textContent = "No matching rows found in source column";
    examplesDiv.title = "0 rows matched this symptom keyword";
  }
  card.appendChild(examplesDiv);

  th.appendChild(card);
  return th;
}

function buildSuggestedSubHeaderCell(item, itemIdx) {
  const th = document.createElement("th");
  th.className = `th-suggested-symptom-header ${item.selected ? "" : "is-excluded"}`;
  th.dataset.suggestedIdx = itemIdx;

  const wrap = document.createElement("div");
  wrap.className = "header-input-wrap";

  const inp = document.createElement("input");
  inp.type = "text";
  inp.className = "header-input";
  inp.value = item.editedName || item.name;
  inp.title = "Edit the proposed column header name before applying";
  inp.addEventListener("change", () => {
    const v = inp.value.trim();
    if (v) {
      item.editedName = v;
    } else {
      inp.value = item.editedName || item.name;
    }
  });
  inp.addEventListener("keydown", (e) => {
    if (e.key === "Enter") inp.blur();
  });
  wrap.appendChild(inp);
  th.appendChild(wrap);

  const cap = document.createElement("div");
  cap.className = "orig-caption";
  cap.textContent = item.selected ? "Will be inserted here" : "Excluded (will not be added)";
  th.appendChild(cap);

  return th;
}

function renderDataGrid(session) {
  const thead = document.getElementById("grid-thead");
  const tbody = document.getElementById("grid-tbody");
  thead.innerHTML = "";
  tbody.innerHTML = "";

  const colsMeta = session.columns_meta || [];
  const rev = APP_STATE.symptomReview;
  const isReviewing = rev.active && rev.colIndex !== null && rev.colIndex < colsMeta.length;

  // Row 1: Model Prediction, Confidence, Routing Tag & Quick Override Dropdown
  const trPred = document.createElement("tr");
  const thCorner1 = document.createElement("th");
  thCorner1.className = "row-num-col";
  thCorner1.textContent = "Model";
  trPred.appendChild(thCorner1);

  colsMeta.forEach((col) => {
    const isSymTrigger =
      col.current_header.toLowerCase() === "symptoms" ||
      col.predicted_label === "Symptoms";
    const isGeneratedSymptom = col.current_header.toLowerCase().startsWith("symptom:");
    const isReviewSource = isReviewing && col.col_index === rev.colIndex;

    const th = document.createElement("th");
    th.dataset.colIndex = col.col_index;
    let thClass = "th-prediction-cell";
    if (isReviewSource) thClass += " is-symptom-source-review";
    else if (isSymTrigger) thClass += " is-symptom-suggested";
    else if (isGeneratedSymptom) thClass += " is-symptom-col";
    th.className = thClass;

    const card = document.createElement("div");
    card.className = "pred-card";

    // Top row: Route tag + confidence
    const topRow = document.createElement("div");
    topRow.className = "pred-top-row";

    const routeSpan = document.createElement("span");
    let routeClass = "route-tag";
    const routedStr = String(col.routed_to || "");
    if (routedStr.includes("Symptom")) routeClass += " route-symptom";
    else if (routedStr.includes("Fallback") || routedStr.includes("Retained")) routeClass += " route-hybrid-fallback";
    else if (routedStr.includes("Hybrid") || routedStr.includes("Gemini") || routedStr.includes("LLM")) routeClass += " route-hybrid";
    else if (routedStr.includes("RECA")) routeClass += " route-reca";
    else if (routedStr.includes("Random Forest") || routedStr.includes("RF")) routeClass += " route-rf";
    routeSpan.className = routeClass;
    routeSpan.textContent = routedStr || "Local";
    if (col.triggers && col.triggers.length > 0) {
      routeSpan.title = `Hybrid Routing Triggers: ${col.triggers.join(", ")}`;
    }
    topRow.appendChild(routeSpan);

    if (col.confidence !== null && col.confidence !== undefined) {
      const confSpan = document.createElement("span");
      confSpan.className = "conf-pill";
      const pct = Math.round(col.confidence * 100);
      const diffTxt = col.num_different_answers ? ` · N_diff=${col.num_different_answers}` : "";
      confSpan.textContent = `${pct}%${diffTxt}`;
      confSpan.title = `Confidence: ${(col.confidence * 100).toFixed(1)}% | Distinct Ensemble Votes: ${col.num_different_answers || 1}`;
      topRow.appendChild(confSpan);
    }
    card.appendChild(topRow);

    // Clickable Prediction Badge
    const predBtn = document.createElement("button");
    const isAccepted = col.current_header === col.predicted_label;
    const isOverridden = col.status === "overridden" && !isAccepted;
    predBtn.className = `pred-badge-btn ${isAccepted ? "accepted" : ""} ${isOverridden ? "overridden" : ""}`;
    predBtn.title = "Left-click to apply predicted label to column header. Right-click to reset to original CSV header.";
    predBtn.innerHTML = `
      <span>${isAccepted ? "&#10003; " : "&#10140; "}${escapeHtml(col.predicted_label)}</span>
      <span style="font-size:0.7rem;opacity:0.75">${isAccepted ? "Active" : "Apply"}</span>
    `;
    predBtn.addEventListener("click", () => {
      overrideColumnHeader(col.col_index, col.predicted_label, "accepted");
    });
    predBtn.addEventListener("contextmenu", (e) => {
      e.preventDefault();
      overrideColumnHeader(col.col_index, col.original_header, "original");
    });
    card.appendChild(predBtn);

    // Quick Override Select
    const sel = document.createElement("select");
    sel.className = "override-select";
    sel.title = "Override prediction with another WHO semantic class";

    const placeholderOpt = document.createElement("option");
    placeholderOpt.value = "";
    placeholderOpt.textContent = "Override class...";
    sel.appendChild(placeholderOpt);

    if (col.alternatives && col.alternatives.length > 0) {
      const altGroup = document.createElement("optgroup");
      altGroup.label = "Top Model Candidates";
      col.alternatives.forEach((alt) => {
        const opt = document.createElement("option");
        opt.value = alt.label;
        opt.textContent = `${alt.label} (${Math.round(alt.prob * 100)}%)`;
        altGroup.appendChild(opt);
      });
      sel.appendChild(altGroup);
    }

    const allGroup = document.createElement("optgroup");
    allGroup.label = "All WHO Semantic Classes";
    APP_STATE.allClasses.forEach((cName) => {
      const opt = document.createElement("option");
      opt.value = cName;
      opt.textContent = cName;
      allGroup.appendChild(opt);
    });
    sel.appendChild(allGroup);

    sel.addEventListener("change", () => {
      if (sel.value) {
        overrideColumnHeader(col.col_index, sel.value, "overridden");
      }
    });
    card.appendChild(sel);

    // Inline suggestion callout OR active source-review indicator
    if (isReviewSource) {
      const srcCallout = document.createElement("div");
      srcCallout.className = "source-review-callout";
      srcCallout.innerHTML = rev.dropOriginal
        ? `<span>&#128269; Source &bull; Will be replaced</span>`
        : `<span>&#128269; Source &bull; Will be kept</span>`;
      card.appendChild(srcCallout);
    } else if (isSymTrigger) {
      const sugCallout = document.createElement("div");
      sugCallout.className = "col-suggestion-callout";
      sugCallout.innerHTML = `<span class="col-suggestion-label">&#128161; Split into symptoms?</span>`;
      const prevBtn = document.createElement("button");
      prevBtn.className = "col-suggestion-btn";
      prevBtn.textContent = "Preview Split";
      prevBtn.title = "Preview extracted boolean symptom columns inline next to this column";
      prevBtn.addEventListener("click", () => startInlineSymptomReview(col.col_index));
      sugCallout.appendChild(prevBtn);
      card.appendChild(sugCallout);
    }

    th.appendChild(card);
    trPred.appendChild(th);

    // Inject inline suggested symptom columns immediately after the source column!
    if (isReviewSource) {
      rev.items.forEach((item, itemIdx) => {
        trPred.appendChild(buildSuggestedHeaderCell(item, itemIdx));
      });
    }
  });
  thead.appendChild(trPred);

  // Row 2: Active Editable Column Header + Remove Column button
  const trHeader = document.createElement("tr");
  const thCorner2 = document.createElement("th");
  thCorner2.className = "row-num-col";
  thCorner2.textContent = "#";
  trHeader.appendChild(thCorner2);

  colsMeta.forEach((col) => {
    const isSymTrigger =
      col.current_header.toLowerCase() === "symptoms" ||
      col.predicted_label === "Symptoms";
    const isGeneratedSymptom = col.current_header.toLowerCase().startsWith("symptom:");
    const isReviewSource = isReviewing && col.col_index === rev.colIndex;

    const th = document.createElement("th");
    th.dataset.colIndex = col.col_index;
    let thClass = "th-active-header";
    if (isReviewSource) thClass += " is-symptom-source-review";
    else if (isSymTrigger || isGeneratedSymptom) thClass += " is-symptom-col";
    th.className = thClass;

    const wrap = document.createElement("div");
    wrap.className = "header-input-wrap";

    const inp = document.createElement("input");
    inp.type = "text";
    inp.className = "header-input";
    inp.value = col.current_header;
    inp.setAttribute("list", "who-semantic-classes");
    inp.title = "Active column header (type any custom name or WHO class and press Enter)";

    const commitInput = () => {
      const val = inp.value.trim();
      if (val && val !== col.current_header) {
        overrideColumnHeader(col.col_index, val, "overridden");
      } else {
        inp.value = col.current_header;
      }
    };
    inp.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        inp.blur();
      }
    });
    inp.addEventListener("blur", commitInput);
    wrap.appendChild(inp);

    const delBtn = document.createElement("button");
    delBtn.className = "col-action-btn";
    delBtn.title = `Remove column "${col.current_header}" (Revertible with Ctrl+Z)`;
    delBtn.innerHTML = "&times;";
    delBtn.addEventListener("click", () => deleteColumn(col.col_index));
    wrap.appendChild(delBtn);

    th.appendChild(wrap);

    const origCap = document.createElement("div");
    origCap.className = "orig-caption";
    origCap.textContent = `Orig: ${col.original_header}`;
    origCap.title = `Original CSV Header: ${col.original_header}`;
    th.appendChild(origCap);

    trHeader.appendChild(th);

    // Inject inline suggested sub-headers right next to source column
    if (isReviewSource) {
      rev.items.forEach((item, itemIdx) => {
        trHeader.appendChild(buildSuggestedSubHeaderCell(item, itemIdx));
      });
    }
  });
  thead.appendChild(trHeader);

  // Data Preview Rows (up to 50 rows, with optional inline review row filtering)
  const unmatchedSet = new Set(rev.unmatchedPreviewRows || []);
  const selectedItems = isReviewing ? rev.items.filter((i) => i.selected) : [];

  let shownRows = 0;
  (session.preview_rows || []).forEach((rowVals, rIdx) => {
    if (isReviewing) {
      const srcVal = String(rowVals[rev.colIndex] ?? "").trim();
      const anySelectedTrue = selectedItems.some((item) => item.preview_values && item.preview_values[rIdx]);
      const isRowUnmatched = (srcVal !== "" && !anySelectedTrue && unmatchedSet.has(rIdx)) || (srcVal !== "" && !anySelectedTrue && selectedItems.length > 0);
      if (rev.rowFilter === "nonempty" && srcVal === "") {
        return;
      }
      if (rev.rowFilter === "unmatched" && !isRowUnmatched) {
        return;
      }
    }

    shownRows += 1;
    const tr = document.createElement("tr");
    const tdNum = document.createElement("td");
    tdNum.className = "row-num-col";
    tdNum.textContent = rIdx + 1;
    tr.appendChild(tdNum);

    rowVals.forEach((cellVal, cIdx) => {
      const td = document.createElement("td");
      td.dataset.colIndex = cIdx;
      const strVal = String(cellVal ?? "");
      const colMeta = colsMeta[cIdx];
      const isSymCol = colMeta && colMeta.current_header.toLowerCase().startsWith("symptom:");
      const isSymTrigger =
        colMeta &&
        (colMeta.current_header.toLowerCase() === "symptoms" || colMeta.predicted_label === "Symptoms");
      const isReviewSource = isReviewing && cIdx === rev.colIndex;

      if (isReviewSource) {
        const trimmed = strVal.trim();
        const anySelectedTrue = selectedItems.some((item) => item.preview_values && item.preview_values[rIdx]);
        const isUnmatched = trimmed !== "" && !anySelectedTrue && (unmatchedSet.has(rIdx) || selectedItems.length > 0);
        td.className = `data-cell is-symptom-source-review-cell ${isUnmatched ? "cell-unmatched-warning" : ""}`;
        td.textContent = strVal || "—";
        if (strVal.length > 30) td.title = strVal;
        if (isUnmatched) {
          const badge = document.createElement("span");
          badge.className = "unmatched-inline-tag";
          badge.textContent = "0 matches";
          badge.title = "None of the selected symptom columns matched this cell";
          td.appendChild(badge);
        }
      } else {
        let cls = "data-cell";
        if (isSymCol && strVal.toLowerCase() === "true") cls += " bool-true";
        else if (isSymTrigger) cls += " is-symptom-suggested-cell";
        td.className = cls;
        td.textContent = strVal.length > 65 ? strVal.slice(0, 65) + "..." : strVal;
        if (strVal.length > 30) td.title = strVal;
      }
      tr.appendChild(td);

      // Inject inline suggested boolean cells right beside source cell!
      if (isReviewSource) {
        rev.items.forEach((item) => {
          const std = document.createElement("td");
          const isTrue = !!(item.preview_values && item.preview_values[rIdx]);
          std.className = `data-cell suggested-sym-cell ${isTrue ? "bool-true" : ""} ${item.selected ? "" : "is-excluded"}`;
          std.innerHTML = isTrue
            ? `<span class="bool-pill-true">True</span>`
            : `<span class="bool-pill-false">False</span>`;
          tr.appendChild(std);
        });
      }
    });
    tbody.appendChild(tr);
  });

  if (shownRows === 0 && isReviewing) {
    const trEmpty = document.createElement("tr");
    const tdEmpty = document.createElement("td");
    tdEmpty.colSpan = colsMeta.length + rev.items.length + 1;
    tdEmpty.style.textAlign = "center";
    tdEmpty.style.padding = "1.2rem";
    tdEmpty.style.color = "#64748b";
    tdEmpty.textContent = "No preview rows match the active filter. Switch back to 'All preview rows' above.";
    trEmpty.appendChild(tdEmpty);
    tbody.appendChild(trEmpty);
  }
}

async function overrideColumnHeader(colIndex, newHeader, status = "overridden") {
  clearSymptomReview();
  try {
    const res = await apiPost("/api/override", {
      col_index: colIndex,
      new_header: newHeader,
      status: status,
    });
    if (newHeader.trim().toLowerCase() === "symptoms") {
      APP_STATE.dismissedRecKey = null;
    }
    renderSession(res.session);
    showToast(`Updated column #${colIndex + 1} to "${newHeader}"`);
  } catch (err) {
    showToast(`Error: ${err.message}`);
  }
}

async function deleteColumn(colIndex) {
  clearSymptomReview();
  try {
    const res = await apiPost("/api/delete_column", { col_index: colIndex });
    renderSession(res.session);
    showToast("Column removed (Press Ctrl+Z to undo)");
  } catch (err) {
    showToast(`Error: ${err.message}`);
  }
}

async function triggerUndo() {
  clearSymptomReview();
  try {
    const res = await apiPost("/api/undo");
    if (res.ok) {
      renderSession(res.session);
      showToast(res.message || "Reverted last action (Ctrl+Z)");
    } else {
      showToast(res.message || "Nothing to undo");
    }
  } catch (err) {
    showToast(`Undo failed: ${err.message}`);
  }
}

async function triggerRedo() {
  clearSymptomReview();
  try {
    const res = await apiPost("/api/redo");
    if (res.ok) {
      renderSession(res.session);
      showToast(res.message || "Restored action (Ctrl+Y)");
    }
  } catch (err) {
    showToast(`Redo failed: ${err.message}`);
  }
}

// Inline In-Table Symptom Split Review Flow (non-invasive!)
async function startInlineSymptomReview(colIndex) {
  try {
    showLoading(
      "Preparing In-Table Symptom Split Preview...",
      "Running Coded-Data Bypass / Medical NER, SpaCy lemmatization, and Fuzzy Clustering (>85%)"
    );
    const res = await apiPost("/api/symptoms/preview", { col_index: colIndex });
    hideLoading();

    APP_STATE.symptomReview = {
      active: true,
      colIndex: res.col_index,
      targetCol: res.target_col,
      detectedLanguage: res.detected_language,
      extractionMode: res.extraction_mode || "coded_bypass",
      nerLoaded: !!res.ner_loaded,
      nonEmptyRows: res.non_empty_rows || 0,
      totalRows: res.total_rows || 0,
      unmatchedCount: res.unmatched_count || 0,
      unmatchedPreviewRows: res.unmatched_preview_rows || [],
      unmatchedSamples: res.unmatched_samples || [],
      showUnmatchedDrawer: false,
      rowFilter: "nonempty",
      dropOriginal: true,
      items: (res.generated_columns || []).map((c) => ({
        name: c.name,
        editedName: c.name,
        true_count: c.true_count,
        total_rows: c.total_rows,
        sample_sources: c.sample_sources || [],
        preview_values: c.preview_values || [],
        selected: true,
        isCustom: false,
        customQuery: null,
      })),
    };

    // If first 50 rows have no non-empty values at all, fall back to "all"
    const previewHasNonEmpty = (APP_STATE.session.preview_rows || []).some(
      (r) => String(r[res.col_index] ?? "").trim() !== ""
    );
    if (!previewHasNonEmpty) {
      APP_STATE.symptomReview.rowFilter = "all";
    }

    renderRecommendationBar(APP_STATE.session);
    renderSymptomReviewBar();
    renderDataGrid(APP_STATE.session);

    // Smoothly scroll directly to the source column & its inline suggested columns
    requestAnimationFrame(() => scrollToColumn(res.col_index, true));
    showToast(
      `Previewing ${APP_STATE.symptomReview.items.length} suggested symptom columns inline next to "${res.target_col}"`
    );
  } catch (err) {
    hideLoading();
    showToast(`Symptom Extraction Error: ${err.message}`);
  }
}

async function addCustomSymptomToInlineReview() {
  const rev = APP_STATE.symptomReview;
  if (!rev.active) return;

  const inputEl = document.getElementById("input-new-symptom-inline");
  const raw = inputEl.value.trim();
  if (!raw) return;

  try {
    const res = await apiPost("/api/symptoms/preview_custom", {
      col_index: rev.colIndex,
      symptom_name: raw,
    });
    const colData = res.column;
    const existing = rev.items.find((i) => i.name.toLowerCase() === colData.name.toLowerCase());
    if (existing) {
      existing.selected = true;
      showToast(`"${colData.name}" is already in the preview (re-selected).`);
    } else {
      rev.items.push({
        name: colData.name,
        editedName: colData.name,
        true_count: colData.true_count,
        total_rows: colData.total_rows,
        sample_sources: colData.sample_sources || [],
        preview_values: colData.preview_values || [],
        selected: true,
        isCustom: true,
        customQuery: raw,
      });
      showToast(`Added live preview column "${colData.name}" (${colData.true_count} matches)`);
    }
    inputEl.value = "";
    renderSymptomReviewBar();
    renderDataGrid(APP_STATE.session);
  } catch (err) {
    showToast(`Error: ${err.message}`);
  }
}

async function applyInlineSymptomReview() {
  const rev = APP_STATE.symptomReview;
  if (!rev.active) return;

  const selectedGenerated = rev.items
    .filter((i) => i.selected && !i.isCustom)
    .map((i) => i.name);
  const selectedCustom = rev.items
    .filter((i) => i.selected && i.isCustom)
    .map((i) => i.customQuery || i.name);

  const totalSelected = selectedGenerated.length + selectedCustom.length;
  if (totalSelected === 0) {
    showToast("Select at least one symptom column to apply, or click Cancel.");
    return;
  }

  const columnRenames = {};
  rev.items.forEach((i) => {
    if (i.selected && i.editedName && i.editedName.trim() && i.editedName.trim() !== i.name) {
      columnRenames[i.name] = i.editedName.trim();
    }
  });

  const colIndex = rev.colIndex;
  const targetName = rev.targetCol;
  const dropOrig = !!rev.dropOriginal;

  try {
    showLoading("Applying Symptom Split In Place...", "Replacing column with normalized boolean symptom flags");
    const res = await apiPost("/api/symptoms/apply", {
      col_index: colIndex,
      selected_columns: selectedGenerated,
      custom_columns: selectedCustom,
      column_renames: columnRenames,
      drop_original: dropOrig,
    });
    hideLoading();
    clearSymptomReview();
    renderSession(res.session);

    const focusPos = typeof res.insert_pos === "number" ? res.insert_pos : colIndex;
    requestAnimationFrame(() => scrollToColumn(focusPos, true));

    const actionVerb = dropOrig ? `Replaced "${targetName}" in place with` : `Inserted`;
    const mergedNote = res.merged_count ? ` (${res.merged_count} merged into existing columns)` : "";
    showToast(`${actionVerb} ${res.inserted_count} symptom column(s)${mergedNote} — Ctrl+Z to revert`);
  } catch (err) {
    hideLoading();
    showToast(`Failed to apply symptom columns: ${err.message}`);
  }
}

function openQuickAddSymptomModal() {
  if (!APP_STATE.session || !APP_STATE.session.loaded) return;
  const sel = document.getElementById("select-quick-symptom-source");
  sel.innerHTML = `<option value="">Do not scan — initialize all rows to False (or True below)</option>`;
  (APP_STATE.session.columns_meta || []).forEach((c) => {
    const opt = document.createElement("option");
    opt.value = c.col_index;
    opt.textContent = `Scan Column #${c.col_index + 1}: ${c.current_header}`;
    if (c.current_header.toLowerCase().includes("symptom") || c.predicted_label === "Symptoms") {
      opt.selected = true;
    }
    sel.appendChild(opt);
  });
  document.getElementById("input-quick-symptom-name").value = "";
  document.getElementById("add-col-modal").classList.remove("hidden");
  document.getElementById("input-quick-symptom-name").focus();
}

async function confirmQuickAddSymptom() {
  const name = document.getElementById("input-quick-symptom-name").value.trim();
  const srcVal = document.getElementById("select-quick-symptom-source").value;
  const defBool = document.getElementById("chk-quick-symptom-default").checked;
  if (!name) {
    showToast("Please enter a symptom name");
    return;
  }
  document.getElementById("add-col-modal").classList.add("hidden");
  clearSymptomReview();
  try {
    const res = await apiPost("/api/add_custom_symptom_column", {
      symptom_name: name,
      source_col_index: srcVal !== "" ? parseInt(srcVal, 10) : null,
      default_value: defBool,
    });
    renderSession(res.session);
    if (typeof res.insert_pos === "number") {
      requestAnimationFrame(() => scrollToColumn(res.insert_pos, true));
    }
    showToast(`Added symptom column "symptom: ${name.toLowerCase()}"`);
  } catch (err) {
    showToast(`Error: ${err.message}`);
  }
}

// File Upload Handler
async function handleFileUpload(file) {
  if (!file) return;
  const reader = new FileReader();
  reader.onload = async (e) => {
    const content = e.target.result;
    const params = getSelectedRoutingParams();
    clearSymptomReview();
    APP_STATE.dismissedRecKey = null;
    try {
      showLoading(
        `Loading & Annotating "${file.name}"...`,
        `Mode: ${params.mode}${params.llm_model ? ` · Model: ${params.llm_model}` : ""} (${params.prompt_strategy === "table_wise" ? "Table-Wise" : "Column-Wise"})`,
        { showProgress: true, cancellable: true, progressPct: 6 }
      );
      const res = await apiPost("/api/upload", {
        filename: file.name,
        content: content,
        auto_annotate: true,
        async_annotate: true,
        ...params,
      });
      if (res.session) {
        renderSession(res.session);
      }
      if (res.job_id) {
        pollAnnotationJob(res.job_id);
      } else {
        hideLoading();
        showToast(`Annotated "${file.name}"`);
      }
    } catch (err) {
      hideLoading();
      showToast(`Upload failed: ${err.message}`, 7000);
    }
  };
  reader.readAsText(file);
}

// DOM Event Listeners
document.addEventListener("DOMContentLoaded", () => {
  initStatus();

  document.getElementById("mode-select").addEventListener("change", syncPresetControls);

  const modelInputEl = document.getElementById("input-llm-model");
  if (modelInputEl && window.localStorage) {
    modelInputEl.addEventListener("change", () => {
      const v = modelInputEl.value.trim();
      if (v) localStorage.setItem("who_cta_llm_model", v);
      else localStorage.removeItem("who_cta_llm_model");
    });
  }

  document.getElementById("btn-advanced-toggle").addEventListener("click", () => {
    document.getElementById("advanced-drawer").classList.toggle("hidden");
  });

  // File input upload
  const fileInput = document.getElementById("file-upload");
  fileInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files[0]) {
      handleFileUpload(e.target.files[0]);
      fileInput.value = "";
    }
  });

  // Drag & drop on dropzone
  const dz = document.getElementById("dropzone");
  if (dz) {
    dz.addEventListener("dragover", (e) => {
      e.preventDefault();
      dz.classList.add("dragover");
    });
    dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
    dz.addEventListener("drop", (e) => {
      e.preventDefault();
      dz.classList.remove("dragover");
      if (e.dataTransfer.files && e.dataTransfer.files[0]) {
        handleFileUpload(e.dataTransfer.files[0]);
      }
    });
  }

  // Sample dataset loader
  const sampleSelect = document.getElementById("sample-select");
  sampleSelect.addEventListener("change", async () => {
    const sName = sampleSelect.value;
    if (!sName) return;
    const params = getSelectedRoutingParams();
    clearSymptomReview();
    APP_STATE.dismissedRecKey = null;
    try {
      showLoading(
        `Loading WHO Sample "${sName}"...`,
        `Mode: ${params.mode}${params.llm_model ? ` · Model: ${params.llm_model}` : ""} (${params.prompt_strategy === "table_wise" ? "Table-Wise" : "Column-Wise"})`,
        { showProgress: true, cancellable: true, progressPct: 6 }
      );
      const res = await apiPost("/api/load_sample", {
        sample_name: sName,
        auto_annotate: true,
        async_annotate: true,
        ...params,
      });
      sampleSelect.value = "";
      if (res.session) {
        renderSession(res.session);
      }
      if (res.job_id) {
        pollAnnotationJob(res.job_id);
      } else {
        hideLoading();
        showToast(`Loaded and annotated "${sName}"`);
      }
    } catch (err) {
      hideLoading();
      showToast(`Error: ${err.message}`, 7000);
    }
  });

  // Re-run annotation button
  document.getElementById("btn-run-annotate").addEventListener("click", async () => {
    const params = getSelectedRoutingParams();
    clearSymptomReview();
    APP_STATE.dismissedRecKey = null;
    try {
      showLoading(
        "Running Column Type Annotation...",
        `Mode: ${params.mode}${params.llm_model ? ` · Model: ${params.llm_model}` : ""} (${params.prompt_strategy === "table_wise" ? "Table-Wise" : "Column-Wise"}, θ=${params.conf_threshold}, τ=${params.ensemble_tolerance})`,
        { showProgress: true, cancellable: true, progressPct: 6 }
      );
      const res = await apiPost("/api/annotate/start", params);
      if (res.job_id) {
        pollAnnotationJob(res.job_id);
      } else {
        hideLoading();
        if (res.session) renderSession(res.session);
        showToast("Annotation complete");
      }
    } catch (err) {
      hideLoading();
      showToast(`Annotation Error: ${err.message}`, 7000);
    }
  });

  document.getElementById("btn-cancel-loading").addEventListener("click", cancelActiveAnnotationJob);

  // Bulk accept / reset
  document.getElementById("btn-accept-all").addEventListener("click", async () => {
    clearSymptomReview();
    try {
      const res = await apiPost("/api/bulk_accept", { action: "accept_all" });
      renderSession(res.session);
      showToast("Accepted all predicted headers (Ctrl+Z to undo)");
    } catch (err) {
      showToast(`Error: ${err.message}`);
    }
  });

  document.getElementById("btn-reset-all").addEventListener("click", async () => {
    clearSymptomReview();
    try {
      const res = await apiPost("/api/bulk_accept", { action: "reset_all" });
      renderSession(res.session);
      showToast("Reset all headers to original CSV names");
    } catch (err) {
      showToast(`Error: ${err.message}`);
    }
  });

  // Undo / Redo buttons & keyboard shortcuts (Ctrl+Z / Ctrl+Y / Escape)
  document.getElementById("btn-undo").addEventListener("click", triggerUndo);
  document.getElementById("btn-redo").addEventListener("click", triggerRedo);

  document.addEventListener("keydown", (e) => {
    const tag = e.target && e.target.tagName ? e.target.tagName.toLowerCase() : "";
    if (tag === "input" || tag === "textarea" || tag === "select") return;
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z" && !e.shiftKey) {
      e.preventDefault();
      triggerUndo();
    } else if (
      (e.ctrlKey || e.metaKey) &&
      (e.key.toLowerCase() === "y" || (e.shiftKey && e.key.toLowerCase() === "z"))
    ) {
      e.preventDefault();
      triggerRedo();
    } else if (e.key === "Escape" && APP_STATE.symptomReview.active) {
      clearSymptomReview();
      renderRecommendationBar(APP_STATE.session);
      renderSymptomReviewBar();
      renderDataGrid(APP_STATE.session);
    }
  });

  // Export CSV button
  document.getElementById("btn-export").addEventListener("click", () => {
    const fmt = document.getElementById("export-format").value;
    window.location.href = `/api/export?format=${encodeURIComponent(fmt)}`;
  });

  // Subtle Recommendation Strip buttons
  document.getElementById("btn-rec-locate").addEventListener("click", () => {
    const bar = document.getElementById("symptom-recommendation-bar");
    const colIdx = bar.dataset.colIndex !== undefined ? parseInt(bar.dataset.colIndex, 10) : null;
    if (colIdx !== null && !Number.isNaN(colIdx)) {
      scrollToColumn(colIdx, true);
    }
  });

  document.getElementById("btn-rec-preview").addEventListener("click", () => {
    const bar = document.getElementById("symptom-recommendation-bar");
    const colIdx = bar.dataset.colIndex !== undefined ? parseInt(bar.dataset.colIndex, 10) : null;
    startInlineSymptomReview(colIdx);
  });

  document.getElementById("btn-rec-dismiss").addEventListener("click", () => {
    APP_STATE.dismissedRecKey = getRecommendationKey(APP_STATE.session);
    document.getElementById("symptom-recommendation-bar").classList.add("hidden");
  });

  // Inline Symptom Review Bar controls
  document.getElementById("btn-cancel-symptom-review").addEventListener("click", () => {
    clearSymptomReview();
    renderRecommendationBar(APP_STATE.session);
    renderSymptomReviewBar();
    renderDataGrid(APP_STATE.session);
  });

  document.getElementById("btn-apply-symptom-review").addEventListener("click", applyInlineSymptomReview);

  document.getElementById("chk-drop-orig-symptoms").addEventListener("change", (e) => {
    APP_STATE.symptomReview.dropOriginal = !!e.target.checked;
    renderSymptomReviewBar();
    renderDataGrid(APP_STATE.session);
  });

  document.getElementById("btn-toggle-unmatched").addEventListener("click", () => {
    APP_STATE.symptomReview.showUnmatchedDrawer = !APP_STATE.symptomReview.showUnmatchedDrawer;
    renderSymptomReviewBar();
  });

  document.querySelectorAll(".filter-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      APP_STATE.symptomReview.rowFilter = chip.dataset.filter;
      renderSymptomReviewBar();
      renderDataGrid(APP_STATE.session);
    });
  });

  document.getElementById("btn-sym-select-all").addEventListener("click", () => {
    APP_STATE.symptomReview.items.forEach((i) => (i.selected = true));
    renderSymptomReviewBar();
    renderDataGrid(APP_STATE.session);
  });

  document.getElementById("btn-sym-deselect-all").addEventListener("click", () => {
    APP_STATE.symptomReview.items.forEach((i) => (i.selected = false));
    renderSymptomReviewBar();
    renderDataGrid(APP_STATE.session);
  });

  const addInlineSymInput = document.getElementById("input-new-symptom-inline");
  document.getElementById("btn-add-symptom-inline").addEventListener("click", addCustomSymptomToInlineReview);
  addInlineSymInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      addCustomSymptomToInlineReview();
    }
  });

  // Quick Add Symptom Column modal (explicit toolbar button)
  document.getElementById("btn-add-symptom-toolbar").addEventListener("click", openQuickAddSymptomModal);
  document.getElementById("btn-close-add-col-modal").addEventListener("click", () => {
    document.getElementById("add-col-modal").classList.add("hidden");
  });
  document.getElementById("btn-cancel-add-col").addEventListener("click", () => {
    document.getElementById("add-col-modal").classList.add("hidden");
  });
  document.getElementById("btn-confirm-add-col").addEventListener("click", confirmQuickAddSymptom);
});
