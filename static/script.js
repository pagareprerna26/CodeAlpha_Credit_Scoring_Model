(() => {
  const PRESETS = {
    low: {
      age: 35,
      employment_years: 9,
      annual_income: 1200000,
      savings_balance: 650000,
      total_debt: 480000,
      monthly_debt_payment: 16000,
      credit_limit: 400000,
      credit_balance: 52000,
      credit_history_months: 120,
      num_open_accounts: 4,
      late_payments_12m: 0,
      num_defaults: 0,
      loan_purpose: "Home",
      home_ownership: "Own",
    },
    mid: {
      age: 30,
      employment_years: 4,
      annual_income: 680000,
      savings_balance: 140000,
      total_debt: 620000,
      monthly_debt_payment: 21000,
      credit_limit: 220000,
      credit_balance: 118000,
      credit_history_months: 42,
      num_open_accounts: 5,
      late_payments_12m: 1,
      num_defaults: 0,
      loan_purpose: "Personal",
      home_ownership: "Rent",
    },
    high: {
      age: 25,
      employment_years: 1,
      annual_income: 360000,
      savings_balance: 15000,
      total_debt: 780000,
      monthly_debt_payment: 23000,
      credit_limit: 120000,
      credit_balance: 110000,
      credit_history_months: 14,
      num_open_accounts: 8,
      late_payments_12m: 4,
      num_defaults: 1,
      loan_purpose: "Debt Consolidation",
      home_ownership: "Rent",
    },
  };

  const themeToggle = document.getElementById("themeToggle");
  const predictForm = document.getElementById("predictForm");
  const predictBtn = document.getElementById("predictBtn");
  const gaugeWrap = document.getElementById("gaugeWrap");
  const verdictBadge = document.getElementById("verdictBadge");
  const probLine = document.getElementById("probLine");
  const ratiosGrid = document.getElementById("ratiosGrid");
  const factorsList = document.getElementById("factorsList");
  const errorBanner = document.getElementById("errorBanner");

  let metricsCache = null;

  function esc(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  // Theme
  const savedTheme = localStorage.getItem("creditwise-theme") || "light";
  document.documentElement.setAttribute("data-theme", savedTheme);
  themeToggle.addEventListener("click", () => {
    const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    localStorage.setItem("creditwise-theme", next);
    if (metricsCache) renderRocChart(metricsCache);
  });

  // Tabs
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      document.querySelectorAll(".tab-btn").forEach((b) => {
        const active = b === btn;
        b.classList.toggle("active", active);
        b.setAttribute("aria-selected", String(active));
      });
      document.querySelectorAll(".tab-panel").forEach((p) => {
        p.classList.toggle("active", p.id === `tab-${target}`);
      });
      if (target === "metrics" && !metricsCache) {
        loadMetrics();
      }
    });
  });

  // Form helpers
  function fillForm(profile) {
    Object.entries(profile).forEach(([k, v]) => {
      const el = document.getElementById(k);
      if (el) el.value = v;
    });
  }

  function readForm() {
    const keys = Object.keys(PRESETS.low);
    const payload = {};
    keys.forEach((k) => {
      const el = document.getElementById(k);
      payload[k] = el.value;
    });
    return payload;
  }

  // Gauge SVG (300 - 900 scale)
  function renderGauge(score, tier) {
    const clamped = Math.max(300, Math.min(900, score));
    const ratio = (clamped - 300) / 600;
    const radius = 84;
    const cx = 120;
    const cy = 112;
    const circumference = Math.PI * radius;
    const dashOffset = circumference * (1 - ratio);

    const colorMap = {
      excellent: "#10b981",
      good: "#22c55e",
      fair: "#f59e0b",
      poor: "#ef4444",
    };
    const stroke = colorMap[tier] || "#4f46e5";

    gaugeWrap.innerHTML = `
      <svg viewBox="0 0 240 132" aria-label="Credit score ${clamped} out of 900">
        <path d="M ${cx - radius} ${cy} A ${radius} ${radius} 0 0 1 ${cx + radius} ${cy}"
              fill="none" stroke="var(--border)" stroke-width="18" stroke-linecap="round" />
        <path d="M ${cx - radius} ${cy} A ${radius} ${radius} 0 0 1 ${cx + radius} ${cy}"
              fill="none" stroke="${stroke}" stroke-width="18" stroke-linecap="round"
              stroke-dasharray="${circumference.toFixed(1)}"
              stroke-dashoffset="${dashOffset.toFixed(1)}" />
        <text x="${cx}" y="${cy - 18}" text-anchor="middle" font-size="34" font-weight="800" fill="var(--text)">${clamped}</text>
        <text x="${cx}" y="${cy + 4}" text-anchor="middle" font-size="11.5" font-weight="600" fill="var(--muted)">CREDIT SCORE (300–900)</text>
        <text x="${cx - radius}" y="${cy + 20}" text-anchor="middle" font-size="10" fill="var(--muted)">300</text>
        <text x="${cx + radius}" y="${cy + 20}" text-anchor="middle" font-size="10" fill="var(--muted)">900</text>
      </svg>
    `;
  }

  function renderPrediction(data) {
    renderGauge(data.credit_score, data.risk_band.tier);
    verdictBadge.className = `verdict-badge ${data.risk_band.tier}`;
    verdictBadge.textContent = `${data.verdict} · ${data.risk_band.label}`;
    probLine.innerHTML = `Predicted probability of repayment: <strong>${data.probability_good}%</strong> (Risk: ${data.probability_risk}%)`;

    const r = data.engineered_ratios;
    const fmtINR = (n) => "₹" + Number(n).toLocaleString("en-IN");
    ratiosGrid.innerHTML = `
      <div class="ratio-tile"><div class="ratio-label">Debt-to-Income (DTI)</div><div class="ratio-value">${r.debt_to_income_pct}%</div></div>
      <div class="ratio-tile"><div class="ratio-label">Credit Utilization</div><div class="ratio-value">${r.credit_utilization_pct}%</div></div>
      <div class="ratio-tile"><div class="ratio-label">Savings-to-Income</div><div class="ratio-value">${r.savings_to_income_pct}%</div></div>
      <div class="ratio-tile"><div class="ratio-label">Net Monthly Cashflow</div><div class="ratio-value">${fmtINR(r.net_monthly_cashflow)}</div></div>
      <div class="ratio-tile"><div class="ratio-label">Payment Reliability</div><div class="ratio-value">${r.payment_reliability_score}/100</div></div>
      <div class="ratio-tile"><div class="ratio-label">Total Debt / Annual Income</div><div class="ratio-value">${r.debt_to_annual_income}×</div></div>
    `;

    factorsList.innerHTML = data.factors
      .map((f) => `<li class="${esc(f.type)}">${esc(f.text)}</li>`)
      .join("");
  }

  async function submitPrediction() {
    errorBanner.classList.add("hidden");
    predictBtn.disabled = true;
    predictBtn.textContent = "Evaluating...";
    try {
      const res = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(readForm()),
      });
      const data = await res.json();
      if (!res.ok) {
        errorBanner.textContent = data.error || "Prediction failed.";
        errorBanner.classList.remove("hidden");
        return;
      }
      renderPrediction(data);
    } catch (err) {
      errorBanner.textContent = "Unable to reach server. Make sure `python app.py` is running.";
      errorBanner.classList.remove("hidden");
    } finally {
      predictBtn.disabled = false;
      predictBtn.textContent = "Predict Creditworthiness";
    }
  }

  predictForm.addEventListener("submit", (e) => {
    e.preventDefault();
    submitPrediction();
  });

  document.querySelectorAll(".preset-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      const profile = PRESETS[chip.dataset.preset];
      if (!profile) return;
      fillForm(profile);
      submitPrediction();
    });
  });

  // ==================== Metrics Tab ====================
  function renderRocChart(payload) {
    const isDark = document.documentElement.getAttribute("data-theme") === "dark";
    const grid = isDark ? "#263244" : "#e2e8f0";
    const txt = isDark ? "#cbd5e1" : "#475569";
    const colors = {
      "Logistic Regression": "#3b82f6",
      "Decision Tree": "#f59e0b",
      "Random Forest": "#10b981",
    };
    const w = 620, h = 340, ml = 54, mr = 20, mt = 18, mb = 48;
    const pw = w - ml - mr, ph = h - mt - mb;
    let svg = `<svg viewBox="0 0 ${w} ${h}">`;
    for (let i = 0; i <= 5; i++) {
      const v = i / 5;
      const gx = ml + v * pw;
      const gy = mt + (1 - v) * ph;
      svg += `<line x1="${gx}" y1="${mt}" x2="${gx}" y2="${mt + ph}" stroke="${grid}"/>`;
      svg += `<line x1="${ml}" y1="${gy}" x2="${ml + pw}" y2="${gy}" stroke="${grid}"/>`;
      svg += `<text x="${gx}" y="${mt + ph + 18}" text-anchor="middle" font-size="11" fill="${txt}">${v.toFixed(1)}</text>`;
      svg += `<text x="${ml - 8}" y="${gy + 4}" text-anchor="end" font-size="11" fill="${txt}">${v.toFixed(1)}</text>`;
    }
    svg += `<line x1="${ml}" y1="${mt + ph}" x2="${ml + pw}" y2="${mt}" stroke="#94a3b8" stroke-dasharray="5,5" stroke-width="1.5"/>`;
    Object.entries(payload.models).forEach(([name, info]) => {
      const pts = info.roc_curve
        .map((p) => `${(ml + p.fpr * pw).toFixed(1)},${(mt + (1 - p.tpr) * ph).toFixed(1)}`)
        .join(" ");
      svg += `<polyline fill="none" stroke="${colors[name] || "#6366f1"}" stroke-width="2.6" points="${pts}"/>`;
    });
    svg += `<text x="${ml + pw / 2}" y="${h - 10}" text-anchor="middle" font-size="12" font-weight="600" fill="${txt}">False Positive Rate</text>`;
    svg += `<text x="16" y="${mt + ph / 2}" text-anchor="middle" font-size="12" font-weight="600" fill="${txt}" transform="rotate(-90 16 ${mt + ph / 2})">True Positive Rate</text>`;

    // Legend
    const lx = ml + pw - 210, ly = mt + ph - 76;
    svg += `<rect x="${lx}" y="${ly}" width="198" height="68" rx="8" fill="${isDark ? "#0f172a" : "#f8fafc"}" stroke="${grid}"/>`;
    let y = ly + 20;
    Object.entries(payload.models).forEach(([name, info]) => {
      svg += `<line x1="${lx + 10}" y1="${y - 4}" x2="${lx + 28}" y2="${y - 4}" stroke="${colors[name] || "#6366f1"}" stroke-width="3"/>`;
      svg += `<text x="${lx + 34}" y="${y}" font-size="11" fill="${isDark ? "#f1f5f9" : "#0f172a"}">${esc(name)} (${info.metrics.roc_auc.toFixed(3)})</text>`;
      y += 19;
    });
    svg += "</svg>";
    document.getElementById("rocChart").innerHTML = svg;
  }

  function renderConfusionMatrix(payload, modelName) {
    const [[tn, fp], [fn, tp]] = payload.models[modelName].confusion_matrix;
    document.getElementById("cmChart").innerHTML = `
      <div class="cm-grid">
        <div></div>
        <div class="cm-head">Pred: High Risk (0)</div>
        <div class="cm-head">Pred: Creditworthy (1)</div>

        <div class="cm-head">Actual:<br>High Risk (0)</div>
        <div class="cm-cell tn"><div class="cm-num">${tn}</div><div class="cm-sub">True Negative</div></div>
        <div class="cm-cell fp"><div class="cm-num">${fp}</div><div class="cm-sub">False Positive</div></div>

        <div class="cm-head">Actual:<br>Creditworthy (1)</div>
        <div class="cm-cell fn"><div class="cm-num">${fn}</div><div class="cm-sub">False Negative</div></div>
        <div class="cm-cell tp"><div class="cm-num">${tp}</div><div class="cm-sub">True Positive</div></div>
      </div>
    `;
  }

  function renderFeatureImportance(payload, modelName) {
    const items = payload.models[modelName].feature_importance || [];
    const maxVal = Math.max(...items.map((i) => i.importance), 0.01);
    document.getElementById("fiChart").innerHTML = items
      .map((item) => {
        const label = item.feature.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
        const pct = (item.importance * 100).toFixed(1);
        const width = ((item.importance / maxVal) * 100).toFixed(1);
        return `
          <div class="fi-row">
            <div class="fi-name" title="${esc(label)}">${esc(label)}</div>
            <div class="fi-track"><div class="fi-bar" style="width:${width}%"></div></div>
            <div class="fi-pct">${pct}%</div>
          </div>`;
      })
      .join("");
  }

  async function loadMetrics() {
    const res = await fetch("/api/metrics");
    const payload = await res.json();
    metricsCache = payload;

    const bestName = payload.best_model;
    const bm = payload.models[bestName].metrics;
    const ds = payload.dataset;

    document.getElementById("kpiRow").innerHTML = `
      <div class="kpi-card"><div class="kpi-label">Best ROC-AUC</div><div class="kpi-val">${(bm.roc_auc * 100).toFixed(1)}%</div></div>
      <div class="kpi-card"><div class="kpi-label">F1-Score</div><div class="kpi-val">${(bm.f1_score * 100).toFixed(1)}%</div></div>
      <div class="kpi-card"><div class="kpi-label">Precision</div><div class="kpi-val">${(bm.precision * 100).toFixed(1)}%</div></div>
      <div class="kpi-card"><div class="kpi-label">Recall</div><div class="kpi-val">${(bm.recall * 100).toFixed(1)}%</div></div>
    `;

    document.getElementById("datasetNote").textContent =
      `${ds.total_samples} applicants · ${ds.total_features} features (${ds.engineered_features.length} engineered) · ${ds.missing_values_imputed} missing values imputed`;

    const tbody = document.querySelector("#metricsTable tbody");
    tbody.innerHTML = Object.entries(payload.models)
      .map(([name, info]) => {
        const m = info.metrics;
        const isBest = name === bestName;
        return `
          <tr class="${isBest ? "best-row" : ""}">
            <td>${esc(name)}${isBest ? '<span class="best-tag">BEST</span>' : ""}</td>
            <td>${(m.accuracy * 100).toFixed(2)}%</td>
            <td>${(m.precision * 100).toFixed(2)}%</td>
            <td>${(m.recall * 100).toFixed(2)}%</td>
            <td>${(m.f1_score * 100).toFixed(2)}%</td>
            <td>${m.roc_auc.toFixed(4)}</td>
            <td>${m.cv_roc_auc_mean.toFixed(4)} &plusmn; ${m.cv_roc_auc_std.toFixed(3)}</td>
          </tr>`;
      })
      .join("");

    const names = Object.keys(payload.models);
    const cmSelect = document.getElementById("cmModelSelect");
    const fiSelect = document.getElementById("fiModelSelect");
    const opts = names.map((n) => `<option value="${esc(n)}" ${n === bestName ? "selected" : ""}>${esc(n)}</option>`).join("");
    cmSelect.innerHTML = opts;
    fiSelect.innerHTML = opts;

    cmSelect.addEventListener("change", () => renderConfusionMatrix(payload, cmSelect.value));
    fiSelect.addEventListener("change", () => renderFeatureImportance(payload, fiSelect.value));

    renderRocChart(payload);
    renderConfusionMatrix(payload, bestName);
    renderFeatureImportance(payload, bestName);
  }

  // Initialize with Low-Risk Applicant preset & evaluate live
  fillForm(PRESETS.low);
  submitPrediction();
})();
