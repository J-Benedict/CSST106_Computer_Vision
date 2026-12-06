// CSST106 Vision Studio — Pure Static GitHub Pages SPA Router & Apple Spotlight Launcher
import {
  GITHUB_REPO_URL,
  LAB_BY_ID,
  LAB_CATALOG,
  REPORT_DOCX_URL,
  escHtml,
  getSvgIcon,
} from "./utils/ui_kit.js";
import { mountLab1 } from "./labs/lab1.js";
import { mountLab2 } from "./labs/lab2.js";
import { mountLab3 } from "./labs/lab3.js";
import { mountLab4 } from "./labs/lab4.js";
import { mountLab5 } from "./labs/lab5.js";
import { mountLab6 } from "./labs/lab6.js";
import { mountLab7 } from "./labs/lab7.js";

const LAB_MOUNTERS = {
  lab_01: mountLab1,
  lab_02: mountLab2,
  lab_03: mountLab3,
  lab_04: mountLab4,
  lab_05: mountLab5,
  lab_06: mountLab6,
  lab_07: mountLab7,
};

const CATEGORIES = ["All Modules", "Image Processing", "Features & ML", "Deep Learning"];

const state = {
  view: "overview",
  spotlightId: "lab_01",
  category: "All Modules",
  search: "",
  theme: localStorage.getItem("csst106_theme") || "dark",
  cleanups: [],
};

const appRoot = document.getElementById("app");

function applyTheme() {
  document.documentElement.setAttribute("data-theme", state.theme);
  localStorage.setItem("csst106_theme", state.theme);
}

function runCleanups() {
  while (state.cleanups.length) {
    try {
      state.cleanups.pop()();
    } catch (_) {}
  }
}

const appCtx = {
  getTheme: () => state.theme,
  onCleanup: (fn) => state.cleanups.push(fn),
  navigate: (viewId) => {
    state.view = viewId;
    window.location.hash = viewId === "overview" ? "" : viewId;
    renderApp();
  },
};

function renderSpotlightHtml(lab) {
  const accent = lab.accent;
  const pipeHtml = lab.pipeline
    .map((step, i) => `<span class="pipe-step">${escHtml(step)}</span>${i < lab.pipeline.length - 1 ? '<span class="pipe-arrow">→</span>' : ""}`)
    .join("");
  const hlHtml = lab.highlights
    .map((h) => `<div class="hl-item"><span style="color:${accent};font-weight:700;">✦</span><span>${escHtml(h)}</span></div>`)
    .join("");

  return `
    <div class="spot-header">
      <div class="icon-box" style="background:${accent}22;border:1px solid ${accent}4D;">
        ${getSvgIcon(lab.icon, accent, 26)}
      </div>
      <div>
        <div class="pill-row">
          <span class="pill" style="background:${accent}22;color:${accent};border-color:${accent}4D;">${escHtml(lab.badge)}</span>
          <span class="pill">${escHtml(lab.week)}</span>
          <span class="pill">${escHtml(lab.category)}</span>
        </div>
        <div class="spot-title">${escHtml(lab.title)}</div>
      </div>
    </div>
    <div class="spot-desc">${escHtml(lab.description)}</div>
    <div class="section-label">Algorithm Pipeline</div>
    <div class="pipe-strip">${pipeHtml}</div>
    <div class="section-label">Interactive Studio Capabilities</div>
    <div class="hl-list">${hlHtml}</div>
    <div class="section-label">Live Output Preview</div>
    <div class="preview-frame"><img src="${lab.preview_fig}" alt="${escHtml(lab.title)} Preview" loading="lazy" /></div>
    <div class="action-row">
      <button class="g-btn active full" data-nav="${lab.id}">Open ${escHtml(lab.badge)} Studio →</button>
      <a class="g-btn full" href="${lab.manual_url}" download="${lab.manual_file}">📘 Download Manual</a>
      <a class="g-btn full" href="${REPORT_DOCX_URL}" download="CSST106_Lab_Report.docx">📄 Compiled Report</a>
    </div>
  `;
}

function renderOverview() {
  const themeBtnLabel = state.theme === "dark" ? "☀️ Light" : "🌙 Dark";
  const filtered = LAB_CATALOG.filter((item) => {
    if (state.category !== "All Modules" && item.category !== state.category) return false;
    if (state.search) {
      const hay = `${item.badge} ${item.title} ${item.description} ${item.category} ${item.week}`.toLowerCase();
      return hay.includes(state.search.toLowerCase());
    }
    return true;
  });

  if (filtered.length > 0 && !filtered.some((x) => x.id === state.spotlightId)) {
    state.spotlightId = filtered[0].id;
  }
  const activeLab = LAB_BY_ID[state.spotlightId] || LAB_CATALOG[0];

  const catButtons = CATEGORIES.map(
    (c) => `<button class="g-btn full ${state.category === c ? "active" : ""}" data-cat="${escHtml(c)}">${escHtml(c)}</button>`
  ).join("");

  const trackRows =
    filtered.length === 0
      ? `<div style="font-size:0.86rem;color:var(--text-muted);padding:12px 4px;">No modules match that search.</div>`
      : filtered
          .map(
            (item) => `
        <div class="track-row">
          <button class="g-btn left full ${item.id === state.spotlightId ? "active" : ""}" data-spot="${item.id}">
            ${item.num} &nbsp;·&nbsp; ${escHtml(item.short_title)} <span style="opacity:0.65;margin-left:auto;font-size:0.76rem;">${escHtml(item.week)}</span>
          </button>
          <button class="g-btn" data-nav="${item.id}">Launch ↗</button>
        </div>`
          )
          .join("");

  appRoot.innerHTML = `
    <div class="glass-panel topbar">
      <div class="topbar-brand">
        <div class="topbar-icon">${getSvgIcon("aperture", "#0A84FF", 24)}</div>
        <div>
          <div class="topbar-title">CSST106 Vision Studio</div>
          <div class="topbar-sub">Benedict Hornilla • BSCS • 1st Sem, AY 2026–2027</div>
        </div>
      </div>
      <div class="topbar-actions">
        <button class="g-btn" data-action="toggle-theme">${themeBtnLabel}</button>
        <a class="g-btn" href="${REPORT_DOCX_URL}" download="CSST106_Lab_Report.docx">📄 Full Report</a>
        <a class="g-btn" href="${GITHUB_REPO_URL}" target="_blank" rel="noopener">↗ GitHub</a>
      </div>
    </div>

    <div class="hero-headline">
      <h1>Explore Perception, <span>Pixel to Neural Net.</span></h1>
      <p>Select any laboratory module from the interactive tracklist below to preview its live visual pipeline on the Spotlight Stage, or launch directly into its client-side studio.</p>
    </div>

    <div class="split-stage">
      <div class="glass-panel">
        <div class="section-label">Curriculum Navigator</div>
        <div class="cat-grid">${catButtons}</div>
        <input type="search" id="studio-search" class="search-input" placeholder="🔍 Search by algorithm, topic, or week…" value="${escHtml(state.search)}" />
        <div class="section-label">Select Module (${filtered.length} Available)</div>
        <div class="track-list">${trackRows}</div>
      </div>
      <div class="glass-panel" id="spotlight-stage">
        ${renderSpotlightHtml(activeLab)}
      </div>
    </div>
  `;

  // Wire search input cleanly preserving cursor focus
  const searchEl = document.getElementById("studio-search");
  if (searchEl) {
    searchEl.addEventListener("input", (ev) => {
      state.search = ev.target.value;
      const pos = ev.target.selectionStart;
      renderOverview();
      const refreshed = document.getElementById("studio-search");
      if (refreshed) {
        refreshed.focus();
        refreshed.setSelectionRange(pos, pos);
      }
    });
  }
}

async function renderApp() {
  runCleanups();
  applyTheme();
  window.scrollTo({ top: 0, behavior: "instant" });

  const mounter = LAB_MOUNTERS[state.view];
  if (!mounter) {
    renderOverview();
  } else {
    appRoot.innerHTML = `<div class="boot-loader"><div class="spinner"></div><div>Loading ${escHtml(LAB_BY_ID[state.view].badge)}…</div></div>`;
    try {
      await mounter(appRoot, appCtx);
    } catch (err) {
      appRoot.innerHTML = `<div class="glass-panel"><h3>Module Load Error</h3><p>${escHtml(err.message)}</p><button class="g-btn active" data-nav="overview">← Back to Studio Home</button></div>`;
    }
  }
}

// Delegated event listener for navigation, theme switching, category pills, and spotlight selection
appRoot.addEventListener("click", (ev) => {
  const navBtn = ev.target.closest("[data-nav]");
  if (navBtn) {
    appCtx.navigate(navBtn.dataset.nav);
    return;
  }
  const spotBtn = ev.target.closest("[data-spot]");
  if (spotBtn) {
    state.spotlightId = spotBtn.dataset.spot;
    renderOverview();
    return;
  }
  const catBtn = ev.target.closest("[data-cat]");
  if (catBtn) {
    state.category = catBtn.dataset.cat;
    renderOverview();
    return;
  }
  const actBtn = ev.target.closest("[data-action='toggle-theme']");
  if (actBtn) {
    state.theme = state.theme === "dark" ? "light" : "dark";
    applyTheme();
    if (state.view === "overview") {
      renderOverview();
    } else {
      actBtn.textContent = state.theme === "dark" ? "☀️ Light" : "🌙 Dark";
    }
  }
});

// Sync with browser hash (deep-linking e.g. #lab_06)
function syncFromHash() {
  const h = window.location.hash.replace("#", "").trim();
  state.view = LAB_MOUNTERS[h] ? h : "overview";
  renderApp();
}

window.addEventListener("hashchange", syncFromHash);
syncFromHash();
