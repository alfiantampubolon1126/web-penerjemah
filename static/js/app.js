// js/app.js — Entry point arsitektur modular JS NusaLSTM
import { ENGINES, PRESETS } from './config.js';
import { getState, setState, subscribe } from './state.js';
import { checkBackendHealth, translateText } from './api.js';
import { renderPipeline } from './components/pipeline.js';
import { renderHeatmap } from './components/heatmap.js';

const el = {
  root: document.documentElement,
  statusDot: document.getElementById('statusDot'),
  statusText: document.getElementById('statusText'),
  engineMeta: document.getElementById('engineMeta'),
  srcLangName: document.getElementById('srcLangName'),
  tgtLangName: document.getElementById('tgtLangName'),
  srcCode: document.getElementById('srcCode'),
  tgtCode: document.getElementById('tgtCode'),
  input: document.getElementById('inputText'),
  output: document.getElementById('outputText'),
  charCount: document.getElementById('charCount'),
  outInfo: document.getElementById('outInfo'),
  latencyBadge: document.getElementById('latencyBadge'),
  pipelineList: document.getElementById('pipelineList'),
  tokenChips: document.getElementById('tokenChips'),
  heatmapBox: document.getElementById('heatmapBox'),
  heatmapTooltip: document.getElementById('heatmapTooltip'),
  historyList: document.getElementById('historyList'),
  presetsBox: document.getElementById('presetsBox'),
  mTokens: document.getElementById('mTokens'),
  mDir: document.getElementById('mDir'),
  toast: document.getElementById('toast'),
};

function showToast(message) {
  el.toast.textContent = message;
  el.toast.classList.add('show');
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => el.toast.classList.remove('show'), 2100);
}

function escapeHtml(str) {
  return String(str).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

function syncUI(state) {
  el.root.dataset.theme = state.theme;
  document.querySelectorAll('.theme-btn').forEach((b) => b.classList.toggle('active', b.dataset.setTheme === state.theme));
  document.querySelectorAll('.engine-btn').forEach((b) => b.classList.toggle('active', b.dataset.engine === state.engine));

  if (el.engineMeta) {
  el.engineMeta.textContent = ENGINES[state.engine].meta(state.direction);
}

  const isEnId = state.direction === 'en-id';
  el.srcLangName.textContent = isEnId ? 'Bahasa Inggris' : 'Bahasa Indonesia';
  el.tgtLangName.textContent = isEnId ? 'Bahasa Indonesia' : 'Bahasa Inggris';
  el.srcCode.textContent = isEnId ? 'EN' : 'ID';
  el.tgtCode.textContent = isEnId ? 'ID' : 'EN';
  el.mDir.textContent = isEnId ? '<2id>' : '<2en>';

  el.statusDot.classList.toggle('online', state.backendOnline);
  el.statusText.textContent = state.backendOnline ? 'Terhubung ke Backend Flask' : 'Mode Pratinjau UI';

  el.output.classList.toggle('loading', state.loading);

  if (!state.history.length) {
    el.historyList.innerHTML = '<span style="font-size:12.5px; color:var(--text-muted);">Belum ada riwayat terjemahan.</span>';
  } else {
    el.historyList.innerHTML = state.history
      .map(
        (h, i) => `
        <div class="history-item" data-idx="${i}">
          <div>
            <strong>${escapeHtml(h.src)}</strong>
            <div style="color:var(--text-muted); font-size:11.8px;">${escapeHtml(h.tgt)}</div>
          </div>
          <span class="badge">${h.dir.toUpperCase()}</span>
        </div>`
      )
      .join('');
    el.historyList.querySelectorAll('.history-item').forEach((node) => {
      node.addEventListener('click', () => {
        const item = getState().history[Number(node.dataset.idx)];
        el.input.value = item.src;
        el.output.textContent = item.tgt;
        el.output.classList.remove('empty');
        updateCounters();
      });
    });
  }
}

function updateCounters() {
  const txt = el.input.value.trim();
  const words = txt ? txt.split(/\s+/).length : 0;
  el.charCount.textContent = `${words} kata • ${txt.length} karakter`;
}

async function handleTranslate() {
  const text = el.input.value.trim();
  if (!text) {
    showToast('Masukkan kalimat terlebih dahulu.');
    return;
  }
  const st = getState();
  setState({ loading: true });
  el.output.textContent = 'Memproses terjemahan…';
  el.output.classList.remove('empty');

  const result = await translateText({
    text,
    direction: st.direction,
    engine: st.engine,
    backendOnline: st.backendOnline,
  });

  el.output.textContent = result.translation;
  el.latencyBadge.textContent = `${result.latency_ms} ms`;
  el.outInfo.textContent = `Selesai (${ENGINES[st.engine].label})`;
  el.mTokens.textContent = result.attention ? result.attention.source_tokens.length : text.split(/\s+/).length;

  renderPipeline(el.pipelineList, result.stages || [], true);
  renderHeatmap(el.heatmapBox, el.tokenChips, el.heatmapTooltip, result.attention);

  const nextHistory = [{ src: text, tgt: result.translation, dir: st.direction }, ...st.history].slice(0, 6);
  setState({ loading: false, lastResult: result, history: nextHistory });
}

function speakOutput() {
  const text = el.output.textContent;
  if (!text || el.output.classList.contains('empty')) return;
  if (!('speechSynthesis' in window)) {
    showToast('Fitur suara tidak didukung peramban ini.');
    return;
  }
  window.speechSynthesis.cancel();
  const utter = new SpeechSynthesisUtterance(text);
  utter.lang = getState().direction === 'en-id' ? 'id-ID' : 'en-US';
  window.speechSynthesis.speak(utter);
  showToast('Memutar audio terjemahan…');
}

function init() {
  // Render preset chips
  el.presetsBox.innerHTML = PRESETS.map(
    (p) => `<button type="button" class="preset-chip" data-text="${escapeHtml(p.text)}">${escapeHtml(p.label)}</button>`
  ).join('');

  el.presetsBox.querySelectorAll('.preset-chip').forEach((chip) => {
    chip.addEventListener('click', () => {
      el.input.value = chip.dataset.text;
      updateCounters();
      handleTranslate();
    });
  });

  // Wire listeners
  document.querySelectorAll('.theme-btn').forEach((btn) =>
    btn.addEventListener('click', () => setState({ theme: btn.dataset.setTheme }))
  );
  document.querySelectorAll('.engine-btn').forEach((btn) =>
    btn.addEventListener('click', () => setState({ engine: btn.dataset.engine }))
  );

  document.getElementById('swapBtn').addEventListener('click', () => {
    const nextDir = getState().direction === 'en-id' ? 'id-en' : 'en-id';
    if (!el.output.classList.contains('empty')) {
      el.input.value = el.output.textContent;
    }
    setState({ direction: nextDir });
    updateCounters();
    showToast(nextDir === 'en-id' ? 'Arah: Inggris → Indonesia' : 'Arah: Indonesia → Inggris');
  });

  document.getElementById('clearBtn').addEventListener('click', () => {
    el.input.value = '';
    el.output.textContent = 'Hasil terjemahan akan muncul di sini…';
    el.output.classList.add('empty');
    updateCounters();
  });

  document.getElementById('copyBtn').addEventListener('click', () => {
    if (!el.output.classList.contains('empty')) {
      navigator.clipboard?.writeText(el.output.textContent);
      showToast('Hasil terjemahan disalin!');
    }
  });

  document.getElementById('speakBtn').addEventListener('click', speakOutput);
  document.getElementById('translateBtn').addEventListener('click', handleTranslate);
  el.input.addEventListener('input', updateCounters);
  el.input.addEventListener('keydown', (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') handleTranslate();
  });

  subscribe(syncUI);
  syncUI(getState());
  updateCounters();

  checkBackendHealth().then((online) => setState({ backendOnline: online }));
}

init();
