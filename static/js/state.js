// js/state.js — Reactive Pub/Sub State Store
const STORAGE_KEY = 'nusalstm_state_v2';

function loadSaved() {
  try {
    return JSON.parse(localStorage.getItem(STORAGE_KEY) || '{}');
  } catch {
    return {};
  }
}

const saved = loadSaved();

const state = {
  theme: saved.theme || 'hybrid',
  direction: 'en-id',
  engine: 'pretrained',
  backendOnline: false,
  loading: false,
  lastResult: null,
  history: Array.isArray(saved.history) ? saved.history.slice(0, 6) : [],
};

const listeners = new Set();

export function getState() {
  return state;
}

export function subscribe(fn) {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

export function setState(patch) {
  Object.assign(state, patch);
  try {
    localStorage.setItem(
      STORAGE_KEY,
      JSON.stringify({ theme: state.theme, history: state.history })
    );
  } catch {
    // Abaikan jika penyimpanan lokal dibatasi peramban
  }
  listeners.forEach((fn) => fn(state));
}
