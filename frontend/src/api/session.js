// What this browser keeps for itself: an anonymous id that scopes its chats on
// the server, and the visitor's own LLM key (BYOK).
//
// The key goes in sessionStorage (gone when the tab closes) unless the visitor
// ticks "remember on this device", which uses localStorage instead. Storage can
// be unavailable (private windows, blocked site data), so every access is
// guarded and falls back to memory for this page load.

const CLIENT_KEY = "rie.clientId";
const LLM_KEY = "rie.llm";

const memory = {};

function read(storage, key) {
  try {
    return storage.getItem(key);
  } catch {
    return memory[key] ?? null;
  }
}

function write(storage, key, value) {
  try {
    if (value === null) storage.removeItem(key);
    else storage.setItem(key, value);
  } catch {
    if (value === null) delete memory[key];
    else memory[key] = value;
  }
}

function randomId() {
  if (globalThis.crypto?.randomUUID) return crypto.randomUUID();
  // Fallback for insecure origins, where randomUUID is missing.
  const bytes = new Uint8Array(16);
  crypto.getRandomValues(bytes);
  bytes[6] = (bytes[6] & 0x0f) | 0x40;
  bytes[8] = (bytes[8] & 0x3f) | 0x80;
  const hex = [...bytes].map((b) => b.toString(16).padStart(2, "0")).join("");
  return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`;
}

export function clientId() {
  let id = read(localStorage, CLIENT_KEY);
  if (!id) {
    id = randomId();
    write(localStorage, CLIENT_KEY, id);
  }
  return id;
}

// -> { provider, apiKey, model, remember } or null
export function loadLlmSettings() {
  for (const [storage, remember] of [[sessionStorage, false], [localStorage, true]]) {
    const raw = read(storage, LLM_KEY);
    if (!raw) continue;
    try {
      const s = JSON.parse(raw);
      if (s?.provider && s?.apiKey) return { ...s, remember };
    } catch {
      // ignore a corrupt entry
    }
  }
  return null;
}

export function saveLlmSettings({ provider, apiKey, model, remember }) {
  const value = JSON.stringify({ provider, apiKey, model });
  // Keep exactly one copy, in the storage the visitor chose.
  write(remember ? localStorage : sessionStorage, LLM_KEY, value);
  write(remember ? sessionStorage : localStorage, LLM_KEY, null);
}

export function clearLlmSettings() {
  write(sessionStorage, LLM_KEY, null);
  write(localStorage, LLM_KEY, null);
}
