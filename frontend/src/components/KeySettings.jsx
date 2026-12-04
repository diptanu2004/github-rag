import { useState } from "react";
import { checkLlmKey, errorMessage } from "../api/api";
import { clearLlmSettings, saveLlmSettings } from "../api/session";

// Visitor's own LLM key (BYOK). The key is checked with one tiny request, then
// kept in this browser only; the server uses it per request and never stores it.
export default function KeySettings({ providers = {}, current, required, onClose, onSaved }) {
  const names = Object.keys(providers);
  const [provider, setProvider] = useState(current?.provider || names[0] || "gemini");
  const models = providers[provider]?.models || [];
  const [model, setModel] = useState(current?.model || models[0] || "");
  const [apiKey, setApiKey] = useState(current?.apiKey || "");
  const [remember, setRemember] = useState(current?.remember ?? false);
  const [showKey, setShowKey] = useState(false);
  const [status, setStatus] = useState(null); // {kind: "checking"|"ok"|"error", text}

  const pickProvider = (p) => {
    setProvider(p);
    setModel(providers[p]?.models?.[0] || "");
    setStatus(null);
  };

  const save = async (e) => {
    e.preventDefault();
    const settings = { provider, apiKey: apiKey.trim(), model, remember };
    if (!settings.apiKey) {
      setStatus({ kind: "error", text: "Paste your API key first." });
      return;
    }
    setStatus({ kind: "checking", text: "Checking the key…" });
    try {
      await checkLlmKey(settings);
    } catch (err) {
      const code = err?.response?.status;
      // A rejected key, a bad model or a malformed key won't work: don't save.
      // A quota or provider hiccup says nothing about the key, so save anyway.
      if (!code || code === 400 || code === 401 || code === 403) {
        setStatus({ kind: "error", text: errorMessage(err, "The key check failed.") });
        return;
      }
      saveLlmSettings(settings);
      onSaved(settings);
      setStatus({ kind: "ok", text: `Saved, but the check didn't complete: ${errorMessage(err)}` });
      return;
    }
    saveLlmSettings(settings);
    onSaved(settings);
    onClose();
  };

  const remove = () => {
    clearLlmSettings();
    setApiKey("");
    setStatus(null);
    onSaved(null);
  };

  const info = providers[provider];

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-4"
      role="dialog"
      aria-modal="true"
      aria-labelledby="key-settings-title"
      onMouseDown={(e) => e.target === e.currentTarget && onClose()}
      onKeyDown={(e) => e.key === "Escape" && onClose()}
    >
      <form onSubmit={save} className="w-full max-w-md space-y-4 rounded-lg bg-white p-5 shadow-xl">
        <div>
          <h2 id="key-settings-title" className="text-lg font-semibold">Your LLM API key</h2>
          <p className="mt-1 text-sm text-gray-600">
            {required
              ? "This server answers with your own key. Both providers offer free keys."
              : "Optional here: without a key the server's own configuration is used."}
          </p>
        </div>

        <div className="grid grid-cols-2 gap-2">
          {names.map((p) => (
            <button
              type="button"
              key={p}
              onClick={() => pickProvider(p)}
              className={`rounded border px-3 py-2 text-sm ${
                p === provider ? "border-blue-600 bg-blue-50 font-semibold text-blue-700" : "border-gray-300"
              }`}
            >
              {providers[p].label}
            </button>
          ))}
        </div>

        <label className="block text-sm">
          <span className="flex items-center justify-between">
            <span className="font-medium">API key</span>
            {info?.key_url && (
              <a href={info.key_url} target="_blank" rel="noopener noreferrer" className="text-blue-600 underline">
                Get a free {info.label} key
              </a>
            )}
          </span>
          <div className="mt-1 flex gap-2">
            <input
              type={showKey ? "text" : "password"}
              value={apiKey}
              onChange={(e) => { setApiKey(e.target.value); setStatus(null); }}
              autoComplete="off"
              spellCheck={false}
              placeholder={provider === "groq" ? "gsk_…" : "AIza…"}
              className="flex-1 rounded border p-2 font-mono text-sm"
            />
            <button type="button" onClick={() => setShowKey((v) => !v)} className="rounded border px-2 text-sm">
              {showKey ? "Hide" : "Show"}
            </button>
          </div>
        </label>

        <label className="block text-sm">
          <span className="font-medium">Model</span>
          <select value={model} onChange={(e) => setModel(e.target.value)} className="mt-1 w-full rounded border p-2">
            {models.map((m) => <option key={m} value={m}>{m}</option>)}
          </select>
        </label>

        <label className="flex items-start gap-2 text-sm">
          <input type="checkbox" checked={remember} onChange={(e) => setRemember(e.target.checked)} className="mt-1" />
          <span>
            Remember on this device
            <span className="block text-xs text-gray-500">
              Otherwise the key is forgotten when you close this tab.
            </span>
          </span>
        </label>

        <p className="rounded bg-gray-50 p-2 text-xs text-gray-600">
          The key stays in this browser. It is sent with each question to this server, which uses it only to
          call {info?.label || "the provider"} for that request and never stores or logs it.
        </p>

        {status && (
          <p className={`text-sm ${status.kind === "error" ? "text-red-600" : status.kind === "ok" ? "text-green-700" : "text-gray-600"}`}>
            {status.text}
          </p>
        )}

        <div className="flex items-center justify-between gap-2">
          {current ? (
            <button type="button" onClick={remove} className="text-sm text-red-600 hover:underline">
              Remove key
            </button>
          ) : <span />}
          <div className="flex gap-2">
            <button type="button" onClick={onClose} className="rounded border px-4 py-2 text-sm">
              {required && !current ? "Later" : "Close"}
            </button>
            <button
              type="submit"
              disabled={status?.kind === "checking"}
              className="rounded bg-blue-600 px-4 py-2 text-sm text-white hover:bg-blue-700 disabled:opacity-50"
            >
              Check & save
            </button>
          </div>
        </div>
      </form>
    </div>
  );
}
