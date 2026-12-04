import axios from "axios";
import { clientId, loadLlmSettings } from "./session";

// Single source of truth for where the backend lives. Override with
// VITE_API_BASE in frontend/.env.local when port 8000 is taken.
export const API_BASE = import.meta.env.VITE_API_BASE || "http://localhost:8000";

const API = axios.create({ baseURL: API_BASE });

// Every request says which browser it comes from (chats are scoped to it) and,
// when the visitor has added one, carries their LLM key for that request only.
API.interceptors.request.use((config) => {
  config.headers["X-Client-Id"] = clientId();
  const llm = config.useStoredKey === false ? null : loadLlmSettings();
  if (llm) {
    config.headers["X-LLM-Provider"] = llm.provider;
    config.headers["X-LLM-Key"] = llm.apiKey;
    if (llm.model) config.headers["X-LLM-Model"] = llm.model;
  }
  return config;
});

export default API;

// The server's explanation of a failed request, for showing to the visitor.
export function errorMessage(err, fallback = "Something went wrong.") {
  const data = err?.response?.data;
  if (typeof data?.error === "string") return data.error;
  if (typeof data?.detail === "string") return data.detail;
  if (Array.isArray(data?.detail)) return "The request was invalid.";
  if (err?.code === "ERR_NETWORK") return `Can't reach the server at ${API_BASE}.`;
  return fallback;
}

// Paths below mirror the routers mounted in backend/app/main.py.
export const getConfig = () => API.get("/config");

// Checks a key without saving it: the headers are set here, not from storage.
export const checkLlmKey = ({ provider, apiKey, model }) =>
  API.post("/llm/check", null, {
    useStoredKey: false,
    headers: { "X-LLM-Provider": provider, "X-LLM-Key": apiKey, "X-LLM-Model": model },
  });

export const listRepos = () => API.get("/repos/");

export const sendQuery = (query, chat_id, repo_ids = []) =>
  API.post("/chat/", { query, chat_id, repo_ids });

export const indexRepo = (repo_url, subdir = "") =>
  API.post("/repos/add", { repo_url, subdir });

export const deleteRepo = (repo_id) =>
  API.delete(`/delete/${repo_id}`);

export const listChats = () => API.get("/chats/");

export const saveChat = (chat_id, messages, repo_ids = [], title = "") =>
  API.post("/chats/", { chat_id, messages, repo_ids, title });

export const deleteChat = (chat_id) =>
  API.delete(`/chats/${chat_id}`);
