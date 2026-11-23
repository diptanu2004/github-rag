import axios from "axios";

// Single source of truth for where the backend lives. Override with
// VITE_API_BASE in frontend/.env.local when port 8000 is taken.
export const API_BASE = import.meta.env.VITE_API_BASE || "http://localhost:8000";

const API = axios.create({ baseURL: API_BASE });

export default API;

// Paths below mirror the routers mounted in backend/app/main.py.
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