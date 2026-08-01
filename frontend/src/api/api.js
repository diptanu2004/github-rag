import axios from "axios";

const API = axios.create({
  baseURL: "http://localhost:8000"
});

export const sendQuery = (query, chat_id) =>
  API.post("/chat", { query, chat_id });

export const indexRepo = (repo_url, subdir) =>
  API.post("/repo/add", { repo_url, subdir });

export const deleteRepo = (repo_id) =>
  API.delete(`/repo/${repo_id}`);