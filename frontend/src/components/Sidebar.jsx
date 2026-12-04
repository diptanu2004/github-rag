import { useState } from "react";
import { v4 as uuidv4 } from "uuid";
import {
  indexRepo as indexRepoApi,
  deleteRepo as deleteRepoApi,
  deleteChat as deleteChatApi,
  errorMessage,
  listRepos,
} from "../api/api";
import { chatTitle, repoName } from "../utils/repos";

export default function Sidebar({
  chats, setChats, activeChat, setActiveChat, repos = [], setRepos,
  config = null, llm = null, needsKey = false, openSettings = () => {},
}) {
  const [indexing, setIndexing] = useState(false);
  // Until the server config loads, behave like a local server.
  const canIndex = config?.allow_indexing ?? true;
  const canDelete = config?.allow_repo_delete ?? true;
  const providerLabel = llm ? config?.providers?.[llm.provider]?.label || llm.provider : null;

  const refreshRepos = () =>
    listRepos()
      .then(res => setRepos(res.data.repos || []))
      .catch(err => console.error("Failed to load repos", err));

  const newChat = () => {
    const id = uuidv4();

    const chat = {
      id,
      messages: [],
      repo_ids: [],
      title: ""
    };

    setChats(prev => [chat, ...prev]);
    setActiveChat(chat);
  };

  const indexRepo = async () => {
    const hint = config?.index_github_only ? " (a public https://github.com/owner/repo)" : "";
    const repo_url = prompt(`Repository URL${hint}:`);
    if (!repo_url) return;
    const subdir = prompt("Subfolder to index (optional, e.g. src/pkg):");

    setIndexing(true);
    try {
      const res = await indexRepoApi(repo_url.trim(), (subdir || "").trim());
      await refreshRepos();
      alert(res.data?.message === "Repo already indexed" ? "That repo is already indexed." : "Repo indexed!");
    } catch (e) {
      console.error(e);
      alert(`Indexing failed: ${errorMessage(e)}`);
    } finally {
      setIndexing(false);
    }
  };

  // 🔥 pick the repo by name; the md5 repo_id stays an implementation detail
  const deleteRepo = async (repo_id) => {
    if (!repo_id) return;

    const repo = repos.find(r => r.repo_id === repo_id);

    if (!confirm(`Delete repo "${repoName(repo)}"?`)) return;

    try {
        await deleteRepoApi(repo_id);
        await refreshRepos();
        alert("Repo deleted!");
    } catch (e) {
        console.error(e);
        alert(`Delete failed: ${errorMessage(e)}`);
    }
  };
  const deleteChat = async (chat_id) => {
    try {
      await deleteChatApi(chat_id);

      setChats(prev => prev.filter(c => c.id !== chat_id));

      // reset active chat if deleted
      setActiveChat(prev => (prev?.id === chat_id ? null : prev));

    } catch (err) {
      console.error("Delete failed:", err);
    }
  };

  return (
    <div className="flex h-full w-72 shrink-0 flex-col bg-gray-900 p-4 text-white">

      <div className="space-y-2 mb-4">
        <button onClick={newChat} className="w-full bg-green-600 p-2 rounded">
          + New Chat
        </button>

        {canIndex && (
          <button
            onClick={indexRepo}
            disabled={indexing}
            className="w-full bg-blue-600 p-2 rounded disabled:opacity-60"
          >
            {indexing ? "Indexing… (can take a few minutes)" : "+ Index Repo"}
          </button>
        )}

        {canDelete && (
          <select
            onChange={(e) => {
              deleteRepo(e.target.value);
              e.target.value = "";
            }}
            className="w-full bg-red-600 p-2 rounded"
            defaultValue=""
          >
            <option value="" disabled>🗑 Delete Repo</option>

            {repos.map((r) => (
              <option key={r.repo_id} value={r.repo_id}>
                {repoName(r)}
              </option>
            ))}
          </select>
        )}
      </div>

      <div className="min-h-0 flex-1 overflow-y-auto">
      <div className="space-y-2">
        {chats.map(chat => {
          const names = (chat.repo_ids || [])
            .map(id => repos.find(r => r.repo_id === id))
            .filter(Boolean)
            .map(repoName);
          return (
          <div
            key={chat.id}
            className={`flex items-center justify-between p-2 hover:bg-gray-700 cursor-pointer rounded ${
              chat.id === activeChat?.id ? "bg-gray-700" : ""
            }`}
          >
            {/* Chat click */}
            <div
              onClick={() => setActiveChat(chat)}
              className="min-w-0 flex-1"
              title={chatTitle(chat)}
            >
              <div className="truncate">{chatTitle(chat)}</div>
              {names.length > 0 && (
                <div className="truncate text-xs text-gray-400">{names.join(", ")}</div>
              )}
            </div>

            {/* Delete button */}
            <button
              onClick={(e) => {
                e.stopPropagation(); // 🔥 prevents triggering chat select
                deleteChat(chat.id);
              }}
              className="text-red-400 hover:text-red-600 px-2"
            >
              🗑
            </button>
          </div>
          );
        })}
      </div>
      </div>

      {config && (
        <button
          onClick={openSettings}
          className={`mt-3 w-full rounded p-2 text-left text-sm ${
            needsKey ? "bg-yellow-500 text-black" : "bg-gray-800 hover:bg-gray-700"
          }`}
        >
          {llm ? (
            <>
              🔑 {providerLabel}
              <span className="block truncate text-xs text-gray-400">{llm.model}</span>
            </>
          ) : needsKey ? "🔑 Add your API key" : "🔑 Use your own API key"}
        </button>
      )}

    </div>
  );
}