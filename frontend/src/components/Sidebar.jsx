import { v4 as uuidv4 } from "uuid";
import {
  indexRepo as indexRepoApi,
  deleteRepo as deleteRepoApi,
  deleteChat as deleteChatApi,
  listRepos,
} from "../api/api";
import { chatTitle, repoName } from "../utils/repos";

export default function Sidebar({ chats, setChats, setActiveChat, repos = [], setRepos }) {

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
    const repo_url = prompt("Enter repo URL:");
    const subdir = prompt("Enter subdirectory (optional):");

    if (!repo_url) return;

    try {
        await indexRepoApi(repo_url, subdir || "");
        await refreshRepos();

        alert("Repo indexed successfully!");
    } catch (e) {
        console.error(e);
        alert("Indexing failed");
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
        alert("Delete failed");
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
    <div className="w-72 h-full bg-gray-900 text-white p-4">

      <div className="space-y-2 mb-4">
        <button onClick={newChat} className="w-full bg-green-600 p-2 rounded">
          + New Chat
        </button>

        <button onClick={indexRepo} className="w-full bg-blue-600 p-2 rounded">
          + Index Repo
        </button>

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
      </div>

      <div className="space-y-2">
        {chats.map(chat => (
          <div
            key={chat.id}
            className="flex items-center justify-between p-2 hover:bg-gray-700 cursor-pointer rounded"
          >
            {/* Chat click */}
            <div
              onClick={() => setActiveChat(chat)}
              className="flex-1 truncate"
            >
              {chatTitle(chat, repos)}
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
        ))}
      </div>

    </div>
  );
}