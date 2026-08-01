import { v4 as uuidv4 } from "uuid";
import axios from "axios";

export default function Sidebar({ chats, setChats, setActiveChat }) {

  const newChat = () => {
    const id = uuidv4();

    const chat = {
      id,
      messages: [],
      repo_ids: []
    };

    setChats(prev => [chat, ...prev]);
    setActiveChat(chat);
  };

  const indexRepo = async () => {
    const repo_url = prompt("Enter repo URL:");
    const subdir = prompt("Enter subdirectory (optional):");

    if (!repo_url) return;

    try {
        await axios.post("http://localhost:8000/repos/add", {
        repo_url,
        subdirectory: subdir || ""
        });

        alert("Repo indexed successfully!");
    } catch (e) {
        console.error(e);
        alert("Indexing failed");
    }
    };
  const deleteRepo = async () => {
    const repo_id = prompt("Enter repo ID to delete:");

    if (!repo_id) return;

    try {
        await axios.delete(`http://localhost:8000/delete/${repo_id}`);
        alert("Repo deleted!");
    } catch (e) {
        console.error(e);
        alert("Delete failed");
    }
  };
  const deleteChat = async (chat_id) => {
    try {
      await fetch(`http://localhost:8000/chats/${chat_id}`, {
        method: "DELETE"
      });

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

        <button onClick={deleteRepo} className="w-full bg-red-600 p-2 rounded">
          🗑 Delete Repo
        </button>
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
              Chat {chat.id}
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