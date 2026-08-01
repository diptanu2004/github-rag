import { useState, useEffect, useRef } from "react";
import axios from "axios";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { Prism as SyntaxHighlighter } from "react-syntax-highlighter";
import { oneDark } from "react-syntax-highlighter/dist/esm/styles/prism";

export default function ChatWindow({ activeChat, updateChat }) {
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [availableRepos, setAvailableRepos] = useState([]);
  const bottomRef = useRef(null);

  // 🔽 auto scroll
  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [activeChat]);

  // 🔽 fetch repos (you should have /repos endpoint)
  useEffect(() => {
    axios.get("http://localhost:8000/repos/")
      .then(res => {
        console.log("Repos:", res.data.repos);
        setAvailableRepos(res.data.repos);
  })
      .catch(err => console.error("Failed to load repos", err));
  }, []);

  const addRepo = (repo_id) => {
    if (!activeChat.repo_ids.includes(repo_id)) {
      const updated = {
        ...activeChat,
        repo_ids: [...activeChat.repo_ids, repo_id],
      };
      updateChat(updated);
    }
  };

  const removeRepo = (repo_id) => {
    const updated = {
      ...activeChat,
      repo_ids: activeChat.repo_ids.filter(r => r !== repo_id),
    };
    updateChat(updated);
  };

  const sendMessage = async () => {
    if (!input.trim() || !activeChat || loading) return;

    // 🚫 block if no repo selected
    if (!activeChat.repo_ids || activeChat.repo_ids.length === 0) {
      alert("Please select a repository first.");
      return;
    }

    const newMsg = { role: "user", content: input };

    const updatedChat = {
      ...activeChat,
      messages: [...activeChat.messages, newMsg],
    };

    updateChat(updatedChat);
    setInput("");
    setLoading(true);

    try {
      const res = await axios.post("http://localhost:8000/chat/", {
        query: input,
        chat_id: activeChat.id,
        repo_ids: activeChat.repo_ids, // 🔥 CRITICAL
      });

      const botMsg = {
        role: "assistant",
        content: res.data.answer,
      };

      updateChat({
        ...updatedChat,
        messages: [...updatedChat.messages, botMsg],
      });

    } catch (err) {
      console.error(err);

      updateChat({
        ...updatedChat,
        messages: [
          ...updatedChat.messages,
          { role: "assistant", content: "⚠️ Error fetching response" },
        ],
      });
    }

    setLoading(false);
  };

  const handleKeyDown = (e) => {
    if (e.key === "Enter") sendMessage();
  };

  if (!activeChat) {
    return (
      <div className="flex flex-1 items-center justify-center text-gray-400">
        Select or start a new chat
      </div>
    );
  }

  return (
    <div className="flex flex-col h-full flex-1 bg-gray-100">

      {/* 🔥 REPO BAR */}
      <div className="flex flex-wrap items-center gap-2 p-3 border-b bg-gray-800 text-white">

        {/* selected repos */}
        {activeChat.repo_ids.map((repo) => (
          <div
            key={repo}
            className="bg-blue-600 px-2 py-1 rounded text-sm flex items-center gap-2"
          >
            {repo}
            <button
              onClick={() => removeRepo(repo)}
              className="text-red-300 hover:text-red-500"
            >
              ✕
            </button>
          </div>
        ))}

        {/* add repo dropdown */}
        <select
          onChange={(e) => addRepo(e.target.value)}
          className="bg-white text-black px-3 py-1 rounded border"
          defaultValue=""
        >
          <option value="" disabled>Add repo</option>

          {availableRepos.map((r) => (
            <option key={r.repo_id} value={r.repo_id}>
              {r.repo_url.split("/").pop()}
            </option>
          ))}
        </select>

      </div>

      {/* 🚨 empty repo warning */}
      {activeChat.repo_ids.length === 0 && (
        <div className="p-3 bg-yellow-200 text-black text-sm text-center">
          ⚠️ Select at least one repository to start chatting
        </div>
      )}

      {/* Messages */}
      <div className="flex-1 overflow-y-auto p-4 space-y-2">
        {activeChat.messages.map((msg, i) => (
          <div
            key={i}
            className={`p-3 rounded max-w-xl ${
              msg.role === "user"
                ? "bg-blue-500 text-white ml-auto"
                : "bg-white text-black"
            }`}
          >
            <div className="prose prose-sm max-w-none">
              <ReactMarkdown
                remarkPlugins={[remarkGfm]}
                components={{
                  code({ inline, className, children, ...props }) {
                    const match = /language-(\w+)/.exec(className || "");
                    return !inline ? (
                      <SyntaxHighlighter
                        style={oneDark}
                        language={match ? match[1] : "python"}
                        PreTag="div"
                        className="rounded-lg text-sm"
                        {...props}
                      >
                        {String(children).replace(/\n$/, "")}
                      </SyntaxHighlighter>
                    ) : (
                      <code className="bg-gray-200 px-1 rounded text-sm">
                        {children}
                      </code>
                    );
                  },
                }}
              >
                {msg.content}
              </ReactMarkdown>
            </div>
          </div>
        ))}

        {loading && (
          <div className="text-gray-500 text-sm">Thinking...</div>
        )}

        <div ref={bottomRef} />
      </div>

      {/* Input */}
      <div className="p-4 flex gap-2 border-t bg-white">
        <input
          className="flex-1 border p-2 rounded"
          placeholder="Type your message..."
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={handleKeyDown}
        />

        <button
          onClick={sendMessage}
          className="bg-green-600 text-white px-4 rounded hover:bg-green-700"
        >
          Send
        </button>
      </div>
    </div>
  );
}