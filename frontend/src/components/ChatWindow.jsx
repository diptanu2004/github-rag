import { useState, useEffect, useRef } from "react";
import { errorMessage, sendQuery } from "../api/api";
import Markdown from "./Markdown";
import { chatTitle, findRepo, repoName } from "../utils/repos";

export default function ChatWindow({
  activeChat, updateChat, repos = [], reposLoaded = false, needsKey = false, openSettings = () => {},
}) {
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const bottomRef = useRef(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [activeChat, loading]);

  if (!activeChat) {
    return (
      <div className="flex flex-1 items-center justify-center text-gray-400">
        Select or start a new chat
      </div>
    );
  }

  const repoIds = activeChat.repo_ids || [];
  // Until the registry has loaded, treat every id as live so chips don't flash
  // "removed" on start-up.
  const isLive = (id) => !reposLoaded || Boolean(findRepo(repos, id));
  const liveRepoIds = repoIds.filter(isLive);
  const addable = repos.filter((r) => !repoIds.includes(r.repo_id));

  const addRepo = (repo_id) => {
    if (!repo_id || repoIds.includes(repo_id)) return;
    updateChat({ ...activeChat, repo_ids: [...repoIds, repo_id] });
  };

  const removeRepo = (repo_id) => {
    updateChat({ ...activeChat, repo_ids: repoIds.filter((r) => r !== repo_id) });
  };

  const sendMessage = async () => {
    const question = input.trim();
    if (!question || loading) return;

    if (liveRepoIds.length === 0) {
      alert("Please select a repository first.");
      return;
    }
    if (needsKey) {
      openSettings();
      return;
    }

    const messages = [...activeChat.messages, { role: "user", content: question }];
    // Saves a title the first time, including for older chats that never had one.
    const updatedChat = { ...activeChat, messages, title: chatTitle({ ...activeChat, messages }) };

    setInput("");
    setLoading(true);

    try {
      // Saved first so the server knows this chat is this browser's.
      await updateChat(updatedChat);
      const res = await sendQuery(question, activeChat.id, liveRepoIds);
      updateChat({
        ...updatedChat,
        messages: [...updatedChat.messages, { role: "assistant", content: res.data.answer }],
      });
    } catch (err) {
      console.error(err);
      // A missing or rejected key: show why, and open the key settings.
      if (err?.response?.status === 401) openSettings();
      updateChat({
        ...updatedChat,
        messages: [
          ...updatedChat.messages,
          { role: "assistant", content: `⚠️ ${errorMessage(err, "Error fetching response.")}` },
        ],
      });
    }

    setLoading(false);
  };

  const handleKeyDown = (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      sendMessage();
    }
  };

  return (
    <div className="flex h-full min-w-0 flex-1 flex-col bg-gray-100">

      <div className="truncate border-b bg-white px-4 py-3 font-semibold">
        {chatTitle(activeChat)}
      </div>

      <div className="flex flex-wrap items-center gap-2 border-b bg-gray-800 p-3 text-white">
        {repoIds.map((id) => {
          const repo = findRepo(repos, id);
          const live = isLive(id);
          return (
            <div
              key={id}
              title={live ? repo?.repo_url : "This repo was deleted from the index, so it is left out of questions"}
              className={`flex items-center gap-2 rounded px-2 py-1 text-sm ${
                live ? "bg-blue-600" : "bg-gray-600 text-gray-300 line-through"
              }`}
            >
              {repo ? repoName(repo) : live ? "…" : "removed repo"}
              <button
                onClick={() => removeRepo(id)}
                className="text-red-300 no-underline hover:text-red-500"
                aria-label="Remove repo from chat"
              >
                ✕
              </button>
            </div>
          );
        })}

        <select
          value=""
          onChange={(e) => addRepo(e.target.value)}
          className="rounded border bg-white px-3 py-1 text-black"
          disabled={addable.length === 0}
        >
          <option value="" disabled>
            {addable.length ? "Add repo" : "No more repos"}
          </option>
          {addable.map((r) => (
            <option key={r.repo_id} value={r.repo_id}>
              {repoName(r)}
            </option>
          ))}
        </select>
      </div>

      {liveRepoIds.length === 0 && (
        <div className="bg-yellow-200 p-3 text-center text-sm text-black">
          ⚠️ Select at least one repository to start chatting
        </div>
      )}

      {needsKey && (
        <div className="bg-blue-50 p-3 text-center text-sm text-blue-900">
          This server answers with your own LLM key.{" "}
          <button onClick={openSettings} className="font-semibold underline">Add a free Gemini or Groq key</button>
        </div>
      )}

      <div className="flex-1 space-y-3 overflow-y-auto p-4">
        {activeChat.messages.map((msg, i) =>
          msg.role === "user" ? (
            <div
              key={i}
              className="ml-auto w-fit max-w-xl whitespace-pre-wrap break-words rounded-lg bg-blue-500 px-3 py-2 text-white"
            >
              {msg.content}
            </div>
          ) : (
            <div key={i} className="max-w-3xl rounded-lg bg-white px-4 py-3 shadow-sm">
              <Markdown>{msg.content}</Markdown>
            </div>
          )
        )}

        {loading && <div className="text-sm text-gray-500">Thinking...</div>}

        <div ref={bottomRef} />
      </div>

      <div className="flex gap-2 border-t bg-white p-4">
        <textarea
          rows={1}
          className="max-h-40 flex-1 resize-none rounded border p-2"
          placeholder="Ask about the selected repos… (Shift+Enter for a new line)"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={handleKeyDown}
        />
        <button
          onClick={sendMessage}
          disabled={loading || !input.trim()}
          className="rounded bg-green-600 px-4 text-white hover:bg-green-700 disabled:opacity-50"
        >
          Send
        </button>
      </div>
    </div>
  );
}
