import { useState, useEffect } from "react";
import Sidebar from "../components/Sidebar";
import ChatWindow from "../components/ChatWindow";
import KeySettings from "../components/KeySettings";
import { getConfig, listChats, listRepos, saveChat } from "../api/api";
import { loadLlmSettings } from "../api/session";

export default function Home() {
  const [chats, setChats] = useState([]);
  const [activeChat, setActiveChat] = useState(null);
  const [repos, setRepos] = useState([]);
  const [reposLoaded, setReposLoaded] = useState(false);
  // Server capabilities (public mode, BYOK providers). Until it loads, assume a
  // local server: nothing required, everything allowed.
  const [config, setConfig] = useState(null);
  const [llm, setLlm] = useState(() => loadLlmSettings());
  const [settingsOpen, setSettingsOpen] = useState(false);

  useEffect(() => {
    getConfig()
      .then(res => {
        setConfig(res.data);
        // First visit to a server that needs the visitor's key: ask right away.
        if (res.data.require_user_key && !loadLlmSettings()) setSettingsOpen(true);
      })
      .catch(err => console.error("Failed to load server config:", err));
  }, []);

  // 🔥 LOAD CHATS ON START
  useEffect(() => {
    listChats()
      .then(res => res.data)
      .then(data => {
        setChats(data);
        setActiveChat(data[0] || null);
      })
      .catch(err => console.error("Failed to load chats:", err));
  }, []);

  // 🔥 Repos live here because both the sidebar (chat titles) and the chat
  // window (repo chips) need to turn repo_ids into names.
  useEffect(() => {
    listRepos()
      .then(res => {
        setRepos(res.data.repos || []);
        setReposLoaded(true);
      })
      .catch(err => console.error("Failed to load repos", err));
  }, []);

  // 🔥 Handles both new + existing chats
  const updateChat = (updatedChat) => {
    setChats((prev) => {
      const exists = prev.find((c) => c.id === updatedChat.id);

      if (exists) {
        return prev.map((c) =>
          c.id === updatedChat.id ? updatedChat : c
        );
      } else {
        return [updatedChat, ...prev];
      }
    });

    setActiveChat(updatedChat);

    // 🔥 SAVE TO BACKEND
    return saveChat(
      updatedChat.id,
      updatedChat.messages,
      updatedChat.repo_ids || [],
      updatedChat.title || ""
    ).catch(err => console.error("Failed to save chat:", err));
  };

  const needsKey = Boolean(config?.require_user_key && !llm);

  return (
    <div className="flex h-screen">

      <Sidebar
        chats={chats}
        setChats={setChats}
        activeChat={activeChat}
        setActiveChat={setActiveChat}
        repos={repos}
        setRepos={setRepos}
        config={config}
        llm={llm}
        needsKey={needsKey}
        openSettings={() => setSettingsOpen(true)}
      />

      <ChatWindow
        activeChat={activeChat}
        updateChat={updateChat}
        repos={repos}
        reposLoaded={reposLoaded}
        needsKey={needsKey}
        openSettings={() => setSettingsOpen(true)}
      />

      {settingsOpen && config && (
        <KeySettings
          providers={config.providers}
          current={llm}
          required={config.require_user_key}
          onClose={() => setSettingsOpen(false)}
          onSaved={setLlm}
        />
      )}

    </div>
  );
}
