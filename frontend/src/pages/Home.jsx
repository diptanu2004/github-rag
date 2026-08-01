import { useState, useEffect } from "react";
import Sidebar from "../components/Sidebar";
import ChatWindow from "../components/ChatWindow";

export default function Home() {
  const [chats, setChats] = useState([]);
  const [activeChat, setActiveChat] = useState(null);

  // 🔥 LOAD CHATS ON START
  useEffect(() => {
    fetch("http://localhost:8000/chats/")
      .then(res => res.json())
      .then(data => {
        setChats(data);
        setActiveChat(data[0] || null);
      })
      .catch(err => console.error("Failed to load chats:", err));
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

    // 🔥 SAVE TO BACKEND (THIS WAS MISSING)
    fetch("http://localhost:8000/chats", {
      method: "POST",
      headers: {
        "Content-Type": "application/json"
      },
      body: JSON.stringify({
        chat_id: updatedChat.id,
        messages: updatedChat.messages,
        repo_ids: updatedChat.repo_ids || []
      })
    }).catch(err => console.error("Failed to save chat:", err));
  };

  return (
    <div className="flex h-screen">

      <Sidebar
        chats={chats}
        setChats={setChats}
        setActiveChat={setActiveChat}
      />

      <ChatWindow
        activeChat={activeChat}
        updateChat={updateChat}
      />

    </div>
  );
}