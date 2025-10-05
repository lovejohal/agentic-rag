"use client";
import { useState, useEffect, useRef } from "react";

interface Message {
role: "user" | "assistant" | "error";
content: string;
sources?: string[];
}

export default function ChatPage() {
const [messages, setMessages] = useState<Message[]>([]);
const [input, setInput] = useState("");
const [isLoading, setIsLoading] = useState(false);
const chatBoxRef = useRef<HTMLDivElement | null>(null);
const inputRef = useRef<HTMLTextAreaElement | null>(null);

// Send message
const sendMessage = async () => {
  const text = input.trim();
  if (!text || isLoading) return;

  const userMsg: Message = { role: "user", content: text };
  setMessages((prev) => [...prev, userMsg]);
  setInput("");
  setIsLoading(true);

  try {
    const res = await fetch("http://localhost:8000/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query: text }),
    });

    if (!res.ok) throw new Error(`API error: ${res.status}`);

    const data = await res.json();
    setMessages((prev) => [
      ...prev,
      { role: "assistant", content: data.answer, sources: data.sources },
    ]);
  } catch (error) {
    console.error("Chat API Error:", error);
    setMessages((prev) => [
      ...prev,
      { role: "error", content: "Error: Could not connect to backend." },
    ]);
  } finally {
    setIsLoading(false);
    requestAnimationFrame(() => {
      inputRef.current?.focus();
    });
  }
};

// Auto-scroll when messages change
useEffect(() => {
  if (chatBoxRef.current) {
    chatBoxRef.current.scrollTop = chatBoxRef.current.scrollHeight;
  }
}, [messages, isLoading]);

useEffect(() => {
  const ta = inputRef.current;
  if (!ta) return;
  ta.style.height = "auto";
  ta.style.height = `${ta.scrollHeight}px`;
}, [input]);

useEffect(() => {
  inputRef.current?.focus();
}, []);

const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendMessage();
  }
};

return (
  <div className="flex flex-col h-screen bg-gray-950 text-gray-100 antialiased">
    {/* Header */}
    <header className="w-full bg-gray-900 p-4 border-b border-gray-800 shadow-lg">
      <div className="max-w-2xl mx-auto text-center">
        <h1 className="text-2xl font-semibold text-cyan-400">AI Chatbot</h1>
      </div>
    </header>

    {/* Chat Area */}
    <main className="flex-1 overflow-hidden max-w-2xl mx-auto w-full p-4">
      <div
        ref={chatBoxRef}
        className="chat-scroll h-full overflow-y-auto flex flex-col space-y-4 pb-6"
        style={{
          msOverflowStyle: "none",
          scrollbarWidth: "none",
        }}
      >
        {messages.length === 0 && !isLoading && (
          <div className="flex-1 flex items-center justify-center text-center">
            <p className="text-gray-400 text-sm">
              Ask me anything! I'll answer using my knowledge base.
            </p>
          </div>
        )}

        {messages.map((m, i) => (
          <MessageBubble key={i} {...m} />
        ))}

        {isLoading && <TypingIndicator />}
      </div>

      <style jsx>{`
        .chat-scroll::-webkit-scrollbar {
          display: none;
        }
      `}</style>
    </main>

    {/* Input Bar */}
    <footer className="bg-gray-900 p-4 border-t border-gray-800 shadow-[0_-5px_15px_rgba(0,0,0,0.5)]">
      <div className="flex gap-3 max-w-2xl mx-auto">
        <textarea
          ref={inputRef}
          rows={1}
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder={isLoading ? "AI is typing..." : "Type a message..."}
          disabled={isLoading}
          className="flex-1 p-3 rounded-xl bg-gray-800 border border-gray-700 text-gray-100 placeholder-gray-400 focus:ring-2 focus:ring-cyan-500 focus:outline-none transition resize-none overflow-hidden text-sm"
        />
        <button
          onClick={sendMessage}
          disabled={!input.trim() || isLoading}
          className={`px-6 py-3 rounded-xl font-medium shadow-lg transition duration-200 ease-in-out ${
            !input.trim() || isLoading
              ? "bg-gray-700 text-gray-500 cursor-not-allowed opacity-70"
              : "bg-cyan-600 hover:bg-cyan-500 text-white transform hover:scale-[1.02] active:scale-[0.98]"
          }`}
        >
          {isLoading ? "..." : "Send"}
        </button>
      </div>
    </footer>
  </div>
);
}

// --- Chat Bubbles ---
const MessageBubble = ({
role,
content,
sources,
}: {
role: string;
content: string;
sources?: string[];
}) => {
const isUser = role === "user";
const isError = role === "error";

let bubbleClasses = "";
let alignment = isUser ? "self-end" : "self-start";

if (isUser) {
  bubbleClasses =
    "bg-cyan-700 text-white rounded-br-md shadow-lg shadow-cyan-900/40";
} else if (isError) {
  bubbleClasses =
    "bg-red-900 text-red-200 border border-red-700 shadow-lg shadow-red-950/50";
} else {
  bubbleClasses =
    "bg-gray-800 text-gray-100 rounded-tl-md border border-gray-700 shadow-lg shadow-gray-900/50";
}

return (
  <div className={`flex ${alignment} max-w-xs md:max-w-md lg:max-w-lg`}>
    <div
      className={`p-3 rounded-2xl whitespace-pre-wrap ${bubbleClasses} text-sm`}
    >
      {!isUser && (
        <strong
          className={`font-semibold capitalize block mb-1 text-xs ${
            isError ? "text-red-300" : "text-cyan-400"
          }`}
        >
          {role}:
        </strong>
      )}
      {content}

      {/* Sources */}
      {sources && sources.length > 0 && (
        <details className="mt-2 text-xs opacity-80">
          <summary className="cursor-pointer hover:opacity-100">
            View Sources ({sources.length})
          </summary>
          <div className="mt-2 space-y-2">
            {sources.map((src, idx) => (
              <div
                key={idx}
                className="bg-gray-900 p-2 rounded border border-gray-700 text-gray-400"
              >
                {src}
              </div>
            ))}
          </div>
        </details>
      )}
    </div>
  </div>
);
};

const TypingIndicator = () => (
<div className="flex self-start max-w-xs md:max-w-md lg:max-w-lg">
  <div className="bg-gray-800 px-4 py-3 rounded-2xl rounded-tl-md border border-gray-700 shadow-lg shadow-gray-900/50">
    <div className="flex space-x-1.5 items-center">
      <span
        className="w-2 h-2 bg-cyan-400 rounded-full animate-bounce-dot"
        style={{ animationDelay: "0s" }}
      ></span>
      <span
        className="w-2 h-2 bg-cyan-400 rounded-full animate-bounce-dot"
        style={{ animationDelay: "0.15s" }}
      ></span>
      <span
        className="w-2 h-2 bg-cyan-400 rounded-full animate-bounce-dot"
        style={{ animationDelay: "0.3s" }}
      ></span>
    </div>
  </div>

  <style jsx global>{`
    @keyframes bounce-dot {
      0%,
      80%,
      100% {
        transform: scale(0);
      }
      40% {
        transform: scale(1);
      }
    }
    .animate-bounce-dot {
      animation: bounce-dot 1.4s infinite ease-in-out both;
    }
  `}</style>
</div>
);