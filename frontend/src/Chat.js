import { useCallback, useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { apiRequest, clearAuth, getStoredUser } from "./api";

const SOURCELESS_ROUTE_TYPES = new Set([
  "static_rule",
  "static_faq",
  "language_guardrail",
  "safety_redirect",
  "security_guardrail",
  "input_validation",
  "unsupported",
]);

const normalizeSources = (sources) => {
  if (!Array.isArray(sources)) return [];

  return sources.map((source, index) => ({
    id: source.chunk_id || `source-${index}`,
    title: source.title || source.chunk_id || `Source ${index + 1}`,
    type: source.chunk_type || "",
    score: typeof source.score === "number" ? source.score : null,
    urls: Array.isArray(source.source_urls) ? source.source_urls : [],
  }));
};

const normalizeRoute = (route) => {
  if (!route || typeof route !== "object") return {};

  return {
    queryType: route.query_type || "unknown",
    answerability: route.answerability || "unknown",
    candidateSource: route.candidate_source || "none",
  };
};

const isSourcelessRoute = (route) => {
  if (!route) return false;
  if (SOURCELESS_ROUTE_TYPES.has(route.queryType)) return true;
  return (
    route.candidateSource === "none" &&
    ["unsupported", "needs_clarification"].includes(route.answerability)
  );
};

const shouldShowSources = (message) => {
  return (
    message.role === "ai" &&
    Array.isArray(message.sources) &&
    message.sources.length > 0 &&
    !isSourcelessRoute(message.route)
  );
};

const getErrorMessage = (error) => {
  if (error?.status === 401) {
    return "Your session expired. Please sign in again.";
  }
  if (error?.status >= 500) {
    return "I couldn't get a clean answer from the backend. Please try again in a moment.";
  }
  if (error?.name === "TypeError") {
    return "I couldn't connect to the backend. Make sure the API is running, then try again.";
  }
  return "Something went wrong while asking the backend. Please try again.";
};

const titleFromMessage = (message) => {
  const clean = message.replace(/\s+/g, " ").trim();
  return clean ? clean.slice(0, 30) : "New Chat";
};

const toConversationSummary = (conversation, loaded = false) => ({
  id: conversation.id,
  title: conversation.title || "New Chat",
  messages: [],
  loaded,
});

const normalizeStoredMessage = (message) => ({
  role: message.role,
  text: message.text,
  sources: normalizeSources(message.sources),
  route: normalizeRoute(message.route),
  isError: Boolean(message.is_error),
});

const renderInlineMarkdown = (text, keyPrefix) => {
  const parts = [];
  const pattern = /(`[^`]+`|\*\*[^*]+\*\*)/g;
  let lastIndex = 0;
  let match;

  while ((match = pattern.exec(text)) !== null) {
    if (match.index > lastIndex) {
      parts.push(text.slice(lastIndex, match.index));
    }

    const token = match[0];
    const key = `${keyPrefix}-${match.index}`;
    if (token.startsWith("`")) {
      parts.push(<code key={key}>{token.slice(1, -1)}</code>);
    } else {
      parts.push(<strong key={key}>{token.slice(2, -2)}</strong>);
    }
    lastIndex = match.index + token.length;
  }

  if (lastIndex < text.length) {
    parts.push(text.slice(lastIndex));
  }

  return parts.flatMap((part, index) => {
    if (typeof part !== "string") return part;
    return part.split("\n").flatMap((line, lineIndex, lines) => {
      const key = `${keyPrefix}-text-${index}-${lineIndex}`;
      const node = line ? [line] : [];
      if (lineIndex < lines.length - 1) {
        node.push(<br key={`${key}-br`} />);
      }
      return node;
    });
  });
};

const parseMarkdownBlocks = (text) => {
  const lines = String(text || "").replace(/\r\n/g, "\n").split("\n");
  const blocks = [];
  let index = 0;

  while (index < lines.length) {
    if (!lines[index].trim()) {
      index += 1;
      continue;
    }

    const unordered = lines[index].match(/^\s*[-*]\s+(.+)$/);
    const ordered = lines[index].match(/^\s*\d+\.\s+(.+)$/);
    if (unordered || ordered) {
      const type = unordered ? "ul" : "ol";
      const items = [];
      while (index < lines.length) {
        const match =
          type === "ul"
            ? lines[index].match(/^\s*[-*]\s+(.+)$/)
            : lines[index].match(/^\s*\d+\.\s+(.+)$/);
        if (!match) break;
        items.push(match[1]);
        index += 1;
      }
      blocks.push({ type, items });
      continue;
    }

    const paragraph = [];
    while (
      index < lines.length &&
      lines[index].trim() &&
      !/^\s*[-*]\s+/.test(lines[index]) &&
      !/^\s*\d+\.\s+/.test(lines[index])
    ) {
      paragraph.push(lines[index]);
      index += 1;
    }
    blocks.push({ type: "paragraph", text: paragraph.join("\n") });
  }

  return blocks;
};

const MarkdownMessage = ({ text }) => {
  const blocks = parseMarkdownBlocks(text);

  return (
    <div className="message-text message-markdown">
      {blocks.map((block, index) => {
        if (block.type === "ul") {
          return (
            <ul key={`block-${index}`}>
              {block.items.map((item, itemIndex) => (
                <li key={`item-${index}-${itemIndex}`}>
                  {renderInlineMarkdown(item, `item-${index}-${itemIndex}`)}
                </li>
              ))}
            </ul>
          );
        }
        if (block.type === "ol") {
          return (
            <ol key={`block-${index}`}>
              {block.items.map((item, itemIndex) => (
                <li key={`item-${index}-${itemIndex}`}>
                  {renderInlineMarkdown(item, `item-${index}-${itemIndex}`)}
                </li>
              ))}
            </ol>
          );
        }
        return (
          <p key={`block-${index}`}>
            {renderInlineMarkdown(block.text, `paragraph-${index}`)}
          </p>
        );
      })}
    </div>
  );
};

function Chat() {
  const navigate = useNavigate();
  const [user, setUser] = useState(() => getStoredUser());
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [conversations, setConversations] = useState([]);
  const [activeId, setActiveId] = useState(null);
  const [input, setInput] = useState("");
  const [isTyping, setIsTyping] = useState(false);
  const [initializing, setInitializing] = useState(true);
  const [loadingMessages, setLoadingMessages] = useState(false);
  const [pageError, setPageError] = useState("");
  const [showSettings, setShowSettings] = useState(false);
  const messagesEndRef = useRef(null);

  const activeConv = conversations.find((c) => c.id === activeId);
  const userEmail = user?.email || "User";
  const userInitial = userEmail[0]?.toUpperCase() || "U";

  const handleUnauthorized = useCallback(
    (error) => {
      if (error?.status !== 401) return false;
      clearAuth();
      navigate("/login", { replace: true });
      return true;
    },
    [navigate]
  );

  const loadConversation = useCallback(
    async (id) => {
      setPageError("");
      setLoadingMessages(true);
      try {
        const detail = await apiRequest(`/api/conversations/${id}`);
        const normalized = {
          id: detail.id,
          title: detail.title || "New Chat",
          messages: (detail.messages || []).map(normalizeStoredMessage),
          loaded: true,
        };
        setConversations((prev) => {
          if (prev.some((conversation) => conversation.id === normalized.id)) {
            return prev.map((conversation) =>
              conversation.id === normalized.id ? normalized : conversation
            );
          }
          return [normalized, ...prev];
        });
        setActiveId(normalized.id);
      } catch (error) {
        if (!handleUnauthorized(error)) {
          setPageError(error.message || "Unable to load conversation.");
        }
      } finally {
        setLoadingMessages(false);
      }
    },
    [handleUnauthorized]
  );

  useEffect(() => {
    let cancelled = false;

    const initialize = async () => {
      setInitializing(true);
      setPageError("");
      try {
        const me = await apiRequest("/api/auth/me");
        if (cancelled) return;
        setUser(me);
        localStorage.setItem("user", JSON.stringify(me));

        const list = await apiRequest("/api/conversations");
        if (cancelled) return;
        const summaries = (list || []).map((conversation) =>
          toConversationSummary(conversation)
        );
        setConversations(summaries);
        if (summaries.length > 0) {
          await loadConversation(summaries[0].id);
        } else {
          setActiveId(null);
        }
      } catch (error) {
        if (!cancelled && !handleUnauthorized(error)) {
          setPageError(error.message || "Unable to load your account.");
        }
      } finally {
        if (!cancelled) {
          setInitializing(false);
        }
      }
    };

    initialize();
    return () => {
      cancelled = true;
    };
  }, [handleUnauthorized, loadConversation]);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [activeConv?.messages, isTyping, loadingMessages]);

  const newConversation = async () => {
    setPageError("");
    try {
      const conversation = await apiRequest("/api/conversations", {
        method: "POST",
      });
      const newItem = toConversationSummary(conversation, true);
      setConversations((prev) => [newItem, ...prev]);
      setActiveId(newItem.id);
    } catch (error) {
      if (!handleUnauthorized(error)) {
        setPageError(error.message || "Unable to create a new chat.");
      }
    }
  };

  const deleteConversation = async (id) => {
    setPageError("");
    try {
      await apiRequest(`/api/conversations/${id}`, { method: "DELETE" });
      const remaining = conversations.filter((conversation) => conversation.id !== id);
      setConversations(remaining);
      if (activeId === id) {
        const nextConversation = remaining[0];
        setActiveId(nextConversation?.id || null);
        if (nextConversation && !nextConversation.loaded) {
          loadConversation(nextConversation.id);
        }
      }
    } catch (error) {
      if (!handleUnauthorized(error)) {
        setPageError(error.message || "Unable to delete conversation.");
      }
    }
  };

  const appendMessage = (conversationId, message) => {
    setConversations((prev) =>
      prev.map((conversation) =>
        conversation.id === conversationId
          ? {
              ...conversation,
              messages: [...conversation.messages, message],
              loaded: true,
            }
          : conversation
      )
    );
  };

  const ensureActiveConversation = async (firstMessage) => {
    if (activeId) return activeId;

    const conversation = await apiRequest("/api/conversations", {
      method: "POST",
    });
    const newItem = {
      ...toConversationSummary(conversation, true),
      title: titleFromMessage(firstMessage),
    };
    setConversations((prev) => [newItem, ...prev]);
    setActiveId(newItem.id);
    return newItem.id;
  };

  const sendMessage = async () => {
    const currentInput = input.trim();
    if (!currentInput || isTyping || initializing) return;

    setInput("");
    setPageError("");

    let conversationId;
    try {
      conversationId = await ensureActiveConversation(currentInput);
    } catch (error) {
      if (!handleUnauthorized(error)) {
        setPageError(error.message || "Unable to create a conversation.");
      }
      return;
    }

    const userMsg = { role: "user", text: currentInput };
    setConversations((prev) =>
      prev.map((conversation) => {
        if (conversation.id !== conversationId) return conversation;
        const isFirst = conversation.messages.length === 0;
        return {
          ...conversation,
          title: isFirst ? titleFromMessage(currentInput) : conversation.title,
          messages: [...conversation.messages, userMsg],
          loaded: true,
        };
      })
    );

    setIsTyping(true);

    try {
      const data = await apiRequest("/api/chat", {
        method: "POST",
        body: {
          message: currentInput,
          top_k: 5,
          include_debug: false,
          conversation_id: conversationId,
        },
      });

      appendMessage(data.conversation_id || conversationId, {
        role: "ai",
        text: data.answer || "The backend did not return an answer.",
        sources: normalizeSources(data.sources),
        route: normalizeRoute(data.route),
      });
    } catch (error) {
      if (handleUnauthorized(error)) return;
      appendMessage(conversationId, {
        role: "ai",
        text: getErrorMessage(error),
        isError: true,
      });
    } finally {
      setIsTyping(false);
    }
  };

  const handleKeyDown = (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  };

  const logout = () => {
    clearAuth();
    navigate("/login", { replace: true });
  };

  return (
    <div className="chat-layout">
      <div className={`sidebar ${sidebarOpen ? "open" : "closed"}`}>
        <div className="sidebar-header">
          <div className="sidebar-logo">AI Chat</div>
          <button className="sidebar-toggle" onClick={() => setSidebarOpen(false)}>
            x
          </button>
        </div>

        <button
          className="btn-primary new-chat-btn"
          onClick={newConversation}
          disabled={initializing}
        >
          + New Chat
        </button>

        <hr className="divider" />

        <div className="sidebar-section-title">Chat History</div>
        <div className="conversation-list">
          {initializing && <div className="sidebar-empty">Loading chats...</div>}
          {!initializing && conversations.length === 0 && (
            <div className="sidebar-empty">No conversations yet.</div>
          )}
          {conversations.map((conversation) => (
            <div
              key={conversation.id}
              className={`conversation-item ${
                conversation.id === activeId ? "active" : ""
              }`}
              onClick={() => loadConversation(conversation.id)}
            >
              <span className="conv-title">{conversation.title}</span>
              <button
                className="conv-delete"
                onClick={(e) => {
                  e.stopPropagation();
                  deleteConversation(conversation.id);
                }}
                aria-label={`Delete ${conversation.title}`}
              >
                x
              </button>
            </div>
          ))}
        </div>

        <div className="sidebar-footer">
          <hr className="divider" />
          <div
            className="sidebar-user"
            onClick={() => setShowSettings(!showSettings)}
          >
            <div className="user-avatar">{userInitial}</div>
            <span className="user-name">{userEmail}</span>
            <span className="settings-icon">Settings</span>
          </div>

          {showSettings && (
            <div className="settings-panel">
              <div className="settings-item" onClick={logout}>
                Sign Out
              </div>
            </div>
          )}
        </div>
      </div>

      <div className="chat-main">
        {!sidebarOpen && (
          <div className="topbar">
            <button
              className="sidebar-toggle-btn"
              onClick={() => setSidebarOpen(true)}
            >
              Menu
            </button>
            <span className="topbar-title">AI Chat</span>
          </div>
        )}

        <div className="messages-area">
          {pageError && <div className="chat-error">{pageError}</div>}

          {(initializing || loadingMessages) && (
            <div className="empty-state">
              <div className="empty-icon">AI</div>
              <h2>Loading conversation...</h2>
            </div>
          )}

          {!initializing && !loadingMessages && (!activeConv || activeConv.messages.length === 0) && (
            <div className="empty-state">
              <div className="empty-icon">AI</div>
              <h2>How can I help you?</h2>
              <p>Ask a Deadlock question to get a sourced backend answer.</p>
            </div>
          )}

          {!loadingMessages &&
            activeConv?.messages.map((msg, index) => (
              <div
                key={`${msg.role}-${index}`}
                className={`message ${msg.role} ${msg.isError ? "error" : ""}`}
              >
                <div className="message-avatar">
                  {msg.role === "user" ? userInitial : "AI"}
                </div>
                <div className="message-bubble">
                  <span className="message-sender">
                    {msg.role === "user" ? userEmail : "AI"}
                  </span>
                  {msg.role === "ai" ? (
                    <MarkdownMessage text={msg.text} />
                  ) : (
                    <p className="message-text">{msg.text}</p>
                  )}

                  {shouldShowSources(msg) && (
                    <div className="message-sources">
                      <div className="sources-title">Sources</div>
                      {msg.sources.map((source, sourceIndex) => (
                        <div className="source-item" key={`${source.id}-${sourceIndex}`}>
                          <div className="source-main">
                            <span className="source-title">{source.title}</span>
                            {source.type && (
                              <span className="source-type">{source.type}</span>
                            )}
                          </div>
                          <div className="source-meta">
                            {source.score !== null && (
                              <span>Score {source.score.toFixed(3)}</span>
                            )}
                            {source.urls.slice(0, 1).map((url) => (
                              <a
                                href={url}
                                key={url}
                                target="_blank"
                                rel="noreferrer"
                              >
                                Open source
                              </a>
                            ))}
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            ))}

          {isTyping && (
            <div className="message ai">
              <div className="message-avatar">AI</div>
              <div className="message-bubble">
                <span className="message-sender">AI</span>
                <p className="message-text typing-dots">
                  <span>.</span>
                  <span>.</span>
                  <span>.</span>
                </p>
              </div>
            </div>
          )}

          <div ref={messagesEndRef} />
        </div>

        <div className="input-area">
          <div className="input-wrapper">
            <textarea
              className="chat-input"
              placeholder="Type a Deadlock question... (Enter to send)"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={handleKeyDown}
              disabled={isTyping || initializing}
              rows={1}
            />
            <button
              className="send-btn"
              onClick={sendMessage}
              disabled={!input.trim() || isTyping || initializing}
              aria-label="Send message"
            >
              &gt;
            </button>
          </div>
          <p className="input-hint">
            Press Enter to send. Shift+Enter for a new line.
          </p>
        </div>
      </div>
    </div>
  );
}

export default Chat;
