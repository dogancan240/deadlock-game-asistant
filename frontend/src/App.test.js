import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import Chat from "./Chat";
import Login from "./Login";
import Register from "./Register";
import { PASSWORD_RULE_MESSAGE } from "./api";

const mockNavigate = jest.fn();

jest.mock(
  "react-router-dom",
  () => ({
    useNavigate: () => mockNavigate,
  }),
  { virtual: true }
);

const mockJsonResponse = (payload, ok = true, status = ok ? 200 : 500) =>
  Promise.resolve({
    ok,
    status,
    text: async () => JSON.stringify(payload),
  });

const setupChatAuth = () => {
  localStorage.setItem("token", "test-token");
  localStorage.setItem("user", JSON.stringify({ id: 1, email: "tester@example.com" }));
};

const installChatFetch = () => {
  fetch.mockImplementation((url, options = {}) => {
    const path = String(url).replace(/^https?:\/\/[^/]+/, "");
    const method = options.method || "GET";

    if (path === "/api/auth/me") {
      return mockJsonResponse({ id: 1, email: "tester@example.com" });
    }
    if (path === "/api/conversations" && method === "GET") {
      return mockJsonResponse([
        {
          id: 7,
          title: "Stored Chat",
          created_at: "2026-01-01T00:00:00Z",
          updated_at: "2026-01-01T00:00:00Z",
        },
      ]);
    }
    if (path === "/api/conversations/7" && method === "GET") {
      return mockJsonResponse({
        id: 7,
        title: "Stored Chat",
        created_at: "2026-01-01T00:00:00Z",
        updated_at: "2026-01-01T00:00:00Z",
        messages: [],
      });
    }
    if (path === "/api/chat" && method === "POST") {
      return mockJsonResponse({
        conversation_id: 7,
        answer: "**Haze item plan**\n- Buy `anti-heal` when needed",
        route: {
          query_type: "hero",
          answerability: "answerable",
          candidate_source: "rules",
        },
        sources: [
          {
            chunk_id: "hero_profile:haze",
            title: "Haze hero profile",
            chunk_type: "hero_profile",
            score: 0.42,
          },
        ],
      });
    }
    throw new Error(`Unexpected fetch: ${method} ${path}`);
  });
};

beforeEach(() => {
  localStorage.clear();
  Element.prototype.scrollIntoView = jest.fn();
  global.fetch = jest.fn();
  mockNavigate.mockClear();
});

afterEach(() => {
  jest.restoreAllMocks();
});

test("register shows English password validation before calling the backend", () => {
  render(<Register />);

  fireEvent.change(screen.getByPlaceholderText(/enter your email/i), {
    target: { value: "new@example.com" },
  });
  fireEvent.change(screen.getByPlaceholderText(/choose a password/i), {
    target: { value: "password" },
  });
  fireEvent.change(screen.getByPlaceholderText(/confirm your password/i), {
    target: { value: "password" },
  });
  fireEvent.click(screen.getByRole("button", { name: /create account/i }));

  expect(screen.getByText(PASSWORD_RULE_MESSAGE)).toBeInTheDocument();
  expect(fetch).not.toHaveBeenCalled();
});

test("register calls the auth API and stores the returned token", async () => {
  fetch.mockResolvedValueOnce(
    await mockJsonResponse({
      access_token: "registered-token",
      token_type: "bearer",
      user: { id: 1, email: "new@example.com" },
    })
  );

  render(<Register />);
  fireEvent.change(screen.getByPlaceholderText(/enter your email/i), {
    target: { value: "new@example.com" },
  });
  fireEvent.change(screen.getByPlaceholderText(/choose a password/i), {
    target: { value: "Password1" },
  });
  fireEvent.change(screen.getByPlaceholderText(/confirm your password/i), {
    target: { value: "Password1" },
  });
  fireEvent.click(screen.getByRole("button", { name: /create account/i }));

  await waitFor(() => expect(localStorage.getItem("token")).toBe("registered-token"));
  expect(mockNavigate).toHaveBeenCalledWith("/chat", { replace: true });

  const [_url, options] = fetch.mock.calls[0];
  expect(JSON.parse(options.body)).toEqual({
    email: "new@example.com",
    password: "Password1",
  });
});

test("login calls the auth API and stores the returned token", async () => {
  fetch.mockResolvedValueOnce(
    await mockJsonResponse({
      access_token: "login-token",
      token_type: "bearer",
      user: { id: 2, email: "player@example.com" },
    })
  );

  render(<Login />);
  fireEvent.change(screen.getByPlaceholderText(/enter your email/i), {
    target: { value: "player@example.com" },
  });
  fireEvent.change(screen.getByPlaceholderText(/enter your password/i), {
    target: { value: "Password1" },
  });
  fireEvent.click(screen.getByRole("button", { name: /sign in/i }));

  await waitFor(() => expect(localStorage.getItem("token")).toBe("login-token"));
  expect(mockNavigate).toHaveBeenCalledWith("/chat", { replace: true });
});

test("chat renders stored conversations and sends auth header with conversation id", async () => {
  setupChatAuth();
  installChatFetch();

  render(<Chat />);

  expect(await screen.findByText("Stored Chat")).toBeInTheDocument();

  fireEvent.change(screen.getByPlaceholderText(/type a deadlock question/i), {
    target: { value: "What should Haze buy?" },
  });
  fireEvent.click(screen.getByLabelText(/send message/i));

  expect(await screen.findByText("Haze item plan")).toBeInTheDocument();
  expect(screen.getByText("anti-heal").tagName.toLowerCase()).toBe("code");
  expect(screen.getByText("Sources")).toBeInTheDocument();

  const chatCall = fetch.mock.calls.find(([url]) => String(url).endsWith("/api/chat"));
  expect(chatCall).toBeTruthy();
  const [_url, options] = chatCall;
  expect(options.headers.Authorization).toBe("Bearer test-token");
  expect(JSON.parse(options.body)).toEqual({
    message: "What should Haze buy?",
    top_k: 5,
    include_debug: false,
    conversation_id: 7,
  });
});

test("sign out clears auth state", async () => {
  setupChatAuth();
  installChatFetch();

  render(<Chat />);

  expect(await screen.findByText("Stored Chat")).toBeInTheDocument();
  fireEvent.click(screen.getByText("Settings"));
  fireEvent.click(screen.getByText("Sign Out"));

  expect(localStorage.getItem("token")).toBeNull();
  expect(localStorage.getItem("user")).toBeNull();
  expect(mockNavigate).toHaveBeenCalledWith("/login", { replace: true });
});
