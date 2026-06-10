const API_BASE_URL = (
  process.env.REACT_APP_API_BASE_URL || "http://127.0.0.1:8000"
).replace(/\/$/, "");

export const PASSWORD_RULE_MESSAGE =
  "Password must be at least 6 characters and include one uppercase letter and one number.";

export const getToken = () => localStorage.getItem("token");

export const getStoredUser = () => {
  const raw = localStorage.getItem("user");
  if (!raw) return null;

  try {
    return JSON.parse(raw);
  } catch {
    return null;
  }
};

export const saveAuth = ({ access_token, user }) => {
  localStorage.setItem("token", access_token);
  localStorage.setItem("user", JSON.stringify(user));
};

export const clearAuth = () => {
  localStorage.removeItem("token");
  localStorage.removeItem("user");
};

export const isPasswordValid = (password) => {
  return password.length >= 6 && /[A-Z]/.test(password) && /\d/.test(password);
};

const readJsonResponse = async (response) => {
  const text = await response.text();
  if (!text) return {};

  try {
    return JSON.parse(text);
  } catch {
    return { detail: text };
  }
};

const detailToMessage = (detail) => {
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    return detail
      .map((item) => item?.msg)
      .filter(Boolean)
      .join(" ");
  }
  return "";
};

export const apiRequest = async (path, options = {}) => {
  const { auth = true, body, headers = {}, ...rest } = options;
  const requestHeaders = { ...headers };

  if (body !== undefined) {
    requestHeaders["Content-Type"] = "application/json";
  }

  if (auth) {
    const token = getToken();
    if (token) {
      requestHeaders.Authorization = `Bearer ${token}`;
    }
  }

  const response = await fetch(`${API_BASE_URL}${path}`, {
    ...rest,
    headers: requestHeaders,
    body: body !== undefined ? JSON.stringify(body) : undefined,
  });
  const data = await readJsonResponse(response);

  if (!response.ok) {
    const error = new Error(detailToMessage(data.detail) || "Request failed.");
    error.status = response.status;
    error.payload = data;
    if (response.status === 401) {
      clearAuth();
    }
    throw error;
  }

  return data;
};
