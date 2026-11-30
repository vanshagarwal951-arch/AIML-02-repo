export const API_URL = (import.meta.env.VITE_API_URL || "http://localhost:8000").replace(/\/$/, "");

export class AuthError extends Error {}

async function request(path, { token, method = "GET", body } = {}) {
  const headers = {};
  if (token) headers.Authorization = `Bearer ${token}`;
  if (body !== undefined) headers["Content-Type"] = "application/json";
  const res = await fetch(`${API_URL}${path}`, {
    method,
    headers,
    body: body !== undefined ? JSON.stringify(body) : undefined,
  });
  if (res.status === 401) throw new AuthError("Not authorized");
  if (!res.ok) {
    let detail = res.statusText;
    try {
      detail = (await res.json()).detail || detail;
    } catch {
      /* non-JSON error body */
    }
    throw new Error(`${res.status}: ${detail}`);
  }
  return res.json();
}

export const login = (username, password) =>
  request("/api/login", { method: "POST", body: { username, password } });
export const listStudies = (token) => request("/api/studies", { token });
export const getStudy = (token, id) => request(`/api/studies/${encodeURIComponent(id)}`, { token });
export const review = (token, id, action, comment) =>
  request(`/api/studies/${encodeURIComponent(id)}/${action}`, {
    token,
    method: "POST",
    body: { comment: comment || null },
  });
export const pngUrl = (path, token) => `${API_URL}${path}?token=${encodeURIComponent(token)}`;
