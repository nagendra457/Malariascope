
const API_BASE = "";

async function authRequest(path, options = {}) {
  const response = await fetch(`${API_BASE}/api/auth${path}`, options);

  const data = await response.json().catch(() => ({}));

  if (!response.ok) {
    throw new Error(data.detail || "Authentication request failed");
  }

  return data;
}

async function registerUser(name, email, password) {
  return authRequest("/register", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name, email, password })
  });
}

async function loginUser(email, password) {
  const form = new URLSearchParams();
  form.set("username", email);
  form.set("password", password);

  return authRequest("/login", {
    method: "POST",
    headers: {
      "Content-Type": "application/x-www-form-urlencoded"
    },
    body: form
  });
}

async function getCurrentUser(token) {
  return authRequest("/me", {
    headers: {
      Authorization: `Bearer ${token}`
    }
  });
}
