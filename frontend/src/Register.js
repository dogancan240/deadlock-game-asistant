import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { apiRequest, isPasswordValid, PASSWORD_RULE_MESSAGE, saveAuth } from "./api";

function Register() {
  const navigate = useNavigate();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  const register = async () => {
    setError("");

    const cleanEmail = email.trim();
    if (!cleanEmail || !password.trim() || !confirmPassword.trim()) {
      setError("Fill in all fields.");
      return;
    }

    if (password !== confirmPassword) {
      setError("Passwords do not match.");
      return;
    }

    if (!isPasswordValid(password)) {
      setError(PASSWORD_RULE_MESSAGE);
      return;
    }

    setLoading(true);
    try {
      const auth = await apiRequest("/api/auth/register", {
        method: "POST",
        auth: false,
        body: {
          email: cleanEmail,
          password,
        },
      });
      saveAuth(auth);
      navigate("/chat", { replace: true });
    } catch (requestError) {
      setError(requestError.message || "Unable to create account.");
    } finally {
      setLoading(false);
    }
  };

  const handleKeyDown = (e) => {
    if (e.key === "Enter") register();
  };

  return (
    <div className="auth-container">
      <div className="auth-card card">
        <div className="auth-header">
          <div className="auth-logo">AI</div>
          <h2>Create Account</h2>
          <p className="auth-subtitle">Create your Deadlock TEG account</p>
        </div>

        <div className="auth-form">
          <div className="form-group">
            <label className="form-label">Email</label>
            <input
              className="input-field"
              type="email"
              placeholder="enter your email"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              onKeyDown={handleKeyDown}
            />
          </div>

          <div className="form-group">
            <label className="form-label">Password</label>
            <input
              className="input-field"
              type="password"
              placeholder="choose a password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              onKeyDown={handleKeyDown}
            />
          </div>

          <div className="form-group">
            <label className="form-label">Confirm Password</label>
            <input
              className="input-field"
              type="password"
              placeholder="confirm your password"
              value={confirmPassword}
              onChange={(e) => setConfirmPassword(e.target.value)}
              onKeyDown={handleKeyDown}
            />
          </div>

          {error && <div className="auth-error">{error}</div>}

          <button
            className="btn-primary"
            onClick={register}
            disabled={loading}
            style={{ marginTop: "8px" }}
          >
            {loading ? "Creating account..." : "Create Account"}
          </button>

          <hr className="divider" />

          <p className="auth-switch">
            Already have an account?{" "}
            <span className="auth-link" onClick={() => navigate("/login")}>
              Sign In
            </span>
          </p>
        </div>
      </div>
    </div>
  );
}

export default Register;
