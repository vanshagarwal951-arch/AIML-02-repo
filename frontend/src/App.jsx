import { useCallback, useEffect, useState } from "react";
import { AuthError, getStudy, listStudies, login, pngUrl, review } from "./api.js";

const NOTICE = "EDUCATION ONLY - NOT FOR CLINICAL USE";

function Banner({ user, onLogout }) {
  return (
    <header className="banner">
      <strong>{NOTICE}</strong>
      <span className="banner-sub">
        Chest X-ray AI review demo. Model outputs are not diagnoses.
      </span>
      {user && (
        <span className="banner-user">
          {user} <button onClick={onLogout}>Log out</button>
        </span>
      )}
    </header>
  );
}

function Login({ onLogin }) {
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  async function submit(e) {
    e.preventDefault();
    setBusy(true);
    setError("");
    try {
      const r = await login(username, password);
      onLogin({ token: r.access_token, user: r.username });
    } catch (err) {
      setError(err instanceof AuthError ? "Invalid username or password" : String(err.message || err));
    } finally {
      setBusy(false);
    }
  }

  return (
    <form className="login" onSubmit={submit}>
      <h2>Demo login</h2>
      <p className="muted">Use a demo user from DEMO_USERS in the server's .env.</p>
      <label>
        Username
        <input value={username} onChange={(e) => setUsername(e.target.value)} autoComplete="username" required />
      </label>
      <label>
        Password
        <input
          type="password"
          value={password}
          onChange={(e) => setPassword(e.target.value)}
          autoComplete="current-password"
          required
        />
      </label>
      {error && <p className="error">{error}</p>}
      <button type="submit" disabled={busy}>
        {busy ? "Signing in..." : "Sign in"}
      </button>
    </form>
  );
}

function StudyList({ studies, selected, onSelect, onRefresh }) {
  return (
    <aside className="study-list">
      <div className="list-head">
        <h3>Studies ({studies.length})</h3>
        <button onClick={onRefresh}>Refresh</button>
      </div>
      {studies.length === 0 && <p className="muted">No processed studies yet. Upload DICOMs to Orthanc.</p>}
      <ul>
        {studies.map((s) => (
          <li
            key={s.study_id}
            className={s.study_id === selected ? "active" : ""}
            onClick={() => onSelect(s.study_id)}
          >
            <span className="sid">{s.study_id.slice(0, 17)}</span>
            <span className="top">
              {s.top_finding} {s.top_score != null && `(${s.top_score.toFixed(2)})`}
            </span>
            <span className={`status status-${s.status}`}>{s.status}</span>
          </li>
        ))}
      </ul>
    </aside>
  );
}

function StudyView({ token, studyId, onReviewed, onAuthError }) {
  const [study, setStudy] = useState(null);
  const [error, setError] = useState("");
  const [showHeatmap, setShowHeatmap] = useState(true);
  const [opacity, setOpacity] = useState(0.6);
  const [comment, setComment] = useState("");
  const [busy, setBusy] = useState(false);

  const load = useCallback(async () => {
    setError("");
    try {
      setStudy(await getStudy(token, studyId));
    } catch (err) {
      if (err instanceof AuthError) onAuthError();
      else setError(String(err.message || err));
    }
  }, [token, studyId, onAuthError]);

  useEffect(() => {
    setStudy(null);
    setComment("");
    load();
  }, [load]);

  async function act(action) {
    setBusy(true);
    setError("");
    try {
      await review(token, studyId, action, comment.trim());
      setComment("");
      await load();
      onReviewed();
    } catch (err) {
      if (err instanceof AuthError) onAuthError();
      else setError(String(err.message || err));
    } finally {
      setBusy(false);
    }
  }

  if (error && !study) return <main className="study-view error">{error}</main>;
  if (!study) return <main className="study-view muted">Loading...</main>;

  return (
    <main className="study-view">
      <div className="viewer">
        <div className="image-stack">
          <img src={pngUrl(study.image_url, token)} alt="Chest X-ray (de-identified sample)" />
          {showHeatmap && (
            <img
              className="overlay"
              src={pngUrl(study.heatmap_url, token)}
              alt={`Grad-CAM heatmap for ${study.heatmap_label}`}
              style={{ opacity }}
            />
          )}
        </div>
        <div className="controls">
          <label>
            <input type="checkbox" checked={showHeatmap} onChange={(e) => setShowHeatmap(e.target.checked)} />
            Grad-CAM overlay ({study.heatmap_label})
          </label>
          <label>
            Opacity
            <input
              type="range"
              min="0"
              max="1"
              step="0.05"
              value={opacity}
              disabled={!showHeatmap}
              onChange={(e) => setOpacity(Number(e.target.value))}
            />
          </label>
        </div>
      </div>

      <section className="details">
        <h3>Model predictions</h3>
        <p className="muted small">
          {study.model_version} &middot; uncalibrated scores, not probabilities of disease
        </p>
        <table>
          <thead>
            <tr>
              <th>Finding</th>
              <th>Score</th>
            </tr>
          </thead>
          <tbody>
            {study.findings.map((f) => (
              <tr key={f.label}>
                <td>{f.label}</td>
                <td>
                  <div className="bar" style={{ width: `${Math.round(f.score * 100)}%` }} />
                  {f.score.toFixed(3)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>

        <h3>Review</h3>
        <p>
          Status: <span className={`status status-${study.status}`}>{study.status}</span>
        </p>
        <textarea
          placeholder="Optional comment (no patient identifiers)"
          value={comment}
          maxLength={2000}
          onChange={(e) => setComment(e.target.value)}
        />
        <div className="actions">
          <button className="approve" disabled={busy} onClick={() => act("approve")}>
            Approve
          </button>
          <button className="reject" disabled={busy} onClick={() => act("reject")}>
            Reject
          </button>
        </div>
        {error && <p className="error">{error}</p>}

        <h3>Audit history</h3>
        {study.reviews.length === 0 ? (
          <p className="muted">No reviews yet.</p>
        ) : (
          <ul className="history">
            {study.reviews.map((r) => (
              <li key={r.id}>
                <span className={`status status-${r.action}`}>{r.action}</span> by {r.user} at {r.timestamp}
                {r.comment && <div className="muted">"{r.comment}"</div>}
              </li>
            ))}
          </ul>
        )}
      </section>
    </main>
  );
}

export default function App() {
  const [session, setSession] = useState(() => {
    const raw = sessionStorage.getItem("session");
    return raw ? JSON.parse(raw) : null;
  });
  const [studies, setStudies] = useState([]);
  const [selected, setSelected] = useState(null);
  const [error, setError] = useState("");

  const logout = useCallback(() => {
    sessionStorage.removeItem("session");
    setSession(null);
    setStudies([]);
    setSelected(null);
  }, []);

  const refresh = useCallback(async () => {
    if (!session) return;
    setError("");
    try {
      const r = await listStudies(session.token);
      setStudies(r.studies);
      setSelected((cur) => cur ?? r.studies[0]?.study_id ?? null);
    } catch (err) {
      if (err instanceof AuthError) logout();
      else setError(String(err.message || err));
    }
  }, [session, logout]);

  useEffect(() => {
    refresh();
  }, [refresh]);

  function onLogin(s) {
    sessionStorage.setItem("session", JSON.stringify(s));
    setSession(s);
  }

  return (
    <div className="app">
      <Banner user={session?.user} onLogout={logout} />
      {!session ? (
        <Login onLogin={onLogin} />
      ) : (
        <div className="layout">
          <StudyList studies={studies} selected={selected} onSelect={setSelected} onRefresh={refresh} />
          {error && <p className="error">{error}</p>}
          {selected ? (
            <StudyView
              key={selected}
              token={session.token}
              studyId={selected}
              onReviewed={refresh}
              onAuthError={logout}
            />
          ) : (
            <main className="study-view muted">Select a study.</main>
          )}
        </div>
      )}
    </div>
  );
}
