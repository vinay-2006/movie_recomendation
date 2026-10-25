import React, { useEffect, useState } from "react";
import { AlertCircle, Cpu, RefreshCw, User } from "lucide-react";
import { api } from "../api/client";
import { RecommendationCard } from "../components/RecommendationCard";
import type { RecommendationResponse, UserProfile } from "../types";

interface PersonalizedPageProps {
  activeUser: UserProfile | null;
  onNavigateToOnboarding: () => void;
  onNavigateToCatalog: () => void;
  onRateMovie: (movieId: number, rating: number) => void;
  userRatings: Record<number, number>;
}

export const PersonalizedPage: React.FC<PersonalizedPageProps> = ({
  activeUser,
  onNavigateToOnboarding,
  onNavigateToCatalog,
  onRateMovie,
  userRatings,
}) => {
  const [data, setData] = useState<RecommendationResponse | null>(null);
  const [mode, setMode] = useState<string>("hybrid");
  const [alpha, setAlpha] = useState<number>(0.65);
  const [topN, setTopN] = useState<number>(10);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  const fetchRecommendations = () => {
    if (!activeUser) return;
    setLoading(true);
    setError(null);

    api.getUserRecommendations(activeUser.id, topN, alpha, mode)
      .then((res) => {
        setData(res);
        setLoading(false);
      })
      .catch((err) => {
        setError(err.message);
        setLoading(false);
      });
  };

  useEffect(() => {
    fetchRecommendations();
  }, [activeUser, mode, alpha, topN]);

  return (
    <div style={{ maxWidth: 1100, margin: "0 auto", padding: "30px 24px" }}>
      {/* Header Profile Bar */}
      <div
        className="glass-panel"
        style={{
          padding: "24px 30px",
          borderRadius: "var(--radius-lg)",
          marginBottom: 28,
          display: "flex",
          flexWrap: "wrap",
          alignItems: "center",
          justifyContent: "space-between",
          gap: 20,
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: 16 }}>
          <div
            style={{
              width: 52,
              height: 52,
              borderRadius: "50%",
              background: "linear-gradient(135deg, #6366f1, #a855f7)",
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              boxShadow: "0 0 20px rgba(139, 92, 246, 0.4)",
            }}
          >
            <User size={26} color="#ffffff" />
          </div>
          <div>
            <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <h2 style={{ fontSize: "1.4rem" }}>
                Recommendations for {activeUser ? activeUser.username : "Guest"}
              </h2>
              <span
                style={{
                  fontSize: "0.75rem",
                  padding: "2px 8px",
                  borderRadius: "var(--radius-full)",
                  background: "rgba(139, 92, 246, 0.2)",
                  color: "#c4b5fd",
                  fontWeight: 600,
                }}
              >
                User ID: {activeUser?.id}
              </span>
            </div>
            <p style={{ fontSize: "0.88rem", color: "var(--text-muted)" }}>
              Based on {activeUser?.ratings_count || Object.keys(userRatings).length} rated movies in profile
              • Evaluated dynamically with zero static fallbacks
            </p>
          </div>
        </div>

        <button className="btn btn-secondary" onClick={fetchRecommendations} disabled={loading}>
          <RefreshCw size={15} className={loading ? "pulse-glow" : ""} />
          Recalculate
        </button>
      </div>

      {/* Algorithm Tuning Panel */}
      <div
        className="glass-panel"
        style={{
          padding: "20px 26px",
          borderRadius: "var(--radius-md)",
          marginBottom: 30,
        }}
      >
        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: 8,
            fontSize: "0.8rem",
            fontWeight: 700,
            textTransform: "uppercase",
            letterSpacing: "0.06em",
            color: "var(--accent-purple)",
            marginBottom: 16,
          }}
        >
          <Cpu size={15} />
          Recommendation Model Controls
        </div>

        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(260px, 1fr))", gap: 20 }}>
          {/* Mode Selector */}
          <div>
            <label style={{ display: "block", fontSize: "0.82rem", color: "var(--text-secondary)", marginBottom: 8, fontWeight: 600 }}>
              Algorithm Engine
            </label>
            <div style={{ display: "flex", gap: 8 }}>
              {[
                { id: "hybrid", label: "Hybrid (Blended)" },
                { id: "collaborative", label: "Collaborative (PyTorch MF)" },
                { id: "content", label: "Content-Based (TF-IDF)" },
              ].map((m) => (
                <button
                  key={m.id}
                  onClick={() => setMode(m.id)}
                  style={{
                    flex: 1,
                    padding: "8px 10px",
                    borderRadius: "var(--radius-sm)",
                    fontSize: "0.78rem",
                    fontWeight: 600,
                    fontFamily: "var(--font-heading)",
                    cursor: "pointer",
                    border: "1px solid",
                    background: mode === m.id ? "rgba(139, 92, 246, 0.25)" : "rgba(255, 255, 255, 0.03)",
                    borderColor: mode === m.id ? "var(--accent-purple)" : "var(--border-subtle)",
                    color: mode === m.id ? "#ffffff" : "var(--text-secondary)",
                    transition: "all 0.15s ease",
                  }}
                >
                  {m.label}
                </button>
              ))}
            </div>
          </div>

          {/* Alpha Slider (for Hybrid) */}
          {mode === "hybrid" && (
            <div>
              <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 8 }}>
                <label style={{ fontSize: "0.82rem", color: "var(--text-secondary)", fontWeight: 600 }}>
                  Hybrid Blend Ratio (Alpha)
                </label>
                <span style={{ fontSize: "0.82rem", color: "var(--accent-cyan)", fontWeight: 700 }}>
                  {Math.round(alpha * 100)}% Collab / {Math.round((1 - alpha) * 100)}% Content
                </span>
              </div>
              <input
                type="range"
                min="0"
                max="1"
                step="0.05"
                value={alpha}
                onChange={(e) => setAlpha(parseFloat(e.target.value))}
                style={{ width: "100%", accentColor: "var(--accent-purple)", cursor: "pointer" }}
              />
            </div>
          )}

          {/* Top-N Slider */}
          <div>
            <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 8 }}>
              <label style={{ fontSize: "0.82rem", color: "var(--text-secondary)", fontWeight: 600 }}>
                Top Recommendations
              </label>
              <span style={{ fontSize: "0.82rem", color: "var(--accent-purple)", fontWeight: 700 }}>
                Top {topN}
              </span>
            </div>
            <input
              type="range"
              min="5"
              max="25"
              step="5"
              value={topN}
              onChange={(e) => setTopN(parseInt(e.target.value, 10))}
              style={{ width: "100%", accentColor: "var(--accent-purple)", cursor: "pointer" }}
            />
          </div>
        </div>
      </div>

      {/* Main Content Area */}
      {loading ? (
        <div style={{ textAlign: "center", padding: "60px 0" }}>
          <div className="pulse-glow" style={{ fontSize: "1.1rem", color: "var(--accent-purple)" }}>
            Computing Latent Factor Dot Products & Content Cosines...
          </div>
        </div>
      ) : error ? (
        <div
          className="glass-panel"
          style={{
            padding: 32,
            textAlign: "center",
            border: "1px solid rgba(239, 68, 68, 0.3)",
            background: "rgba(239, 68, 68, 0.05)",
          }}
        >
          <AlertCircle size={40} color="#f87171" style={{ margin: "0 auto 16px" }} />
          <h3 style={{ fontSize: "1.25rem", color: "#f87171", marginBottom: 8 }}>
            Recommendation Generation Notice
          </h3>
          <p style={{ color: "var(--text-secondary)", maxWidth: 540, margin: "0 auto 20px" }}>
            {error}
          </p>
          <div style={{ display: "flex", gap: 12, justifyContent: "center" }}>
            <button className="btn btn-primary" onClick={onNavigateToOnboarding}>
              Onboard User Profile
            </button>
            <button className="btn btn-secondary" onClick={onNavigateToCatalog}>
              Rate Movies in Catalog
            </button>
          </div>
        </div>
      ) : data && data.recommendations.length > 0 ? (
        <div>
          <div
            style={{
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
              marginBottom: 16,
              fontSize: "0.85rem",
              color: "var(--text-muted)",
            }}
          >
            <span>
              Showing {data.recommendations.length} recommendations • Model version: {data.model_version}
            </span>
            <span style={{ color: "#34d399", fontWeight: 600 }}>
              ✓ All previously rated movies strictly excluded
            </span>
          </div>

          <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
            {data.recommendations.map((item, idx) => (
              <RecommendationCard
                key={item.movie_id}
                item={item}
                rank={idx + 1}
                onRate={onRateMovie}
                userRating={userRatings[item.movie_id]}
              />
            ))}
          </div>
        </div>
      ) : (
        <div style={{ textAlign: "center", padding: "60px 0", color: "var(--text-muted)" }}>
          No recommendations could be generated for this configuration.
        </div>
      )}
    </div>
  );
};
