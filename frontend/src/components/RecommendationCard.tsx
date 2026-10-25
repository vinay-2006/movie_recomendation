import React, { useState } from "react";
import { ChevronDown, ChevronUp, Cpu, Info, Sparkles, Star } from "lucide-react";
import type { RecommendationItem } from "../types";
import { StarRating } from "./StarRating";

interface RecommendationCardProps {
  item: RecommendationItem;
  rank: number;
  onRate?: (movieId: number, rating: number) => void;
  userRating?: number;
}

export const RecommendationCard: React.FC<RecommendationCardProps> = ({
  item,
  rank,
  onRate,
  userRating,
}) => {
  const [expanded, setExpanded] = useState(false);
  const [selectedRating, setSelectedRating] = useState<number>(userRating || 0);

  const matchPercent = Math.round(item.recommendation_score * 100);
  const exp = item.explanation;

  const handleRating = (r: number) => {
    setSelectedRating(r);
    if (onRate) onRate(item.movie_id, r);
  };

  return (
    <div
      className="glass-panel"
      style={{
        padding: 20,
        borderRadius: "var(--radius-md)",
        position: "relative",
        overflow: "hidden",
        border: "1px solid rgba(255, 255, 255, 0.08)",
        transition: "all 0.2s ease",
      }}
    >
      {/* Top Header */}
      <div style={{ display: "flex", alignItems: "flex-start", justifyContent: "space-between", gap: 16 }}>
        <div style={{ display: "flex", alignItems: "flex-start", gap: 14 }}>
          {/* Rank Badge */}
          <div
            style={{
              width: 38,
              height: 38,
              borderRadius: "50%",
              background: "linear-gradient(135deg, rgba(139, 92, 246, 0.3), rgba(6, 182, 212, 0.3))",
              border: "1px solid rgba(139, 92, 246, 0.5)",
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              fontFamily: "var(--font-heading)",
              fontWeight: 800,
              fontSize: "1.1rem",
              color: "#c4b5fd",
              flexShrink: 0,
            }}
          >
            #{rank}
          </div>

          <div>
            <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap", marginBottom: 4 }}>
              <h3 style={{ fontSize: "1.2rem", color: "var(--text-primary)" }}>{item.clean_title}</h3>
              <span
                style={{
                  fontSize: "0.8rem",
                  color: "var(--text-muted)",
                  fontWeight: 600,
                }}
              >
                ({item.release_year})
              </span>
            </div>

            {/* Genres */}
            <div style={{ display: "flex", flexWrap: "wrap", gap: 6, marginBottom: 8 }}>
              {item.genres.map((g) => (
                <span key={g} className="tag-pill">
                  {g}
                </span>
              ))}
            </div>
          </div>
        </div>

        {/* Score Pill & Predicted Rating */}
        <div style={{ textAlign: "right", flexShrink: 0 }}>
          <div
            className={`score-badge ${matchPercent >= 75 ? "score-badge-high" : "score-badge-med"}`}
            style={{ fontSize: "0.95rem", padding: "6px 12px", marginBottom: 6 }}
          >
            <Sparkles size={14} />
            {matchPercent}% Match
          </div>
          {exp.predicted_rating && (
            <div
              style={{
                fontSize: "0.78rem",
                color: "#fbbf24",
                fontWeight: 600,
                display: "flex",
                alignItems: "center",
                justifyContent: "flex-end",
                gap: 4,
              }}
            >
              <Star size={12} fill="#fbbf24" color="#fbbf24" />
              Predicted: {exp.predicted_rating.toFixed(1)}/5.0
            </div>
          )}
        </div>
      </div>

      {/* Rationale snippet */}
      <div
        style={{
          marginTop: 12,
          padding: "10px 14px",
          borderRadius: "var(--radius-sm)",
          background: "rgba(255, 255, 255, 0.03)",
          border: "1px solid rgba(255, 255, 255, 0.05)",
          fontSize: "0.86rem",
          color: "var(--text-secondary)",
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          gap: 12,
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <Cpu size={16} color="#8b5cf6" />
          <span>{exp.rationale}</span>
        </div>

        <button
          onClick={() => setExpanded(!expanded)}
          style={{
            background: "none",
            border: "none",
            color: "var(--accent-purple)",
            cursor: "pointer",
            display: "flex",
            alignItems: "center",
            gap: 4,
            fontSize: "0.8rem",
            fontWeight: 600,
            fontFamily: "var(--font-heading)",
          }}
        >
          {expanded ? "Hide Breakdown" : "View Factors"}
          {expanded ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
        </button>
      </div>

      {/* Expanded Explainability Breakdown */}
      {expanded && (
        <div
          className="animate-fade-in"
          style={{
            marginTop: 14,
            padding: 16,
            borderRadius: "var(--radius-sm)",
            background: "rgba(10, 13, 20, 0.9)",
            border: "1px solid rgba(139, 92, 246, 0.25)",
          }}
        >
          <div
            style={{
              fontSize: "0.75rem",
              fontWeight: 700,
              textTransform: "uppercase",
              letterSpacing: "0.06em",
              color: "var(--accent-cyan)",
              marginBottom: 10,
              display: "flex",
              alignItems: "center",
              gap: 6,
            }}
          >
            <Info size={14} />
            Model Decision Breakdown
          </div>

          {/* Component weights bar */}
          <div style={{ marginBottom: 14 }}>
            <div
              style={{
                display: "flex",
                justifyContent: "space-between",
                fontSize: "0.78rem",
                color: "var(--text-secondary)",
                marginBottom: 4,
              }}
            >
              <span>Collaborative Filtering ({Math.round(exp.collaborative_weight * 100)}%)</span>
              <span>Content TF-IDF ({Math.round(exp.content_weight * 100)}%)</span>
            </div>
            <div
              style={{
                width: "100%",
                height: 8,
                borderRadius: 4,
                background: "#1e293b",
                overflow: "hidden",
                display: "flex",
              }}
            >
              <div
                style={{
                  width: `${exp.collaborative_weight * 100}%`,
                  height: "100%",
                  background: "linear-gradient(90deg, #6366f1, #8b5cf6)",
                }}
              />
              <div
                style={{
                  width: `${exp.content_weight * 100}%`,
                  height: "100%",
                  background: "linear-gradient(90deg, #06b6d4, #38bdf8)",
                }}
              />
            </div>
          </div>

          {/* Similar past rated movies */}
          {exp.similar_rated_movies && exp.similar_rated_movies.length > 0 && (
            <div>
              <div
                style={{
                  fontSize: "0.78rem",
                  color: "var(--text-muted)",
                  fontWeight: 600,
                  marginBottom: 6,
                }}
              >
                Top Relevant Movies From Your History:
              </div>
              <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                {exp.similar_rated_movies.map((m, idx) => (
                  <div
                    key={idx}
                    style={{
                      display: "flex",
                      alignItems: "center",
                      justifyContent: "space-between",
                      fontSize: "0.82rem",
                      padding: "6px 10px",
                      background: "rgba(255, 255, 255, 0.04)",
                      borderRadius: 6,
                    }}
                  >
                    <span style={{ fontWeight: 600, color: "var(--text-primary)" }}>
                      {m.title}
                    </span>
                    <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                      <span style={{ color: "#fbbf24", fontWeight: 700 }}>
                        ★ {m.user_rating.toFixed(1)}
                      </span>
                      {m.shared_genres && m.shared_genres.length > 0 && (
                        <span style={{ color: "var(--text-muted)", fontSize: "0.75rem" }}>
                          ({m.shared_genres.join(", ")})
                        </span>
                      )}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Interactive Rating on this card */}
          <div
            style={{
              marginTop: 14,
              paddingTop: 10,
              borderTop: "1px solid rgba(255, 255, 255, 0.06)",
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
            }}
          >
            <span style={{ fontSize: "0.8rem", color: "var(--text-secondary)" }}>
              Rate this recommendation to improve future suggestions:
            </span>
            <StarRating
              rating={selectedRating}
              onRatingChange={handleRating}
              size={18}
            />
          </div>
        </div>
      )}
    </div>
  );
};
