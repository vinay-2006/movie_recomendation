import React, { useEffect, useState } from "react";
import { Sparkles, Star, Tag, X } from "lucide-react";
import { api } from "../api/client";
import type { Movie } from "../types";
import { StarRating } from "./StarRating";

interface MovieDetailsModalProps {
  movie: Movie | null;
  onClose: () => void;
  onRateMovie?: (movieId: number, rating: number) => void;
  userRating?: number;
  onSelectSimilar?: (movie: Movie) => void;
}

export const MovieDetailsModal: React.FC<MovieDetailsModalProps> = ({
  movie,
  onClose,
  onRateMovie,
  userRating,
  onSelectSimilar,
}) => {
  const [similarMovies, setSimilarMovies] = useState<Array<{ movie: Movie; similarity_score: number }>>([]);
  const [currentRating, setCurrentRating] = useState<number>(userRating || 0);
  const [ratingSaved, setRatingSaved] = useState<boolean>(false);

  useEffect(() => {
    if (movie) {
      setCurrentRating(userRating || 0);
      setRatingSaved(false);
      api.getSimilarMovies(movie.movieId, 6)
        .then(setSimilarMovies)
        .catch(console.error);
    }
  }, [movie, userRating]);

  if (!movie) return null;

  const handleRatingSubmit = (newRating: number) => {
    setCurrentRating(newRating);
    if (onRateMovie) {
      onRateMovie(movie.movieId, newRating);
      setRatingSaved(true);
      setTimeout(() => setRatingSaved(false), 3000);
    }
  };

  return (
    <div className="modal-overlay" onClick={onClose}>
      <div className="modal-content animate-fade-in" onClick={(e) => e.stopPropagation()}>
        {/* Header banner */}
        <div
          style={{
            padding: "24px 28px",
            background: "linear-gradient(135deg, #1e1b4b 0%, #172554 50%, #0f172a 100%)",
            borderBottom: "1px solid var(--border-subtle)",
            position: "relative",
          }}
        >
          <button
            onClick={onClose}
            style={{
              position: "absolute",
              top: 18,
              right: 18,
              background: "rgba(0, 0, 0, 0.4)",
              border: "1px solid rgba(255, 255, 255, 0.1)",
              borderRadius: "50%",
              width: 32,
              height: 32,
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              color: "#cbd5e1",
              cursor: "pointer",
            }}
          >
            <X size={18} />
          </button>

          <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 8 }}>
            <span
              style={{
                fontSize: "0.78rem",
                padding: "3px 10px",
                borderRadius: "var(--radius-full)",
                background: "rgba(139, 92, 246, 0.25)",
                color: "#c4b5fd",
                fontWeight: 600,
              }}
            >
              MovieLens ID: {movie.movieId}
            </span>
            <span style={{ fontSize: "0.85rem", color: "var(--text-muted)" }}>
              Released: {movie.release_year}
            </span>
          </div>

          <h2 style={{ fontSize: "1.6rem", color: "#ffffff", marginBottom: 12 }}>
            {movie.clean_title}
          </h2>

          <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
            {movie.genres.map((g) => (
              <span key={g} className="tag-pill" style={{ background: "rgba(255, 255, 255, 0.12)" }}>
                {g}
              </span>
            ))}
          </div>
        </div>

        {/* Body */}
        <div style={{ padding: "24px 28px" }}>
          {/* Rating Stats & Interactive Rating Row */}
          <div
            style={{
              display: "grid",
              gridTemplateColumns: "1fr 1fr",
              gap: 16,
              padding: 16,
              borderRadius: "var(--radius-md)",
              background: "rgba(255, 255, 255, 0.03)",
              border: "1px solid var(--border-subtle)",
              marginBottom: 24,
            }}
          >
            {/* Catalog Stats */}
            <div>
              <div style={{ fontSize: "0.75rem", color: "var(--text-muted)", marginBottom: 4, textTransform: "uppercase" }}>
                Catalog Statistics
              </div>
              <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                <Star size={20} fill="#fbbf24" color="#fbbf24" />
                <span style={{ fontSize: "1.3rem", fontWeight: 800, color: "var(--text-primary)" }}>
                  {movie.avg_rating > 0 ? movie.avg_rating.toFixed(2) : "Unrated"}
                </span>
                <span style={{ fontSize: "0.82rem", color: "var(--text-muted)" }}>
                  ({movie.rating_count} reviews in MovieLens)
                </span>
              </div>
            </div>

            {/* Rate Movie */}
            <div>
              <div style={{ fontSize: "0.75rem", color: "var(--text-muted)", marginBottom: 4, textTransform: "uppercase" }}>
                Your Rating
              </div>
              <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
                <StarRating rating={currentRating} onRatingChange={handleRatingSubmit} size={22} />
                {ratingSaved && (
                  <span style={{ fontSize: "0.78rem", color: "#34d399", fontWeight: 600 }}>
                    Saved!
                  </span>
                )}
              </div>
            </div>
          </div>

          {/* Aggregated Tags */}
          {movie.tags && movie.tags.length > 0 && (
            <div style={{ marginBottom: 24 }}>
              <div
                style={{
                  fontSize: "0.8rem",
                  fontWeight: 700,
                  color: "var(--text-muted)",
                  textTransform: "uppercase",
                  letterSpacing: "0.05em",
                  marginBottom: 8,
                  display: "flex",
                  alignItems: "center",
                  gap: 6,
                }}
              >
                <Tag size={14} />
                Audience Tags & Keywords
              </div>
              <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
                {movie.tags.map((t, idx) => (
                  <span
                    key={idx}
                    style={{
                      fontSize: "0.75rem",
                      padding: "3px 8px",
                      borderRadius: 6,
                      background: "rgba(6, 182, 212, 0.1)",
                      color: "#38bdf8",
                      border: "1px solid rgba(6, 182, 212, 0.2)",
                    }}
                  >
                    #{t}
                  </span>
                ))}
              </div>
            </div>
          )}

          {/* Similar Movies (Learned Content Representations) */}
          <div>
            <div
              style={{
                fontSize: "0.85rem",
                fontWeight: 700,
                color: "var(--text-primary)",
                marginBottom: 12,
                display: "flex",
                alignItems: "center",
                gap: 6,
              }}
            >
              <Sparkles size={16} color="#8b5cf6" />
              Content-Similar Movies (TF-IDF Cosine Match)
            </div>

            {similarMovies.length === 0 ? (
              <div style={{ fontSize: "0.85rem", color: "var(--text-muted)" }}>
                Loading learned content similarities...
              </div>
            ) : (
              <div
                style={{
                  display: "grid",
                  gridTemplateColumns: "repeat(auto-fill, minmax(160px, 1fr))",
                  gap: 12,
                }}
              >
                {similarMovies.map(({ movie: simMovie, similarity_score }) => (
                  <div
                    key={simMovie.movieId}
                    onClick={() => onSelectSimilar && onSelectSimilar(simMovie)}
                    style={{
                      padding: 10,
                      borderRadius: "var(--radius-sm)",
                      background: "rgba(255, 255, 255, 0.03)",
                      border: "1px solid var(--border-subtle)",
                      cursor: "pointer",
                      transition: "all 0.15s ease",
                    }}
                    onMouseEnter={(e) => (e.currentTarget.style.borderColor = "var(--accent-purple)")}
                    onMouseLeave={(e) => (e.currentTarget.style.borderColor = "var(--border-subtle)")}
                  >
                    <div
                      style={{
                        fontSize: "0.85rem",
                        fontWeight: 600,
                        color: "var(--text-primary)",
                        marginBottom: 4,
                        whiteSpace: "nowrap",
                        overflow: "hidden",
                        textOverflow: "ellipsis",
                      }}
                      title={simMovie.clean_title}
                    >
                      {simMovie.clean_title}
                    </div>
                    <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.72rem", color: "var(--text-muted)" }}>
                      <span>{simMovie.release_year}</span>
                      <span style={{ color: "#34d399", fontWeight: 700 }}>
                        {Math.round(similarity_score * 100)}% sim
                      </span>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
