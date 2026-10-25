import React from "react";
import { Film, Info, Star } from "lucide-react";
import type { Movie } from "../types";

interface MovieCardProps {
  movie: Movie;
  onSelect: (movie: Movie) => void;
  onRate?: (movie: Movie) => void;
  userRating?: number;
}

// Generate deterministic gradient based on movie ID for aesthetic variety
function getPosterGradient(movieId: number): string {
  const gradients = [
    "linear-gradient(135deg, #1e1b4b 0%, #312e81 50%, #0f172a 100%)",
    "linear-gradient(135deg, #14532d 0%, #064e3b 50%, #022c22 100%)",
    "linear-gradient(135deg, #701a75 0%, #4a044e 50%, #1e1b4b 100%)",
    "linear-gradient(135deg, #831843 0%, #4c0519 50%, #09090b 100%)",
    "linear-gradient(135deg, #1e3a8a 0%, #172554 50%, #030712 100%)",
    "linear-gradient(135deg, #7c2d12 0%, #431407 50%, #18181b 100%)",
  ];
  return gradients[movieId % gradients.length];
}

export const MovieCard: React.FC<MovieCardProps> = ({
  movie,
  onSelect,
  onRate,
  userRating,
}) => {
  return (
    <div className="movie-card">
      {/* Poster area */}
      <div
        className="movie-poster-placeholder"
        style={{ background: getPosterGradient(movie.movieId) }}
      >
        <Film size={38} color="rgba(255, 255, 255, 0.4)" strokeWidth={1.5} />
        <div
          style={{
            position: "absolute",
            bottom: 12,
            left: 12,
            right: 12,
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
          }}
        >
          <span
            style={{
              fontSize: "0.75rem",
              fontWeight: 700,
              padding: "2px 8px",
              borderRadius: "var(--radius-full)",
              background: "rgba(0, 0, 0, 0.6)",
              color: "#cbd5e1",
              backdropFilter: "blur(4px)",
            }}
          >
            {movie.release_year}
          </span>
          <div
            style={{
              display: "flex",
              alignItems: "center",
              gap: 4,
              fontSize: "0.78rem",
              fontWeight: 700,
              padding: "2px 8px",
              borderRadius: "var(--radius-full)",
              background: "rgba(0, 0, 0, 0.6)",
              color: "#fbbf24",
              backdropFilter: "blur(4px)",
            }}
          >
            <Star size={12} fill="#fbbf24" color="#fbbf24" />
            {movie.avg_rating > 0 ? movie.avg_rating.toFixed(1) : "N/A"}
          </div>
        </div>

        {/* User rating indicator if user already rated this movie */}
        {userRating !== undefined && (
          <div
            style={{
              position: "absolute",
              top: 10,
              right: 10,
              background: "rgba(139, 92, 246, 0.9)",
              color: "#ffffff",
              fontSize: "0.72rem",
              fontWeight: 700,
              padding: "3px 8px",
              borderRadius: "var(--radius-full)",
              display: "flex",
              alignItems: "center",
              gap: 4,
              boxShadow: "0 2px 8px rgba(0,0,0,0.5)",
            }}
          >
            <Star size={11} fill="#ffffff" color="#ffffff" />
            Your Rating: {userRating.toFixed(1)}
          </div>
        )}
      </div>

      {/* Content area */}
      <div style={{ padding: "16px", flex: 1, display: "flex", flexDirection: "column" }}>
        <h4
          style={{
            fontSize: "1rem",
            fontWeight: 700,
            color: "var(--text-primary)",
            marginBottom: 8,
            lineHeight: 1.3,
            minHeight: "2.6rem",
            display: "-webkit-box",
            WebkitLineClamp: 2,
            WebkitBoxOrient: "vertical",
            overflow: "hidden",
          }}
          title={movie.clean_title}
        >
          {movie.clean_title}
        </h4>

        {/* Genres */}
        <div style={{ display: "flex", flexWrap: "wrap", gap: 5, marginBottom: 12 }}>
          {movie.genres.slice(0, 3).map((g) => (
            <span key={g} className="tag-pill">
              {g}
            </span>
          ))}
        </div>

        {/* Action buttons */}
        <div
          style={{
            marginTop: "auto",
            display: "flex",
            alignItems: "center",
            gap: 8,
            paddingTop: 10,
            borderTop: "1px solid var(--border-subtle)",
          }}
        >
          <button
            className="btn btn-secondary"
            onClick={() => onSelect(movie)}
            style={{ flex: 1, padding: "7px 10px", fontSize: "0.8rem" }}
          >
            <Info size={14} />
            Details
          </button>
          {onRate && (
            <button
              className="btn btn-outline"
              onClick={() => onRate(movie)}
              style={{ padding: "7px 12px", fontSize: "0.8rem" }}
            >
              <Star size={13} />
              Rate
            </button>
          )}
        </div>
      </div>
    </div>
  );
};
