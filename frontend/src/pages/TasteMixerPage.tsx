import React, { useState } from "react";
import { Plus, Search, Sparkles, Trash2, Wand2 } from "lucide-react";
import { api } from "../api/client";
import { RecommendationCard } from "../components/RecommendationCard";
import { StarRating } from "../components/StarRating";
import type { Movie, RecommendationResponse } from "../types";

interface TasteMixerPageProps {
  onNavigateToOnboardingWithRatings: (ratings: Record<number, number>) => void;
}

export const TasteMixerPage: React.FC<TasteMixerPageProps> = ({
  onNavigateToOnboardingWithRatings,
}) => {
  const [selectedRatings, setSelectedRatings] = useState<Record<number, { movie: Movie; rating: number }>>({});
  const [searchQuery, setSearchQuery] = useState("");
  const [searchResults, setSearchResults] = useState<Movie[]>([]);
  const [recommendations, setRecommendations] = useState<RecommendationResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleSearch = (q: string) => {
    setSearchQuery(q);
    if (q.trim().length < 2) {
      setSearchResults([]);
      return;
    }
    api.getMovies({ query: q, page_size: 5 })
      .then((res) => {
        setSearchResults(res.items);
      })
      .catch(() => {});
  };

  const handleAddMovie = (movie: Movie) => {
    setSelectedRatings((prev) => ({
      ...prev,
      [movie.movieId]: { movie, rating: 5.0 },
    }));
    setSearchQuery("");
    setSearchResults([]);
  };

  const handleRemoveMovie = (movieId: number) => {
    setSelectedRatings((prev) => {
      const copy = { ...prev };
      delete copy[movieId];
      return copy;
    });
  };

  const handleRatingChange = (movieId: number, rating: number) => {
    setSelectedRatings((prev) => ({
      ...prev,
      [movieId]: { ...prev[movieId], rating },
    }));
  };

  const generateRecommendations = () => {
    const ratingsMap: Record<number, number> = {};
    Object.values(selectedRatings).forEach((item) => {
      ratingsMap[item.movie.movieId] = item.rating;
    });

    if (Object.keys(ratingsMap).length === 0) {
      setError("Please add at least 1 movie to your taste mix.");
      return;
    }

    setLoading(true);
    setError(null);
    api.getRecommendationsFromSelected(ratingsMap, 10, 0.65)
      .then((res) => {
        setRecommendations(res);
        setLoading(false);
      })
      .catch((err) => {
        setError(err.message);
        setLoading(false);
      });
  };

  return (
    <div style={{ maxWidth: 1000, margin: "0 auto", padding: "30px 24px" }}>
      {/* Header */}
      <div style={{ textAlign: "center", marginBottom: 32 }}>
        <h1 style={{ fontSize: "2.2rem", marginBottom: 10 }}>
          Interactive <span className="gradient-text">Taste Mixer</span>
        </h1>
        <p style={{ color: "var(--text-secondary)", maxWidth: 640, margin: "0 auto" }}>
          Pick movies you enjoy, adjust ratings, and project your custom preference vector
          into the learned collaborative & content feature space.
        </p>
      </div>

      {/* Movie Search & Selection Box */}
      <div className="glass-panel" style={{ padding: 24, marginBottom: 28 }}>
        <h3 style={{ fontSize: "1.1rem", marginBottom: 14, display: "flex", alignItems: "center", gap: 8 }}>
          <Search size={18} color="var(--accent-purple)" />
          Step 1: Search & Add Movies to Your Taste Mix
        </h3>

        <div style={{ position: "relative", marginBottom: 16 }}>
          <input
            type="text"
            className="input-field"
            placeholder="Search movie title (e.g. Inception, Pulp Fiction, Toy Story)..."
            value={searchQuery}
            onChange={(e) => handleSearch(e.target.value)}
          />

          {/* Search Dropdown Results */}
          {searchResults.length > 0 && (
            <div
              className="glass-panel"
              style={{
                position: "absolute",
                top: "105%",
                left: 0,
                right: 0,
                zIndex: 40,
                padding: 8,
                background: "#0f172a",
                border: "1px solid rgba(139, 92, 246, 0.4)",
              }}
            >
              {searchResults.map((m) => (
                <div
                  key={m.movieId}
                  onClick={() => handleAddMovie(m)}
                  style={{
                    padding: "8px 12px",
                    borderRadius: "var(--radius-sm)",
                    cursor: "pointer",
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "space-between",
                    transition: "background 0.15s ease",
                  }}
                  onMouseEnter={(e) => (e.currentTarget.style.background = "rgba(139, 92, 246, 0.2)")}
                  onMouseLeave={(e) => (e.currentTarget.style.background = "transparent")}
                >
                  <div>
                    <span style={{ fontWeight: 600, color: "var(--text-primary)" }}>{m.clean_title}</span>
                    <span style={{ fontSize: "0.78rem", color: "var(--text-muted)", marginLeft: 8 }}>
                      ({m.release_year})
                    </span>
                  </div>
                  <button className="btn btn-outline" style={{ padding: "4px 8px", fontSize: "0.75rem" }}>
                    <Plus size={14} /> Add
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>

        {/* Selected Movies List */}
        <div style={{ marginTop: 20 }}>
          <h4 style={{ fontSize: "0.85rem", color: "var(--text-muted)", textTransform: "uppercase", marginBottom: 12 }}>
            Selected Movies in Taste Mix ({Object.keys(selectedRatings).length})
          </h4>

          {Object.keys(selectedRatings).length === 0 ? (
            <div
              style={{
                padding: 24,
                borderRadius: "var(--radius-sm)",
                background: "rgba(255, 255, 255, 0.02)",
                border: "1px dashed var(--border-subtle)",
                textAlign: "center",
                color: "var(--text-muted)",
                fontSize: "0.9rem",
              }}
            >
              No movies added yet. Search above to add 2 or 3 of your favorites!
            </div>
          ) : (
            <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
              {Object.values(selectedRatings).map(({ movie, rating }) => (
                <div
                  key={movie.movieId}
                  style={{
                    padding: "12px 16px",
                    borderRadius: "var(--radius-sm)",
                    background: "rgba(255, 255, 255, 0.04)",
                    border: "1px solid var(--border-subtle)",
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "space-between",
                  }}
                >
                  <div>
                    <span style={{ fontWeight: 700, color: "var(--text-primary)" }}>{movie.clean_title}</span>
                    <span style={{ fontSize: "0.8rem", color: "var(--text-muted)", marginLeft: 6 }}>
                      ({movie.release_year})
                    </span>
                    <div style={{ fontSize: "0.75rem", color: "var(--text-muted)", marginTop: 2 }}>
                      {movie.genres.join(", ")}
                    </div>
                  </div>

                  <div style={{ display: "flex", alignItems: "center", gap: 16 }}>
                    <StarRating
                      rating={rating}
                      onRatingChange={(r) => handleRatingChange(movie.movieId, r)}
                      size={20}
                    />
                    <button
                      onClick={() => handleRemoveMovie(movie.movieId)}
                      style={{
                        background: "none",
                        border: "none",
                        color: "#f87171",
                        cursor: "pointer",
                        padding: 4,
                      }}
                      title="Remove"
                    >
                      <Trash2 size={16} />
                    </button>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>

        {/* Generate Button */}
        <div style={{ marginTop: 24, display: "flex", gap: 14, justifyContent: "flex-end" }}>
          {Object.keys(selectedRatings).length >= 3 && (
            <button
              className="btn btn-secondary"
              onClick={() => {
                const map: Record<number, number> = {};
                Object.values(selectedRatings).forEach((item) => (map[item.movie.movieId] = item.rating));
                onNavigateToOnboardingWithRatings(map);
              }}
            >
              Save as Onboarded User Profile
            </button>
          )}

          <button
            className="btn btn-primary"
            onClick={generateRecommendations}
            disabled={loading || Object.keys(selectedRatings).length === 0}
            style={{ padding: "10px 24px" }}
          >
            <Wand2 size={18} />
            Generate Recommendations
          </button>
        </div>
      </div>

      {/* Results */}
      {loading && (
        <div style={{ textAlign: "center", padding: "40px 0" }}>
          <div className="pulse-glow" style={{ fontSize: "1.05rem", color: "var(--accent-purple)" }}>
            Projecting User Factor Vector into PyTorch Latent Embedding Space...
          </div>
        </div>
      )}

      {error && (
        <div
          className="glass-panel"
          style={{
            padding: 20,
            textAlign: "center",
            border: "1px solid rgba(239, 68, 68, 0.4)",
            color: "#f87171",
            marginBottom: 20,
          }}
        >
          {error}
        </div>
      )}

      {recommendations && recommendations.recommendations.length > 0 && (
        <div className="animate-fade-in">
          <div
            style={{
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              marginBottom: 16,
            }}
          >
            <h3 style={{ fontSize: "1.2rem", display: "flex", alignItems: "center", gap: 8 }}>
              <Sparkles size={18} color="var(--accent-cyan)" />
              Top Recommendations For Your Mix
            </h3>
            <span style={{ fontSize: "0.82rem", color: "var(--text-muted)" }}>
              {recommendations.recommendations.length} items returned
            </span>
          </div>

          <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
            {recommendations.recommendations.map((item, idx) => (
              <RecommendationCard
                key={item.movie_id}
                item={item}
                rank={idx + 1}
              />
            ))}
          </div>
        </div>
      )}
    </div>
  );
};
