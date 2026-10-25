import React, { useEffect, useState } from "react";
import { ChevronLeft, ChevronRight, Search, SlidersHorizontal, Sparkles } from "lucide-react";
import { api } from "../api/client";
import { MovieCard } from "../components/MovieCard";
import type { Movie, MoviePagination } from "../types";

interface DiscoveryPageProps {
  onSelectMovie: (movie: Movie) => void;
  onRateMovie: (movie: Movie) => void;
  userRatings: Record<number, number>;
  onNavigateToPersonalized: () => void;
}

export const DiscoveryPage: React.FC<DiscoveryPageProps> = ({
  onSelectMovie,
  onRateMovie,
  userRatings,
  onNavigateToPersonalized,
}) => {
  const [data, setData] = useState<MoviePagination | null>(null);
  const [genres, setGenres] = useState<string[]>([]);
  const [searchQuery, setSearchQuery] = useState("");
  const [selectedGenre, setSelectedGenre] = useState("All");
  const [sortBy, setSortBy] = useState("popularity");
  const [page, setPage] = useState(1);
  const [loading, setLoading] = useState(true);

  // Fetch genres once
  useEffect(() => {
    api.getGenres().then((g) => setGenres(["All", ...g])).catch(console.error);
  }, []);

  // Fetch movies when query, genre, sort, or page changes
  useEffect(() => {
    setLoading(true);
    const timer = setTimeout(() => {
      api.getMovies({
        query: searchQuery || undefined,
        genre: selectedGenre !== "All" ? selectedGenre : undefined,
        sort_by: sortBy,
        page,
        page_size: 20,
      })
        .then((res) => {
          setData(res);
          setLoading(false);
        })
        .catch((err) => {
          console.error(err);
          setLoading(false);
        });
    }, 200);

    return () => clearTimeout(timer);
  }, [searchQuery, selectedGenre, sortBy, page]);

  return (
    <div style={{ maxWidth: 1280, margin: "0 auto", padding: "30px 24px" }}>
      {/* Hero Banner */}
      <div
        className="glass-panel"
        style={{
          padding: "36px 40px",
          borderRadius: "var(--radius-lg)",
          background: "linear-gradient(135deg, rgba(30, 27, 75, 0.7) 0%, rgba(15, 23, 42, 0.8) 100%)",
          marginBottom: 32,
          position: "relative",
          overflow: "hidden",
        }}
      >
        <div style={{ maxWidth: 720, position: "relative", zIndex: 2 }}>
          <div
            style={{
              display: "inline-flex",
              alignItems: "center",
              gap: 6,
              padding: "4px 12px",
              borderRadius: "var(--radius-full)",
              background: "rgba(139, 92, 246, 0.2)",
              border: "1px solid rgba(139, 92, 246, 0.4)",
              color: "#c4b5fd",
              fontSize: "0.8rem",
              fontWeight: 700,
              marginBottom: 14,
            }}
          >
            <Sparkles size={14} />
            MovieLens-Trained ML Engine
          </div>
          <h1 style={{ fontSize: "2.4rem", lineHeight: 1.15, marginBottom: 12 }}>
            Explore 9,700+ Movies Powered by <span className="gradient-text">Latent Factors</span>
          </h1>
          <p style={{ color: "var(--text-secondary)", fontSize: "1.05rem", lineHeight: 1.6, marginBottom: 20 }}>
            Every recommendation is calculated dynamically through PyTorch Matrix Factorization
            and TF-IDF content representations. Zero hardcoded lists.
          </p>

          <button className="btn btn-primary" onClick={onNavigateToPersonalized}>
            <Sparkles size={18} />
            View Your Personalized Recommendations
          </button>
        </div>
      </div>

      {/* Search & Filter Bar */}
      <div
        className="glass-panel"
        style={{
          padding: "18px 24px",
          marginBottom: 28,
          display: "flex",
          flexWrap: "wrap",
          gap: 16,
          alignItems: "center",
          justifyContent: "space-between",
        }}
      >
        {/* Search Input */}
        <div style={{ position: "relative", flex: "1 1 280px" }}>
          <Search
            size={18}
            color="var(--text-muted)"
            style={{ position: "absolute", left: 14, top: "50%", transform: "translateY(-50%)" }}
          />
          <input
            type="text"
            className="input-field"
            placeholder="Search by title, keywords or tags..."
            value={searchQuery}
            onChange={(e) => {
              setSearchQuery(e.target.value);
              setPage(1);
            }}
            style={{ paddingLeft: 42 }}
          />
        </div>

        {/* Sort Dropdown */}
        <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
          <SlidersHorizontal size={16} color="var(--text-muted)" />
          <span style={{ fontSize: "0.85rem", color: "var(--text-secondary)" }}>Sort by:</span>
          <select
            value={sortBy}
            onChange={(e) => {
              setSortBy(e.target.value);
              setPage(1);
            }}
            className="input-field"
            style={{ width: "auto", padding: "8px 12px" }}
          >
            <option value="popularity">Most Reviewed</option>
            <option value="rating">Highest Rated</option>
            <option value="year">Newest Release</option>
            <option value="title">Alphabetical (A-Z)</option>
          </select>
        </div>
      </div>

      {/* Genre Pills */}
      <div
        style={{
          display: "flex",
          alignItems: "center",
          gap: 8,
          overflowX: "auto",
          paddingBottom: 14,
          marginBottom: 24,
        }}
      >
        {genres.map((g) => (
          <button
            key={g}
            onClick={() => {
              setSelectedGenre(g);
              setPage(1);
            }}
            style={{
              padding: "6px 14px",
              borderRadius: "var(--radius-full)",
              fontSize: "0.82rem",
              fontWeight: 600,
              fontFamily: "var(--font-heading)",
              cursor: "pointer",
              whiteSpace: "nowrap",
              border: "1px solid",
              background: selectedGenre === g ? "rgba(139, 92, 246, 0.25)" : "rgba(255, 255, 255, 0.04)",
              borderColor: selectedGenre === g ? "var(--accent-purple)" : "var(--border-subtle)",
              color: selectedGenre === g ? "#ffffff" : "var(--text-secondary)",
              transition: "all 0.15s ease",
            }}
          >
            {g}
          </button>
        ))}
      </div>

      {/* Movie Cards Grid */}
      {loading ? (
        <div style={{ textAlign: "center", padding: "60px 0", color: "var(--text-muted)" }}>
          <div className="pulse-glow" style={{ fontSize: "1.1rem" }}>
            Querying MovieLens Catalog...
          </div>
        </div>
      ) : data && data.items.length > 0 ? (
        <>
          <div className="cards-grid">
            {data.items.map((movie) => (
              <MovieCard
                key={movie.movieId}
                movie={movie}
                onSelect={onSelectMovie}
                onRate={onRateMovie}
                userRating={userRatings[movie.movieId]}
              />
            ))}
          </div>

          {/* Pagination Controls */}
          <div
            style={{
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              gap: 16,
              marginTop: 40,
            }}
          >
            <button
              className="btn btn-secondary"
              disabled={page <= 1}
              onClick={() => setPage((p) => Math.max(1, p - 1))}
              style={{ opacity: page <= 1 ? 0.4 : 1, cursor: page <= 1 ? "default" : "pointer" }}
            >
              <ChevronLeft size={16} />
              Previous
            </button>

            <span style={{ fontSize: "0.9rem", color: "var(--text-secondary)", fontWeight: 600 }}>
              Page {data.page} of {data.total_pages} ({data.total.toLocaleString()} total movies)
            </span>

            <button
              className="btn btn-secondary"
              disabled={page >= data.total_pages}
              onClick={() => setPage((p) => p + 1)}
              style={{
                opacity: page >= data.total_pages ? 0.4 : 1,
                cursor: page >= data.total_pages ? "default" : "pointer",
              }}
            >
              Next
              <ChevronRight size={16} />
            </button>
          </div>
        </>
      ) : (
        <div style={{ textAlign: "center", padding: "60px 0", color: "var(--text-muted)" }}>
          No movies found matching your filters.
        </div>
      )}
    </div>
  );
};
