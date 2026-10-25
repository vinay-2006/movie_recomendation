import React, { useEffect, useState } from "react";
import { ArrowRight, CheckCircle2 } from "lucide-react";
import { api } from "../api/client";
import { StarRating } from "../components/StarRating";
import type { Movie, UserProfile } from "../types";

interface OnboardingPageProps {
  initialRatings?: Record<number, number>;
  onOnboardingComplete: (newUser: UserProfile) => void;
}

export const OnboardingPage: React.FC<OnboardingPageProps> = ({
  initialRatings = {},
  onOnboardingComplete,
}) => {
  const [step, setStep] = useState<number>(1);
  const [username, setUsername] = useState<string>("");
  const [genres, setGenres] = useState<string[]>([]);
  const [selectedGenres, setSelectedGenres] = useState<string[]>([]);
  const [candidateMovies, setCandidateMovies] = useState<Movie[]>([]);
  const [ratings, setRatings] = useState<Record<number, number>>(initialRatings);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.getGenres()
      .then((gList) => setGenres(gList.filter((g) => g !== "All")))
      .catch(console.error);
  }, []);

  const toggleGenre = (genre: string) => {
    setSelectedGenres((prev) =>
      prev.includes(genre) ? prev.filter((g) => g !== genre) : [...prev, genre]
    );
  };

  const handleProceedToRating = async () => {
    if (!username.trim()) {
      setError("Please choose a username.");
      return;
    }
    if (selectedGenres.length === 0) {
      setError("Please pick at least one favorite genre.");
      return;
    }
    setError(null);

    // Fetch popular movies matching selected genres
    try {
      const promises = selectedGenres.slice(0, 3).map((g) =>
        api.getMovies({ genre: g, sort_by: "popularity", page_size: 4 })
      );
      const results = await Promise.all(promises);
      const allItems: Movie[] = [];
      const seen = new Set<number>();

      results.forEach((r) => {
        r.items.forEach((m) => {
          if (!seen.has(m.movieId)) {
            seen.add(m.movieId);
            allItems.push(m);
          }
        });
      });

      setCandidateMovies(allItems.slice(0, 10));
      setStep(2);
    } catch (err: any) {
      setError(err.message);
    }
  };

  const handleRateMovie = (movieId: number, rating: number) => {
    setRatings((prev) => ({ ...prev, [movieId]: rating }));
  };

  const handleFinalSubmit = async () => {
    if (Object.keys(ratings).length < 3) {
      setError("Please rate at least 3 movies so the model can construct your latent factor representation.");
      return;
    }

    setIsSubmitting(true);
    setError(null);
    try {
      const resp = await api.onboardUser(username.trim(), ratings);
      const newUser: UserProfile = {
        id: resp.user_id,
        username: resp.username,
        created_at: new Date().toISOString(),
        ratings_count: resp.ratings_count,
        is_custom: true,
      };
      onOnboardingComplete(newUser);
    } catch (err: any) {
      setError(err.message);
      setIsSubmitting(false);
    }
  };

  return (
    <div style={{ maxWidth: 840, margin: "0 auto", padding: "30px 24px" }}>
      {/* Steps Indicator */}
      <div style={{ display: "flex", justifyContent: "center", alignItems: "center", gap: 14, marginBottom: 36 }}>
        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: 8,
            color: step >= 1 ? "var(--accent-purple)" : "var(--text-muted)",
            fontWeight: 700,
            fontSize: "0.9rem",
          }}
        >
          <span
            style={{
              width: 28,
              height: 28,
              borderRadius: "50%",
              background: step >= 1 ? "var(--accent-purple)" : "rgba(255, 255, 255, 0.1)",
              color: "#ffffff",
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              fontSize: "0.85rem",
            }}
          >
            1
          </span>
          Profile & Genres
        </div>

        <div style={{ width: 40, height: 2, background: step >= 2 ? "var(--accent-purple)" : "var(--border-subtle)" }} />

        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: 8,
            color: step >= 2 ? "var(--accent-purple)" : "var(--text-muted)",
            fontWeight: 700,
            fontSize: "0.9rem",
          }}
        >
          <span
            style={{
              width: 28,
              height: 28,
              borderRadius: "50%",
              background: step >= 2 ? "var(--accent-purple)" : "rgba(255, 255, 255, 0.1)",
              color: "#ffffff",
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              fontSize: "0.85rem",
            }}
          >
            2
          </span>
          Rate Sample Movies
        </div>
      </div>

      {error && (
        <div
          className="glass-panel"
          style={{
            padding: 16,
            borderRadius: "var(--radius-sm)",
            border: "1px solid rgba(239, 68, 68, 0.4)",
            color: "#f87171",
            marginBottom: 20,
            textAlign: "center",
          }}
        >
          {error}
        </div>
      )}

      {/* Step 1: User & Genre Selection */}
      {step === 1 && (
        <div className="glass-panel animate-fade-in" style={{ padding: 36, borderRadius: "var(--radius-lg)" }}>
          <div style={{ textAlign: "center", marginBottom: 28 }}>
            <h2 style={{ fontSize: "1.8rem", marginBottom: 8 }}>
              Welcome! Let's Build Your <span className="gradient-text">Movie Persona</span>
            </h2>
            <p style={{ color: "var(--text-secondary)", fontSize: "0.95rem" }}>
              The model needs to learn your preferences to ground your collaborative latent factors.
            </p>
          </div>

          <div style={{ marginBottom: 28 }}>
            <label style={{ display: "block", fontSize: "0.85rem", fontWeight: 600, color: "var(--text-secondary)", marginBottom: 8 }}>
              Choose a Username
            </label>
            <input
              type="text"
              className="input-field"
              placeholder="e.g. Cinephile99, Alex_Movies"
              value={username}
              onChange={(e) => setUsername(e.target.value)}
              style={{ fontSize: "1rem", padding: "12px 16px" }}
            />
          </div>

          <div style={{ marginBottom: 32 }}>
            <label style={{ display: "block", fontSize: "0.85rem", fontWeight: 600, color: "var(--text-secondary)", marginBottom: 12 }}>
              Select 2 or More Favorite Genres:
            </label>
            <div style={{ display: "flex", flexWrap: "wrap", gap: 10 }}>
              {genres.map((g) => {
                const isSelected = selectedGenres.includes(g);
                return (
                  <button
                    key={g}
                    onClick={() => toggleGenre(g)}
                    style={{
                      padding: "8px 16px",
                      borderRadius: "var(--radius-full)",
                      fontSize: "0.85rem",
                      fontWeight: 600,
                      cursor: "pointer",
                      border: "1px solid",
                      background: isSelected ? "linear-gradient(135deg, rgba(99, 102, 241, 0.3), rgba(139, 92, 246, 0.3))" : "rgba(255, 255, 255, 0.04)",
                      borderColor: isSelected ? "var(--accent-purple)" : "var(--border-subtle)",
                      color: isSelected ? "#ffffff" : "var(--text-secondary)",
                      transition: "all 0.15s ease",
                    }}
                  >
                    {isSelected ? `✓ ${g}` : g}
                  </button>
                );
              })}
            </div>
          </div>

          <div style={{ display: "flex", justifyContent: "flex-end" }}>
            <button className="btn btn-primary" onClick={handleProceedToRating} style={{ padding: "12px 28px" }}>
              Next: Rate Movies <ArrowRight size={16} />
            </button>
          </div>
        </div>
      )}

      {/* Step 2: Rate Sample Movies */}
      {step === 2 && (
        <div className="glass-panel animate-fade-in" style={{ padding: 36, borderRadius: "var(--radius-lg)" }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", marginBottom: 24 }}>
            <div>
              <h2 style={{ fontSize: "1.6rem", marginBottom: 6 }}>
                Rate at Least 3 Movies
              </h2>
              <p style={{ color: "var(--text-secondary)", fontSize: "0.9rem" }}>
                These ratings calibrate your user embedding vector against the MovieLens model.
              </p>
            </div>
            <div
              style={{
                padding: "6px 14px",
                borderRadius: "var(--radius-full)",
                background: Object.keys(ratings).length >= 3 ? "rgba(16, 185, 129, 0.2)" : "rgba(239, 68, 68, 0.2)",
                color: Object.keys(ratings).length >= 3 ? "#34d399" : "#f87171",
                fontWeight: 700,
                fontSize: "0.82rem",
              }}
            >
              {Object.keys(ratings).length}/3 minimum rated
            </div>
          </div>

          <div style={{ display: "flex", flexDirection: "column", gap: 12, marginBottom: 32 }}>
            {candidateMovies.map((movie) => {
              const currentR = ratings[movie.movieId] || 0;
              return (
                <div
                  key={movie.movieId}
                  style={{
                    padding: "14px 18px",
                    borderRadius: "var(--radius-md)",
                    background: "rgba(255, 255, 255, 0.03)",
                    border: "1px solid var(--border-subtle)",
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "space-between",
                  }}
                >
                  <div>
                    <div style={{ fontWeight: 700, fontSize: "1.05rem", color: "var(--text-primary)" }}>
                      {movie.clean_title}
                    </div>
                    <div style={{ fontSize: "0.78rem", color: "var(--text-muted)", marginTop: 2 }}>
                      {movie.release_year} • {movie.genres.join(", ")}
                    </div>
                  </div>

                  <StarRating
                    rating={currentR}
                    onRatingChange={(r) => handleRateMovie(movie.movieId, r)}
                    size={24}
                  />
                </div>
              );
            })}
          </div>

          <div style={{ display: "flex", justifyContent: "space-between" }}>
            <button className="btn btn-secondary" onClick={() => setStep(1)}>
              Back
            </button>
            <button
              className="btn btn-primary"
              onClick={handleFinalSubmit}
              disabled={isSubmitting || Object.keys(ratings).length < 3}
              style={{ padding: "12px 28px" }}
            >
              {isSubmitting ? (
                "Constructing Embedding Profile..."
              ) : (
                <>
                  <CheckCircle2 size={18} /> Complete Onboarding
                </>
              )}
            </button>
          </div>
        </div>
      )}
    </div>
  );
};
