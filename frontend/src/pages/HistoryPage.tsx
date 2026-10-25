import React, { useEffect, useState } from "react";
import { Film, History } from "lucide-react";
import { api } from "../api/client";
import { StarRating } from "../components/StarRating";
import type { UserProfile, UserRating } from "../types";

interface HistoryPageProps {
  activeUser: UserProfile | null;
  onRateMovie: (movieId: number, rating: number) => void;
  onNavigateToCatalog: () => void;
}

export const HistoryPage: React.FC<HistoryPageProps> = ({
  activeUser,
  onRateMovie,
  onNavigateToCatalog,
}) => {
  const [ratings, setRatings] = useState<UserRating[]>([]);
  const [loading, setLoading] = useState(true);

  const fetchHistory = () => {
    if (!activeUser) return;
    setLoading(true);
    api.getUserRatings(activeUser.id)
      .then((data) => {
        setRatings(data);
        setLoading(false);
      })
      .catch((err) => {
        console.error(err);
        setLoading(false);
      });
  };

  useEffect(() => {
    fetchHistory();
  }, [activeUser]);

  const handleUpdateRating = (movieId: number, newRating: number) => {
    onRateMovie(movieId, newRating);
    setRatings((prev) =>
      prev.map((r) => (r.movie_id === movieId ? { ...r, rating: newRating } : r))
    );
  };

  // Compute distribution
  const avgGiven = ratings.length > 0
    ? (ratings.reduce((acc, r) => acc + r.rating, 0) / ratings.length).toFixed(2)
    : "0.0";

  return (
    <div style={{ maxWidth: 1000, margin: "0 auto", padding: "30px 24px" }}>
      {/* Header */}
      <div
        className="glass-panel"
        style={{
          padding: 28,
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
              width: 48,
              height: 48,
              borderRadius: "50%",
              background: "linear-gradient(135deg, #06b6d4, #3b82f6)",
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
            }}
          >
            <History size={24} color="#ffffff" />
          </div>
          <div>
            <h2 style={{ fontSize: "1.4rem" }}>
              Rating History: {activeUser?.username}
            </h2>
            <p style={{ fontSize: "0.88rem", color: "var(--text-muted)" }}>
              {ratings.length} movies evaluated • Average rating given: {avgGiven} / 5.0
            </p>
          </div>
        </div>

        <button className="btn btn-outline" onClick={onNavigateToCatalog}>
          Rate More Movies
        </button>
      </div>

      {/* Ratings List */}
      {loading ? (
        <div style={{ textAlign: "center", padding: "60px 0", color: "var(--text-muted)" }}>
          Loading user rating records...
        </div>
      ) : ratings.length > 0 ? (
        <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          {ratings.map((item) => (
            <div
              key={item.movie_id}
              className="glass-panel"
              style={{
                padding: "16px 20px",
                borderRadius: "var(--radius-md)",
                display: "flex",
                alignItems: "center",
                justifyContent: "space-between",
              }}
            >
              <div>
                <div style={{ fontWeight: 700, fontSize: "1.05rem", color: "var(--text-primary)" }}>
                  {item.title}
                </div>
                <div style={{ fontSize: "0.8rem", color: "var(--text-muted)", marginTop: 2 }}>
                  Released: {item.release_year} • {item.genres.join(", ")}
                </div>
              </div>

              <div style={{ display: "flex", alignItems: "center", gap: 16 }}>
                <StarRating
                  rating={item.rating}
                  onRatingChange={(r) => handleUpdateRating(item.movie_id, r)}
                  size={20}
                />
              </div>
            </div>
          ))}
        </div>
      ) : (
        <div
          className="glass-panel"
          style={{ padding: 48, textAlign: "center", color: "var(--text-muted)" }}
        >
          <Film size={40} style={{ margin: "0 auto 12px", opacity: 0.4 }} />
          <p style={{ fontSize: "1rem", marginBottom: 16 }}>
            No ratings recorded for this profile yet.
          </p>
          <button className="btn btn-primary" onClick={onNavigateToCatalog}>
            Browse Catalog to Rate Movies
          </button>
        </div>
      )}
    </div>
  );
};
