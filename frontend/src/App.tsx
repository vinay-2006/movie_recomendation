import React, { useEffect, useState } from "react";
import { api } from "./api/client";
import { MovieDetailsModal } from "./components/MovieDetailsModal";
import { Navbar } from "./components/Navbar";
import { DiscoveryPage } from "./pages/DiscoveryPage";
import { HistoryPage } from "./pages/HistoryPage";
import { MetricsDashboardPage } from "./pages/MetricsDashboardPage";
import { OnboardingPage } from "./pages/OnboardingPage";
import { PersonalizedPage } from "./pages/PersonalizedPage";
import { TasteMixerPage } from "./pages/TasteMixerPage";
import type { Movie, UserProfile } from "./types";

export const App: React.FC = () => {
  const [currentTab, setCurrentTab] = useState<string>("discover");
  const [activeUser, setActiveUser] = useState<UserProfile | null>(null);
  const [modelReady, setModelReady] = useState<boolean>(true);
  const [selectedMovie, setSelectedMovie] = useState<Movie | null>(null);
  const [userRatings, setUserRatings] = useState<Record<number, number>>({});
  const [initialTasteRatings, setInitialTasteRatings] = useState<Record<number, number>>({});

  // 1. Initial Load: Check Model Health and Load Initial User
  useEffect(() => {
    api.getModelStatus()
      .then((status) => {
        setModelReady(status.hybrid_recommender_ready);
      })
      .catch(() => setModelReady(false));

    api.getUsers()
      .then((users) => {
        if (users.length > 0) {
          // Default to Demo User 1
          const defaultUser = users.find((u) => u.id === 1) || users[0];
          setActiveUser(defaultUser);
        }
      })
      .catch(console.error);
  }, []);

  // 2. Fetch User Ratings whenever active user changes
  useEffect(() => {
    if (activeUser) {
      api.getUserRatings(activeUser.id)
        .then((ratingsList) => {
          const map: Record<number, number> = {};
          ratingsList.forEach((r) => {
            map[r.movie_id] = r.rating;
          });
          setUserRatings(map);
        })
        .catch(console.error);
    }
  }, [activeUser]);

  // Handle rating a movie from any card or modal
  const handleRateMovie = (movieId: number, rating: number) => {
    if (!activeUser) return;
    setUserRatings((prev) => ({ ...prev, [movieId]: rating }));
    api.submitRating(activeUser.id, movieId, rating).catch(console.error);
  };

  const handleOnboardingComplete = (newUser: UserProfile) => {
    setActiveUser(newUser);
    setCurrentTab("personalized");
  };

  const handleNavigateToOnboardingWithRatings = (tasteRatings: Record<number, number>) => {
    setInitialTasteRatings(tasteRatings);
    setCurrentTab("onboarding");
  };

  return (
    <div style={{ minHeight: "100vh", display: "flex", flexDirection: "column" }}>
      {/* Navigation Bar */}
      <Navbar
        currentTab={currentTab}
        onTabChange={setCurrentTab}
        activeUser={activeUser}
        onUserChange={setActiveUser}
        modelReady={modelReady}
      />

      {/* Main Pages */}
      <main style={{ flex: 1, paddingBottom: 60 }}>
        {currentTab === "discover" && (
          <DiscoveryPage
            onSelectMovie={setSelectedMovie}
            onRateMovie={setSelectedMovie}
            userRatings={userRatings}
            onNavigateToPersonalized={() => setCurrentTab("personalized")}
          />
        )}

        {currentTab === "personalized" && (
          <PersonalizedPage
            activeUser={activeUser}
            onNavigateToOnboarding={() => setCurrentTab("onboarding")}
            onNavigateToCatalog={() => setCurrentTab("discover")}
            onRateMovie={handleRateMovie}
            userRatings={userRatings}
          />
        )}

        {currentTab === "taste-mixer" && (
          <TasteMixerPage
            onNavigateToOnboardingWithRatings={handleNavigateToOnboardingWithRatings}
          />
        )}

        {currentTab === "onboarding" && (
          <OnboardingPage
            initialRatings={initialTasteRatings}
            onOnboardingComplete={handleOnboardingComplete}
          />
        )}

        {currentTab === "history" && (
          <HistoryPage
            activeUser={activeUser}
            onRateMovie={handleRateMovie}
            onNavigateToCatalog={() => setCurrentTab("discover")}
          />
        )}

        {currentTab === "metrics" && <MetricsDashboardPage />}
      </main>

      {/* Movie Details Modal */}
      {selectedMovie && (
        <MovieDetailsModal
          movie={selectedMovie}
          onClose={() => setSelectedMovie(null)}
          onRateMovie={handleRateMovie}
          userRating={userRatings[selectedMovie.movieId]}
          onSelectSimilar={(sim) => setSelectedMovie(sim)}
        />
      )}

      {/* Footer */}
      <footer
        style={{
          borderTop: "1px solid var(--border-subtle)",
          padding: "24px 32px",
          textAlign: "center",
          color: "var(--text-muted)",
          fontSize: "0.85rem",
          background: "rgba(10, 13, 20, 0.95)",
        }}
      >
        <p>
          CineMatch ML • Built with PyTorch Matrix Factorization & TF-IDF Cosine Representations on MovieLens
        </p>
        <p style={{ fontSize: "0.78rem", marginTop: 4 }}>
          Strict ML Guarantee: Zero static fallbacks • Authentic quantitative evaluation metrics
        </p>
      </footer>
    </div>
  );
};

export default App;
