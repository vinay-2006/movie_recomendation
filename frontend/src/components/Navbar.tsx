import React, { useEffect, useState } from "react";
import {
  BrainCircuit,
  Compass,
  History,
  Layers,
  Sparkles,
  Sliders,
  UserCheck,
  UserPlus,
} from "lucide-react";
import { api } from "../api/client";
import type { UserProfile } from "../types";

interface NavbarProps {
  currentTab: string;
  onTabChange: (tab: string) => void;
  activeUser: UserProfile | null;
  onUserChange: (user: UserProfile) => void;
  modelReady: boolean;
}

export const Navbar: React.FC<NavbarProps> = ({
  currentTab,
  onTabChange,
  activeUser,
  onUserChange,
  modelReady,
}) => {
  const [users, setUsers] = useState<UserProfile[]>([]);
  const [dropdownOpen, setDropdownOpen] = useState(false);

  useEffect(() => {
    api.getUsers().then(setUsers).catch(console.error);
  }, []);

  return (
    <nav className="navbar">
      {/* Brand */}
      <div
        style={{ display: "flex", alignItems: "center", gap: 12, cursor: "pointer" }}
        onClick={() => onTabChange("discover")}
      >
        <div
          style={{
            width: 40,
            height: 40,
            borderRadius: 12,
            background: "linear-gradient(135deg, #6366f1, #8b5cf6)",
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            boxShadow: "0 0 20px rgba(139, 92, 246, 0.4)",
          }}
        >
          <BrainCircuit size={22} color="#ffffff" />
        </div>
        <div>
          <span style={{ fontSize: "1.25rem", fontWeight: 800, letterSpacing: "-0.03em" }}>
            Cine<span className="gradient-text">Match</span>
          </span>
          <span
            style={{
              display: "block",
              fontSize: "0.68rem",
              color: "var(--text-muted)",
              letterSpacing: "0.08em",
              textTransform: "uppercase",
              fontWeight: 600,
            }}
          >
            ML Recommendation Engine
          </span>
        </div>
      </div>

      {/* Nav tabs */}
      <div className="nav-links">
        <button
          className={`nav-item ${currentTab === "discover" ? "active" : ""}`}
          onClick={() => onTabChange("discover")}
        >
          <Compass size={17} />
          Catalog
        </button>
        <button
          className={`nav-item ${currentTab === "personalized" ? "active" : ""}`}
          onClick={() => onTabChange("personalized")}
        >
          <Sparkles size={17} />
          For You
        </button>
        <button
          className={`nav-item ${currentTab === "taste-mixer" ? "active" : ""}`}
          onClick={() => onTabChange("taste-mixer")}
        >
          <Sliders size={17} />
          Taste Mixer
        </button>
        <button
          className={`nav-item ${currentTab === "onboarding" ? "active" : ""}`}
          onClick={() => onTabChange("onboarding")}
        >
          <UserPlus size={17} />
          Onboard User
        </button>
        <button
          className={`nav-item ${currentTab === "history" ? "active" : ""}`}
          onClick={() => onTabChange("history")}
        >
          <History size={17} />
          Ratings
        </button>
        <button
          className={`nav-item ${currentTab === "metrics" ? "active" : ""}`}
          onClick={() => onTabChange("metrics")}
        >
          <Layers size={17} />
          Model Metrics
        </button>
      </div>

      {/* User profile & Model indicator */}
      <div style={{ display: "flex", alignItems: "center", gap: 14 }}>
        {/* Model status pill */}
        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: 6,
            fontSize: "0.78rem",
            padding: "5px 12px",
            borderRadius: "var(--radius-full)",
            background: modelReady ? "rgba(16, 185, 129, 0.12)" : "rgba(239, 68, 68, 0.12)",
            border: `1px solid ${modelReady ? "rgba(16, 185, 129, 0.3)" : "rgba(239, 68, 68, 0.3)"}`,
            color: modelReady ? "#34d399" : "#f87171",
          }}
        >
          <span
            style={{
              width: 7,
              height: 7,
              borderRadius: "50%",
              backgroundColor: modelReady ? "#10b981" : "#ef4444",
              display: "inline-block",
            }}
          />
          {modelReady ? "PyTorch & TF-IDF Active" : "Models Not Loaded"}
        </div>

        {/* User Switcher */}
        <div style={{ position: "relative" }}>
          <button
            className="user-badge"
            onClick={() => setDropdownOpen(!dropdownOpen)}
            style={{
              background: "rgba(255, 255, 255, 0.05)",
              border: "1px solid var(--border-subtle)",
              color: "var(--text-primary)",
              fontFamily: "var(--font-heading)",
              fontSize: "0.85rem",
              fontWeight: 600,
            }}
          >
            <UserCheck size={16} color="#8b5cf6" />
            <span>{activeUser ? activeUser.username : "Select User"}</span>
            <span style={{ fontSize: "0.68rem", color: "var(--text-muted)" }}>▼</span>
          </button>

          {dropdownOpen && (
            <div
              className="glass-panel"
              style={{
                position: "absolute",
                top: "120%",
                right: 0,
                width: 280,
                zIndex: 60,
                padding: 8,
                borderRadius: "var(--radius-md)",
                boxShadow: "0 15px 35px rgba(0,0,0,0.7)",
              }}
            >
              <div
                style={{
                  padding: "6px 12px",
                  fontSize: "0.72rem",
                  color: "var(--text-muted)",
                  fontWeight: 600,
                  textTransform: "uppercase",
                  letterSpacing: "0.05em",
                }}
              >
                Switch Active User
              </div>
              <div style={{ maxHeight: 240, overflowY: "auto" }}>
                {users.map((u) => (
                  <div
                    key={u.id}
                    onClick={() => {
                      onUserChange(u);
                      setDropdownOpen(false);
                    }}
                    style={{
                      padding: "8px 12px",
                      borderRadius: "var(--radius-sm)",
                      cursor: "pointer",
                      background: activeUser?.id === u.id ? "rgba(139, 92, 246, 0.2)" : "transparent",
                      color: activeUser?.id === u.id ? "#ffffff" : "var(--text-secondary)",
                      display: "flex",
                      alignItems: "center",
                      justifyContent: "space-between",
                      fontSize: "0.85rem",
                      transition: "background 0.15s ease",
                    }}
                  >
                    <div>
                      <div style={{ fontWeight: 600 }}>{u.username}</div>
                      <div style={{ fontSize: "0.72rem", color: "var(--text-muted)" }}>
                        ID: {u.id} • {u.ratings_count} ratings
                      </div>
                    </div>
                    {u.is_custom && (
                      <span
                        style={{
                          fontSize: "0.68rem",
                          padding: "2px 6px",
                          borderRadius: 4,
                          background: "rgba(6, 182, 212, 0.2)",
                          color: "#38bdf8",
                        }}
                      >
                        Custom
                      </span>
                    )}
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>
    </nav>
  );
};
