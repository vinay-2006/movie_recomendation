import React, { useState } from "react";
import { Star } from "lucide-react";

interface StarRatingProps {
  rating: number;
  onRatingChange?: (rating: number) => void;
  readOnly?: boolean;
  size?: number;
}

export const StarRating: React.FC<StarRatingProps> = ({
  rating,
  onRatingChange,
  readOnly = false,
  size = 18,
}) => {
  const [hoverRating, setHoverRating] = useState<number | null>(null);

  const displayRating = hoverRating !== null ? hoverRating : rating;

  return (
    <div style={{ display: "inline-flex", alignItems: "center", gap: 3 }}>
      {[1, 2, 3, 4, 5].map((star) => {
        const isFilled = displayRating >= star;
        const isHalf = displayRating >= star - 0.5 && displayRating < star;

        return (
          <button
            key={star}
            type="button"
            disabled={readOnly}
            onClick={() => onRatingChange && onRatingChange(star)}
            onMouseEnter={() => !readOnly && setHoverRating(star)}
            onMouseLeave={() => !readOnly && setHoverRating(null)}
            style={{
              background: "none",
              border: "none",
              padding: 1,
              cursor: readOnly ? "default" : "pointer",
              display: "flex",
              alignItems: "center",
              transition: "transform 0.15s ease",
            }}
          >
            <Star
              size={size}
              fill={isFilled || isHalf ? "#f59e0b" : "transparent"}
              color={isFilled || isHalf ? "#f59e0b" : "#475569"}
              strokeWidth={1.5}
            />
          </button>
        );
      })}
      {rating > 0 && (
        <span
          style={{
            marginLeft: 6,
            fontSize: "0.85rem",
            fontWeight: 600,
            color: "#fbbf24",
            fontFamily: "var(--font-heading)",
          }}
        >
          {rating.toFixed(1)}
        </span>
      )}
    </div>
  );
};
