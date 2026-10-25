import type {
  EvaluationMetrics,
  ModelStatus,
  Movie,
  MoviePagination,
  RecommendationResponse,
  UserProfile,
  UserRating,
} from "../types";

const API_BASE = "http://localhost:8008/api/v1";

async function request<T>(endpoint: string, options: RequestInit = {}): Promise<T> {
  const url = `${API_BASE}${endpoint}`;
  const response = await fetch(url, {
    ...options,
    headers: {
      "Content-Type": "application/json",
      ...(options.headers || {}),
    },
  });

  if (!response.ok) {
    let errorDetail = `HTTP ${response.status}: ${response.statusText}`;
    try {
      const errJson = await response.json();
      if (errJson.detail) errorDetail = errJson.detail;
    } catch {
      // ignore
    }
    throw new Error(errorDetail);
  }

  return response.json();
}

export const api = {
  // Catalog
  getMovies: (params: {
    query?: string;
    genre?: string;
    year?: string;
    sort_by?: string;
    page?: number;
    page_size?: number;
  }) => {
    const searchParams = new URLSearchParams();
    if (params.query) searchParams.append("query", params.query);
    if (params.genre) searchParams.append("genre", params.genre);
    if (params.year) searchParams.append("year", params.year);
    if (params.sort_by) searchParams.append("sort_by", params.sort_by);
    if (params.page) searchParams.append("page", params.page.toString());
    if (params.page_size) searchParams.append("page_size", params.page_size.toString());
    return request<MoviePagination>(`/movies?${searchParams.toString()}`);
  },

  getGenres: () => request<string[]>("/movies/genres"),

  getMovie: (id: number) => request<Movie>(`/movies/${id}`),

  getSimilarMovies: (id: number, top_n: number = 6) =>
    request<Array<{ movie: Movie; similarity_score: number }>>(`/movies/${id}/similar?top_n=${top_n}`),

  // Recommendations
  getUserRecommendations: (
    userId: number,
    top_n: number = 10,
    alpha?: number,
    mode: string = "hybrid"
  ) => {
    const params = new URLSearchParams({
      top_n: top_n.toString(),
      mode,
    });
    if (alpha !== undefined) params.append("alpha", alpha.toString());
    return request<RecommendationResponse>(`/recommendations/users/${userId}?${params.toString()}`);
  },

  getRecommendationsFromSelected: (
    ratings: Record<number, number>,
    top_n: number = 10,
    alpha?: number
  ) =>
    request<RecommendationResponse>("/recommendations/from-movies", {
      method: "POST",
      body: JSON.stringify({ ratings, top_n, alpha }),
    }),

  // Users & Ratings
  getUsers: () => request<UserProfile[]>("/users"),

  getUserProfile: (userId: number) => request<UserProfile>(`/users/${userId}`),

  onboardUser: (username: string, ratings: Record<number, number>) =>
    request<{ message: string; user_id: number; username: string; ratings_count: number }>(
      "/users/onboarding",
      {
        method: "POST",
        body: JSON.stringify({ username, ratings }),
      }
    ),

  getUserRatings: (userId: number) => request<UserRating[]>(`/users/${userId}/ratings`),

  submitRating: (userId: number, movieId: number, rating: number) =>
    request<{ message: string; user_id: number; movie_id: number; rating: number }>(
      `/users/${userId}/ratings`,
      {
        method: "POST",
        body: JSON.stringify({ movie_id: movieId, rating }),
      }
    ),

  // Models
  getModelStatus: () => request<ModelStatus>("/models/status"),

  getEvaluationMetrics: () => request<EvaluationMetrics>("/models/evaluation"),

  triggerRetraining: (epochs: number = 20, dim: number = 32, lr: number = 0.005, adminKey: string = "") =>
    request<{ message: string; status: string; version_info: any }>(
      `/models/train?epochs=${epochs}&dim=${dim}&lr=${lr}`,
      {
        method: "POST",
        headers: { "x-admin-key": adminKey },
      }
    ),
};
