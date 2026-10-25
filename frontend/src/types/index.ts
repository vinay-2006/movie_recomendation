export interface Movie {
  movieId: number;
  title: string;
  clean_title: string;
  release_year: string;
  genres: string[];
  genres_str: string;
  tags: string[];
  avg_rating: number;
  rating_count: number;
}

export interface MoviePagination {
  total: number;
  page: number;
  page_size: number;
  total_pages: number;
  items: Movie[];
}

export interface RecommendationExplanation {
  predicted_rating?: number | null;
  collaborative_score?: number | null;
  content_score?: number | null;
  collaborative_weight: number;
  content_weight: number;
  rationale: string;
  similar_rated_movies: Array<{
    title: string;
    user_rating: number;
    shared_genres: string[];
    shared_tags: string[];
  }>;
}

export interface RecommendationItem {
  movie_id: number;
  title: string;
  clean_title: string;
  release_year: string;
  genres: string[];
  avg_rating: number;
  rating_count: number;
  recommendation_score: number;
  recommendation_mode: string;
  explanation: RecommendationExplanation;
}

export interface RecommendationResponse {
  user_id?: number | null;
  top_n: number;
  recommendation_mode: string;
  model_version: string;
  recommendations: RecommendationItem[];
}

export interface UserProfile {
  id: number;
  username: string;
  created_at: string;
  ratings_count: number;
  is_custom: boolean;
}

export interface UserRating {
  movie_id: number;
  rating: number;
  title: string;
  release_year: string;
  genres: string[];
  avg_rating: number;
}

export interface ModelStatus {
  status: string;
  model_version: string;
  content_model_loaded: boolean;
  collab_model_loaded: boolean;
  hybrid_recommender_ready: boolean;
  dataset_summary?: {
    movie_count: number;
    rating_count: number;
    unique_users: number;
    rating_mean: number;
    rating_std: number;
    genres_count: number;
  };
  version_info?: {
    model_version: string;
    training_timestamp: string;
    content_features: number;
    collaborative_latent_dim: number;
    test_rmse: number;
    test_mae: number;
    hybrid_precision_at_10: number;
    hybrid_ndcg_at_10: number;
    hybrid_catalog_coverage: number;
  };
  train_history?: Array<{
    epoch: number;
    train_loss: number;
    val_rmse: number;
    val_mae: number;
  }>;
}

export interface EvaluationMetrics {
  dataset: string;
  split_strategy: string;
  rating_prediction: {
    test_eval_count: number;
    test_unseen_count: number;
    rmse: number;
    mae: number;
  };
  ranking_evaluation: {
    num_evaluated_users: number;
    catalog_size: number;
    hybrid_model: {
      catalog_coverage: number;
      unique_items_recommended: number;
      k_5: { precision: number; recall: number; ndcg: number; hit_rate: number };
      k_10: { precision: number; recall: number; ndcg: number; hit_rate: number };
      k_20: { precision: number; recall: number; ndcg: number; hit_rate: number };
    };
    popularity_baseline: {
      catalog_coverage: number;
      unique_items_recommended: number;
      k_5: { precision: number; recall: number; ndcg: number; hit_rate: number };
      k_10: { precision: number; recall: number; ndcg: number; hit_rate: number };
      k_20: { precision: number; recall: number; ndcg: number; hit_rate: number };
    };
  };
  model_architecture: {
    collaborative: string;
    content: string;
    hybrid: string;
  };
}
