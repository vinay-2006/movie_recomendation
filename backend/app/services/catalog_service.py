"""
Catalog Service for Movie Search, Filtering, and Lookup.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd
from backend.app.config import settings
from backend.app.schemas.schemas import MovieOut, MoviePagination


class CatalogService:
    def __init__(self, data_path: Optional[Path] = None):
        self.data_path = data_path or (settings.DATA_DIR / "processed" / "movies_processed.csv")
        self.movies_df: pd.DataFrame = pd.DataFrame()
        self.movies_dict: Dict[int, MovieOut] = {}
        self.genres_list: List[str] = []
        self._load_catalog()

    def _load_catalog(self) -> None:
        if not self.data_path.exists():
            return

        self.movies_df = pd.read_csv(self.data_path)
        all_genres = set()
        self.movies_dict = {}

        for _, row in self.movies_df.iterrows():
            mid = int(row["movieId"])
            g_str = str(row.get("genres", ""))
            genres = [g.strip() for g in g_str.split("|") if g.strip() and g != "(no genres listed)"]
            all_genres.update(genres)

            tags = [t for t in str(row.get("tags_clean", "")).split() if t]

            movie = MovieOut(
                movieId=mid,
                title=str(row["title"]),
                clean_title=str(row.get("clean_title", row["title"])),
                release_year=str(row.get("release_year", "Unknown")),
                genres=genres,
                genres_str=g_str,
                tags=tags,
                avg_rating=float(row.get("avg_rating", 0.0)),
                rating_count=int(row.get("rating_count", 0)),
            )
            self.movies_dict[mid] = movie

        self.genres_list = sorted(list(all_genres))

    def get_by_id(self, movie_id: int) -> Optional[MovieOut]:
        return self.movies_dict.get(movie_id)

    def get_genres(self) -> List[str]:
        return self.genres_list

    def search(
        self,
        query: Optional[str] = None,
        genre: Optional[str] = None,
        year: Optional[str] = None,
        sort_by: str = "popularity",  # 'popularity', 'rating', 'year', 'title'
        page: int = 1,
        page_size: int = 20,
    ) -> MoviePagination:
        items = list(self.movies_dict.values())

        if query:
            q = query.lower().strip()
            items = [m for m in items if q in m.title.lower() or q in m.clean_title.lower() or any(q in t.lower() for t in m.tags)]

        if genre and genre != "All":
            items = [m for m in items if genre in m.genres]

        if year and year != "All":
            items = [m for m in items if m.release_year == year]

        # Sorting
        if sort_by == "popularity":
            items.sort(key=lambda m: (m.rating_count, m.avg_rating), reverse=True)
        elif sort_by == "rating":
            items.sort(key=lambda m: (m.avg_rating, m.rating_count), reverse=True)
        elif sort_by == "year":
            items.sort(key=lambda m: m.release_year if m.release_year.isdigit() else "0000", reverse=True)
        elif sort_by == "title":
            items.sort(key=lambda m: m.clean_title.lower())

        total = len(items)
        total_pages = max(1, (total + page_size - 1) // page_size)
        start = (page - 1) * page_size
        end = start + page_size
        paged_items = items[start:end]

        return MoviePagination(
            total=total,
            page=page,
            page_size=page_size,
            total_pages=total_pages,
            items=paged_items,
        )


catalog_service = CatalogService()
