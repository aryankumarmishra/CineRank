export type Film = {
  id: number;
  title: string;
  genres: string[];
  rank: number;
  reason: string;
  sources?: string[];
  rating?: number;
  ts?: number;
};
export type Feed = {
  items: Film[];
  strategy: string;
  ranker: string;
  history_count: number;
  candidate_count: number;
  catalog_size: number;
  version: string | null;
};
export type Demo = {
  users: { id: number; ratings: number }[];
  genres: string[];
  catalog_size: number;
  version: string | null;
};
export type Stats = {
  cases: number;
  candidate_recall_100: number;
  recall_10: number;
  ndcg_10: number;
};
export type Report = {
  test: Record<string, Record<string, Stats>>;
  validation: Record<string, Record<string, Stats>>;
  selected: string;
  eligible_movies: number;
  source: string;
  weights: number[];
  test_events: number;
  train_events: number;
  validation_events: number;
};
export const names: Record<string, string> = {
  popularity: "Popularity",
  content: "Content only",
  collaborative: "Two-tower CF",
  weighted: "Weighted hybrid",
  learned: "Neural ranker",
  user_knn: "User neighbors",
  item_knn: "Item neighbors",
  neural_cf: "Neural CF",
  matrix_factorization: "Matrix factorization",
  hybrid: "Hybrid retrieval",
  genre_onboarding: "Genre onboarding",
  empty_catalog: "Empty catalog",
  content_fallback: "Content fallback",
  genre_onboarding_fallback: "Genre onboarding fallback",
  popularity_fallback: "Popularity fallback",
};
export const label = (s: string) => names[s] || s;
export function title(f: Film) {
  return f.title
    .replace(/\s*\(\d{4}\)\s*$/, "")
    .replace(/^(.*), (The|A|An)$/, "$2 $1");
}
export const year = (f: Film) => f.title.match(/\((\d{4})\)\s*$/)?.[1] || "";
export function artwork(f: Film) {
  if ([318, 589, 150, 858].includes(f.id)) return "/art/film-" + f.id + ".webp";
  const g = f.genres;
  const theme = g.includes("Sci-Fi")
    ? "sci-fi"
    : g.includes("Thriller") || g.includes("Crime") || g.includes("Horror")
      ? "noir"
      : g.includes("Romance")
        ? "romance"
        : g.includes("Comedy") || g.includes("Musical")
          ? "comedy"
          : g.includes("Adventure") || g.includes("Action")
            ? "adventure"
            : "drama";
  return "/art/" + theme + ".webp";
}
export async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const r = await fetch("/api/" + path, { cache: "no-store", ...init });
  if (!r.ok) {
    const b = await r.json().catch(() => ({}));
    throw Error(
      typeof b.detail === "string"
        ? b.detail
        : "Request failed (" + r.status + ")",
    );
  }
  return r.json();
}
