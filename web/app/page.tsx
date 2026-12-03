"use client";
import { useEffect, useState } from "react";
import {
  Clapperboard,
  Compass,
  FlaskConical,
  History,
  SlidersHorizontal,
  ChevronDown,
  Layers3,
  UserRound,
  Film,
  LayoutGrid,
  List,
  ScanLine,
  Star,
  Plus,
  Check,
  ChevronRight,
  Settings2,
  Orbit,
  GalleryHorizontalEnd,
  LoaderCircle,
} from "lucide-react";
import { motion } from "framer-motion";
import {
  api,
  artwork,
  Demo,
  Feed,
  Film as Movie,
  label,
  title,
  year,
} from "./lib";
import Dialog from "./dialog";
import Lab from "./lab";

const viewerName = (id: number, isNew: boolean) =>
  isNew ? "New viewer" : "Viewer " + String(id).padStart(3, "0");
const newId = () =>
  1_000_000 + (crypto.getRandomValues(new Uint32Array(1))[0] % 1_900_000_000);

function Detail({
  movie,
  uid,
  onSave,
  close,
}: {
  movie: Movie;
  uid: number;
  onSave: () => void;
  close: () => void;
}) {
  const [rating, setRating] = useState("4"),
    [similar, setSimilar] = useState<Movie[]>([]),
    [error, setError] = useState(""),
    [busy, setBusy] = useState(false),
    [choice, setChoice] = useState(movie);
  const [key, setKey] = useState(() => crypto.randomUUID());
  useEffect(() => {
    let live = true;
    setSimilar([]);
    setError("");
    api<{ items: Movie[] }>("items/" + choice.id + "/similar?limit=3")
      .then((v) => {
        if (live) setSimilar(v.items);
      })
      .catch((e) => {
        if (live) setError(e.message);
      });
    return () => {
      live = false;
    };
  }, [choice.id]);
  async function save() {
    setBusy(true);
    setError("");
    try {
      await api("interactions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          user_id: uid,
          movie_id: choice.id,
          rating: Number(rating),
          request_id: key,
        }),
      });
      onSave();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }
  return (
    <Dialog title="Film details" close={close}>
      <img
        className="detail-art"
        src={artwork(choice)}
        alt="Original editorial film artwork"
      />
      <div className="film-meta">
        {year(choice)} <span> / </span> {choice.genres.join(" · ")}
      </div>
      <h3 className="detail-title">{title(choice)}</h3>
      <p>{choice.reason}</p>
      {choice.sources && (
        <div className="sources">
          {choice.sources.map((s) => (
            <span key={s}>{s}</span>
          ))}
        </div>
      )}
      <div className="rate">
        <label>
          Your rating
          <select
            value={rating}
            onChange={(e) => {
              setRating(e.target.value);
              setKey(crypto.randomUUID());
            }}
          >
            {Array.from({ length: 10 }, (_, i) => (i + 1) / 2).map((v) => (
              <option key={v} value={v}>
                {v} / 5
              </option>
            ))}
          </select>
        </label>
        <button className="primary" disabled={busy} onClick={save}>
          <Star size={15} />
          {busy ? "Saving…" : "Save rating"}
        </button>
      </div>
      <h4>Similar films</h4>
      <div className="similar">
        {similar.map((f) => (
          <button
            key={f.id}
            onClick={() => {
              setChoice(f);
              setKey(crypto.randomUUID());
            }}
          >
            {title(f)}
            <ChevronRight size={15} />
          </button>
        ))}
      </div>
      {error && <p role="alert">{error}</p>}
    </Dialog>
  );
}

export default function Home() {
  const [tab, setTab] = useState("Discover"),
    [demo, setDemo] = useState<Demo>(),
    [uid, setUid] = useState(1),
    [prefs, setPrefs] = useState<string[]>([]),
    [ready, setReady] = useState(false);
  const [feed, setFeed] = useState<Feed>(),
    [hist, setHist] = useState<Movie[]>([]),
    [error, setError] = useState(""),
    [busy, setBusy] = useState(true),
    [tick, setTick] = useState(0);
  const [modal, setModal] = useState<"viewer" | "prefs" | null>(null),
    [draft, setDraft] = useState<string[]>([]),
    [detail, setDetail] = useState<Movie | null>(null),
    [filter, setFilter] = useState("All genres"),
    [view, setView] = useState("grid"),
    [limit, setLimit] = useState(8),
    [notice, setNotice] = useState("");
  useEffect(() => {
    try {
      const s = JSON.parse(localStorage.getItem("cinerank-viewer") || "null");
      if (s && Number.isInteger(s.id) && Array.isArray(s.genres)) {
        setUid(s.id);
        setPrefs(s.genres);
      }
    } catch {}
    setReady(true);
  }, []);
  useEffect(() => {
    api<Demo>("demo")
      .then(setDemo)
      .catch((e) => setError(e.message));
  }, [tick]);
  useEffect(() => {
    if (!ready) return;
    localStorage.setItem(
      "cinerank-viewer",
      JSON.stringify({ id: uid, genres: prefs }),
    );
    let live = true;
    setBusy(true);
    setError("");
    const params = new URLSearchParams({ limit: "60" });
    prefs.forEach((g) => params.append("genres", g));
    Promise.all([
      api<Feed>("recommendations/" + uid + "?" + params),
      api<{ items: Movie[] }>("users/" + uid + "/history"),
    ])
      .then(([f, h]) => {
        if (live) {
          setFeed(f);
          setHist(h.items);
        }
      })
      .catch((e) => {
        if (live) setError(e.message);
      })
      .finally(() => {
        if (live) setBusy(false);
      });
    return () => {
      live = false;
    };
  }, [uid, prefs, tick, ready]);
  useEffect(() => {
    if (notice) {
      const t = setTimeout(() => setNotice(""), 4500);
      return () => clearTimeout(t);
    }
  }, [notice]);
  const isNew = !(demo?.users.some((u) => u.id === uid) ?? true),
    name = viewerName(uid, isNew);
  const openPrefs = () => {
    setDraft(prefs);
    setModal("prefs");
  };
  const choose = (id: number) => {
    setUid(id);
    setPrefs([]);
    setFilter("All genres");
    setLimit(8);
    setModal(null);
    setTab("Discover");
    setFeed(undefined);
  };
  const visible = (feed?.items || []).filter(
    (f) => filter === "All genres" || f.genres.includes(filter),
  );
  const nav = [
    { s: "Discover", Icon: Compass },
    { s: "Model lab", Icon: FlaskConical },
    { s: "History", Icon: History },
  ];
  return (
    <>
      <header>
        <div className="shell topbar">
          <button
            className="brand"
            aria-label="CineRank home"
            onClick={() => setTab("Discover")}
          >
            <span className="brandmark">
              <Clapperboard size={23} strokeWidth={1.8} />
            </span>
            CineRank
          </button>
          <nav>
            {nav.map(({ s, Icon }) => (
              <button
                key={s}
                className={tab === s ? "active" : ""}
                onClick={() => setTab(s)}
              >
                <Icon size={16} />
                {s}
              </button>
            ))}
          </nav>
          <div className="topright">
            <span className="online">
              <i className={feed ? "lit" : ""} />
              {feed ? "Engine online" : "Connecting"}
            </span>
            <button className="viewer" onClick={() => setModal("viewer")}>
              <UserRound size={15} />
              {name}
              <ChevronDown size={14} />
            </button>
          </div>
        </div>
      </header>
      <main className="shell">
        {tab === "Discover" && (
          <>
            <section className="hero">
              <div className="hero-content">
                <div className="hero-kicker">
                  <span className="dash" /> PERSONALIZED DISCOVERY
                </div>
                <h1>
                  The Screening <em>Room.</em>
                </h1>
                <p>
                  {feed?.strategy.includes("genre_onboarding")
                    ? "A selection of films shaped by the genres you chose."
                    : feed?.strategy.includes("popularity")
                      ? "Audience favorites to start your viewing history."
                      : "A film selection shaped by your taste and viewing history."}
                </p>
                <button className="hero-button" onClick={openPrefs}>
                  <SlidersHorizontal size={15} />
                  Tune preferences
                </button>
              </div>
              <div className="framecorner a" />
              <div className="framecorner b" />
            </section>
            <div className="statusstrip">
              {[
                {
                  icon: Layers3,
                  k: "Strategy",
                  v: feed ? label(feed.strategy) : "Loading",
                },
                {
                  icon: ScanLine,
                  k: "Candidates",
                  v: feed ? feed.candidate_count + " films" : "—",
                },
                {
                  icon: GalleryHorizontalEnd,
                  k: "Catalog",
                  v: demo ? demo.catalog_size.toLocaleString() + " films" : "—",
                },
              ].map(({ icon: Icon, k, v }) => (
                <div key={k}>
                  <Icon size={17} />
                  <span>{k}</span>
                  <b>{v}</b>
                </div>
              ))}
            </div>
            <section className="feed">
              <div className="section-head">
                <div>
                  <div className="eyebrow accent">
                    <span className="dash" /> DISCOVERY FEED
                  </div>
                  <h2>Recommended for you</h2>
                </div>
                <div className="feedtools">
                  <label className="filter">
                    <Settings2 size={15} />
                    <select
                      value={filter}
                      aria-label="Filter recommendations by genre"
                      onChange={(e) => {
                        setFilter(e.target.value);
                        setLimit(8);
                      }}
                    >
                      <option>All genres</option>
                      {(demo?.genres || []).map((g) => (
                        <option key={g}>{g}</option>
                      ))}
                    </select>
                    <ChevronDown size={13} />
                  </label>
                  <div className="switch">
                    {[
                      { s: "grid", Icon: LayoutGrid },
                      { s: "list", Icon: List },
                    ].map(({ s, Icon }) => (
                      <button
                        key={s}
                        aria-label={s + " view"}
                        aria-pressed={view === s}
                        className={view === s ? "selected" : ""}
                        onClick={() => setView(s)}
                      >
                        <Icon size={16} />
                      </button>
                    ))}
                  </div>
                </div>
              </div>
              {error ? (
                <div className="empty" role="alert">
                  {error}{" "}
                  <button onClick={() => setTick((t) => t + 1)}>Retry</button>
                </div>
              ) : busy ? (
                <div className="empty">
                  <LoaderCircle className="spin" size={21} /> Finding films…
                </div>
              ) : visible.length === 0 ? (
                <div className="empty">
                  {feed?.catalog_size === 0
                    ? "Import a movie catalog to begin."
                    : "No films in this selection match your filter."}
                </div>
              ) : (
                <div
                  className={"filmgrid " + (view === "list" ? "listview" : "")}
                >
                  {visible.slice(0, limit).map((f) => (
                    <motion.button
                      initial={{ opacity: 0, y: 5 }}
                      animate={{ opacity: 1, y: 0 }}
                      transition={{ duration: 0.18 }}
                      className="movie"
                      key={f.id}
                      onClick={() => setDetail(f)}
                    >
                      <div className="still">
                        <img src={artwork(f)} alt="" />
                        <span className="rank">
                          #{String(f.rank).padStart(2, "0")}
                        </span>
                        <span className="card-open">
                          <Plus size={16} />
                        </span>
                      </div>
                      <div className="filmcopy">
                        <div className="film-meta">
                          {year(f) || "Film"} <i />{" "}
                          {f.genres.slice(0, 2).join(" · ")}
                        </div>
                        <h3>{title(f)}</h3>
                        <div className="filmreason">
                          <Orbit size={13} />
                          <span>{f.reason}</span>
                        </div>
                      </div>
                    </motion.button>
                  ))}
                </div>
              )}
              {visible.length > limit && !busy && (
                <button className="load" onClick={() => setLimit((n) => n + 8)}>
                  Show more films <ChevronDown size={15} />
                </button>
              )}
            </section>
          </>
        )}
        {tab === "Model lab" && <Lab />}
        {tab === "History" && (
          <section className="history">
            <div className="eyebrow accent">
              <History size={15} /> VIEWER ACTIVITY
            </div>
            <h1>Rating history</h1>
            <p>
              Recent ratings for {name}. Films you have rated are excluded from
              discovery.
            </p>
            {error && <p role="alert">{error}</p>}
            {hist.length ? (
              <div className="history-list">
                {hist.map((f, i) => (
                  <button
                    key={i}
                    onClick={() =>
                      setDetail({
                        ...f,
                        reason: "Previously rated by this viewer.",
                      })
                    }
                  >
                    <img src={artwork(f)} alt="" />
                    <div>
                      <h3>{title(f)}</h3>
                      <small>
                        {year(f)} · {f.genres.slice(0, 2).join(" · ")}
                      </small>
                    </div>
                    <b>
                      <Star size={14} />
                      {f.rating}
                    </b>
                  </button>
                ))}
              </div>
            ) : (
              <div className="empty">
                Your saved film ratings will appear here.
              </div>
            )}
          </section>
        )}
      </main>
      <footer className="shell">
        <span>
          <Clapperboard size={16} />
          CineRank
        </span>
        <span>MovieLens discovery engine</span>
      </footer>
      {modal === "viewer" && (
        <Dialog title="Viewing profile" close={() => setModal(null)}>
          <p>Choose a MovieLens viewer or start with a fresh profile.</p>
          <div className="profiles">
            {demo?.users.map((u) => (
              <button key={u.id} onClick={() => choose(u.id)}>
                <span>
                  <UserRound size={16} />
                  {viewerName(u.id, false)}
                </span>
                <small>{u.ratings} rated</small>
                {uid === u.id && <Check size={16} />}
              </button>
            ))}
          </div>
          <button
            className="primary"
            onClick={() => {
              choose(newId());
              setDraft([]);
              setModal("prefs");
            }}
          >
            <Plus size={16} />
            Start as a new viewer
          </button>
        </Dialog>
      )}
      {modal === "prefs" && (
        <Dialog title="Tune your preferences" close={() => setModal(null)}>
          <p>
            Select genres for {name}. A new viewer with no selections starts
            with popular films.
          </p>
          <div className="chips">
            {demo?.genres.map((g) => (
              <button
                key={g}
                aria-pressed={draft.includes(g)}
                className={draft.includes(g) ? "on" : ""}
                onClick={() =>
                  setDraft((d) =>
                    d.includes(g) ? d.filter((x) => x !== g) : [...d, g],
                  )
                }
              >
                {draft.includes(g) && <Check size={13} />} {g}
              </button>
            ))}
          </div>
          <button
            className="primary"
            onClick={() => {
              setPrefs(draft);
              setFilter("All genres");
              setLimit(8);
              setModal(null);
              setTab("Discover");
            }}
          >
            Apply preferences
          </button>
        </Dialog>
      )}
      {detail && (
        <Detail
          movie={detail}
          uid={uid}
          close={() => setDetail(null)}
          onSave={() => {
            setDetail(null);
            setTick((k) => k + 1);
            setNotice("Rating saved to your history.");
          }}
        />
      )}
      {notice && (
        <div className="toast" role="status">
          <Check size={16} />
          {notice}
        </div>
      )}
    </>
  );
}
