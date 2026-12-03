CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE users (id integer PRIMARY KEY CHECK (id > 0));
CREATE TABLE movies (
    id integer PRIMARY KEY CHECK (id > 0), title text NOT NULL,
    genres text[] NOT NULL, metadata_vec vector(128) NOT NULL
);
CREATE INDEX movies_metadata_hnsw ON movies USING hnsw (metadata_vec vector_cosine_ops);
CREATE TABLE interactions (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    user_id integer NOT NULL REFERENCES users, movie_id integer NOT NULL REFERENCES movies,
    rating numeric(2,1) NOT NULL CHECK (rating BETWEEN 0.5 AND 5 AND mod(rating, 0.5) = 0),
    ts bigint NOT NULL CHECK (ts >= 0),
    source text NOT NULL, event_key text NOT NULL,
    UNIQUE(source, event_key)
);
CREATE INDEX interactions_user_time ON interactions(user_id, ts, id);
CREATE INDEX interactions_movie ON interactions(movie_id);
CREATE TABLE model_runs (
    version text PRIMARY KEY, created_at timestamptz NOT NULL DEFAULT now(),
    cutoff bigint NOT NULL, selection text NOT NULL, metadata jsonb NOT NULL
);
CREATE TABLE catalog_state (id integer PRIMARY KEY, revision bigint NOT NULL);
INSERT INTO catalog_state VALUES (1,0);
CREATE FUNCTION bump_catalog_revision() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN UPDATE catalog_state SET revision=revision+1 WHERE id=1; RETURN NULL; END;
$$;
CREATE TRIGGER catalog_changed AFTER INSERT OR UPDATE OR DELETE ON movies
FOR EACH STATEMENT EXECUTE FUNCTION bump_catalog_revision();
