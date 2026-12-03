"use client";
import { useEffect, useState } from "react";
import {
  BarChart,
  Bar,
  Cell,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  CartesianGrid,
} from "recharts";
import { FlaskConical } from "lucide-react";
import { api, label, Report } from "./lib";
export default function Lab() {
  const [r, setR] = useState<Report>(),
    [error, setError] = useState(""),
    [group, setGroup] = useState("all"),
    [part, setPart] = useState<"validation" | "test">("test");
  useEffect(() => {
    api<Report>("evaluation")
      .then(setR)
      .catch((e) => setError(e.message));
  }, []);
  if (!r) return <div className="empty">{error || "Loading evaluation…"}</div>;
  const stats = r[part][group],
    rows = Object.entries(stats).map(([method, s]) => ({
      method,
      name: label(method),
      ...s,
    }));
  return (
    <section className="lab">
      <div className="eyebrow accent">
        <FlaskConical size={15} /> OFFLINE EVALUATION
      </div>
      <h1>Model lab</h1>
      <p>
        Compare every method on the same chronological holdout and eligible
        catalog.
      </p>
      <div className="statgrid">
        {[
          ["Active ranker", label(r.selected)],
          ["Eligible catalog", r.eligible_movies.toLocaleString() + " films"],
          ["Evaluation cases", String(stats[r.selected].cases)],
        ].map(([k, v]) => (
          <div key={k}>
            <small>{k}</small>
            <strong>{v}</strong>
          </div>
        ))}
      </div>
      <div className="labfilters">
        <label>
          Window
          <select
            value={part}
            onChange={(e) => setPart(e.target.value as "validation" | "test")}
          >
            <option value="test">Test</option>
            <option value="validation">Validation</option>
          </select>
        </label>
        <label>
          Viewer cohort
          <select value={group} onChange={(e) => setGroup(e.target.value)}>
            {["all", "established", "sparse", "cold"].map((g) => (
              <option key={g}>{g}</option>
            ))}
          </select>
        </label>
      </div>
      <h2>Ranking quality</h2>
      <p>NDCG@10 gives more credit when relevant films appear near the top.</p>
      <div className="chart">
        <ResponsiveContainer width="100%" height={250}>
          <BarChart
            data={rows}
            margin={{ top: 18, right: 12, bottom: 5, left: -15 }}
          >
            <CartesianGrid vertical={false} stroke="#e8e2d9" />
            <XAxis dataKey="name" tick={{ fontSize: 11 }} />
            <YAxis tick={{ fontSize: 12 }} />
            <Tooltip formatter={(v) => Number(v).toFixed(4)} />
            <Bar dataKey="ndcg_10" name="NDCG@10" radius={[3, 3, 0, 0]}>
              {rows.map((x) => (
                <Cell
                  key={x.method}
                  fill={x.method === r.selected ? "#bf462e" : "#968877"}
                />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
      <div className="tablewrap">
        <table>
          <thead>
            <tr>
              <th>Method</th>
              <th>Candidate Recall@100</th>
              <th>Recall@10</th>
              <th>NDCG@10</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((x) => (
              <tr key={x.method}>
                <td>
                  {x.name}
                  {x.method === r.selected && (
                    <span className="tag">Active</span>
                  )}
                </td>
                {[x.candidate_recall_100, x.recall_10, x.ndcg_10].map(
                  (v, i) => (
                    <td key={i}>{v?.toFixed(4) ?? "—"}</td>
                  ),
                )}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="methodnote">
        Established viewers have rated at least five films. Sparse viewers have
        rated one to four. Cold viewers have no prior ratings or stated genres.
        Validation NDCG@10 selects the deployed ranker.
      </p>
    </section>
  );
}
