import "./style.css";
import type { Metadata } from "next";
export const metadata: Metadata = {
  title: "CineRank — Screening Room",
  description:
    "Discover films with an explainable two-stage recommendation engine.",
};
export default function Layout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
