import { NextRequest } from "next/server";

async function forward(
  req: NextRequest,
  ctx: { params: Promise<{ path: string[] }> },
) {
  const { path } = await ctx.params;
  const base = process.env.API_ORIGIN || "http://127.0.0.1:8100";
  const url = new URL(base);
  url.pathname = "/" + path.map(encodeURIComponent).join("/");
  url.search = req.nextUrl.search;
  try {
    const response = await fetch(url, {
      method: req.method,
      cache: "no-store",
      headers: { "Content-Type": "application/json" },
      body: req.method === "POST" ? await req.text() : undefined,
      signal: AbortSignal.timeout(20000),
    });
    return new Response(response.body, {
      status: response.status,
      headers: {
        "Content-Type": "application/json",
        "Cache-Control": "no-store",
      },
    });
  } catch {
    return Response.json(
      { detail: "The recommendation service is unavailable." },
      { status: 503 },
    );
  }
}
export { forward as GET, forward as POST };
