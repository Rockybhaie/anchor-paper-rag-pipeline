import { useEffect, useState } from "react";

// Hash routes (#/paper/titans) work on any static host, with no server rewrites.
export type Route = { page: "home" } | { page: "paper"; id: string; job?: string };

function parse(hash: string): Route {
  const [path, query] = hash.replace(/^#/, "").split("?");
  const parts = path.split("/").filter(Boolean);
  if (parts[0] === "paper" && parts[1]) {
    const job = new URLSearchParams(query ?? "").get("job") ?? undefined;
    return { page: "paper", id: decodeURIComponent(parts[1]), job };
  }
  return { page: "home" };
}

export function useRoute(): Route {
  const [route, setRoute] = useState(() => parse(window.location.hash));
  useEffect(() => {
    const update = () => setRoute(parse(window.location.hash));
    window.addEventListener("hashchange", update);
    return () => window.removeEventListener("hashchange", update);
  }, []);
  return route;
}

export function go(route: Route): void {
  window.location.hash =
    route.page === "home" ? "/" : `/paper/${encodeURIComponent(route.id)}${route.job ? `?job=${route.job}` : ""}`;
}
