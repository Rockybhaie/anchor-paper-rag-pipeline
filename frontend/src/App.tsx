import { useEffect, useState } from "react";
import { api } from "./api";
import Home from "./pages/Home";
import PaperPage from "./pages/PaperPage";
import { go, useRoute } from "./router";
import MonitorDrawer from "./ui/MonitorDrawer";

/** The free API host sleeps when idle; this waits for it, saying why instead of failing. */
function useServer(): "waking" | "up" | "down" {
  const [state, setState] = useState<"waking" | "up" | "down">("waking");
  useEffect(() => {
    let tries = 0;
    let stop = false;
    const knock = () =>
      api.health().then(
        () => !stop && setState("up"),
        () => {
          if (stop) return;
          if (++tries > 20) setState("down");
          else setTimeout(knock, 4000);
        },
      );
    knock();
    return () => {
      stop = true;
    };
  }, []);
  return state;
}

export default function App() {
  const route = useRoute();
  const server = useServer();
  const [drawer, setDrawer] = useState(false);

  return (
    <>
      <nav className="topbar">
        <a className="wordmark" href="#/" onClick={() => go({ page: "home" })}>
          <img src="/favicon.svg" width={22} height={22} alt="" /> Anchor
        </a>
        <div className="row">
          <button className="pill" onClick={() => setDrawer(true)}>
            <span className="dot" style={{ background: server === "up" ? "var(--ok)" : "var(--muted)" }} /> Monitoring
          </button>
          <a className="pill" href="https://github.com/Rockybhaie/anchor-paper-rag-pipeline" target="_blank" rel="noreferrer">
            Code
          </a>
        </div>
      </nav>
      {server === "up" ? (
        route.page === "home" ? <Home /> : <PaperPage key={route.id + (route.job ?? "")} id={route.id} jobId={route.job} />
      ) : (
        <div className="waking">
          <div className="fade-up">
            <div className={server === "waking" ? "ring" : ""} />
            <div className="display" style={{ fontSize: 24 }}>
              {server === "waking" ? "Waking the server" : "The server is not answering"}
            </div>
            <div className="small steel" style={{ maxWidth: 360, margin: "6px auto 0" }}>
              {server === "waking"
                ? "The free host sleeps when nobody is using it. It takes up to a minute to start."
                : "Please try again in a minute."}
            </div>
          </div>
        </div>
      )}
      {drawer && (
        <>
          <div className="scrim" onClick={() => setDrawer(false)} />
          <MonitorDrawer onClose={() => setDrawer(false)} />
        </>
      )}
    </>
  );
}
