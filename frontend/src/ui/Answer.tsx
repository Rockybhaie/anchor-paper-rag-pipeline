import { Fragment, type ReactNode } from "react";

type Props = { text: string; onCite: (source: number) => void };

/** Bold text and "(Source 2)" or "(Source 1, Source 3)" markers become clickable chips. */
function inline(text: string, onCite: Props["onCite"]): ReactNode[] {
  const parts = text.split(/(\*\*[^*]+\*\*|\((?:Sources?\s*\d+(?:\s*(?:,|and)\s*(?:Source\s*)?\d+)*)\))/g);
  return parts.map((part, i) => {
    if (part.startsWith("**") && part.endsWith("**")) return <b key={i} style={{ fontWeight: 500 }}>{part.slice(2, -2)}</b>;
    if (/^\(Sources?\s*\d/.test(part)) {
      const numbers = [...part.matchAll(/\d+/g)].map((m) => Number(m[0]));
      return (
        <Fragment key={i}>
          {numbers.map((n) => (
            <span key={n} className="cite" title={`Show source ${n}`} onClick={() => onCite(n)}>
              {n}
            </span>
          ))}
        </Fragment>
      );
    }
    return <Fragment key={i}>{part.replace(/\$([^$]+)\$/g, "$1")}</Fragment>;
  });
}

/** A small Markdown subset: paragraphs and bullet lists, which is what the generator writes. */
export default function Answer({ text, onCite }: Props) {
  const blocks: ReactNode[] = [];
  let bullets: string[] = [];
  const flush = () => {
    if (bullets.length)
      blocks.push(
        <ul key={blocks.length}>
          {bullets.map((b, i) => (
            <li key={i}>{inline(b, onCite)}</li>
          ))}
        </ul>,
      );
    bullets = [];
  };
  for (const line of text.split("\n")) {
    const bullet = line.match(/^\s*[*-]\s+(.*)/);
    if (bullet) bullets.push(bullet[1]);
    else {
      flush();
      if (line.trim()) blocks.push(<p key={blocks.length}>{inline(line, onCite)}</p>);
    }
  }
  flush();
  return <div className="answer">{blocks}</div>;
}
