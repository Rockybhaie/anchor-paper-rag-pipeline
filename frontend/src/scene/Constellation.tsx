import { QuadraticBezierLine } from "@react-three/drei";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import type { PaperRecord } from "../api";
import { ANCHOR_COLOR, FAINT_COLOR, LIT_COLOR, Stage, categoryColor, spherePoints } from "./common";

type Props = { records: PaperRecord[]; onOpen: (id: string) => void };

const CAMERA_Z = 10;
const FOV = 40;
const WIDE = 900;
// Spots as fractions of the screen (0 is the centre, y up), either side of the headline.
const SPOTS: [number, number][] = [
  [-0.34, 0.25], [0.35, 0.27], [-0.37, -0.03], [0.37, 0.0], [-0.33, -0.31], [0.34, -0.29],
];
const MAX_STARS = SPOTS.length;

const grow = new THREE.Vector3();
const sizeOf = (record: PaperRecord) => (record.featured ? 0.36 : 0.3);

/** Pixels per world unit at the depth of the stars, so labels can be placed in plain HTML. */
function pixelsPerUnit(): number {
  return window.innerHeight / (2 * CAMERA_Z * Math.tan(((FOV / 2) * Math.PI) / 180));
}

function useWindowSize() {
  const [size, setSize] = useState({ w: window.innerWidth, h: window.innerHeight });
  useEffect(() => {
    const resize = () => setSize({ w: window.innerWidth, h: window.innerHeight });
    window.addEventListener("resize", resize);
    return () => window.removeEventListener("resize", resize);
  }, []);
  return size;
}

/** A paper with its citing papers orbiting it like moons, coloured by kind of follow-up work. */
function PaperStar({ record, index, hover, onHover, onOpen }: {
  record: PaperRecord; index: number; hover: boolean; onHover: (on: boolean) => void; onOpen: () => void;
}) {
  const { viewport } = useThree();
  const orbit = useRef<THREE.Group>(null);
  const core = useRef<THREE.Mesh>(null);
  const size = sizeOf(record);
  const [fx, fy] = SPOTS[index];
  const moons = useMemo(() => spherePoints(record.papers.length, size + 0.38, index * 1.7), [record, size, index]);

  useFrame((_, delta) => {
    if (orbit.current) orbit.current.rotation.y += delta * (hover ? 0.9 : 0.18);
    if (core.current) core.current.scale.lerp(grow.setScalar(hover ? 1.12 : 1), 0.12);
  });

  return (
    <group position={[fx * viewport.width, fy * viewport.height, 0]}>
      <mesh
        ref={core}
        onPointerOver={(e) => (e.stopPropagation(), onHover(true))}
        onPointerOut={() => onHover(false)}
        onClick={(e) => (e.stopPropagation(), onOpen())}
      >
        <sphereGeometry args={[size, 48, 48]} />
        <meshStandardMaterial color={hover ? LIT_COLOR : ANCHOR_COLOR} metalness={0.8} roughness={0.22} />
      </mesh>
      <group rotation={[0.35 + index * 0.25, 0, index % 2 ? 0.3 : -0.3]}>
        <group ref={orbit}>
          {moons.map((point, i) => (
            <mesh key={i} position={point}>
              <sphereGeometry args={[0.05, 14, 14]} />
              <meshStandardMaterial color={categoryColor(record.papers[i]?.category)} metalness={0.45} roughness={0.4} />
            </mesh>
          ))}
        </group>
      </group>
    </group>
  );
}

/** Papers that share citing papers are linked: the field they belong to, made visible. */
function Links({ records }: { records: PaperRecord[] }) {
  const { viewport } = useThree();
  const links = useMemo(() => {
    const sets = records.map((r) => new Set(r.papers.map((p) => p.arxiv).filter(Boolean)));
    const result: { a: number; b: number; shared: number }[] = [];
    for (let a = 0; a < records.length; a++)
      for (let b = a + 1; b < records.length; b++) {
        const shared = [...sets[a]].filter((x) => sets[b].has(x)).length;
        if (shared) result.push({ a, b, shared });
      }
    return result;
  }, [records]);

  return (
    <>
      {links.map(({ a, b, shared }) => {
        const [ax, ay] = SPOTS[a];
        const [bx, by] = SPOTS[b];
        const start = new THREE.Vector3(ax * viewport.width, ay * viewport.height, -0.4);
        const end = new THREE.Vector3(bx * viewport.width, by * viewport.height, -0.4);
        // A link across the page bows under the headline instead of crossing it.
        const across = Math.sign(ax) !== Math.sign(bx);
        const mid = start.clone().add(end).multiplyScalar(0.5);
        if (across) mid.y = -0.85 * viewport.height;
        else mid.x += Math.sign(ax) * 0.06 * viewport.width;
        return (
          <QuadraticBezierLine
            key={`${a}-${b}`}
            start={start}
            end={end}
            mid={mid}
            color={FAINT_COLOR}
            lineWidth={0.6 + Math.min(shared, 4) * 0.35}
            dashed
            dashSize={0.12}
            gapSize={0.09}
            transparent
            opacity={0.8}
          />
        );
      })}
    </>
  );
}

/** Slow dust behind everything, leaning towards the pointer: depth without clutter. */
function Dust() {
  const points = useRef<THREE.Points>(null);
  const geometry = useMemo(() => {
    let seed = 7;
    const random = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
    const positions = new Float32Array(700 * 3);
    for (let i = 0; i < positions.length; i += 3) {
      positions[i] = (random() - 0.5) * 26;
      positions[i + 1] = (random() - 0.5) * 16;
      positions[i + 2] = -2 - random() * 10;
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    return g;
  }, []);
  useFrame(({ pointer, clock }) => {
    if (!points.current) return;
    points.current.rotation.y += (pointer.x * 0.08 - points.current.rotation.y) * 0.03;
    points.current.rotation.x += (-pointer.y * 0.05 - points.current.rotation.x) * 0.03;
    points.current.position.y = Math.sin(clock.elapsedTime * 0.15) * 0.3;
  });
  return (
    <points ref={points} geometry={geometry}>
      <pointsMaterial color="#8d949b" size={0.035} sizeAttenuation transparent opacity={0.55} depthWrite={false} />
    </points>
  );
}

export default function Constellation({ records, onOpen }: Props) {
  const [hover, setHover] = useState<string | null>(null);
  const { w, h } = useWindowSize();
  const wide = w > WIDE;
  // On a phone the headline fills the width, so only the dust stays; the pills list every paper.
  const shown = wide ? records.slice(0, MAX_STARS) : [];

  useEffect(() => {
    document.body.style.cursor = hover ? "pointer" : "";
    return () => {
      document.body.style.cursor = "";
    };
  }, [hover]);

  return (
    <>
      <Canvas className="canvas" camera={{ position: [0, 0, CAMERA_Z], fov: FOV }} dpr={[1, 2]}>
        <Stage />
        <Dust />
        <Links records={shown} />
        {shown.map((record, i) => (
          <PaperStar
            key={record.id}
            record={record}
            index={i}
            hover={hover === record.id}
            onHover={(on) => setHover(on ? record.id : null)}
            onOpen={() => onOpen(record.id)}
          />
        ))}
      </Canvas>
      {shown.map((record, i) => {
          const [fx, fy] = SPOTS[i];
          const below = (sizeOf(record) + 0.52) * pixelsPerUnit();
          return (
            <button
              key={record.id}
              className={`star-label ${hover === record.id ? "on" : ""}`}
              style={{ left: (0.5 + fx) * w, top: (0.5 - fy) * h + below }}
              onMouseEnter={() => setHover(record.id)}
              onMouseLeave={() => setHover(null)}
              onClick={() => onOpen(record.id)}
            >
              <span className="serif">{shortTitle(record.anchor.title)}</span>
              <span className="small muted">
                {record.featured ? "featured" : "built live"} · {record.papers.length} citing
              </span>
            </button>
          );
        })}
    </>
  );
}

function shortTitle(title: string): string {
  const head = title.split(/[:—]/)[0].trim();
  return head.length > 34 ? `${head.slice(0, 32)}…` : head;
}
