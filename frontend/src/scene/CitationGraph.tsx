import { Line, PresentationControls } from "@react-three/drei";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { ANCHOR_COLOR, FAINT_COLOR, LIT_COLOR, Stage, categoryColor, spherePoints } from "./common";

export type GraphNode = {
  key: string;
  title: string;
  arxiv: string | null;
  year: number | null;
  category: string | null;
  total: number | null;
  reason?: string | null;
  // candidate: found, not yet scored. weak: scored as a passing mention. chosen: in the corpus.
  state: "candidate" | "scored" | "weak" | "chosen";
};

type Props = { title: string; nodes: GraphNode[]; lit: Set<string>; building: boolean };
type Hover = { node: GraphNode; x: number; y: number } | null;

const OUTER = 4.3;
const tmpColor = new THREE.Color();
const tmpScale = new THREE.Vector3();

/** Chosen papers sit closer to the anchor the more closely they build on it. */
function innerRadius(total: number | null): number {
  const score = Math.min(15, Math.max(5, total ?? 10));
  return 1.45 + ((15 - score) / 10) * 1.35;
}

function Node({ node, home, target, lit, hover, onHover }: {
  node: GraphNode; home: THREE.Vector3; target: THREE.Vector3; lit: boolean; hover: boolean; onHover: (h: Hover) => void;
}) {
  const mesh = useRef<THREE.Mesh>(null);
  const material = useRef<THREE.MeshStandardMaterial>(null);
  const color =
    lit ? LIT_COLOR : node.state === "chosen" || node.state === "scored" ? categoryColor(node.category) : FAINT_COLOR;
  const size = node.state === "chosen" ? 0.085 + ((node.total ?? 10) - 5) * 0.006 : node.state === "weak" ? 0.035 : 0.05;

  useFrame(({ clock }, delta) => {
    if (!mesh.current || !material.current) return;
    // Every change of state is an animation: positions and colours ease towards their targets.
    mesh.current.position.lerp(target, 1 - Math.exp(-delta * 2.2));
    const pulse = lit ? 1 + Math.sin(clock.elapsedTime * 4) * 0.12 : 1;
    const scale = (hover ? 1.6 : 1) * pulse * size;
    mesh.current.scale.lerp(tmpScale.setScalar(scale), 0.15);
    material.current.color.lerp(tmpColor.set(color), 0.08);
    material.current.opacity += ((node.state === "weak" ? 0.35 : 1) - material.current.opacity) * 0.08;
  });

  return (
    <mesh
      ref={mesh}
      position={home}
      scale={0.001}
      onPointerOver={(e) => (e.stopPropagation(), onHover({ node, x: e.nativeEvent.clientX, y: e.nativeEvent.clientY }))}
      onPointerMove={(e) => hover && onHover({ node, x: e.nativeEvent.clientX, y: e.nativeEvent.clientY })}
      onPointerOut={() => onHover(null)}
      onClick={(e) => {
        e.stopPropagation();
        if (node.arxiv) window.open(`https://arxiv.org/abs/${node.arxiv}`, "_blank", "noopener");
      }}
    >
      <sphereGeometry args={[1, 24, 24]} />
      <meshStandardMaterial ref={material} color={FAINT_COLOR} metalness={0.55} roughness={0.35} transparent />
    </mesh>
  );
}

function Anchor({ building }: { building: boolean }) {
  const ring = useRef<THREE.Mesh>(null);
  useFrame(({ clock }, delta) => {
    if (!ring.current) return;
    ring.current.rotation.z += delta * (building ? 1.4 : 0.2);
    ring.current.rotation.x = Math.PI / 2.4 + Math.sin(clock.elapsedTime * 0.5) * 0.1;
    const s = building ? 1 + Math.sin(clock.elapsedTime * 3) * 0.06 : 1;
    ring.current.scale.setScalar(s);
  });
  return (
    <group>
      <mesh>
        <sphereGeometry args={[0.34, 64, 64]} />
        <meshStandardMaterial color={ANCHOR_COLOR} metalness={0.85} roughness={0.18} />
      </mesh>
      <mesh ref={ring}>
        <torusGeometry args={[0.56, 0.005, 8, 128]} />
        <meshStandardMaterial color={building ? LIT_COLOR : "#5c646c"} metalness={0.6} roughness={0.3} />
      </mesh>
    </group>
  );
}

function Graph({ nodes, lit, building, hover, onHover }: Omit<Props, "title"> & { hover: Hover; onHover: (h: Hover) => void }) {
  const { size, viewport } = useThree();
  // On wide screens the graph sits left of the chat panel and below the title.
  const wide = size.width > 860;
  const offset = wide ? -viewport.width * 0.17 : 0;
  const lower = wide ? -viewport.height * 0.09 : -viewport.height * 0.12;
  const scale = wide ? 0.95 : 0.75;

  const { homes, targets } = useMemo(() => {
    const outer = spherePoints(nodes.length, OUTER, 0.3);
    // Chosen papers are grouped by category, so each kind of follow-up work forms a region.
    const chosen = nodes
      .map((node, i) => ({ node, i }))
      .filter(({ node }) => node.state === "chosen")
      .sort((a, b) => (a.node.category ?? "").localeCompare(b.node.category ?? ""));
    const inner = spherePoints(Math.max(chosen.length, 1), 1, 1.1);
    const targetList = outer.map((p) => p.clone());
    chosen.forEach(({ node, i }, k) => targetList[i] = inner[k].clone().multiplyScalar(innerRadius(node.total)));
    return { homes: outer, targets: targetList };
  }, [nodes]);

  const group = useRef<THREE.Group>(null);
  const spin = useRef<THREE.Group>(null);
  useFrame((_, delta) => {
    if (!group.current || !spin.current) return;
    const ease = Math.min(1, delta * 3);
    group.current.position.x += (offset - group.current.position.x) * ease;
    group.current.position.y += (lower - group.current.position.y) * ease;
    // The graph turns about its own centre (the anchor), slowly, and holds still while a paper is hovered.
    if (!hover) spin.current.rotation.y += delta * (building ? 0.35 : 0.08);
  });

  return (
    <group ref={group} scale={scale}>
      <PresentationControls global cursor={false} polar={[-0.5, 0.5]} azimuth={[-Infinity, Infinity]} speed={1.4}>
      <group ref={spin}>
      <Anchor building={building} />
      {nodes.map((node, i) => (
        <Node
          key={node.key}
          node={node}
          home={homes[i]}
          target={targets[i]}
          lit={lit.has(node.key)}
          hover={hover?.node.key === node.key}
          onHover={onHover}
        />
      ))}
      {nodes.map((node, i) =>
        node.state === "chosen" ? (
          <Line
            key={`edge-${node.key}`}
            points={[[0, 0, 0], targets[i]]}
            color={lit.has(node.key) ? LIT_COLOR : "#a7adb3"}
            lineWidth={lit.has(node.key) ? 1.4 : 0.5}
            transparent
            opacity={lit.has(node.key) ? 0.9 : 0.35}
          />
        ) : null,
      )}
      </group>
      </PresentationControls>
    </group>
  );
}

/** The tooltip is plain HTML beside the pointer, outside the 3D scene. */
function Tooltip({ hover }: { hover: Hover }) {
  if (!hover) return null;
  const { node, x, y } = hover;
  const flip = x > window.innerWidth - 320;
  return (
    <div className="tooltip" style={{ position: "fixed", left: flip ? x - 296 : x, top: y, zIndex: 20 }}>
      <div>{node.title}</div>
      <div className="muted">
        {[node.year, node.category, node.total ? `relevance ${node.total}/15` : null].filter(Boolean).join(" · ")}
      </div>
      {node.reason && <div style={{ marginTop: 4 }}>{node.reason}</div>}
    </div>
  );
}

export default function CitationGraph(props: Props) {
  const [hover, setHover] = useState<Hover>(null);
  useEffect(() => {
    document.body.style.cursor = hover ? "pointer" : "";
    return () => {
      document.body.style.cursor = "";
    };
  }, [hover]);

  return (
    <>
      <Canvas className="canvas" camera={{ position: [0, 0.9, 9.5], fov: 42 }} dpr={[1, 2]} onPointerMissed={() => setHover(null)}>
        <Stage />
        <Graph nodes={props.nodes} lit={props.lit} building={props.building} hover={hover} onHover={setHover} />
      </Canvas>
      <Tooltip hover={hover} />
    </>
  );
}
