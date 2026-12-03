import { Environment, Lightformer } from "@react-three/drei";
import * as THREE from "three";

export const CATEGORY_COLORS: Record<string, string> = {
  "Core Extension": "#2c333a",
  Application: "#4f7a95",
  "Related Theory": "#9a7a57",
};
export const ANCHOR_COLOR = "#16191d";
export const LIT_COLOR = "#2f6fed";
export const FAINT_COLOR = "#b9bec3";

export function categoryColor(category: string | null | undefined): string {
  return (category && CATEGORY_COLORS[category]) || "#5c646c";
}

/** Evenly spread n points on a sphere (a golden-angle spiral), the same every time. */
export function spherePoints(n: number, radius: number, seed = 0): THREE.Vector3[] {
  const points: THREE.Vector3[] = [];
  const golden = Math.PI * (3 - Math.sqrt(5));
  for (let i = 0; i < n; i++) {
    const y = n === 1 ? 0 : 1 - (i / (n - 1)) * 2;
    const r = Math.sqrt(1 - y * y);
    const theta = golden * i + seed;
    points.push(new THREE.Vector3(Math.cos(theta) * r, y * 0.78, Math.sin(theta) * r).multiplyScalar(radius));
  }
  return points;
}

/** Studio lighting made locally (no downloaded HDR), giving metal spheres soft reflections. */
export function Stage() {
  return (
    <>
      <ambientLight intensity={0.55} />
      <directionalLight position={[4, 6, 5]} intensity={1.4} />
      <directionalLight position={[-5, -2, -4]} intensity={0.35} />
      <Environment resolution={128}>
        <Lightformer form="rect" intensity={2.2} position={[0, 5, -6]} scale={[12, 4, 1]} />
        <Lightformer form="rect" intensity={1.1} position={[-6, 1, 2]} rotation-y={Math.PI / 2} scale={[10, 3, 1]} />
        <Lightformer form="ring" intensity={0.8} position={[5, -2, 3]} scale={3} />
      </Environment>
    </>
  );
}
