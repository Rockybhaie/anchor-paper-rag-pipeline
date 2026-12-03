import { Canvas, useFrame } from "@react-three/fiber";
import { useRef } from "react";
import * as THREE from "three";
import { ANCHOR_COLOR, CATEGORY_COLORS, Stage } from "./common";

// Three tilted orbits of small moons around one anchor: the whole idea of the app in one object.
const ORBITS = [
  { radius: 1.25, tilt: 0.35, speed: 0.32, moons: 5, color: CATEGORY_COLORS["Core Extension"] },
  { radius: 1.6, tilt: -0.55, speed: -0.22, moons: 4, color: CATEGORY_COLORS.Application },
  { radius: 1.95, tilt: 1.1, speed: 0.16, moons: 3, color: CATEGORY_COLORS["Related Theory"] },
];

function Orbit({ radius, tilt, speed, moons, color }: (typeof ORBITS)[number]) {
  const group = useRef<THREE.Group>(null);
  useFrame((_, delta) => {
    if (group.current) group.current.rotation.y += delta * speed;
  });
  return (
    <group rotation={[tilt, 0, tilt / 3]}>
      <mesh rotation={[Math.PI / 2, 0, 0]}>
        <torusGeometry args={[radius, 0.004, 6, 160]} />
        <meshBasicMaterial color="#9aa0a6" transparent opacity={0.35} />
      </mesh>
      <group ref={group}>
        {Array.from({ length: moons }, (_, i) => {
          const angle = (i / moons) * Math.PI * 2;
          return (
            <mesh key={i} position={[Math.cos(angle) * radius, 0, Math.sin(angle) * radius]}>
              <sphereGeometry args={[0.085, 24, 24]} />
              <meshStandardMaterial color={color} metalness={0.55} roughness={0.35} />
            </mesh>
          );
        })}
      </group>
    </group>
  );
}

export default function Orb() {
  return (
    <div className="orb" aria-hidden>
      <Canvas camera={{ position: [0, 0.6, 6], fov: 40 }} dpr={[1, 2]} gl={{ alpha: true }}>
        <Stage />
        <mesh>
          <sphereGeometry args={[0.62, 64, 64]} />
          <meshStandardMaterial color={ANCHOR_COLOR} metalness={0.85} roughness={0.18} />
        </mesh>
        {ORBITS.map((orbit) => (
          <Orbit key={orbit.radius} {...orbit} />
        ))}
      </Canvas>
    </div>
  );
}
