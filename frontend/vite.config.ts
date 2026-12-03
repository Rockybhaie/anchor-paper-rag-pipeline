import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [react()],
  build: {
    rollupOptions: {
      output: {
        // three.js is large on its own; keep it in its own file so the page shell loads first.
        manualChunks: (id: string) => (/node_modules[/\\](three|@react-three)/.test(id) ? "three" : undefined),
      },
    },
    chunkSizeWarningLimit: 1400,
  },
});
