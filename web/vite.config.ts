/// <reference types="vitest/config" />
import react from "@vitejs/plugin-react";
import { defineConfig, loadEnv } from "vite";

// https://vite.dev/config/
export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), "");
  // where the FastAPI backend listens (gesturelink serve)
  const backend = env.VITE_PROXY_TARGET || "http://127.0.0.1:8000";
  return {
    plugins: [react()],
    server: {
      port: 5173,
      // the client calls /api/*; strip the prefix so the backend sees /health, /predict...
      // (qua proxy nên không dính CORS khi dev)
      proxy: {
        "/api": {
          target: backend,
          changeOrigin: true,
          rewrite: (path) => path.replace(/^\/api/, ""),
        },
      },
    },
    test: {
      environment: "jsdom",
      globals: true,
      setupFiles: ["./src/test/setup.ts"],
      coverage: {
        provider: "v8",
        include: ["src/**/*.{ts,tsx}"],
        // entry point, type-only files and test helpers say nothing about our logic
        exclude: ["src/main.tsx", "src/vite-env.d.ts", "src/api/types.ts", "src/test/**", "src/**/*.test.{ts,tsx}"],
        reporter: ["text", "html", "lcov"],
        // `npm run coverage` fails below these. Measured: 93% stmts, 81% branches, 90% funcs,
        // 94% lines; gates sit a few points under so a small refactor doesn't trip them
        // (ngưỡng đặt thấp hơn số đo thực tế một chút)
        thresholds: { statements: 85, branches: 75, functions: 80, lines: 85 },
      },
    },
  };
});
