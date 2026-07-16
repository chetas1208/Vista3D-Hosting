import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The frontend talks to the backend via VITE_API_BASE (default same host :8000).
// During `npm run dev` you can also proxy /api and /health to avoid CORS.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": { target: process.env.VITE_API_BASE || "http://localhost:8000", changeOrigin: true },
      "/health": { target: process.env.VITE_API_BASE || "http://localhost:8000", changeOrigin: true },
    },
  },
});
