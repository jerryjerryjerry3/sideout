import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'
import { defineConfig } from 'vite'

// Dev: the FastAPI backend (`sideout serve`, port 8000) serves /api.
export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: { proxy: { '/api': { target: process.env.SIDEOUT_API ?? 'http://127.0.0.1:8000', ws: true } } },
})
