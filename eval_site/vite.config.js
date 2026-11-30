import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// base './': the built site works from any folder (GitHub Pages, a file share).
export default defineConfig({
  base: './',
  plugins: [react()],
})
