import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import { resolve } from 'node:path'

// Pages: the product page, the documentation, the terms and the privacy policy. Everything is bundled: no CDN at run time.
export default defineConfig({
  plugins: [react()],
  build: {
    rollupOptions: {
      input: { main: resolve(__dirname, 'index.html'), docs: resolve(__dirname, 'docs.html'),
        terms: resolve(__dirname, 'terms.html'), privacy: resolve(__dirname, 'privacy.html') },
    },
  },
})
