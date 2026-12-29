import { defineConfig } from 'vite'; import react from '@vitejs/plugin-react';
// base './' keeps the build portable: it runs from any path on any static host.
export default defineConfig({ base: './', plugins: [react()], worker: { format: 'es' }, build: { target: 'es2022', chunkSizeWarningLimit: 3000 } });
