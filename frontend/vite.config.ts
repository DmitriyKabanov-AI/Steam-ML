import { defineConfig, loadEnv } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig(({ mode }) => {
  const target = loadEnv(mode, '.', '').VITE_API_URL || 'http://localhost:8000';
  const paths = ['/health', '/search', '/lookup', '/similar', '/predict', '/dashboard'];
  // страницы живут после "#", поэтому пути API не пересекаются с роутами
  return { plugins: [react()], server: { proxy: Object.fromEntries(paths.map(p => [p, target])) } };
});
