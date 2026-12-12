import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { defineConfig, type Plugin } from 'vite';
import react from '@vitejs/plugin-react';
import { viteSingleFile } from 'vite-plugin-singlefile';

const isSingleFile = process.env.SINGLE_FILE === 'true';
const basePath = process.env.VITE_BASE_PATH ?? '/';

/**
 * In single-file builds, vite-plugin-singlefile inlines JS during generateBundle.
 * Compute the exact SHA-256 hash of every non-empty inline script in writeBundle
 * so strict CSP remains intact offline without unsafe-inline.
 */
function singleFileCspHashPlugin(): Plugin {
  return {
    name: 'singlefile-csp-hash',
    writeBundle(outputOptions) {
      const outDir = outputOptions.dir ?? 'dist-single';
      const htmlPath = resolve(outDir, 'index.html');
      const html = readFileSync(htmlPath, 'utf8');
      const hashes: string[] = [];
      const scriptRegex = /<script\b[^>]*>([\s\S]*?)<\/script>/gi;
      let match: RegExpExecArray | null;
      while ((match = scriptRegex.exec(html)) !== null) {
        if (match[1].length > 0) {
          const digest = createHash('sha256').update(match[1], 'utf8').digest('base64');
          hashes.push(`'sha256-${digest}'`);
        }
      }
      if (hashes.length === 0) return;
      const updated = html.replace(
        "script-src 'self';",
        `script-src 'self' ${hashes.join(' ')};`,
      );
      writeFileSync(htmlPath, updated, 'utf8');
    },
  };
}

export default defineConfig({
  base: isSingleFile ? './' : basePath,
  plugins: isSingleFile ? [react(), viteSingleFile(), singleFileCspHashPlugin()] : [react()],
  server: {
    host: '127.0.0.1',
    port: 5173,
    strictPort: false,
  },
  preview: {
    host: '127.0.0.1',
    port: 4173,
    strictPort: false,
  },
});
