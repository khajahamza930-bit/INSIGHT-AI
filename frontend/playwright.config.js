import { defineConfig } from '@playwright/test'
import { mkdtempSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'

const e2eDataDir = mkdtempSync(join(tmpdir(), 'insight-ai-e2e-'))

export default defineConfig({
  testDir: './e2e',
  fullyParallel: false,
  workers: 1,
  retries: 0,
  reporter: 'list',
  globalTeardown: './e2e/global-teardown.js',
  metadata: { e2eDataDir },
  use: {
    baseURL: 'http://127.0.0.1:5173',
    browserName: 'chromium',
    headless: true,
    screenshot: 'only-on-failure',
    trace: 'retain-on-failure',
  },
  webServer: [
    {
      command: 'python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000',
      cwd: resolve('..'),
      url: 'http://127.0.0.1:8000/health',
      timeout: 60000,
      reuseExistingServer: false,
      env: {
        INSIGHT_AI_DATA_DIR: e2eDataDir,
        INSIGHT_AI_MODEL_SIGNING_KEY: 'insight-ai-e2e-only-signing-key-2026',
        INSIGHT_AI_ALLOWED_HOSTS: '127.0.0.1,localhost',
        INSIGHT_AI_CORS_ORIGINS: 'http://127.0.0.1:5173',
        INSIGHT_AI_COOKIE_SECURE: 'false',
        INSIGHT_AI_COOKIE_SAMESITE: 'lax',
      },
    },
    {
      command: 'npm run dev -- --host 127.0.0.1 --port 5173 --strictPort',
      cwd: resolve('.'),
      url: 'http://127.0.0.1:5173',
      timeout: 60000,
      reuseExistingServer: false,
    },
  ],
})
