import { defineConfig } from '@playwright/test';

export default defineConfig({
  testDir: './tests',
  timeout: 100_000,
  workers: 1,
  use: {
    baseURL: process.env.OUTFRAME_BROWSER_URL ?? 'http://127.0.0.1:8170',
    viewport: { width: 1440, height: 960 },
    browserName: 'chromium',
    headless: true,
    launchOptions: {
      executablePath: process.env.OUTFRAME_CHROMIUM,
      args: ['--enable-unsafe-swiftshader'],
    },
  },
});
