import { expect, test } from '@playwright/test';
import { readFile } from 'node:fs/promises';
import { resolve } from 'node:path';

test('reconstructs a phone video and renders its scene layers', async ({ page }, testInfo) => {
  const errors: string[] = [];
  page.on('pageerror', (error) => errors.push(error.message));
  page.on('console', (entry) => {
    if (entry.type() === 'error') errors.push(entry.text());
  });
  await page.goto('/');
  await expect(page.getByText('Local worker')).toBeVisible();
  const video = process.env.OUTFRAME_BROWSER_VIDEO ?? resolve('../artifacts/input/phone.mp4');
  await page.getByLabel('Choose video').setInputFiles(video);
  const submission = page.waitForResponse((response) => (
    response.request().method() === 'POST' && response.url().endsWith('/api/v1/reconstructions')
  ));
  await page.getByRole('button', { name: 'Reconstruct', exact: true }).click();
  expect((await submission).status()).toBe(202);
  const canvas = page.getByLabel('Interactive 3D scene');
  await expect(canvas).toHaveAttribute('data-status', 'ready', { timeout: 75_000 });
  await expect(page.getByText('Relative scale')).toBeVisible();
  await expect(page.getByRole('link', { name: 'Gaussian PLY' })).toBeVisible();
  await page.screenshot({ path: testInfo.outputPath('workspace.png') });
  const before = await canvas.screenshot({ path: testInfo.outputPath('gaussians.png') });
  const bounds = await canvas.boundingBox();
  const viewport = await page.getByRole('region', { name: 'Scene viewport' }).boundingBox();
  if (!bounds || !viewport) throw new Error('No viewport bounds');
  expect(bounds.width).toBeLessThanOrEqual(viewport.width);
  expect(bounds.height).toBeLessThanOrEqual(viewport.height);
  await page.mouse.move(bounds.x + bounds.width * .55, bounds.y + bounds.height * .45);
  await page.mouse.down();
  await page.mouse.move(bounds.x + bounds.width * .64, bounds.y + bounds.height * .49, { steps: 5 });
  await page.mouse.up();
  const after = await canvas.screenshot({ path: testInfo.outputPath('novel-view.png') });
  expect(after.equals(before)).toBe(false);
  await page.getByRole('button', { name: 'Reset view' }).click();

  for (const [button, id] of [
    ['Points', 'points'], ['Observed + inferred', 'combined'], ['Inferred', 'inferred'],
    ['Occupancy', 'occupancy'], ['Unknown', 'unknown'], ['View support', 'support'],
  ]) {
    await page.getByRole('button', { name: button, exact: true }).click();
    await expect(canvas).toHaveAttribute('data-mode', id);
    if (id === 'combined' || id === 'inferred') {
      const rendered = await canvas.screenshot({ path: testInfo.outputPath(`${id}.png`) });
      expect(rendered.equals(before)).toBe(false);
    }
  }
  const downloadEvent = page.waitForEvent('download');
  await page.getByRole('link', { name: 'Gaussian PLY' }).click();
  const download = await downloadEvent;
  const file = await download.path();
  expect((await readFile(file)).subarray(0, 40).toString()).toContain('format binary_little_endian');
  expect(errors).toEqual([]);
});
