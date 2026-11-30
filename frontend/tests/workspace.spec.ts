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
  const existingJob = process.env.OUTFRAME_BROWSER_JOB;
  if (existingJob) {
    const response = await page.request.get(`/api/v1/reconstructions/${existingJob}`);
    expect(response.ok()).toBe(true);
    const job = await response.json();
    expect(job.state).toBe('completed');
    const manifest = await page.request.get(`/api/v1/reconstructions/${existingJob}/scene`);
    const scene = await manifest.json();
    expect(scene.model.device).toBe('cuda');
    expect(scene.gaussian_fit).toBe('optimized');
    await page.locator('.job-list button').filter({ hasText: job.filename }).click();
  } else {
    const photos = process.env.OUTFRAME_BROWSER_PHOTOS?.split(',');
    const video = process.env.OUTFRAME_BROWSER_VIDEO ?? resolve('../artifacts/input/phone.mp4');
    const refine = process.env.OUTFRAME_BROWSER_REFINE === '1';
    await page.getByLabel('Choose video or photos').setInputFiles(photos ?? video);
    if (photos) {
      await expect(page.getByTestId('photo-preflight')).toContainText(`${photos.length} photos`);
      await expect(page.getByTestId('photo-preflight')).toContainText('check sharpness and overlap');
    } else {
      await expect(page.getByTestId('video-preflight')).toContainText('Video preflight');
      await expect(page.getByTestId('video-preflight')).toContainText('Outframe will correct display rotation');
    }
    if (process.env.OUTFRAME_BROWSER_PROFILE === 'high-detail') {
      await page.getByLabel('Profile').selectOption('high-detail');
      await expect(page.getByLabel('Keyframes')).toHaveValue('20');
      await expect(page.getByLabel('Resolution')).toHaveValue('560');
      await expect(page.getByLabel('Gaussian detail')).toHaveValue('120');
    } else if (refine) {
      await page.getByLabel('Gaussian detail').selectOption({ label: 'Refined (NVIDIA GPU)' });
    }
    const submission = page.waitForResponse((response) => (
      response.request().method() === 'POST' && response.url().endsWith('/api/v1/reconstructions')
    ));
    await page.getByRole('button', { name: 'Prepare & reconstruct', exact: true }).click();
    const response = await submission;
    expect(response.status()).toBe(202);
    const job = await response.json();
    await expect.poll(async () => {
      const status = await page.request.get(`/api/v1/reconstructions/${job.id}`);
      return (await status.json()).state;
    }, { timeout: 75_000 }).toBe('completed');
    const manifest = await page.request.get(`/api/v1/reconstructions/${job.id}/scene`);
    expect(manifest.ok()).toBe(true);
    const scene = await manifest.json();
    expect(scene.gaussian_fit).toBe(refine || process.env.OUTFRAME_BROWSER_PROFILE === 'high-detail'
      ? 'optimized' : 'initialized');
    if (process.env.OUTFRAME_BROWSER_PROFILE === 'high-detail') {
      expect(scene.settings).toMatchObject({ keyframes: 20, resolution: 560, optimization_steps: 120, device: 'cuda' });
    }
    if (photos) {
      expect(scene.media_type).toBe('photos');
      expect(scene.photo_set.image_count).toBe(photos.length);
      expect(scene.photo_set.filenames).toHaveLength(photos.length);
    }
    await expect(page.locator('.job-list button[aria-pressed="true"] .job-status'))
      .toHaveAttribute('data-state', 'completed');
  }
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
