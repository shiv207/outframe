import { z } from 'zod';

const triplet = z.tuple([z.number(), z.number(), z.number()]);
const camera = z.object({ timestamp: z.number(), center: triplet });
const settings = z.object({
  keyframes: z.number(),
  resolution: z.number(),
  completion: z.string(),
});
const photoSet = z.object({
  image_count: z.number(),
  filenames: z.array(z.string()),
  display_sizes: z.array(z.tuple([z.number(), z.number()])),
});

const job = z.object({
  id: z.string(),
  filename: z.string(),
  state: z.enum(['queued', 'running', 'completed', 'failed', 'cancelled']),
  stage: z.string().nullable(),
  settings,
  updated_at: z.string(),
  error: z.string().nullable(),
  cancel_requested: z.boolean(),
});

const manifest = z.object({
  version: z.literal(1),
  quality: z.string(),
  media_type: z.enum(['video', 'photos']).optional(),
  photo_set: photoSet.optional(),
  warnings: z.array(z.string()),
  scale: z.string(),
  artifacts: z.record(z.string(), z.string()),
  cameras: z.array(camera),
  bounds: z.object({ min: triplet, max: triplet }).nullable(),
  grid: z.object({ origin: triplet, cell: z.number().positive(), shape: triplet }).nullable(),
  planes: z.array(z.object({ kind: z.string() })),
  up: triplet.optional(),
  metrics: z.object({
    gaussians: z.number().optional(),
    supported_samples: z.number().optional(),
    voxels: z.record(z.string(), z.number()).optional(),
    total_seconds: z.number(),
    overlapping_pairs: z.number(),
    parallax_pairs: z.number(),
  }),
  keyframes: z.array(z.number()),
  gaussian_fit: z.string().optional(),
});

export type Job = z.infer<typeof job>;
export type Scene = z.infer<typeof manifest>;
export type Vector = z.infer<typeof triplet>;

const base = '/api/v1/reconstructions';
const jobUrl = (id: string) => `${base}/${encodeURIComponent(id)}`;

async function request<T>(
  url: string,
  schema: z.ZodType<T>,
  options?: RequestInit,
): Promise<T> {
  const response = await fetch(url, options);
  if (!response.ok) {
    const data: unknown = await response.json().catch(() => undefined);
    const message = z.object({ detail: z.string() }).safeParse(data);
    throw new Error(message.success ? message.data.detail : `Request failed (${response.status})`);
  }
  return schema.parse(await response.json());
}

export const listJobs = (signal?: AbortSignal) => request(base, z.array(job), { signal });
export const getScene = (id: string, signal: AbortSignal) =>
  request(`${jobUrl(id)}/scene`, manifest, { signal });
export const submit = (body: FormData) => request(base, job, { method: 'POST', body });
export const cancel = (id: string) => request(jobUrl(id), job, { method: 'DELETE' });
export const artifactUrl = (id: string, filename: string) =>
  `${jobUrl(id)}/artifacts/${encodeURIComponent(filename)}`;

export function pending(job: Job) {
  return job.state === 'queued' || job.state === 'running';
}
