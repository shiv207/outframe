# Local jobs and viewer

To check an already registered optimized CUDA scene, set `OUTFRAME_BROWSER_JOB` to its completed local job ID when running the Chromium test. The test validates CUDA/optimized manifest labels, selects that job, orbits its actual Gaussians, checks all layers and downloads its PLY. Omit the variable to exercise a new upload instead. Keep separate screenshots for each run under `artifacts/verification/`.

Install Chromium with `npm --prefix frontend exec -- playwright install chromium`. Fetch the demo with `./scripts/fetch-demo.sh`. Start the isolated server on port 8170 and run `npm --prefix frontend run test:browser`. The test stores screenshots in `frontend/test-results/`. Set `OUTFRAME_BROWSER_URL` to use another port or `OUTFRAME_CHROMIUM` to use an existing Chromium executable.

Set `OUTFRAME_BROWSER_REFINE=1` with a CUDA-enabled server to test **Gaussian detail → Refined (NVIDIA GPU)** on a fresh upload. The test requires an optimized scene and checks the same orbit, layers, and export.

For a manual pass, open the server in Chromium with WebGL. Upload the real RGB clip with the low-VRAM profile. Wait for the job to complete and select it. Confirm the viewport shows real Gaussians. Orbit and check that the framebuffer changes. Switch between points, occupancy and structure. Inspect the colors and diagnostics, download a PLY, and confirm its header. Save screenshots of the loaded scene and inferred view.

Restart the isolated server with the same job directory and check that the completed job and its scene persist. Use a second job to check cancellation and the corresponding status. Check an invalid or corrupt upload for a clear API error.
