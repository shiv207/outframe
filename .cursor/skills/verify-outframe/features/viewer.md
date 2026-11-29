# Local jobs and viewer

Install Chromium with `npm --prefix frontend exec -- playwright install chromium`. Fetch the demo with `./scripts/fetch-demo.sh`. Start the isolated server on port 8170 and run `npm --prefix frontend run test:browser`. The test stores screenshots in `frontend/test-results/`. Set `OUTFRAME_BROWSER_URL` to use another port or `OUTFRAME_CHROMIUM` to use an existing Chromium executable.

For a manual pass, open the server in Chromium with WebGL. Upload the real RGB clip with the low-VRAM profile. Wait for the job to complete and select it. Confirm the viewport shows real Gaussians. Orbit and check that the framebuffer changes. Switch between points, occupancy and structure. Inspect the colors and diagnostics, download a PLY, and confirm its header. Save screenshots of the loaded scene and inferred view.

Restart the isolated server with the same job directory and check that the completed job and its scene persist. Use a second job to check cancellation and the corresponding status. Check an invalid or corrupt upload for a clear API error.
