# Local jobs and viewer

Open the isolated server in Chromium with WebGL. Upload the real RGB clip with the low-VRAM profile. Wait for the job to complete and select it. Confirm the viewport shows real Gaussians. Orbit and check that the framebuffer changes. Switch between points, occupancy and structure. Inspect the colors and diagnostics, download a PLY, and confirm its header. Save screenshots of the loaded scene and inferred view.

Restart the isolated server with the same job directory and check that the completed job and its scene persist. Use a second job to check cancellation and the corresponding status. Check an invalid or corrupt upload for a clear API error.
