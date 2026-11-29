# Outframe implementation plan

1. Verify the geometry checkpoint, source revision, conventions, license and CPU execution. Compare a joint pretrained model with a classical pose and monocular depth stack.
2. Decode and score keyframes. Reject low-parallax geometry claims. Prove camera math and run a real video through depth, pose, fusion and Gaussian PLY export.
3. Integrate voxel visibility and conservative plane completion. Prove that candidate completion cannot alter surface or free-space evidence.
4. Add persistent local jobs and connect the viewer to published scene manifests. Exercise upload, rendering, layer switches and download in a browser.
5. Run a synthetic completion training smoke experiment. Evaluate occupancy, preservation and novel views with explicit reference requirements. Record the target GPU experiments separately.
