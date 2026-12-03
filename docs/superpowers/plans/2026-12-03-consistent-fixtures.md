# Consistent virtual fixtures implementation plan

Build an engine-only workflow where a photographer can save one lamp setup, apply it to a folder of photographs, and predict how moving or recoloring the lamp will affect each subject. The first release targets additive fixtures on individual stills. A preset places the lamp relative to a selected subject using camera axes. Keeping a lamp fixed in the room across moving cameras requires camera registration and is a separate capability.

## 1. Establish reference images and baseline

- [ ] Extend benchmarks/validate_additive_transport.py and benchmarks/domain_matrix.json to replay identical named rigs across cached scenes. Start with both reported portraits, a dark and a reflective product, a group, and an interior. Split by subject and scene before tuning. Reserve unseen photos for release evaluation.
- [ ] Use benchmarks/render_blender_ground_truth.py to render a fixed camera with the base lights alone and with one added fixture. Save linear RGB, depth, normals, material and visibility. Sweep position with color and power fixed, then color with position and power fixed. Repeat with small and large emitters. Run once with known buffers and once with inferred buffers to locate errors in rendering or scene estimation.
- [ ] Collect fixed-camera RAW pairs with locked exposure, white balance and ambient lighting. Start with a stationary matte object, a glossy object and a portrait. Record fixture position, emitter dimensions, color and power. Include a gray patch for exposure calibration. Reject or mask moving pixels. Measure repeat capture noise before choosing real-photo tolerances.

## 2. Make a preset portable

- [ ] Define a versioned fixture preset in relight_engine/contracts.py. Store target selection, azimuth, elevation, distance and emitter size in subject radii, linear RGB or temperature, and power referenced to a neutral card at one subject radius. Define zero azimuth and elevation as directly in front of the subject, positive azimuth toward camera-right and positive elevation upward.
- [ ] In geometry.py and workflows.py resolve each preset into the existing camera-space LightingRig using a selected mask, robust center and size. Keep the choice of target explicit for groups. Allow an anchor override for ambiguous scenes. Persist resolved coordinates, scale estimate, and confidence. Existing absolute rigs retain their meaning.
- [ ] Verify a front/below fixture hits the same side after resizing, padding or translating the subject in frame. Check a tight crop with a supplied anchor. Flag crops where automatic subject scale cannot be recovered.

## 3. Calibrate brightness, color and material response

- [ ] Use lighting.py and composite.py to add the fixture in linear light and apply the display transform once. Calibrate power and color on the known neutral material. Hold power fixed when moving the lamp so falloff remains visible. Give multiple lights independent controls and sum their contributions before tone mapping.
- [ ] Prefer reliable reflectance and shading maps. Test the current face fallback against real captures, especially under colored source light. Cover dark cloth, matte paint, glossy packaging and metal before generalizing a correction. Record when the renderer relies on a photographic estimate.
- [ ] Verify light-off identity, monotonic power response, color on the neutral patch and linear addition of two lights before display compression. Check that highlights move on glossy materials.

## 4. Verify shadow placement and preview agreement

- [ ] Extend shadows.py coverage from the directional detached-shadow case to point and area lamps. Test a face beside a distant wall, an object touching a table, hair edges and two people at different depths. Compare shadow position, contact and penumbra against known geometry. Investigate a mesh visibility pass if the depth marcher misses the reference.
- [ ] Render the same resolved rig through preview and final paths. Compare which side receives light, shadow displacement, and brightness on the same surface. Record errors separately at depth boundaries.

## 5. Deliver repeatable batch rendering

- [ ] Expose the preset through the existing workflow and server schema. Analyze each image once, render all requested variants from the same cached scene, and persist input hash, model revision, settings, engine version, preset and resolved rig per output. Retrying a failed image should reproduce its earlier result independently of batch order.
- [ ] Run the held-out matrix through the normal product workflow. Proposed initial checks are exact light-off identity and repeatability on a pinned backend, correct shadow direction in every controlled case, and shadow location within two pixels on the 512-pixel synthetic fixture. Set tolerances for real photos and cross-device differences from the capture baseline. Report failures by scene and material alongside side-by-side crops. Ship supported cases with their measured limits.
