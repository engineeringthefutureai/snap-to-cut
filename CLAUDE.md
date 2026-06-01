# CLAUDE.md — Snap to Cut

Name: **Snap to Cut** (package `snaptocut`, repo `snap-to-cut`). A free,
self-hosted replacement for the photo-to-SVG
half of Shaper Trace: shoot a flat drawing through a printed marker frame with a
phone, and get back a dimensionally-correct SVG that goes straight to a laser/CNC.

This file is the source of truth for scope, formats, and constraints. Read it
before changing the pipeline or the output format. If a change alters the SVG
contract or the frame geometry, update this file in the same commit.

---

## 1. Goal

One sentence: **photo in (any angle) → 1:1-scale SVG out, in real-world mm.**

The metric ground truth is a **printed frame of known geometry**. Everything
downstream is "recover the plane, measure against the frame, trace, emit mm."

## 2. Non-goals (hold the line on these)

- **No centerline tracing** in v1. Outline only. Centerline is a separate,
  finickier problem (medial-axis skeletonization) and is not required to cut.
- **No arbitrary 3D objects.** The input is assumed flat and coplanar with the
  frame markers (a drawing on paper). 3D objects introduce parallax error the
  single-homography model cannot correct. Document, don't fix.
- **No accounts, cloud, or persistence.** Stateless request → response. No DB.
- **No client-side processing.** The phone is a dumb camera + uploader. All
  vision runs server-side so it works on any phone with a browser.
- **No segmentation cleverness.** We copy Shaper's input constraint
  (**dark ink on light paper**) and use a threshold. If someone needs GrabCut /
  SAM, that's a different project.

## 3. Target environment

- Primary: **Raspberry Pi 4/5**, 64-bit Raspberry Pi OS (Debian-based).
- Fallback: any modern x86-64 Linux. Same code path; no ARM-only assumptions.
- Single-user, LAN-only by default. Not hardened for public internet.
- Process **one request at a time** on the Pi (memory ceiling on full-res
  phone images). Serialize at the app layer; do not rely on a worker pool.

## 4. Architecture / request flow

```
phone browser                server (Pi or Linux)
-------------                 --------------------
[capture page]  --GET /-->    serve static HTML (file input, rear camera)
[take photo]
[upload]        --POST /trace--> 1. read bytes, apply EXIF rotation
                                 2. detect ArUco markers
                                 3. solve homography (image -> frame plane)
                                 4. warp to a mm-scaled raster canvas
                                 5. threshold (dark-on-light) -> binary
                                 6. potrace (CLI) -> bezier paths in pixels
                                 7. scale px -> mm, assemble SVG
                <--200 SVG--    return image/svg+xml (download)
                <--422 JSON--   on failure: structured error (see §7)
```

No queue, no async job. The whole thing is synchronous and should finish in a
few seconds on a Pi for a ~12 MP image.

## 5. Tech stack (with rationale)

- **Python 3.11+**.
- **FastAPI + uvicorn** — small, typed, trivial to serve one static page + one
  POST endpoint. Flask is an acceptable substitute; do not add Django.
- **OpenCV with contrib** (`opencv-contrib-python`) — needed for `cv2.aruco`.
  On Pi, prefer the piwheels build or the distro `python3-opencv`; a from-source
  build is a time sink and not required.
- **potrace via the CLI binary** (`apt install potrace`), invoked with
  `subprocess`. **Do not use pypotrace** — its native build is fragile on ARM.
  Feed potrace a PBM on stdin, take SVG on stdout, then rewrite the geometry
  into our own SVG with correct units (potrace's own SVG units are not what we
  want; we only use it as a bitmap→bezier engine).
- **Pillow** — EXIF orientation handling and PBM encoding.
- **numpy** — comes with OpenCV anyway.

Keep the dependency list this short. Each new dependency is a Pi build risk.

## 6. The Frame Specification (metric ground truth)

This is the most important format in the project. **The printed frame defines
the scale.** If the frame is wrong, every output is proportionally wrong, and
nothing downstream can detect it. Treat the frame definition as a versioned
constant.

The frame is a single config object, e.g. `frames/default.json`:

```json
{
  "name": "default",
  "aruco_dict": "DICT_4X4_50",
  "marker_length_mm": 12.7,
  "surface": "wood",
  "burn_margin_mm": 6.35,
  "markers": [
    { "id": 0, "corner_mm": [-15.875, -15.875] },
    { "id": 1, "corner_mm": [231.775, -15.875] },
    { "id": 2, "corner_mm": [231.775,  168.275] },
    { "id": 3, "corner_mm": [-15.875,  168.275] }
  ],
  "capture_area_mm": { "width": 228.6, "height": 165.1 }
}
```

- `corner_mm` is the position of each marker's **top-left corner** in the frame
  coordinate system, origin at the top-left of the usable capture area, +x right,
  +y down (matches SVG and image conventions; no axis flips anywhere in the
  pipeline).
- **Markers sit fully outside the capture area**, centered in the four corner
  squares of the frame border. With a 3/4 in border and 1/2 in markers the
  inset from outer edge is (3/4 − 1/2)/2 = 1/8 in. Corner markers therefore have
  negative coordinates on the sides where they extend beyond the capture-area
  edge.
- `burn_margin_mm` is the width of the perimeter strip masked out of the
  warped binary before potrace runs — needed for laser-cut frames where the
  inner-cutout edge is charred and would otherwise be traced as a contour
  around the whole drawing. Paper frames set this to 0.
- The four marker corners (4 markers × 4 corners = 16 point correspondences)
  feed the homography. More markers = better distortion averaging; four is the
  floor.
- `capture_area_mm` is the rectangle that becomes the SVG canvas. Anything
  outside it is cropped.
- `surface` is `"paper"` or `"wood"` and selects a detector parameter profile
  (§7.2). Lower-contrast surfaces (char on wood) want looser adaptive-threshold
  and border-error tolerances than ink on paper.

### 6a. The frame is generated and shipped, not authored by hand

The project **emits** the frame, both the JSON above and a laser-cut SVG, from a
single generator (`scripts/make_frame.py`). This is the important invariant:

> **One source → both artifacts.** The marker positions the server measures
> against (`corner_mm` in the JSON) and the marker positions the user physically
> cuts (the engraved cells in the SVG) are the *same numbers by construction*.
> They cannot drift, because neither is hand-edited.

The generator takes frame parameters (paper size, marker size, dictionary) and
writes a versioned pair into `frames/`, e.g. `default.json` + `default.svg`,
both stamped with the same `name`/version. `default.svg` is a release
deliverable — it ships with the project so the user can cut a frame without
running anything.

**The laser-cut SVG must have two layers** (distinct stroke colors so LightBurn /
the user can map them to cut vs engrave operations):

- **Cut layer** — the frame outline (and any handling cutouts). Hairline stroke.
- **Engrave layer** — the marker patterns, **black cells only**. The "white"
  cells and the quiet-zone border are left as bare material. Flood-engraving the
  whole marker patch destroys the quiet zone and detection fails outright. The
  engrave layer is placed so each marker's top-left lands exactly on its
  `corner_mm`.

**Material guidance baked into the deliverable's README/notes:**
- Use light, even-grained stock (maple, birch ply, basswood). Dark or figured
  wood (walnut, oak) kills char-vs-substrate contrast — wrong material for a
  machine-vision target even though it looks nicer.
- For best results, engrave-then-paint-fill the black cells; that recovers
  near-paper contrast with the rigidity of wood.
- Keep the surface matte and light it diffusely. Gloss/oil finish + phone flash
  = glare hotspots = the most common detection failure.
- Keep markers ≥20 mm so laser kerf and char-bleed along the grain are
  negligible relative to cell size.

### 6b. As-built calibration (rigid frame, done once)

A rigid frame is a net accuracy win over paper: it removes the humidity error
floor and holds the workpiece flat (less non-coplanarity error). But laser kerf
can shift dimensions a hair from nominal. After cutting **once**, caliper the
actual marker spacing; if it deviates from the generated nominal, write the
**as-built** numbers into the frame JSON (or a `frames/default.local.json`
override). The software trusts the JSON as ground truth — so make the JSON match
the object you actually cut. This replaces the per-print check the paper
workflow needed: measure the permanent frame once, trust it forever.

### 6c. Recommended: self-fabricate the frame on the destination machine

If the laser that cuts the frame is the **same** laser that later cuts the
traced parts, the laser's absolute accuracy stops mattering. This is common-mode
cancellation — the frame is a ruler expressed in the machine's own units, so
measuring against it and emitting back into the same machine cancels the
machine's error inside the scan→cut loop:

> Let the machine's scale error be `k` (commanded × k = physical). Frame markers
> come out at `S_nom·k`. The scanner trusts the nominal JSON, so it reports an
> object as `O_true · S_nom/(S_nom·k) = O_true/k`. Cutting that on the same
> machine gives `O_true/k · k = O_true`. `k` cancels.

What this buys, and its limits — both belong in the README so the claim isn't
oversold:

- **Cancels** global linear scale, *anisotropic* scale (X≠Y steps/mm) per-axis,
  and even the SVG-importer DPI ambiguity (§8) — but only if frame and parts go
  through the **same import settings, same machine, same bed region, and the SVG
  is not rotated between scan and cut.** Rotating the part swaps `kx`/`ky` and the
  anisotropy reappears.
- **Does NOT cancel** camera-side error (lens distortion, non-coplanarity) — that
  is upstream of the loop and remains the dominant term (§9). Nor does it cancel
  spatially non-uniform machine error (galvo field distortion, non-square
  gantry); exact cancellation assumes the machine's transform is uniform across
  the bed region used.
- It protects the **scan→cut reproduction path only.** A part designed in CAD in
  real mm and sent straight to the laser still eats the full `k`. The correct
  claim is "the reproduction loop is accurate," not "the laser is now accurate."

Consequence for §8: when the frame is self-fabricated this way, the **calibration
square is no longer load-bearing** — it demotes to a one-time sanity check, and
is mainly there for users who do *not* self-fab (paper frame, or a different
output machine). Keep emitting it; just don't depend on it in the self-fab path.

## 7. Processing pipeline (stages + required failure modes)

Each stage has a defined failure mode that returns a structured 422, never a
500 with a stack trace. Errors are JSON: `{ "stage": "...", "error": "..." }`.

1. **Decode + orient.** Read upload, apply EXIF orientation (Pillow
   `ImageOps.exif_transpose`). *Failure:* not an image → 422 `decode`.
2. **Detect markers.** Optionally CLAHE-preprocess for low-contrast surfaces,
   then `cv2.aruco.detectMarkers` with the frame's dictionary and a
   `DetectorParameters` profile chosen by the frame's `surface` field — the
   `"wood"` profile loosens `adaptiveThreshWinSizeMin/Max`, `errorCorrectionRate`,
   and `maxErroneousBitsInBorderRate` to tolerate feathered/lower-contrast cells.
   Refine to sub-pixel (`cornerSubPix`). *Failure:* fewer than 4 of the expected
   marker IDs found → 422 `markers` with the list of IDs actually seen. This is
   the most common real failure (glare, crop, blur); the message must be
   actionable ("found IDs [0,1], need [0,1,2,3] — check lighting/framing").
3. **Homography.** `cv2.findHomography` from detected image corners to
   `corner_mm`. Compute and log the **reprojection error**. *Failure:* RMS
   reprojection error above a threshold (start at 2.0 px) → 422 `homography`
   ("frame not flat, or lens distortion too high"). This is the signal for
   non-coplanar input or bad optics.
4. **Rectify.** `cv2.warpPerspective` into a canvas of
   `capture_area_mm * px_per_mm`. Fix `px_per_mm` (e.g. 10 → 0.1 mm/px) so the
   rectified raster has an exact, known mm/px. This constant is the only scale
   factor in the system.
5. **Threshold.** Otsu or adaptive threshold, dark→foreground. Expose one
   sensitivity knob; do not auto-tune cleverly. *Failure:* foreground is >60% or
   <0.1% of the canvas → 422 `threshold` ("no clear drawing / not dark-on-light").
6. **Trace.** Encode the binary canvas as PBM, pipe to `potrace -b svg`
   (or `-o -` to stdout). Parse the returned path geometry. *Failure:* no closed
   contour → 422 `trace`.
7. **Assemble SVG.** Convert path coordinates from canvas pixels to mm
   (`mm = px / px_per_mm`), emit per §8. No transforms — bake mm into the
   coordinates.

Log the reprojection error and detected marker count on every request; they are
the health metrics that tell you if accuracy is degrading.

## 8. SVG Output Format (the cut-ready contract)

This is what gets thrown at the laser, so it is specified tightly.

**Root element — units live here:**

```xml
<svg xmlns="http://www.w3.org/2000/svg"
     width="263mm" height="173mm"
     viewBox="0 0 263 173">
```

- `width`/`height` in **mm** = physical size. `viewBox` numbers **equal** the mm
  extents, so **1 user unit = 1 mm**. A compliant importer (Inkscape 1.x,
  LightBurn) reproduces real size with no scaling step.
- **All path coordinates are authored directly in mm.** No `transform="scale(...)"`
  on groups, no nested coordinate systems. The fewer places a unit can be
  reinterpreted, the fewer ways the scale can silently break.

**Coordinate origin:** top-left of the capture area, +x right, +y down (SVG
native). This matches the frame coordinate system from §6, so a point at
`(50, 30)` in the SVG is 50 mm right / 30 mm down from the frame's top-left
corner. Some laser tools flip Y on import — that is predictable and acceptable;
document it, don't fight it.

**Geometry / cut-readiness:**
- Traced outlines are **closed paths**, `fill="none"`, `stroke="#000000"`,
  `stroke-width="0.1"` (= 0.1 mm, for on-screen visibility only — LightBurn cuts
  the geometry and ignores stroke width).
- Put traced geometry in a group `id="trace"`.

**Calibration square (the importer-sanity check):**
- Always emit, in a separate group `id="calibration"`, a square of known size
  (default **50×50 mm**) at a fixed location, with a `<title>` reading
  `"calibration 50mm"`.
- Workflow: import once into the target tool, measure this square. If it reads
  50 mm, the tool honors our units and the trace is trustworthy. If it reads
  ~19 mm (≈50 × 38%), the tool applied 96 dpi to the viewBox — set that tool's
  SVG import to "mm / 96→25.4" or enable explicit-units import. After this
  one-time check per tool, the calibration group can be deleted before cutting.
- This square is cheap insurance against the single most likely
  "my part came out the wrong size" failure.

**Why not DXF:** DXF is also viable (and unitless, with the importer choosing
mm), but SVG with explicit mm + the calibration square is more self-describing
and needs no second exporter. DXF can be a later add-on, not v1.

## 9. Accuracy budget (know where error comes from)

Ranked by expected magnitude:

1. **Lens distortion** — dominant. Phone barrel distortion bows straight lines;
   a homography cannot correct it because it is nonlinear. Mitigations, in order:
   (a) keep the drawing centered where distortion is lowest; (b) add more
   markers across the field so the homography averages local error; (c) optional
   per-device camera calibration (`cv2.calibrateCamera` + `undistort`) as a
   future feature. Expect ~1% edge error uncorrected.
2. **Print/paper accuracy** — the frame's own dimensional error (see §6).
3. **Non-coplanarity / parallax** — only matters if input isn't flat; the
   reprojection-error gate (§7.3) catches gross cases.
4. **Marker corner localization** — smallest, already handled by sub-pixel
   refinement; sub-0.05 mm at typical resolutions.

**Not in this budget when self-fabricating (§6c):** the destination machine's own
scale error. In the scan→cut loop it is common-mode and cancels, so a wildly
miscalibrated laser still reproduces parts at true size. This is why the budget
is dominated by the *camera*, not the machine — but it holds only for the
scan→cut path, same machine, no rotation between scan and cut.

State this budget in the README too. Users who expect <0.1 mm on a 12 MP phone
shot through uncorrected optics are mis-calibrated, not the tool.

## 10. Project layout

```
snap-to-cut/
  CLAUDE.md
  README.md
  pyproject.toml
  app/
    main.py            # FastAPI app, routes
    pipeline.py        # stages 1-7, pure functions where possible
    svg.py             # §8 SVG assembly
    frame.py           # load/validate frame JSON
  frames/
    default.json       # generated: scale ground truth (server reads)
    default.svg        # generated: laser-cut deliverable (user cuts) — ships with repo
  scripts/
    make_frame.py      # single source -> default.json + default.svg (cut + engrave layers)
  static/
    index.html         # capture/upload page
  tests/
    fixtures/          # sample photos + their expected mm measurements
    test_pipeline.py
    test_svg.py
```

## 11. The capture page (`static/index.html`)

Minimal. One file input that opens the rear camera and uploads:

```html
<input type="file" accept="image/*" capture="environment">
```

`capture="environment"` requests the rear camera on mobile. On POST success,
trigger a download of the returned SVG. No framework, no build step — plain
HTML/JS so it loads instantly on a phone and has nothing to break on the Pi.

## 12. HTTP API

- `GET /` → the capture page (text/html).
- `POST /trace`
  - Request: `multipart/form-data`, field `photo` (the image), optional
    `frame` (frame name, default `"default"`).
  - Success: `200`, `Content-Type: image/svg+xml`,
    `Content-Disposition: attachment; filename="trace.svg"`.
  - Failure: `422`, `application/json`, body `{ "stage": ..., "error": ... }`
    per §7. Reserve `500` for genuine bugs.
- `GET /healthz` → `200 "ok"`.

## 13. Build / run on Raspberry Pi

```bash
sudo apt update && sudo apt install -y potrace python3-opencv
python3 -m venv .venv && . .venv/bin/activate
pip install fastapi uvicorn pillow numpy   # opencv from apt, not pip, on Pi
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Then open `http://<pi-ip>:8000/` on the phone (same LAN). If `opencv-contrib`
must come from pip on x86, that's fine; on Pi prefer the system package to avoid
a long compile.

## 14. Definition of done (acceptance tests)

A fixture-driven test in `tests/` must verify the real-world contract, not just
"it returned an SVG":

1. Given a known fixture photo of a frame containing a printed **100.0 mm line**,
   the output SVG's corresponding path measures **100.0 mm ± 0.5 mm**.
2. The output `<svg>` has `width`/`height` in mm and a `viewBox` equal to the
   capture-area mm extents.
3. The calibration group is present and its square is exactly 50 mm in the
   coordinate space.
4. A photo with <4 markers returns `422 markers`, not a 500.
5. The same drawing shot at ~30° off-axis and head-on produces outputs that
   agree within 1 mm (the homography is doing its job).

If test 1 or 5 fails, the tool is decorative — those are the gates that matter.

## 15. Open decisions (resolve before/while building)

- Frame size: the §6 example uses Shaper's 263×173 mm capture area on A4-ish
  stock. Pick the paper size you'll actually print on and lock the frame JSON.
- `px_per_mm` for the rectified canvas: 10 (0.1 mm/px) is a sane default;
  raise to 20 if traces look chunky, at a memory cost on the Pi.
- Whether to ship optional per-device lens calibration in v1.1.
