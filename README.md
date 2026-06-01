# Snap to Cut

**Photo in (any angle) → 1:1-scale SVG out, in real-world mm.**

A free, self-hosted replacement for the photo-to-SVG half of Shaper Trace.
Shoot a flat drawing through a printed marker frame with a phone, get back a
dimensionally-correct SVG that goes straight to a laser or CNC.

## Quick start

```bash
# Install system deps (Raspberry Pi / Debian)
sudo apt update && sudo apt install -y potrace python3-opencv

# Python deps (skip opencv-contrib-python on Pi; it comes from apt above)
python3 -m venv .venv && . .venv/bin/activate
pip install fastapi uvicorn[standard] pillow numpy python-multipart

# Run
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open `http://<device-ip>:8000/` on your phone.

## Frame setup

Print or laser-cut `frames/default.svg` onto A4 paper or light-coloured wood.
Place your drawing inside the marker frame, photograph it, upload via the web UI.

To regenerate the frame (e.g. different paper size):

```bash
python scripts/make_frame.py --paper a4 --marker-mm 30
```

This rewrites both `frames/default.json` (server ground truth) and
`frames/default.svg` (laser-cut deliverable) from the same numbers.

## Accuracy

The captured SVG is 1:1 in mm. Dominant error source is phone lens barrel
distortion (~1% at edges). For highest accuracy: keep the drawing centred in
the frame and use consistent lighting without glare.

When the destination laser cuts the frame *and* the parts (self-fabrication
loop), its scale error cancels — see `CLAUDE.md §6c` for details.

## Output SVG

Imported into Inkscape, LightBurn, etc., the SVG reports its size in mm.
A calibration square (50×50 mm, group id `calibration`) is always emitted —
measure it in the target tool after the first import to confirm units are
honoured, then delete it before cutting.

## Development

```bash
pip install -e ".[dev]"
pytest
```
