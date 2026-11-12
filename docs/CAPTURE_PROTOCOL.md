# Capture protocol: mixture / transmission / reflection triplets

**Version 2026-11-12.** Implements the capture part of step 9 of
`reports/Making RSGAR substantially better.md`. The registration tool is `scripts/register_capture.py`; its
output is a new subset of the real-photo layout read by `src/rsgar/real_data.py`.

The goal is 20 to 40 static scenes, each photographed as three aligned frames:

| Frame | File stem | What is in front of the lens |
|---|---|---|
| Transmission `T` | `transmission` | The scene, glass removed |
| Mixture `I` | `mixture` | The scene through the glass, with the reflection |
| Reflection `R` | `reflection` | The glass in place, black cloth directly behind it: only the reflection |
| Repeat | `repeat` | The first frame (`T`) again, shot last |

A captured reflection layer is what makes the set useful: of the public test sets only SIR2 has one (Wan et
al., ICCV 2017, black paper behind the glass), and it is the only way to check a severity map against the
reflected light itself. The recipe below combines the two documented ones: glass removed for the
transmission (Zhang et al., CVPR 2018; also SIR2 and Nature) and black cloth behind the glass for the
reflection (SIR2; Zhu et al., CVPR 2024; CDR). How the pieces are assembled, and every threshold, is this
project's choice; no dataset paper covers phone-specific processing.

The captured subset is **evaluation data**, like the public sets (`docs/EVALUATION_PLAN.md`, section 7):
nothing is tuned on it. Registration is part of building the data set. Register once, keep
`registration_summary.json`, and do not re-register after looking at method results.

## 1. Equipment

- **Camera on a tripod**, with a remote or the 2 s self-timer. Nothing may touch the camera between the
  first and the last frame of a scene. A phone needs a clamp, not a hand.
- **A pane of clear glass**, 2 to 3 mm thick, about A3 size or larger so that it covers the whole field of
  view, with clean edges taped. Thin glass keeps the refractive shift (section 4) and the double-reflection
  ghost small. Add a 5 to 6 mm pane for the scenes that are meant to show ghosting.
- **A stand for the glass** that lets it be put in place and taken away without touching the tripod: two
  clamps on a second stand or a slotted block on the table. Mark its position with tape, so that the
  glass stands at the same place for the mixture and the reflection frame.
- **Black cloth** (velvet or thick matte cotton), larger than the pane. It goes *behind* the glass, on the
  scene side, as close to the pane as possible.
- Glass cleaner and a lint-free cloth. Dust and fingerprints on the pane are part of neither layer.

## 2. Camera settings: lock everything

All four frames of a scene must differ only in what is in front of the lens.

| Setting | Requirement |
|---|---|
| Exposure | Manual. Same shutter time and aperture for all frames of a scene. Expose for the **mixture**: it is the brightest frame, and no channel may clip (check the histogram). |
| ISO | Fixed, as low as the light allows. Auto-ISO off. |
| Focus | Manual, or focus once on the scene and lock. Do not refocus when the glass goes in or out. |
| White balance | Fixed preset or a fixed Kelvin value. Auto white balance off: it reacts to the reflection. |
| Processing | Off: HDR, night mode, multi-frame fusion, "scene optimiser", portrait mode, beauty filters, lens-correction differences between frames, digital zoom, flash. On a phone use the manual / "Pro" mode or a manual camera app. |
| Stabilisation | Off on a tripod if the camera allows it (an optical stabiliser can drift between frames). |
| Format | RAW (DNG) where possible, see below. Otherwise the highest-quality JPEG, or lossless PNG / TIFF. |

**RAW or linear capture.** The image-formation model `I = T + R` holds in linear light. RAW frames avoid
the camera's tone curve, local tone mapping, sharpening and denoising, all of which act differently on the
three frames. Develop all frames of a scene with the same fixed settings: same white-balance multipliers,
no automatic brightening, no local adjustments, no sharpening or denoising, lens corrections either on for
all or off for all. Export 16-bit TIFF, either

- sRGB-encoded (the default expectation of the script), or
- linear (for example `dcraw -4 -T` with a fixed white balance; check the flags of the developer you use),
  and pass `--input-linear`.

JPEG frames are acceptable when RAW is not available. The script then inverts the standard sRGB curve,
which is only an approximation of what the camera applied; the fitted gains and the residual in the
per-scene record show how well the linear model holds.

## 3. Shooting sequence for one scene

Light and scene must be static: no people, no moving foliage, no screens that change, no clouds passing in
front of the sun. Daylight scenes need a clear or evenly overcast sky. Work quickly: the whole sequence
should take under two minutes.

1. Set up tripod, framing, focus, exposure and white balance. Put the glass in place once to check that
   it covers the whole frame and that the mixture does not clip, then take it away.
2. **`transmission`**: glass removed. Shoot.
3. Put the glass in place (at the tape marks), without touching the tripod. **`mixture`**: shoot.
4. Hang the black cloth directly behind the glass, covering the whole field of view. The cloth must not
   shade what is reflected (the things on the camera side) and must not move the glass.
   **`reflection`**: shoot.
5. Remove cloth and glass. **`repeat`**: shoot the transmission again.
6. Write `notes.txt` (section 7) before moving on.

The transmission is shot first and repeated last because it is the only frame that can be reproduced
exactly: the two shots bracket the sequence, so any movement of the camera or drift of the light during the
sequence shows up between them (section 5).

**Variant: glass kept in place for the transmission.** Instead of removing the glass, block the reflected
light on the camera side with black cloth (a hood from the lens to the pane) and shoot the transmission
through the glass (Zhu et al. 2024; CDR). This avoids the refractive shift and the 8 to 10 % brightness
difference of section 4, at the price of a more awkward set-up; the hood must not touch the camera. Use the
same file names; the script treats both variants alike (the fitted transmission gain is then close to 1).
Write the variant into `notes.txt`.

## 4. Why the frames need registration, and how it is done

**Refractive shift.** A plane-parallel pane of thickness `d` and refractive index `n` displaces a ray that
meets it at angle `θ` sideways by

    Δ = d · sin θ · (1 − cos θ / sqrt(n² − sin² θ))

For `n = 1.52` and `d = 3 mm` this is 0.28 mm at 15°, 0.60 mm at 30° and 1.01 mm at 45°; it scales with
`d`. Removing the glass therefore moves the picture, as if the camera had been moved sideways by `Δ`: an
object at distance `Z` shifts by about `f · Δ / Z` pixels (`f` = focal length in pixels, about 0.7 times
the image width for a phone main camera). With 3 mm glass tilted by 30° and the output scaled to 1024
pixels, that is 0.9 px at 0.5 m, 0.4 px at 1 m and 0.2 px at 2 m. Because `θ` changes across the field of
view, the shift is not the same everywhere in the frame, and because it depends on `Z`, near and far
objects shift by different amounts.

Consequences for shooting:

- thin glass (2 to 3 mm), tilted by no more than about 30° from perpendicular to the optical axis;
- the nearest scene object at least 1 m from the camera, and no extreme depth range in one scene;
- do not rely on the glass being "close enough to parallel": always register.

The pane also shifts the focus by about `d (1 − 1/n)`, 1 mm for 3 mm glass, which is negligible, and it
removes light: about 4 % per surface plus absorption, so the transmission through clear glass is about 8 to
10 % darker than without it, more and colour-dependent for tinted glass.

**What `scripts/register_capture.py` does about it.**

1. *Geometry.* The transmission is aligned to the mixture with a coarse-to-fine ECC fit
   (`cv2.findTransformECC`) of a homography. ECC is invariant to gain and offset, so the brightness
   difference does not matter and the reflection acts only as clutter. A homography absorbs a shift that
   varies smoothly over the frame for a distant or roughly planar scene. It does not absorb the
   depth-dependent part: that is why the distance rule above exists. If ECC fails, SIFT features with a
   RANSAC homography are used (`--method auto`, the default; `--method features` forces it). A registration
   that does not raise the correlation above the unregistered frames, or that moves a corner by more than
   5 % of the image side, is rejected and the scene fails.
2. *Reflection frame.* It was shot through the same glass from the same position, so it should need no
   alignment. It is registered to the residual `I − a·T` with a translation only, and the estimate is used
   only if the correlation does not drop. A reported reflection shift above about 1 px means the glass or
   the camera moved between the mixture and the reflection frame.
3. *Refinement.* Each layer is re-registered against the mixture minus the other layer (two rounds), which
   removes the bias a strong reflection causes in the first fit.
4. *Exposure in linear light.* The frames are converted from sRGB to linear light and a robust fit
   (Huber weights) of `I ≈ a·T + b·R` gives the two gains; saturated pixels are left out. `a` is the
   transmittance of the pane times any exposure drift, `b` should be 1. The written layers are `a·T` and
   `b·R`, converted back to sRGB, so that the written transmission is what the camera saw through the
   glass. A gain outside 0.7 to 1.3 produces a warning: exposure, ISO or white balance was probably not
   locked. Tinted glass needs `--per-channel-gain`.
5. *Crop.* All layers are cropped to the common valid rectangle of the warped frames.
6. *Severity map.* `rsgar.severity_target.pair_severity_target(I, T)` of the written pair. Its low-pass
   and pooling steps make it tolerant of a residual misalignment of about a pixel; a larger residual
   shows up as false severity along strong edges.

The per-scene record lists the estimated shift, the correlation before and after, the gains and the
residual `sRGB(I) − sRGB(a·T + b·R)` in 8-bit levels before and after registration. After registration the
mean absolute residual should be a few levels (sensor noise of three frames); a residual that stays above
about 5 levels means the linear model does not hold: check for clipping, tone mapping or a scene that
changed.

## 5. Repeat-frame check

The last frame repeats the first. The script compares the two at the working size and rejects the scene
unless all three conditions hold:

| Quantity | Threshold | A failure means |
|---|---|---|
| Shift between the two frames (translation fit) | at most 0.5 px | the camera or tripod moved |
| Ratio of the linear-light levels (median over well-exposed pixels) | within 3 % of 1 | exposure or light changed |
| Mean absolute difference of the sRGB frames | at most 2 levels (of 255) | something in the scene changed |

Do the same check in the field: flip between the first and the last frame on the camera display at full
magnification. If anything jumps, shoot the scene again. A scene without a `repeat` frame is processed and
marked `repeat_check: missing` (`--require-repeat` rejects it). A rejected scene can be written anyway
with `--keep-failed`; it is then marked in its record and should not enter the reported set. The thresholds
are options of the script (`--repeat-max-shift`, `--repeat-max-gain`, `--repeat-max-diff`); if they are
changed, say so with the results.

## 6. Scene diversity targets

Twenty scenes is the size of the Real20 and Nature test splits; forty is the upper target. The scene is
the unit of the statistical tests, so twenty different scenes are worth more than ten scenes shot twice.
At most two variants per scene (for example two glass angles), named `<scene>__<variant>`.

Plan the set with a tally sheet. Targets for a set of 30 scenes, to be scaled:

| Factor | Target |
|---|---|
| Reflection strength | about one third each: faint (barely visible), clear, dominant (hides scene detail in places) |
| Reflection sharpness | about 30 % in focus (sharp), about 55 % defocused, about 15 % with a visible double image (thick glass). This follows the 2.34 : 5.13 : 1 statistic of Wen et al. (CVPR 2019); sharp reflections are the ones existing methods fail on |
| Spatial extent | half of the scenes with the reflection in part of the frame only, so that clean regions exist in the same picture |
| Transmission content | textured (shelves, plants, print), flat (wall, sky, table top), dark and bright scenes; at least 5 scenes with large flat areas and at least 5 with an out-of-focus background behind a near subject. These are where a detector produces false positives |
| Reflected content | lamps and windows (small, bright), room interiors (structured), a person-free bright wall (veil without structure) |
| Lighting | daylight, warm indoor light, and at least 5 scenes where the two layers have different colour temperature |
| Glass | 2 to 3 mm for most scenes; 5 to 6 mm for the double-image scenes; tilt between about 10° and 30° |
| Controls | 3 to 5 scenes with the room on the camera side darkened, so that the mixture has almost no reflection |

Avoid: moving content, mirrors and screens in the scene, direct sun on the lens, scenes where the mixture
clips, and reflections of the camera or tripod themselves.

## 7. File naming and folder layout

One folder per scene under a raw root that lies outside `data/real` (for example `data/capture_raw`;
`data/` is not under version control):

    data/capture_raw/
        s01-desk/
            transmission.tif     glass removed (first frame)
            mixture.tif          glass in place
            reflection.tif       glass in place, black cloth behind it
            repeat.tif           transmission again (last frame)
            notes.txt
        s02-window__g3mm-a15/
            ...
        s02-window__g6mm-a30/
            ...

- **Scene folder**: letters, digits and hyphens. An optional variant follows a double underscore:
  `<scene>__<variant>`. The folder name becomes the file name in the output, and the part before `__` is
  the scene (the cluster of the statistical tests). Folders whose name starts with `_` or `.` are ignored.
- **Frames**: exactly the stems `transmission`, `mixture`, `reflection` and `repeat` (case does not
  matter), with extension `png`, `tif`, `tiff`, `jpg`, `jpeg` or `bmp`, 8 or 16 bit. All frames of a scene
  must have the same pixel size. RAW files are not read directly: develop them first (section 2).
- **`notes.txt`** (free text, not read by the script): date and time, camera and lens, shutter time,
  aperture, ISO, white balance, glass thickness and tilt, distance to the nearest object, light, the
  variant of section 3 if used, and anything unusual.

The script writes, for subset name `captured` under the output root `data/real`:

    data/real/captured/mixture/<scene folder name>.png
    data/real/captured/transmission/<scene folder name>.png     aligned, gain-normalised
    data/real/captured/reflection/<scene folder name>.png       aligned, gain-normalised
    data/real/captured/severity/<scene folder name>.png         severity target, 16-bit grey (value / 65535)
    data/real/captured/meta/<scene folder name>.json            alignment, residuals, gains, repeat check
    data/real/captured/registration_summary.json                one line per scene of the last run

`mixture/`, `transmission/` and `reflection/` are the loader's layout; `severity/` and `meta/` are ignored
by the loader. The script refuses any subset name that is, or starts with, `sir2`, `real20` or `nature`.

## 8. Running the script

From the repository root:

    # register every scene folder into data/real/captured (working size 1024 px on the longer side)
    .venv/bin/python scripts/register_capture.py data/capture_raw

Options (all optional; `--help` lists them with their defaults):

| Option | Meaning |
|---|---|
| `--out-root data/real`, `--subset captured` | where the subset is written (these are the defaults) |
| `--max-side 1024` | working and output size, longer side in pixels; `0` = native resolution |
| `--method auto\|ecc\|features` | ECC with the SIFT + RANSAC fit as fallback (default), ECC only, features only |
| `--motion homography` | motion model of the transmission alignment (`translation`, `euclidean`, `affine`, `homography`) |
| `--reflection-motion translation` | motion model of the reflection alignment; `--no-align-reflection` keeps it unregistered |
| `--refine 2` | refinement rounds of section 4, item 3 |
| `--input-linear` | the files hold linear values (developed RAW) |
| `--per-channel-gain` | one gain per colour channel (tinted glass); `--no-gain` writes the layers as shot |
| `--crop-margin 2`, `--max-shift 0.05` | extra crop in pixels; largest admissible corner shift as a fraction of the longer side |
| `--repeat-max-shift 0.5`, `--repeat-max-gain 0.03`, `--repeat-max-diff 2` | thresholds of section 5 |
| `--require-repeat`, `--keep-failed` | reject scenes without a repeat frame; write scenes whose repeat check failed (marked) |
| `--scenes s01-desk ...` | only these scene folders |
| `--overwrite` | re-register scenes that were already written (they are skipped otherwise) |
| `--bits 8\|16`, `--workers 1` | bit depth of the written layers; worker processes (at most 4) |

The script prints one line per scene (shift, gains, residual before and after, repeat check) and returns a
non-zero exit code when a scene failed or was rejected. Then:

1. Read `data/real/captured/registration_summary.json`. For every scene check: repeat check `passed`,
   transmission gain between about 0.85 and 1.0 (clear glass, glass removed for `T`), reflection gain
   close to 1, residual after registration of a few levels, no warnings.
2. Look at the written triplets: flip between `mixture` and `transmission` at full size. Edges of the
   scene must not move.
3. Check that the loader sees the subset, and evaluate:

       PYTHONPATH=src .venv/bin/python -c "from rsgar.real_data import count_files; print(count_files('data/real')['captured'])"
       .venv/bin/python scripts/run_real_eval.py --subsets captured

All geometry is estimated at the working size. The frames are warped at native resolution in linear light
and averaged down afterwards, so registration does not blur the layers. `--max-side 0` keeps the native
resolution; expect roughly 2 GB of memory for a 12-megapixel scene and a several times longer run
(an estimate from the array sizes, not measured).

## 9. Checklist

Before leaving a scene:

- [ ] four frames: transmission, mixture, reflection, repeat
- [ ] nothing touched the camera; glass at the tape marks for mixture and reflection
- [ ] exposure, ISO, focus and white balance identical in all four frames (check the metadata)
- [ ] mixture not clipped
- [ ] first and last frame flip without a jump
- [ ] black cloth covered the whole frame in the reflection shot
- [ ] `notes.txt` written; tally sheet of section 6 updated
