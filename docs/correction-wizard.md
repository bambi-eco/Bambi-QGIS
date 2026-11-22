# Correction Wizard

The Correction Calibration Wizard helps you find and store the positional and rotational correction factors that align the camera poses with the DEM. It is opened via the dedicated toolbar button between the main BAMBI icon and the inspector tools.

![Correction Wizard Toolbar Button](../images/correction_wizard_toolbar.png)

> **Prerequisite**: Frames must be extracted first ([P1](pipeline.md#p1-extract-frames)) so that `poses_t.json` / `poses_w.json` exist in the target folder.
>
> **Headings and the map's north**: frames extracted with *Turn headings from true north to the map's north* (the default) already have the grid convergence taken from their headings; the rotation correction found here then only has to make up for the compass. A *z* rotation calibrated on frames extracted with 9.0 or earlier contains that angle - see [Headings and the map's north](pipeline.md#headings-and-the-maps-north).

## Choosing the mode

The wizard's first view asks how the correction is to be found:

| Mode | How | Use it when |
|---|---|---|
| **Corresponding point** | You click the same ground point on two frames; the correction is the one that puts both clicks on the same spot. Steps 1 to 3 below. | The flight shows a feature that can be found twice - a road corner, the edge of a roof. |
| **Corresponding track positions** | No clicking: the boxes of every animal that stood still should land on one point of the ground. See [Mode: Corresponding track positions](#mode-corresponding-track-positions). | The flight has imported or hand-labelled tracks of animals that did not move. |

Both modes write the same `correction.json`, and **←  Mode** leads back to
this view from either.

# Mode: Corresponding point

## Step 1: Select corresponding ground points

Two side-by-side frame views (thermal or RGB) are shown. Load a frame for each side using the type selector and frame index, then **click on the same identifiable ground feature** in both images to place a corresponding point for matching.

- Any clearly visible fixed object on the ground works (road marking, building corner, etc.)
- With the "Reference Points Mode" you can add additional (optional) points to visually evaluate the match
- The "Next" button is enabled once both points are placed and the DEM has finished loading

![Correction Wizard Step 1](../images/correction_wizard_step1.png)

## Step 2: Calibration

The two selected points for matching are geo-referenced onto the DEM and visualized as circle markers in the **Circle Visualization** panel. Each circle is centred on the camera's XY position; the radius is the horizontal distance from the camera to the geo-referenced ground point. When the correction is correct the two circles intersect and the cross markers (×) as well as the additional visual reference points overlap.

![Correction Wizard Step 2](../images/correction_wizard_step2.png)

### Automatic mode

Click **Auto-Solve Z-Offset + Yaw** to let the wizard compute the correction automatically:

1. **Analytic solve**: perfect overlap requires the common ground point to lie on the intersection of both circles, reached with the *same* yaw delta from both cameras. Using the flat-terrain relation `r(Δtz) = r + (r/h)·Δtz` (with `h` the camera height above the ground point), the wizard finds the z-translations where both circle-intersection branches yield equal yaw deltas - a fast 1-D root search that needs no ray-casting
2. **Gauss-Newton refinement**: the analytic solution is refined with true DEM ray-casts (numeric Jacobian, backtracking line search) until the two geo-referenced points coincide within 2 cm, absorbing terrain relief

If the analytic solver cannot set up the geometry (e.g. a ray misses the DEM), the wizard falls back to the legacy ±1 m z-step probe followed by a 360-candidate yaw sweep; **Max steps** limits that fallback probe.

### Manual fine-tuning

All six correction components (translation X/Y/Z, rotation X/Y/Z) can be adjusted with the spinboxes or via click/drag in the circle plot. Rotation values can be entered in **radians** or **degrees** via the unit toggle.

> Typically only the **z-translation** (altitude offset) and **z-rotation** (yaw) need adjustment.

## Step 3: Light-field preview & save

A light-field integral image is rendered using the found correction and displayed in the preview panel.

- Toggle **Show geo-referenced points** to overlay the two calibration reference points (red × and blue ×) on the render; no re-rendering is needed
- Use **Add neighbouring frames** to include frames before and after the selected indices for a denser render
- Choose the render resolution (512, 1024, or 2048 pixels)

### Saving

| Button | Effect |
|--------|--------|
| **Save as Global Default** | Writes `translation` and `rotation` as the top-level values in `correction.json`, applied to all frames that have no local override |
| **Save as Local Correction** | Appends an `additional` entry with the specified start/end frame range to `correction.json`, overriding the global default for those frames only |

See [Correction JSON](pipeline.md#correction-json-optional) for the resulting file format.

## Camera model (since 9.0.0)

The wizard's light-field preview, ALFS mosaics, the GeoTIFF / orthomosaic export, the 3D Flight Viewer and geo-referencing all turn a pose and its correction factors into a camera in the same way (`core/camera_pose.py`): translation corrections along east / north / up in metres, rotation corrections in radians subtracted once from the pose angles, heading about world up. A correction that aligns the preview therefore aligns the geo-referenced detections and tracks as well. Before 9.0.0 the renderers used their own variant (translation turned with the heading, x rotation with the opposite sign, tilted frames mis-oriented), so values tuned by eye in an older preview may need re-checking - the [3D Flight Viewer](tools.md#3d-flight-viewer)'s Corrections tab shows the effect live.

# Mode: Corresponding track positions

The second mode of the wizard - chosen on its first view - finds the
correction without any clicking, from **animals that stood still**.

**The idea.** An animal that stands still while the drone passes is one point
on the ground. Each of its boxes, sent from its frame's camera onto the
terrain model, should land on that point. With a camera recorded a little too
high, or turned a little, the boxes of one animal land apart - in a line along
the flight. The correction that brings the boxes of every such animal together
is the flight's correction.

**Which tracks.** Only tracks that were made *in the picture* can be used:

- imported tracks (TRex tracklets, a [custom importer](custom-implementations.md#importer)),
- animals labelled by hand, including the labels of the BAMBI dataset's
  example flights.

The tracks of the built-in and the other geo-referenced trackers cannot be
used. Those trackers put boxes together that the *present* correction placed
near each other, so their tracks agree with it by construction - the wizard
says so when it leaves them out. Interpolated boxes and boxes on duplicated
(frozen) thermal frames are left out too, and a track needs at least three
boxes.

## 1. Tick the animals that stood still

The table lists every usable track with its species, where it came from, its
boxes and frames, and **Spread now** - how far its boxes land from their
common middle with the correction as it is (RMS, metres). Selecting a row
draws those landing points on the right, joined in frame order: an animal
that stood still is a small knot, one that walked is a line.

**An animal that moved must be unticked.** Its boxes do not belong in one
place, and it pulls the correction towards whatever makes its walk look
shorter. You know your animals better than the wizard does; it helps in the
second step.

## 2. Find the correction

| Setting | |
|---|---|
| **Find** | Which factors may change. **Height (z)** and **Heading (yaw)** are ticked: an animal standing still tells both plainly. **Pitch** and **Roll** show only where the flight turns - on one straight leg a tilt looks like a shift - so tick them for flights with several legs. **Shift x / y** cannot be told at all (every box moves with the flight) and are there for completeness. |
| **For** | *The whole flight* finds the default correction. *A frame range* finds a correction of its own for those frames, from the boxes on them only - for a compass that drifts or a height that changes along the flight. |

**Find from the tracks** runs a least-squares fit on how far the boxes of each
ticked animal land from their common middle, starting from the correction on
file. Afterwards:

- the result line says what was found and how far apart the boxes landed
  before and after (e.g. *z +4.25 m, yaw +1.90° - they landed 2.10 m apart,
  now 0.35 m*);
- **Spread found** and **Drift found** are filled in for every track - also
  the unticked ones, so you can see how an animal you left out fits;
- tracks whose boxes stay spread out where the others' come together are
  marked **moved?** in red. **Untick suspected movers** unticks them; then
  find again. It is a pointer, not a verdict: look at the plot.
- a ticked factor these tracks cannot tell is named and left as it was;
- a factor that ran into the limit of the search (150 m, 20°) is called out -
  then the poses, the DEM or the tracks are not what they seem, and the
  result should not be saved.

A few animals spread over the flight are enough; more make it steadier. With
a single animal the fit still runs, but nothing can then tell a walk from a
wrong camera.

## 3. Refine by ALFS sharpness (optional)

The fit can only be as good as the boxes were drawn. **Refine by ALFS
sharpness** reads the pictures instead: around each ticked animal (the eight
with the most boxes) its frames are laid over each other on the terrain - an
[ALFS](pipeline.md) integral of a patch of ground a few metres wide - and the
correction is searched that makes those integrals sharpest, starting from what
was found. It takes a few minutes and can be stopped.

The way sharpness is measured follows
AutoCor, which optimises a correction
by the sharpness inside the labels of a rendered light field:

- **Where:** in the middle of each patch, where the animal is - its own size
  plus as far as its boxes land apart. The ground around it is rendered so
  that the animal stays in the picture while the search moves the cameras,
  but a stone or a tree beside it does not count.
- **By which measure** (the first box next to the button):

  | Measure | |
  |---|---|
  | **Laplacian variance + acutance** | Fine detail and steep edges together, weighted 1.5 : 1 - AutoCor's measure, and the default |
  | **Laplacian variance** | Fine detail alone; the measure of *Auto-refine* in the 3D Flight Viewer |
  | **Acutance (gradients)** | The mean squared gradient; steadier on noisy pictures |
  | **Brenner gradient** | Differences two pixels apart; forgiving when the integral is still far from sharp |

  Pixels that no frame covered are not taken for edges.
- **Each animal against its own start.** A stag on cold ground has many times
  the contrast of a hare in grass. What is searched is how many times sharper
  each animal becomes, not the raw numbers - otherwise the stag would decide
  alone.
- **The animals together** (the second box): a **Huber mean** by default - a
  mean that one animal far from the others cannot pull along, such as one
  that moved after all. *Trimmed mean*, *Median* and plain *Mean* are there
  too.

Afterwards the column **Sharper (x)** says for every animal that was rendered
how many times sharper it became, and the result line names animals that did
not sharpen while the others did. An animal that moved is blurred whatever the
correction, so the rule of step 1 holds here even more: look at those, untick
them and refine again. If no sharper integral is found, the correction stays
as it was.

Find from the tracks first: the sharpness search starts from that result and
looks nearby (steps of half a metre and a quarter of a degree, getting finer).
From a correction that is far off it can settle on a nearby peak that is not
the right one.

**←  Mode** leads back to the first view at any time; nothing is written
before *Save*.

## 4. Save

**Save to correction.json** writes what was found into the flight's correction
file - as the default correction or as the frame range - and keeps a backup of
the file as it was. The BAMBI panel takes the new values, and results that
were computed with the old correction (geo-referencing, field of view,
tracking, ...) are marked out of date, so re-run them.
