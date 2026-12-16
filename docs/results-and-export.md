# Results, Flights and Export

New in 6.0. Where earlier versions wrote each processing step to a text file,
results now live in GeoPackages that record what they mean - which detection a
track point came from, why a detection could not be placed on the DEM, what a
density figure counted. This page covers what that changes for you.

The 5.x text files are still **written** alongside, so external scripts keep
working - but nothing in the plugin **reads** them any more. See
[Legacy text outputs](#legacy-text-outputs).

---

## Where results live

Each flight's target folder contains:

```
<target folder>/
    project.gpkg              species, enums, custom fields, configuration,
                              step status
    bambi_t/                  thermal results, one file per step
        detections.gpkg
        georeferenced.gpkg
        tracks.gpkg
        fov.gpkg
        labels.gpkg
        segmentation.gpkg
        classification.gpkg   embedding runs, per-frame and per-animal calls
    bambi_w/                  RGB, same set
    matches.gpkg              which thermal and RGB track are the same animal
    frames_t/  frames_w/      extracted frames (unchanged)
    embeddings_t/ …           feature vectors, one file per frame
    poses_t.json …            camera poses (unchanged)
```

`matches.gpkg` sits beside `project.gpkg` rather than under one camera, because
a match is a statement about both at once - filing it under one would make that
copy authoritative by accident, and resetting that camera would take the other's
matches with it.

These are ordinary GeoPackages: open one from the QGIS **Browser** panel to
look at a table, or delete a file to make that step run again from scratch.
Deleting `bambi_t/tracks.gpkg` in Explorer is a valid way to reset tracking -
the plugin reconciles what it recorded against what is actually on disk, and
the files win.

> **On Windows**, a file you have opened in the Browser is locked. Close the
> layer before deleting the file or resetting the step, or the deletion is
> refused with an explanation.

### Why it is not one file

One file per step means `rm bambi_t/tracks.gpkg` still works as a reset, that
thermal and RGB never contend, and that a corrupt file costs you one step
rather than the project. Queries across steps use SQLite's `ATTACH`.

---

## Migrating an existing project

Open a 5.x target folder and **Migrate 5.x…** appears next to the target
folder on the Input tab. It reads the existing outputs and writes the
equivalent rows into the new format. **The existing files are only read**,
never modified or deleted, so a migration that goes wrong is fixed by deleting
the generated `.gpkg` files and trying again.

Migration refuses to run over a folder that already has a store, because it
adds rows rather than reconciling them - it would duplicate what is there.
A `project.gpkg` that holds nothing but the flight's settings does not count:
that file appears as soon as the folder is a flight's (when the QGIS project
is saved, when a project from an earlier version is opened), and the button
stays until results have been imported. Once species or fields have been
added to it, or a step has run, the folder is no longer migrated over.

Two limits of 5.x data, both reported when they apply:

- **TRex detections cannot be told apart from detector output.** 5.x wrote both
  into the same `detections.txt` in the same format, so everything above the
  labelling tool's marker is imported as detector output.
- **Where `georeferenced.txt` and `detections.txt` disagree on how many rows a
  frame has**, the original alignment is unrecoverable, so those rows are
  reported and left unlinked rather than matched by guesswork.

---

## Flights

A QGIS project can hold several flights. The **Flight** box at the top of the
Input tab shows the active one; **Rename…** renames it and 🗑 removes it.

- **Adding a new flight:** fill in the Flight box from top to bottom - the
  **Name**, the **Target Folder** and, if you know it already, the **Target
  CRS** - and press **+ Add Flight**. Nothing is created before that. While a
  name is typed in, folder and CRS are those of the new flight; the active
  flight keeps its own, and its inputs and the other tabs are locked. Clear
  the name to go back to it. Without a name in the field, folder and CRS are
  the active flight's, and changing them changes that flight. A flight can be
  added without a folder, too, and then waits for the one you enter next.
  You are asked whether the new flight copies the current flight's settings
  or starts from the defaults. Its recordings are empty either way, and
  *default* means what a new project shows (since 9.1; before, a default
  flight started in photo mode, with crop padding 0.10 instead of the 0.25
  the classifiers were trained with, the first-frame orthomosaic and no
  measured flight-log margin).
- **Adding an existing flight:** **Browse and Add…** picks a target folder
  that has been processed before (see below). The name is taken from the
  Name field, or asked for.
- Every flight has **a name you give it** - also when the project holds only
  one flight (since 9.0.0). Names are unique within the project, nothing is
  suggested, and `Thermal`, `RGB` and `BAMBI Survey` are not available because
  they title the plugin's own layer groups. If a target folder is set before
  any flight exists and the Name field is empty, the plugin asks for the name; no
  step runs before the flight is named. Projects saved by an earlier version
  keep the name they had (derived from the folder).
- The **target folder field checks the folder**: one that another flight
  already uses is refused, and a folder that has been processed before is
  taken over with its stored configuration, after a confirmation - for the
  first flight of a project, for a flight just added by name and for a flight
  you point at another folder alike (see
  [below](#adding-a-flight-that-was-processed-before)). Decline, and the
  field goes back to what it was.
- A flight's settings are **written only to its own folder**. A folder that
  is merely in the target folder field - there is no flight yet, because it
  has no name - is not written to.
- A flight that has **no folder to keep its settings in** - added by name and
  still waiting for one, or a project without a flight yet - has them kept in
  the QGIS project, each flight its own, until they can move into its folder.
- A flight whose **folder is not there** (a drive that is not connected, a
  folder that was moved) or whose `project.gpkg` **cannot be read** is shown
  with the default settings and its own folder, and the log says why. Nothing
  is written to it, and its settings are back when the folder is. (Before 9.1
  such a flight was shown with the folder, recordings and settings of the
  flight selected before it.)
- Only one flight at a time can be waiting for its target folder - a flight
  keeps its configuration in its folder, so set it before adding the next.

- Each flight has **its own target folder**. This is enforced: the result files
  are per folder, so two flights sharing one would overwrite each other's
  detections.
- Each flight has **its own configuration**, stored in its `project.gpkg`. Hand
  someone the folder and the settings that produced it come with it.
- Each flight has **its own QGIS layer group**, named after the flight.
  Renaming the flight renames the group. Inside it, the layers of each camera
  are collected in a **Thermal** and an **RGB** subgroup (see
  [Layer groups and order](#layer-groups-and-order)).
- **Exactly one flight is active.** Everything else in the plugin reads that
  one flight, so nothing changes about how the steps work.
- **The flights belong to the QGIS project.** A new project starts without
  any, and opening a project brings back its own.

### Layer groups and order

```
BAMBI Survey                 survey-wide layers (all flights)
<flight name>
├── Thermal                  everything from the thermal camera
├── RGB                      everything from the RGB camera
└── BAMBI Environment        satellite, land-cover and terrain rasters
```

**Adding a product again replaces it.** Every "→ Add … to QGIS" button shows
its product as it is now: the group or layer of that name that is already in
the flight's (or the survey's) group is taken out first, with its layers. A
group added for a range of frames therefore shows the range asked for last -
choose a wider range to see more at once. Layers of your own, and the
plugin's layers under another name or camera, are left alone. (Before 9.1 a
second press added a second group of the same name, and left the first one
standing empty where its layers' files had been rewritten.)

Within a group the plugin's layers keep one fixed order, top to bottom,
whatever the order they were created in - overlays on top, rasters below:

1. Survey area and exclusion zones
2. Flight route
3. FoV polygons and coverage
4. Density heatmaps
5. Coverage map
6. Transect areas
7. Track inventory, habitat tracks, matched RGB/thermal pairs
8. Wildlife tracks
9. Detections
10. Distance sampling (perpendicular distances)
11. Segmentation masks
12. 3D reconstruction rasters (DSM, height, texture)
13. Orthomosaic
14. ALFS
15. Per-frame GeoTIFFs

The [environment rasters](environment.md) are base layers that cover the whole
flight, so their group goes below the camera groups and shows one raster at a
time.

A new layer is inserted at its place in this order; layers that already exist
are never moved. So you can re-arrange the tree by hand and add your own
layers - the plugin leaves them where they are and fits new results in around
them. Layer groups created by an earlier version (directly in the flight
group) are replaced by the new ones the next time the step adds its layers.

### How animals are drawn

Two scales, two questions.

**Zoomed in** - *which animal is this?* An animal is its geo-referenced **bounding box**, and every tracked individual has a colour of its own for its box and its path, so two roe deer side by side can be told apart. The colour comes from the track id: a track looks the same on its own layers and on the detection layers, and keeps its colour when the layers are added again. Detections that belong to no track share one neutral colour.

**Zoomed out** - *what is where?* Where a one-metre box is a speck, the animal becomes a teardrop **pin** of fixed size on screen whose tip is the box's centre, in the **colour of its species**. Sex and age are part of the pin itself, so with several pins close together they cannot be read as a neighbour's:

- the **sex** is the mark in the middle of the pin - `♀`, `♂`, or the first letter of a sex your project defined - and `?` when it is not known;
- the **age** is a small badge on the pin's lower right, ringed in the pin's colour, with the first letter of the age class - `J` juvenile, `A` adult, `S` for a subadult class you added; no badge when it is not known.

The mark is white or near-black, whichever contrasts more with the pin's colour.

Every species has a default colour from the colour-blind-safe [Okabe-Ito palette](https://jfly.uni-koeln.de/color/): red deer orange, roe deer blue, wild boar green, and an animal whose species is not determined black. Any species you add gets one of the palette's colours by its name, the same in every flight. Each can be changed in **Configuration → Project → Edit Project Schema… → Species → Colour…** (*Default Colour* goes back). The colours are stored with the flight and follow a species when it is renamed. A detection that belongs to a track takes its track's species, sex and age - the classifier's vote and the labelling tool's annotations included - so the map agrees with the track inventory.

| Setting (Configuration → Project → Map Symbols) | Default | Meaning |
|---|---|---|
| Show pins when zoomed out | on | Off draws the boxes at every scale |
| Pins beyond | 1:500 | Map scale at which boxes give way to pins |
| Apply to Layers in QGIS | | Restyle the animal layers already added (new ones take the settings anyway; changing a colour in the Project Schema restyles them by itself) |

This is ordinary QGIS symbology - a rule-based style with a "Boxes" rule and a "Pins" rule, each with its scale range, and one rule per species below "Pins" - so it can be inspected and changed per layer under *Layer Properties → Symbology*. The layers carry the attributes `species`, `sex`, `age`, `sex_mark`, `age_mark` and `box_colour` it reads. Layers added by an earlier version do not have them and keep their look until they are added again.

### Adding a flight that was processed before

Because a target folder describes itself, a folder that has already been
through the pipeline can simply be added back. Pick it with **Browse and
Add…**, or enter it as the target folder - of a new project's first flight,
of a new flight before pressing `+ Add Flight`, or of the active flight, to point it there.
Choosing the recordings counts as well: it fills in `<their folder>/qgis`.
The plugin notices the `project.gpkg` and result stores, lists what it
found, and asks before it takes the folder over.

- Its **stored configuration is loaded**, so the inputs and settings come back
  as they were - the copy/default question is not asked, because neither
  answer applies.
- Nothing is recomputed or overwritten. Steps that already ran show as done.
- A folder with results but no stored configuration (a migrated 5.x project,
  say) is still adopted; the settings are left as they are, so check the
  inputs before running anything.
- **Pointing the active flight at a processed folder** loads that folder's
  configuration; what the form showed is stored with the folder the flight
  leaves, as when switching flights. A folder that is new takes the flight
  with the settings shown.
- If the question comes up as a step is started (the flight had no name
  until then), the step does not start: look at what was loaded, then start
  it again.
- The flight shows the folder its settings were read from. The path saved
  with them may be an older one - the folder was moved, copied or handed on -
  and is not used.

Before 9.1 only **Browse and Add…** and a flight just added by name loaded
the stored configuration. Everywhere else the form's values stayed, and the
next save - saving the QGIS project is one - replaced what the folder had
stored with them.

This is also what happens when you add back a flight you removed.

Removing a flight (🗑) takes it out of the project and removes its layer group,
after a confirmation. **Nothing on disk is deleted** - the target folder keeps
its frames, detections, tracks and configuration, so pointing a flight at the
folder again picks up exactly where it left off. To delete the results
themselves, delete the folder in a file manager, or reset individual stages
with **Reset Step**.

Switching, adding and removing flights, and pointing a flight at another folder, are blocked while a step is running.

Projects from earlier versions become a single flight named after their target
folder, and behave exactly as before.

### Flights in the survey analytics

The Survey Analytics tab is not tied to the active flight. At its top you
**tick the flights** that make up the survey, pick the survey's **camera** and
a **survey folder**; every analytic - census summary, grid density, the
comparison of visits, track inventory, density, coverage, survey
orthomosaic, distance sampling, the reaction to the drone, the position
uncertainty, population estimation - then works on all ticked flights and
writes into
`<survey folder>/analytics_{t|w}/`. Each flight's DEM and settings are taken
from the flight itself. See
[Survey analytics](pipeline.md#survey-analytics).

What these tools found is put together by the
[survey report](pipeline.md#survey-report): one HTML file in the same folder,
`survey_report.html`, with the map, the tables and the charts in it - the
thing to hand on, where the exports below are the data to work with.

---

## The project schema

**Edit Project Schema…** on the **Project** configuration tab (also reachable from the
labelling tool's gear button and from *Manage species…* beside any species
list) edits three things that belong to the whole project.

Nothing changes until you press **OK**: the dialog works on a copy of the
project's vocabulary, so **Cancel** discards everything - a renamed field
and its stored values included - and a step that finishes while the dialog is
open can record its results (up to 9.0 the open dialog locked the project
file, and such a step failed with "database is locked"). If the vocabulary
was changed elsewhere in the meantime, or a step is writing just now, OK says
so and the dialog stays open. A custom field is its name *and* its scope:
renaming or deleting a track field leaves a detection field of the same name,
and its values, alone. A field's name may be anything - umlauts, quotes - and
its values follow a rename or go with a deletion whatever it is called (before
9.1 a field whose name was not plain ASCII counted as unused, and its values
stayed behind under the old name).

### Species

Each species also has a map colour, set here with **Colour…** - see [How animals are drawn](#how-animals-are-drawn).

**Group Distance…** sets how far apart two animals of the species may be and still belong to one [group](pipeline.md#groups) in the survey analytics: 50 m unless set, `0` for a species that is never grouped. A distance the project set itself is shown in the list ("groups within 20 m", "never grouped"). Like the rest of the schema it belongs to the flight, and a survey takes each flight's own - so after a change the plugin offers to use the group distances for the other flights of the project as well.

Every project has three base classes that cannot be renamed or removed:

| Species | Meaning |
|---|---|
| `animal` | an animal, species not determined - what the detector reports |
| `unknown` | not yet determined by a person |
| `not-an-animal` | a labelled false positive |

`not-an-animal` is **excluded from every survey analytic**: leaving it in would
bias a density estimate upward. `unknown` and `animal` do count - the
distinction is determinacy, not presence.

Everything else is yours to define. Species keep their identity when renamed,
so correcting a spelling never changes the meaning of data already recorded,
and adding a species never renumbers the existing ones.

For publishing, a species can carry a **scientific name**, a rank and a **GBIF
taxon key**. The name you work with (`roe deer`) is a vernacular name; Darwin
Core needs the scientific one (`Capreolus capreolus`), and a GBIF key lets GBIF
resolve the record exactly instead of matching a string. Scientific names are
pre-filled for the built-in species as editable starting points; GBIF keys are
not, because a wrong identifier publishes confidently wrong data - take them
from the species' page on gbif.org.

### Detector class mapping

A detector reports whatever classes its weights were trained on - `0`, `1`, `2`,
or names of its own - and those are not the project's species. **Edit Class
Mapping…** on the **Detection** configuration tab connects the two. It sits with
the model rather than with the species, because the mapping describes *these
weights*: a different model needs a different mapping even for the same species.

The table lists the classes the detector actually reported, with how often each
one occurred, so there is nothing to guess. Anything left unmapped counts as
`animal`, which is why a single-class detector needs no configuration at all.

Applying a change **re-reads the detections already stored** - every detection
keeps the raw class it was reported with, so correcting a mapping never means
running the detector again. The boxes do not move, so geo-referencing and
tracking stay valid; only the species-dependent analytics need re-running.

**Only the detector's own answers are replaced.** A box follows the new
mapping when it still says what the mapping made of its class before - or
nothing at all (`animal`). A box that has been identified since - by a
classifier, by a label synced across from the other camera - keeps that
species, and pressing **OK** without changing anything changes nothing. The
labelling tool's boxes are not listed as a detector: their species is the
label, and they have no class to map. The choices made for one detector are
kept while you look at another; **OK** applies them all.

Before 9.1 every box of the selected source was re-resolved from its raw
class: **OK** took the species off every box a classifier had named, and with
the labelling tool's own source selected - it was offered like a detector -
turned every hand label into `animal`.

### Classification results, and how they reach everything else

The [classifiers](pipeline.md#classification) record their answers in
`classification.gpkg` with the evidence behind each one - the model used, the
per-frame probability, and the vote margin per animal. Nothing else in the
plugin reads that file, so a further step copies the answers onto the animals
themselves:

| Result | Written to |
|--------|------------|
| occlusion, per frame | the detection's `occlusion` attribute |
| species, per animal | the track's species **and** its detections' |
| sex, per animal | the track's `sex` attribute |
| life stage, per animal | the track's `age` attribute |

which is what makes them visible to the exports, the map layers, the survey
analytics and the labelling tool without any of those needing to know
classification exists. Species is written at both levels because the exports
and the analytics filter on the *detection's* species; the track carries the
individual's answer, and the detections carry it so the existing queries find
it.

Three things this never does:

- **It never changes a track you annotated by hand.** A labelling-tool track
  keeps everything you gave it.
- **It never overwrites a species the detector itself identified** - only
  animals still recorded as `animal` are filled in, so a class mapping you
  configured is not quietly undone. There is an option to let the classifier
  win everywhere if you want that.
- **It never becomes the only copy.** `classification.gpkg` remains the record,
  so applying the results again is always safe: one click of **→ Apply
  Results** puts the classifications back, rather than re-running anything.
  (A changed detector class mapping leaves them alone since 9.1 - see above.)

### Enums and custom fields

An **enum** is a reusable list of values - `sex`, `age` and `occlusion` are
ordinary enums you can extend. Values keep their identity when renamed, so
fixing a label never orphans the data using it.

> **Changed in 6.1.** New projects seed `occlusion` as `clear` / `occluded`,
> matching what the occlusion classifier reports so that predictions need no
> translation. Projects created earlier keep the values they have - enum ids
> are append-only and are never renumbered - and a classifier is pointed at
> them through its label mapping. Migrating a 5.x flight appends any level it
> carries (`none`, `partially`, `fully`) rather than dropping it.

A **custom field** adds an attribute to detections, tracks, frames or the
project. Enum-typed fields are picked from a list, which is how typos are kept
out; `string` fields remain available for genuinely free-form notes.

Custom fields now travel with the data through geo-referencing and tracking and
reach the exports - in 5.x they stayed in `labels.json`.

---

## Re-running steps

Steps know what they depend on. Re-running detection marks geo-referencing,
tracking, the perpendicular distances and the population estimate as **out of
date** - their files are kept, they are simply flagged. The panel shows the
flag on every step it applies to (🟠 *Out of date*), for the camera selected
for that step, until the step has run again.

**Reset Step…** (next to Refresh Status) deletes one step's outputs so it runs
from scratch. The list offers every step that has results, separately for the
thermal and the RGB camera (the thermal/RGB track match once, for both), and
it names what depended on the step before doing anything.

Results that are kept can never be mistaken for the new ones: a box and a
track are numbered once and for all. When a step is reset - or its file is
deleted by hand - and run again, the new boxes and tracks number on from every
number that anything in the flight's folder still refers to, so what was
computed for the old ones (map positions, track membership, matches,
classifications) does not attach to the new.

---

## Export

The **Export** box on the Processing tab writes the current flight out in a
standard format. Species names and enum values are resolved, so nothing
receives an internal id, and custom fields travel where the format has room.

| Format | For | `not-an-animal` |
|---|---|---|
| **COCO** | detection training; carries custom fields as annotation attributes | dropped |
| **YOLO** | training dataset: `images/`, `labels/` and `data.yaml` | dropped |
| **MOT** | tracking benchmarks: a MOTChallenge sequence (see below), with a sidecar for what the columns cannot hold | dropped |
| **TRex `.npz`** | back to TRex, or into another flight with the [TRex import](pipeline.md#trex-tracklet-import): one file per track with the fields that import reads, boxes in the pixels of the extracted frames (tick *Labels already in undistorted frame space* when importing them), and `classes.txt` naming the class numbers | dropped |
| **GeoJSON (animals)** | detections as points, or tracks as lines, in the project CRS | kept |
| **GeoJSON (segmentations)** | SAM3 mask outlines as polygons - exported from the [Segmentation Tool](tools.md#segmentation-tool), one feature per object with prompt, frame, object id and confidence | n/a |
| **Camtrap DP** | survey package after [Camtrap DP 1.0](https://camtrap-dp.tdwg.org): deployment, media, observations (see below) | kept as `blank` |
| **Darwin Core Archive** | GBIF publishing | never included |

Things worth knowing:

- **A box is exported as a box of its animal.** Species, sex and age are
  mostly known per animal - the classifiers vote over a whole track, the
  labelling tool and the inventory edit the track - while the boxes keep
  what the detector called them, often just `animal`. Every format
  therefore writes a tracked box with **the animal's species**: the track's
  own where the animal was identified, otherwise what most of its boxes were
  called. The animal's **sex, age and approval** travel with it: as
  attributes of a COCO annotation, as properties in GeoJSON, as columns of
  the MOT sidecar, and as `sex`, `lifeStage` and
  `identificationVerificationStatus` (`verified` once approved) in Darwin
  Core. A box that belongs to no track keeps its own species, and a box
  marked `not-an-animal` stays one even inside a track. A whole track marked
  `not-an-animal` takes its boxes out of the training formats with it.
  (Before 9.1 the exports read the boxes alone: a classified and checked
  flight left as `animal` everywhere, and Darwin Core held every such animal
  back for having no species.)
- **Darwin Core writes one occurrence per track**, not per detection - a track
  is one animal seen once, and publishing every detection would report the same
  roe deer hundreds of times. Tracks whose species has no scientific name are
  held back, and the export says how many.
- **The GeoJSON formats, Camtrap DP and Darwin Core need the target CRS**, and refuse
  before asking where to save rather than writing coordinates in the wrong
  reference system.
- **"Include images"** copies the frames the export refers to alongside it.
  It is on by default and applies to the four formats that name images:

  | Format | Where the images land |
  |---|---|
  | COCO | `images/` next to the JSON |
  | YOLO | `images/`, beside `labels/` |
  | MOT | `img1/`, the MOTChallenge layout - **every** frame of the flight, as `000001.jpg`, `000002.jpg`, … |
  | Camtrap DP | `media/`, and `filePath` points there |

  Only frames carrying a detection are copied (MOT excepted: a sequence is
  all of its frames), and frames with no image on
  disk are reported rather than silently skipped. Turn it off when the
  annotations are all you need - the frames are usually the heaviest part of a
  project. The GeoJSON formats and TRex `.npz` reference no image, so the option is
  disabled for them.

  Two consequences worth knowing. YOLO is a folder layout rather than a
  manifest - nothing in it names the images, and a label is found by swapping
  `images` for `labels` in the path - so without the images the dataset does
  not resolve at all. Camtrap DP's `filePath` follows the choice: with media it
  points at `media/`, without it stays relative to the target folder, so the
  package only resolves next to the flight it came from.

  `val` in `data.yaml` names the training images so the file is valid as
  written; split it before believing any validation number.

A format that is not in the list can be written by a class of your own: the
format **Custom exporter…** hands the flight's detections, tracks and
segmentation masks to it ([Custom Implementations](custom-implementations.md#exporter)).

### Several flights as one dataset, with splits

*Processing → Export* writes one flight. **Survey Analytics → Export →
Dataset Export** writes the flights ticked in the Survey box as one dataset,
in the same formats, and says for every flight whether it is trained on,
validated on or tested on.

**A flight goes into one split whole.** Its frames are seconds apart and show
the same animals from almost the same place. Frames of one flight on both
sides of a split measure how well a model remembers, not how well it
generalises - so the splits are made of flights, never of frames or labels.

| Setting | |
|---|---|
| **Format** | The formats of the single-flight export |
| **Flight / Split** | The ticked flights, each with **Train**, **Validation**, **Test** or **Leave out** (in the survey, not in the dataset). A flight nobody placed is trained on. |
| **Train / validation / test** and **Seed**, **Assign** | Deals every listed flight into the splits at random by these shares of the flights. The same seed deals the same way every time. Whole flights are dealt, so with few flights the shares are met only roughly; a split with a share gets at least one flight where there are enough. Single flights can be changed in the table afterwards. |
| **Include detections labelled 'not-an-animal'**, **Include images** | As for one flight |
| **Folder** | Where the dataset is written; empty = `dataset` in the survey folder |

```
<folder>/
├── splits.json            {"train": [flight, ...], "val": [...], "test": [...]}
├── dataset.json           format, camera, classes, what each flight gave
├── train/<flight>/...     the flight as the single-flight export writes it
├── val/<flight>/...
└── test/<flight>/...
```

- **Classes are named alike in every flight.** Species ids are a flight's
  own - roe deer may be 3 in one flight and 7 in the next - so for **COCO**
  and **YOLO** the classes are numbered by species name over all flights.
- **COCO** also gets one `annotations.json` per split with all its flights;
  an image is `<flight>/images/<name>` and carries its `flight`, without
  which a track id means nothing.
- **YOLO** gets one `data.yaml` at the top that lists the image folders of
  every flight under `train`, `val` and `test`.
- The other formats are a folder per flight inside its split - for **MOT**
  that is the layout of the benchmark itself (`train/<sequence>`).
- **What is exported** is what the flights hold for the survey's camera.
  With *Only animals confirmed by the other camera* ticked in the Survey box,
  only the boxes of tracks the other camera saw too are written - cleaner
  labels, without the animals only one camera could see - and `dataset.json`
  says so (`confirmed_by_other_camera`). Every flight must then have been
  matched. The species filter and the survey area are questions of an
  analysis and do not apply.
- **Exporting again** into the same folder is fine while every flight is in
  the split it was in. A folder that holds an earlier export in which a
  flight was in another split is refused, naming the flight - otherwise it
  would be left in both.
- A flight that cannot be exported (no detections, say) is named in the log
  and in `dataset.json` under `not_exported`; the others are written.

The splits, shares and seed are saved with the QGIS project, per flight
folder, so renaming a flight keeps its split.

### The Camtrap DP package

The package follows **Camtrap DP 1.0**: `datapackage.json` names the profile
and the three table schemas, and each table has every field of its schema, in
the schema's order (readers take the column names from the schema and the
values by position).

- **Deployment** - the flight. Its location is the centre of the animals
  seen, and `coordinateUncertainty` says how far the furthest one is from it.
- **Media** - the frames that carry a box, with their capture time,
  `fileMediatype` and a `filePath` inside the package (`media/…` with
  *Include images*, else relative to the flight's folder).
- **Observations** - two kinds, as the format provides:
  - one **media** observation per box, with its place on the frame
    (`bboxX` … `bboxHeight`, as fractions of the frame);
  - one **event** observation per tracked animal, from its first frame to
    its last, with its species, `sex` and `lifeStage`. The boxes of an animal
    carry the same `eventID`.

  `classificationMethod` is `human` for a hand-labelled box and for an animal
  approved in the inventory or the labelling tool, otherwise `machine` with
  the detector's confidence as `classificationProbability`.
- What the format has no column for is in `observationTags`, as `key:value`
  pairs: the **position** of the animal (`latitude`, `longitude` - a
  deployment has one location, and a drone's animals are spread over the
  flight), your custom fields, and the plugin's name for a species that has
  no scientific name yet.
- The package's `taxonomic` list names every species seen that has a
  scientific name, with its GBIF taxon key where one is set.

Three things are yours to check before publishing: **`contributors`** (the
plugin enters itself - add the people responsible), **`project.samplingDesign`**
(`systematicRandom`, which fits a flight along planned lines) and the
licences, which the plugin does not know.

The export **refuses** rather than write something false: without the target
CRS, when no box is geo-referenced (the deployment needs a location - it used
to be written as latitude 0, longitude 0), and when frames have no capture
time with a time zone.

Before 9.1 the package named the Camtrap DP profile and met little of it: no
`contributors`, `project`, `spatial`, `temporal` or `taxonomic`, no table
schemas, no `filePublic` / `fileMediatype`, no `eventStart` / `eventEnd`, and
columns of its own (`vernacularName`, `taxonID`, `latitude`, `longitude`, one
per custom field) that the schema does not know.

### The MOT sequence

```
<export folder>/
├── seqinfo.ini        # name, frameRate, seqLength, imWidth, imHeight, imExt
├── gt/gt.txt          # frame,id,bb_left,bb_top,bb_width,bb_height,conf,class,visibility
├── img1/000001.jpg …  # with "Include images"
└── attributes.csv     # frame,id,species,confidence,sex,age,approved,<your fields>
```

- `gt.txt` is a MOTChallenge **ground truth** file: frames count from 1,
  `conf` is the "evaluate this row" flag (1), `class` is 1 for every animal -
  the class the benchmark tools evaluate - and `visibility` is 1. Species
  have no column in the format; they are in `attributes.csv`, with the
  detector's confidence, keyed by the same `frame` and `id`.
- A `not-an-animal` box is left out by default. Kept, it is written the way
  the format marks such things: flag 0, class 8 (distractor).
- Frame *n* of the flight is image *n + 1* of the sequence, whether or not an
  animal is on it - a tracker run on `img1` numbers its output by image, and
  that number has to be the one in `gt.txt`. `seqLength` is the number of the
  flight's frames, `frameRate` comes from their capture times.
- Only boxes that belong to a track are written.

Before 9.1 the export wrote `gt.txt` beside the images, with the detector's
confidence as the flag, classes counted from 0 (which the benchmark tools
refuse) and a tenth column, without `seqinfo.ini`, and copied only the frames
that had a box, under their own names.

If a track export comes back empty it says why. The usual cause is a tracking
run that never reached the store: `tracks.csv` exists, so tracking looks as
though it worked, but the exports and analytics read the store. Re-run
**Geo-reference detections** and then tracking.

---

## What the analytics counted

Density, coverage, distance sampling and population estimation now record the
filter they used beside the result - which tracking run, whether manual tracks
were included, which species, how many false positives were excluded. A number
can be traced back to the rows behind it.

Two rules apply to all of them:

- **One tracker run contributes.** Built-in, BoxMOT and TRex are alternative
  descriptions of the same animals; pooling two would double-count.
- **Manual tracks are added, not chosen between.** Labels are usually animals
  the detector missed. The exception is a label created with *Import as label
  track*, which replaces the tracker track it came from rather than adding to
  it.

### Counting one species

The **Species** box at the top of the tab decides which species the analytics
count. It applies to the whole tab, because a density map of roe deer and an
abundance estimate of everything are not comparable - the filter belongs to the
question rather than to one product.

- **All species** (the default) counts everything, as every earlier version
  did. It means *no filter*, not "every species in today's list", so a species
  added later stays included without revisiting the tab.
- Untick it to choose species individually. `not-an-animal` is never offered:
  it is excluded from every analytic either way.
- The **coverage map is unaffected** - it counts frames rather than animals.
- The choice is recorded in the provenance, so a result says which species it
  counted.

### One result, or one per species

Ticking several species pools them into a single result by default: one density
raster, one abundance figure. **Separate result per species** runs the analytic
once per species instead, writing one result each:

| Analytic | Pooled | Per species |
|---|---|---|
| Density heatmap | `density_tracks.tif` | `density_tracks_roe-deer.tif`, … |
| Distance sampling | `distance_sampling_tracks.json` | `distance_sampling_tracks_roe-deer.json`, … |
| Population estimation | `population_estimate.json` | `population_estimate_roe-deer.json`, … |

Each result records the species it counted, and the summary dialogs and layer
names carry it through. Two details:

- **A species with nothing to count is skipped**, not given an empty result,
  and the skipped ones are named in the log.
- **A species too thin to fit a detection function is reported and skipped**,
  rather than failing the whole run. With several species it is normal for the
  rare ones to have too few distances - that is a result about those species,
  not an error about the others. If none can be fitted, the run fails and says
  so for each.

The filter is applied when the analytic runs, and each observation counts as
what its animal (or box) is **now**: the perpendicular distances are written
once, but classifying, relabelling or marking a false positive afterwards
changes what distance sampling and the population estimate count without
calculating the distances again. If the filter matches nothing the step stops
and says so, rather than falling back to the legacy text files, which know
nothing about species.

The selection is not saved with the project. Species belong to a flight's own
`project.gpkg`, so an id carried into another flight would mean something else
there.

---

## Legacy text outputs

`detections.txt`, `georeferenced.txt`, `tracks.csv` and `tracks_pixel.csv` are
still written beside the new files, controlled by **Also write legacy text
outputs (.txt / .csv; will be removed in future)** in the Flight box of the Input
tab.

**Nothing in the plugin reads them.** Every step, layer, overlay and analytic
reads the store, so turning the switch off costs nothing but disk writes - and
it is how you find out whether scripts of your own still depend on them before
the files disappear.

Two consequences of that:

- **A 5.x project must be migrated once** before anything works. **Migrate
  5.x…** appears next to the target folder when there is something to import.
  Before 6.0.0 the tools reconstructed what they needed from the text files;
  those reconstructions guessed at which detection a track point came from, so
  they are gone.
- **A step that has run is decided by the store**, not by its text file being
  on disk. Deleting `tracks.csv` no longer resets tracking - delete
  `bambi_t/tracks.gpkg`, or use **Reset Step**. The same holds for what a
  step or a button asks for before it starts: a flight folder that holds the
  stores and none of the `detections_t`, `georeferenced_t` or `tracks_t`
  folders can be geo-referenced, tracked, measured and added to the map.

`fov_polygons.txt` is written both ways: to the store, which is what the
coverage map, the transect areas and the FoV layers read, and as text for
external scripts. The segmentation JSON and `labels.csv` are not covered by the
switch, because no step writes them to the store yet - turning it off would
otherwise delete your only copy.
