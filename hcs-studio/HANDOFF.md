# Handoff — where HCS Studio stands (2026-11-28)

Read this with `CLAUDE.md` (rules, conventions, architecture) when picking up the work in a new
session. Branch: `claude/keen-heisenberg-lod7dm`.

## State

- All phases (PROMPT.md 0–10, PROMPT_ADDON.md 11–15, PROMPT_ILASTIK.md 16a–h,
  PROMPT_PLATFORM.md 17–28) are built. Linux suite: 712 passed, 0 failed. Done-when audit
  (`docs/done_when.md`, `scripts/done_when_audit.py`): 52 criteria — 33 met, 11 met on
  synthetic data, 7 waiting for data, 1 open (Cellpose fine-tuning accuracy gain: needs 20–40
  annotated fields of the hardest cell line + a GPU).
- Windows (workflow `hcs-studio-windows`, run 9, commit 3c4bf1f): 599 tests passed, 0 failed;
  installer builds, installs silently, installed copy passes `hcs-studio selftest` 10/10.
  Installer artifact: https://github.com/thanhtam9295/sam3/actions/runs/45573414143
  (`HCS-Studio-0.1.0-cpu-setup.exe`, CPU build; GPU build on request: `-Variant cuda`).
- The user installed it on their PC (DESKTOP-34UCUHI, Claude app 7.37095.0): **the GUI opens and
  shows images** (first real Windows GPU/driver check — passed).

## Open with the user

1. **Nikon `.nd2` reader on a real file** (Phase 1 main criterion; the reader has only seen
   `FakeND2`): `C:\Data JiSORA\488 Nucleus Plate.nd2` (Nikon JiSoRa demo data, Day1; original at
   `H:\Nikon JiSoRa Demo Data\Day1`). Needed: output of
   `hcs-studio.exe inspect "C:\Data JiSORA\488 Nucleus Plate.nd2"` (prints the reader's view +
   raw nd2 structure) and what NIS-Elements shows (wells, fields/well, channels, Z planes/step,
   pixel size). Compare and fix `io/` Nikon reader if they differ (CLAUDE.md rule 8: show the
   file structure before changing reader behaviour). Then Operetta and ImageXpress plates.
2. **Segmentation tools the user expected**:
   - Cellpose is bundled (pipeline step "Segmentation: Cellpose", not a napari plugin);
     weights download from Hugging Face on first use.
   - SAM 3 is never bundled: own venv `C:\envs\sam3` (Python 3.12, torch, facebookresearch/sam3,
     einops, pycocotools, psutil, setuptools<81, numpy<2), gated weights (facebook/sam3 access +
     `huggingface-cli login` by the user — never handle the token), then Tools → SAM 3 settings.
     Offered: a "Set up SAM 3…" button that automates this.
   - **StarDist is not in the app** (never in the spec). Proposed: own environment + worker, like
     SAM 3 (TensorFlow kept out of the app), step "Segmentation: StarDist" with
     `2D_versatile_fluo`. **Waiting for the user's yes** (new heavy dependency → ask first).
3. Remote Control: the user's folders (`Data JiSORA`, `Desktop`) are listed but refused for
   cloud sessions with no reason given (app is current). Computer use is not offered in their
   app. A Claude Code session on their PC (or commands they run in cmd) is the working route.
4. Still waiting for data/decisions (details in `docs/done_when.md` → "needs"): Prism /
   SynergyFinder references, Coloc 2 fields, manual counts, bead stack, QC fields, assay control
   plates, spheroid/kinetic/screening/Cell Painting plates, `.ilp` projects, Echo/D300 file;
   decisions on MuSyC, RDKit (PAINS), MSR formula (Eastwood 2006, unverified vs NCATS AGM), GR
   interval convention (Hafner, unverified), server location, SMTP + scheduler, assistant key
   (via the secure credential form only).

## How to continue on the user's PC

```bash
git clone https://github.com/thanhtam9295/sam3.git
cd sam3
git checkout claude/keen-heisenberg-lod7dm
```

Start Claude Code in that folder; it reads `hcs-studio/CLAUDE.md` and this file. Raw data folders
(e.g. `C:\Data JiSORA`) are read-only: never write into them.
