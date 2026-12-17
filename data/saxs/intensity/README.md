SAXS intensities against a forward model with the hydration shell and displaced solvent (JCTC revision, December 2026).

- `m6_runs.csv`: one row per construct and force field (77 constructs, three force fields) with the reduced chi-squared of the bead-level Debye curve, of FoXS with c1 = 1 and c2 = 0, and of FoXS with c1 and c2 fitted, each with the reported errors and with a 2% error floor, plus the fitted c1 and c2 and the back-mapping diagnostics.
- `m6_summary.csv` and `m6_summary.txt`: medians, shares and force-field comparisons with 95% bootstrap intervals over proteins.
- `curves/`: the measured and fitted profiles of each run (q in 1/Angstrom).
- Scripts: `extract_frames.py` (50 C-alpha frames per run), `backmap_fit.py` (PULCHRA and FoXS in IMP 2.25.0), `foxs_tools.py`, `m6_summary.py`, `validate_pulchra.py`.
- Measured profiles are the SASBDB intensity files, which are not redistributed here (`data/saxs/sasbdb/` is ignored by git). `sasbdb_profiles_manifest.tsv` lists the 14 files retrieved on 2026-12-16 for this comparison with their URLs, angular units (inferred from the q range and q_min times Rg), sizes and SHA-256 checksums, and the other 63 files were retrieved on 2026-12-08 for the Flory-axis letter. Set `BENDER_SASBDB` to the folder that holds them (see `paths.py`).
- PULCHRA was compiled from the source at github.com/euplotes/pulchra (the pirx.com download was unavailable).
