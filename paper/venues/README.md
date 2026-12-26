# Venue presentations

These are local candidates, not submitted manuscripts and not proof of acceptance. The ISCB routes (GLBIO proceedings, GLBIO abstract, ISMB/ECCB abstract) were removed on 2026-12-26 because the ISCB policy on large language models forbids LLM-drafted sections and abstracts; the full route assessment, the verified facts (with URLs and access date) and the owner items are in [submission routes](../../docs/submission_routes.md).

| File | Use |
| --- | --- |
| `xai2027_abstract.txt` | Plain-text abstract (246 words) for the XAI World Conference 2027 route (Mechanistic Interpretability track). The track's page rules apply to the paper, which must be condensed into Springer LNCS by the author; no LNCS class is vendored here. |
| `workshop_abstract.txt` | Plain-text abstract (235 words) of `paper/workshop.tex` for an ICLR 2027 workshop route (the accepted list and per-workshop rules are UNVERIFIED). |
| `cbm.pdf`, `cbm.tex`, `cbm_abstract.txt`, `cbm_highlights.txt`, `cbm_highlights.tex`, `cbm_cover_letter.txt`, `cbm_author_fields.md` | Journal fallback for Computers in Biology and Medicine. Owner decision needed on the authorship rule first (see the routes document). |
| `figure_alt_text.txt` | Main figure description for portal accessibility fields. |
| `references.bib` | Normalized copy of `paper/references.bib` for the editable sources. |
| `manifest.json` | Presentation input and output hashes and abstract word counts. |

The neutral workshop layout (`paper/workshop.tex`) and the double-blind copies (`paper/blind/`) are built by `tools/build_pdfs.py`, not by this generator. FM4Science is not a target (its contributions must be primarily human-authored), MLCB is on a watchlist and no material is prepared for either.

Run `python tools/build_venue_materials.py --compile`. The generator derives the CBM body from the scientific master (`paper/main.tex`, which now has no venue-specific omissions) and the existing generated inserts, not from model inference. Render and inspect regenerated PDFs before uploading. Use the common `paper/supplement.pdf` as the separately marked supplement when a venue allows one. Code and unchanged numeric evidence remain at their existing repository and Zenodo version.

Original MINTS source is MIT; original manuscript and scientific outputs are CC-BY-4.0. The OUP authoring template that the removed GLBIO candidate used (LPPL 1.3-or-later) is no longer in the tree; it remains in git history.
