# Submission routes

Retargeted on 2026-12-26. Nothing has been submitted, no portal account was used and no message was sent to any venue. The scientific master (`paper/main.tex`), saved evidence and failed gates are unchanged by this retargeting; only presentation files and route documents changed.

## Why the ISCB routes were removed

The ISCB policy on the acceptable use of large language models ([policy](https://www.iscb.org/about-iscb/policy-statements-bylaws-and-legal-documents/acceptable-use-of-large-language-models-policy), accessed 2026-12-26) forbids LLM-drafted sections and abstracts. This manuscript's design, code, runs and text were produced largely by AI agents acting for the author (stated in the paper's author declarations), so the GLBIO 2027 proceedings, GLBIO abstract and poster, and ISMB/ECCB abstract routes cannot be used with it. Their materials were removed from the build with `git rm` (`paper/venues/glbio*`, `paper/venues/ismb_abstract.txt`, `paper/venues/oup_waiver_request.txt`, the OUP class and bibliography styles and `paper/venues/vendor/`) and from `tools/build_venue_materials.py`. They remain in git history.

## Verified facts and what is not verified

"Verified" means read from the official page by the delegating agent on 2026-12-26 and recorded here and in `docs/venue_checks.json` as supplied; the paper/docs agent (X4) did not re-fetch them. Everything else is marked UNVERIFIED and must be checked at the page before use.

| Route | Verified (accessed 2026-12-26) | UNVERIFIED |
| --- | --- | --- |
| [XAI World Conference 2027, Mechanistic Interpretability track](https://xaiworldconference.com/2027/call-for-papers/) | Upload deadline 1 February 2027; single-blind review; Springer LNCS format; short papers 10 to 16 pages; no dual submission; AI tools allowed, with the authors responsible for the content. | Time zone of the deadline; whether references, appendices and the supplement count toward 10 to 16 pages; track-specific rules; notification and camera-ready dates; fees and registration; Springer's own generative-AI wording; the official LNCS class (none is vendored here). |
| [ICLR 2027 workshops](https://iclr.cc/Conferences/2027/WorkshopGuidelines) | Suggested contribution deadline 1 February 2027 (a suggestion, not a universal deadline). | The accepted workshop list, any workshop's topic fit, page limit, anonymity, archival or overlap rule, AI policy and deadline. |
| [FM4Science](https://fm-science.github.io/cfp.html) | Contributions must be primarily human-authored, so this route is **not targetable** with the AI-written text of this manuscript. The page was still labelled as a workshop proposal. | Everything else. No materials are prepared for it. |
| [MLCB](https://www.mlsb.io/) | The site says MLCB is merging with MLSB into MLBio. | The 2027 call, dates, page limit, anonymity rule and AI policy. |
| Elsevier generative-AI policy ([policy](https://www.elsevier.com/about/policies-and-standards/generative-ai-policies-for-journals)) | Requires a declaration of AI use and bars generating sections without genuine author contribution. | Computers in Biology and Medicine's own guide (it returned HTTP 403 on 2026-12-26). The October 2026 details recorded below were seen then through a collaborative browser and are not re-verified. |

## XAI World Conference 2027 (primary candidate)

Use `paper/main.pdf` as the content base. It is 30 pages in a neutral article layout and the XAI short-paper limit is 10 to 16 pages in Springer LNCS, so the paper must be condensed by the author after the official LNCS class is obtained; `paper/workshop.pdf` (8 pages including references and an appendix) is the closest existing length. No LNCS file was invented or vendored, and the page count under LNCS has not been measured. XAI is single-blind, so the author-bearing PDFs are the right ones; do not upload the blinded copies. `paper/venues/xai2027_abstract.txt` is the plain-text abstract (246 words; the portal's word limit is UNVERIFIED). The paper's AI-use declaration already states the AI agents' role; the venue allows AI tools provided the author takes responsibility, so the author should reread the manuscript and be satisfied that the declaration is accurate before upload.

**Dual-submission ban.** XAI forbids dual submission. Do not send the same material to XAI and to any other venue at the same time, including an ICLR workshop with archival or overlap rules, the CBM fallback or a preprint server with its own rules, until each venue's overlap rule has been read.

## ICLR 2027 workshops (conditional)

Wait for an accepted, relevant workshop (mechanistic interpretability, biology or foundation-model evaluation) and read its own call: page limit, anonymity, archival status, overlap with other submissions and AI policy are UNVERIFIED. `paper/workshop.pdf` is a neutral article layout, not a venue style, and `paper/blind/workshop_blind.pdf` is its double-blind copy (no names, affiliation, e-mail, repository, dataset DOI or AI-tool names; a neutral "AI-assisted tooling" line). Replace the preamble with the workshop's style file; do not hand-write one.

## FM4Science and MLCB

FM4Science is not a target (human-authored requirement). MLCB is a watchlist item until the merged MLBio call, page limit, anonymity and AI policy are published and read.

## Conditional Computers in Biology and Medicine review (fallback, flagged)

`paper/venues/cbm.pdf` and `cbm.tex` present the master as a journal candidate with an abstract (246 words; limit 250), keywords, five highlights of at most 85 characters, figure alt text, the author declarations, data availability and the shared supplement, and `cbm_cover_letter.txt`. Earlier observations (2026-10-10, not re-verified): single-anonymized review, abstract at most 250 words, 1 to 7 keywords, editable LaTeX source and separate highlights required, subscription publication with no author fee and optional open access listed at USD 3,080.

**Owner decision needed before any use of this route.** Elsevier requires an AI-use declaration and bars generating sections without genuine author contribution, and the CBM guide's own authorship rule could not be read (403). The manuscript's design, code, runs and much of its text were produced by AI agents acting for the author. Whether this satisfies the journal's authorship rule is the owner's decision, not something this repository can settle; if in doubt, ask the editors before submitting. The existing declaration in the manuscript is honest and should not be softened for this route. `paper/venues/cbm_author_fields.md` lists the CRediT and competing-interest form actions that remain with the author.

## Owner items

1. Decide whether XAI (and which AI-use wording) is acceptable, obtain the LNCS class and condense the paper to 10 to 16 pages; confirm what counts toward the page limit.
2. Respect the XAI dual-submission ban across all routes.
3. Read the target ICLR workshop's call before adapting `paper/workshop.tex`.
4. Resolve the CBM authorship-rule question before using that fallback.
5. Do not use FM4Science, GLBIO, ISMB or ECCB with this manuscript.
6. Hosted CI for the commits that add the naive-versus-repaired, severity-matched and sign-flip analyses will be recorded after they are pushed; until then only runs 51615426932 (`cpu checks`) and 51615426754 (`linux strict regeneration`) at `6b75d41` are cited.

## Rebuild and inspect

Run `python tools/build_venue_materials.py --compile` with installed latexmk and the project dependencies, then `python tools/build_pdfs.py` for the main, supplement, workshop and blinded PDFs and `python tools/check_blind.py --strict` for the blinding check. `paper/venues/manifest.json` records inputs, outputs and word counts; the page counts and hashes of the last local rebuild are in the `x4_rebuild` entry of `docs/venue_checks.json`. The calendar (`docs/submission-calendar.ics`) holds reminders, not authorization.
