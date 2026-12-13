# Changelog

## 1.0.0 — 2026-12-08

Initial ontology and released evidence graph.

- Added RDF/OWL ontology with reified `Segmentation` and `SegmentationComponent`
  occurrences, separate `SurfaceString`, `MorphemeSurface`,
  `CandidateMorpheme`, and `ValidatedMorpheme` classes.
- Added SHACL shapes for words, segmentations, components, candidates, evidence,
  human-key rows, surfaces, clusters, and validated morphemes.
- Added JSON-LD context and self-contained JSON-LD instance graph.
- Added deterministic extractor from the released 1,578-item FST benchmark,
  903-row human key v2, 7,559-surface FST inventory, training attestations, and
  published composition buckets.
- Added 4,105 unvalidated candidate morphemes. No validated morphemes are
  asserted; the FST and the human key are not treated as independent validation.
- Added evidence records with source, method, dataset, status, and validation
  relations; human-key audit statuses are preserved verbatim.
- Added dialect separation for Plains, Woods, and Swampy Cree.
- Added surface-cluster nodes for the published largest clusters, explicitly
  marked exploratory and not allomorphy.
- Added `summary.json` graph analysis (components, shared surfaces, positions,
  co-occurrence, source/method inventory) and a deterministic review queue for
  human/LLM-assisted proposals.
- Added a validator for offsets, joins, evidence, composition counts, references,
  and the zero-validated boundary; optional pyshacl run.
- Added the UniMorph cre external comparison as a dataset and experiment node;
  it is marked as having no boundary annotation and zero benchmark overlap, so
  it cannot be used as a segmentation key.
- Added website payload and dedicated Ontology page.

### Known record

The human-key v2 file contains 469 Plains rows over 462 distinct Plains words
(seven words have two conflict rows), 432 Woods rows, and 2 Swampy rows. The
older `cree_splits.csv` summary reports 463 distinct Plains words. The graph
records v2 and does not overwrite the older figure.
