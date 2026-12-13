# Research and architecture note

Version 1.0.0 · 2026-12-08

This note records the research behind the ontology and graph, the alternatives
that were rejected, the extraction architecture, and the limits of what the
result can support. It is deliberately short enough to audit alongside the
Turtle files.

## 1. Problem framing

The repository's research question is whether a language model can learn
reusable morphological structure from limited Plains Cree text without manual
morphological annotation, and whether that structure improves generalisation to
unseen word forms. The study separates **discovery**, **reuse**, and
**modelling**.

An ontology cannot answer that question by itself. It can do four narrower
things:

1. make the entities and evidence types explicit;
2. preserve the difference between observed strings and linguistic units;
3. connect word forms, segmentations, components, sources, methods, and
   experiments without changing any experiment's measurement;
4. make it possible to query whether a component is merely frequent, attested in
   training, or actually supported as a morpheme.

The graph therefore models the project's evidence, not an idealised lexicon. It
does not add a new training signal, a new segmentation, or a new gloss.

## 2. Standards reviewed

### RDF, RDFS, OWL 2, JSON-LD

RDF 1.1 supplies the triple model and global identifiers. RDFS supplies the
basic class/property hierarchy. OWL 2 supplies disjointness, functional
properties, inverse properties, and domain/range statements. JSON-LD 1.1 gives a
JSON serialisation with an explicit context, which is what the browser reads.

The ontology uses OWL 2 DL-compatible constructs but does not require a
reasoner. It avoids constructs that would make the graph inconsistent merely
because an analyser is incomplete. For example, it does not declare
`crm:WordForm` disjoint with `crm:MorphemeSurface`: a free-standing word can also
be an inventory surface, and pretending otherwise would create false
inconsistency.

### SHACL

SHACL 1.0 is used for structural constraints: exactly one surface string per
word, one dialect, at least one evidence record, contiguous components,
mandatory audit status, and a validation record for any validated morpheme. The
shapes live in `shapes.ttl`; the stdlib validator enforces the project-specific
invariants that are awkward in SHACL (offset joins, composition counts,
zero-validated count). A SHACL engine is optional, not required for the site.

### OntoLex-Lemon

The W3C Ontology-Lexica Community Group's *Lexicon Model for Ontologies*
(2016) provides `ontolex:LexicalEntry`, `ontolex:Form`, and
`ontolex:writtenRep`. The project's `crm:WordForm` and `crm:SurfaceString` align
with `ontolex:Form`; `crm:LexicalEntry` aligns with `ontolex:LexicalEntry`.
OntoLex is a model for lexical resources, not a morphological validator. It does
not by itself carry the per-component evidence or offsets this project needs.

### OntoLex-Morph

The OntoLex Morphology module (community draft, `ontolex.github.io/morph`)
distinguishes descriptive morphology (a form consists of morphs) from
word-formation and inflection rules, with `morph:Morph`, `morph:consistsOf`,
`morph:baseForm`, and grammatical meaning values. The project adopts the
descriptive idea but not the stronger claim that every inventory item is a
`morph:Morph`. The module is emerging, not a final W3C Recommendation, and its
`morph:Morph` is still a linguistic unit; using it directly for all 7,559 FST
surfaces would overstate the evidence. The graph keeps `crm:MorphemeSurface` and
`crm:CandidateMorpheme` separate, and would align a future validated unit with
`morph:Morph`.

### LexInfo

LexInfo 3.0 is the data-category ontology used with OntoLex-Lemon. It supplies
part-of-speech and morphosyntactic categories. The project does **not** map its
analyser tags to LexInfo wholesale: the tag strings (`Ipc`, `VAI`, `Pl`, `Obv`,
`Cnj`, …) are preserved as `crm:AnalysisTag` with a source code, while
part-of-speech values are `crm:PartOfSpeech`. A future mapping table could
justify LexInfo IRIs, but that mapping is not in the data and is not invented
here.

### GOLD

GOLD (General Ontology for Linguistic Description; Farrar & Langendoen 2003,
GOLD 2010) is a descriptive-linguistics ontology with classes for morphemes,
stems, allomorphy, and grammatical categories. It is useful as a conceptual
check and as an alignment target, but development stalled and its categories are
language-neutral. It cannot tell us whether a particular FST surface is a
Plains Cree morpheme. It is cited, not imported.

### UniMorph

UniMorph represents lemma + feature bundle for inflectional paradigms. The
project's E25 check established that the UniMorph `cre` file has **no morpheme
boundary annotation** and zero overlap with the benchmark, so it cannot grade
the segmentation benchmark. UniMorph is useful for feature vocabulary and
cross-linguistic interoperability, not for this segmentation task. The graph
does not claim UniMorph-style feature analyses for the FST tags.

### Universal Dependencies

UD was reviewed and is not applicable to the released artefacts: the project has
no dependency treebank, no UD annotation, and no sentence-level syntactic
analysis for the benchmark. Importing UD categories would create a syntactic
claim the data cannot support.

### GiellaLT

The GiellaLT `analyser-crk` is the hand-built finite-state analyser that produced
the gold benchmark and the morph inventory. It is a valuable linguistic
resource, but it is **not** an unsupervised model trained by this project and its
output is not independent validation. The ontology cites the analyser as an
`AnalysisMethod` and marks its evidence `analyser-derived`.

### Linguistic Linked Data and LLM-assisted construction

The broader linguistic-linked-data literature (for example Khan et al. 2022 on
recent advances in modelling linguistic linked data) supports RDF/JSON-LD as an
interoperable publication format. The Thoughtworks article on an ontology-LLM
approach to data modernisation describes a per-source ontology context,
reconciliation, gap classification, and human decision loop. That workflow is
adopted conceptually:

1. inspect each source's schema and artefacts;
2. extract candidate entities and relations with their provenance;
3. reconcile against the ontology;
4. classify gaps and conflicts;
5. put uncertain items in a review queue;
6. let a human accept, reject, or amend;
7. only then add a validation record and update the graph.

The implementation does steps 1–3 deterministically and writes steps 5–7 as an
explicit queue. It does not call an LLM to invent Cree morphology. The 2025–2026
literature on LLM-assisted ontology engineering and knowledge-graph validation
is consistent on this point: LLMs are useful for proposals, mapping, and
conflict detection, but standalone LLM validation is weak and human-in-the-loop
review improves precision and structural validity.

## 3. Alternatives considered

| Alternative | Why not chosen |
| --- | --- |
| Plain JSON/property graph only | Easier traversal, but no standard predicate semantics or SHACL; provenance would be bespoke and harder to reuse |
| OntoLex-Lemon only | Lexical entries and forms, but no per-component offsets/evidence; would force a false choice between form and morpheme |
| OntoLex-Morph only | Emerging module; `morph:Morph` would overstate FST surfaces; still needs reified evidence |
| Full GOLD import | Large, stalled, language-neutral; would not resolve Cree-specific evidence |
| Neo4j/Property Graph | Good for graph algorithms, but adds a service and loses portable RDF/JSON-LD publication; the website needs a small static payload |
| Graph embeddings / GNN now | Interesting for link prediction, but no validated labels; training on FST surfaces would learn the analyser's biases, not Cree morphology |
| LLM-generated glosses/categories | Would fabricate linguistic facts; explicitly prohibited |

## 4. Ontology design

### Reification

A direct `WordForm -> Morpheme` edge cannot carry component order, character
offsets, source, method, and evidence per component. The graph therefore
reifies `crm:Segmentation` and `crm:SegmentationComponent`. This is the central
modelling decision:

```
WordForm --hasSegmentation--> Segmentation --containsComponent--> Component
                                      |                              |
                                      +--hasEvidence--> Evidence     +--componentSurface--> MorphemeSurface
```

A word can have several segmentations (FST and human; or two human sources that
disagree). They are not merged or voted on.

### Identity

- `crm:SurfaceString` identity: dialect + exact NFC string.
- `crm:WordForm` identity: dialect + normalised written form.
- `crm:Segmentation` identity: source row or benchmark word + method.
- `crm:SegmentationComponent` identity: segmentation + zero-based index.
- `crm:MorphemeSurface` identity: dialect + FST surface.
- `crm:CandidateMorpheme` identity: candidate surface + basis version.
- `crm:EvidenceRecord` identity: source row/word + method + dataset.

The builder uses SHA-1-derived stable local IRIs under
`https://haaaarsh4.github.io/cree-morphology-research/kg/`. The displayed Cree
string is never the only identifier. Unicode is preserved in NFC; the source
orthography is not transliterated.

### Evidence status lattice

The status vocabulary is not a numeric confidence score. It records the kind of
warrant:

- `observed` — the string/relation is in a released artefact;
- `analyser-derived` — the hand-built FST produced it;
- `human-attested` — a human source printed the split, subject to its audit;
- `induced` — a dictionary-free statistical method produced it;
- `experiment-derived` — a measurement/aggregate, not a linguistic unit;
- `unverified` — no independent validation;
- `contested` — sources disagree or the row is unsupported;
- `rejected` — not Cree, duplicate, or otherwise unusable.

A candidate is always `unverified`. A validated morpheme would require
`crm:validatedBy` pointing to a `ValidationRecord`; none exists in the released
graph.

## 5. Graph construction

The extractor reads released JSON/CSV/JSONL artefacts only. It does not rerun
the FST, the tokenizers, or model training. It builds:

- 1,578 benchmark word forms with FST segmentations and evidence;
- 903 human-key rows (469 Plains, 432 Woods, 2 Swampy) with audit status,
  source, confidence, lineage, and gloss where present;
- 7,559 FST inventory surfaces with token/type frequencies and position counts;
- 4,105 candidate morphemes (surfaces with at least two training types);
- 10 published largest surface clusters, marked exploratory;
- source, dataset, method, experiment, validation, status, dialect, orthography,
  position, and composition vocabulary nodes;
- composition buckets recomputed from the benchmark and checked against the
  published `395 / 731 / 437 / 15 / 0`.

The default JSON-LD is about 23 MB because it contains every inventory surface and
every benchmark/key component. Training word forms are represented by aggregate
surface attestations; `--include-training` adds 23,568 word nodes and their
segmentations. The website payload is a 2.5 MB filtered view; it adds no facts.

## 6. Graph analysis

The summary reports structural facts, not Cree grammar:

- 436 bipartite connected components over released words and shared surfaces;
  the largest has 2,920 nodes, and the median is 2. This is a property of the
  released word/surface incidence graph, not a claim about word families.
- 179 surfaces occur in more than one observed position. This is descriptive;
  it does not establish free or bound status.
- 40 highest-degree shared surfaces are listed for inspection. The list includes
  very short strings such as `w`, `t`, and `n`; these are exactly the cases where
  a frequency-only reading would overclaim. The site labels them "surface", not
  "morpheme".
- The top benchmark co-occurrences are listed with counts and no rule
  interpretation.
- 1,578 benchmark surfaces split into seen/unseen against the training inventory;
  the exact numbers are in `summary.json`.

Graph embeddings, link prediction, and GNNs are **not** implemented. A future
experiment could use the graph as a relation-typed input (for example R-GCN or
GraphSAGE), but with zero validated morphemes and FST-derived labels, any
prediction would be a prediction about the analyser's inventory, not about
Cree morphology. That distinction must be stated before any such experiment.

## 7. LLM-assisted workflow

The Thoughtworks pattern is implemented as an auditable boundary, not as an
automatic knowledge generator:

1. **Source context.** Each source is registered with path, licence, role, and
   method.
2. **Candidate extraction.** Deterministic scripts extract strings, counts,
   segmentations, audit statuses, and source references.
3. **Ontology mapping.** The extractor creates only classes/properties that the
   source supports; raw tags remain `AnalysisTag`.
4. **Conflict detection.** Composition counts, component joins, dialect
   separation, and source counts are checked against published artefacts.
5. **Review queue.** `data/ontology/review_queue.json` contains pending
   candidate-morpheme questions, contested human rows, and exploratory clusters.
   An LLM may propose an answer or a mapping here; the proposal is not a fact.
6. **Human validation.** A `crm:ValidationRecord` must be added, with a named
   reviewer and evidence, before a `crm:ValidatedMorpheme` can exist.
7. **Update.** The graph is rebuilt; the validator refuses a validated node
   without validation.

The queue is deterministic at build time. No LLM call is made by this
repository, and no LLM output is stored in the released graph.

## 8. Limitations and threats to validity

- **Analyser circularity.** The benchmark's "gold" is FST-validated, not
  independently human-validated. The graph's `analyser-derived` status is the
  honest label. The E26 human-key comparison is a separate evaluation, not a
  validation of the FST.
- **Coverage.** The FST does not analyse every word; 166 Plains key words have no
  analysis in the released E26 numbers. The graph preserves missing analyses as
  absent evidence, not as zero boundaries.
- **Human key is not a lexicon.** It records printed splits, sometimes from
  paradigms, with 3 unsupported splits and 11 not-Cree rows in v2. It does not
  supply a validated role for each piece.
- **Dialect.** Woods (432 rows) and Swampy (2 rows) are present in the key but
  are not pooled with Plains. Any cross-dialect query must filter dialect
  explicitly; the supplied query does.
- **Composition bucket.** `suffix_only` depends on the FST morph inventory and
  training attestation; it is a research operationalisation, not a universal
  definition of compositional reuse.
- **Surface clusters.** The 499 clusters are exploratory. The graph records only
  the published largest clusters and labels them as not validated allomorphy.
- **Graph analysis.** Degree, components, and co-occurrence are descriptive.
  They do not identify morphemes, word families, or paradigms.
- **No reasoner run.** OWL axioms are documented but not used to infer new
  facts. The SHACL run is optional; the stdlib validator checks the project
  invariants. This is a deliberate choice to avoid a false sense of logical
  completeness.

## 9. References

Standards and primary resources:

- RDF 1.1 Concepts and Abstract Syntax. W3C Recommendation, 2014.
  https://www.w3.org/TR/rdf11-concepts/
- RDF Schema 1.1. W3C Recommendation, 2014.
  https://www.w3.org/TR/rdf-schema/
- OWL 2 Web Ontology Language: Structural Specification and Functional-Style
  Syntax. W3C Recommendation, 2012. https://www.w3.org/TR/owl2-syntax/
- Shapes Constraint Language (SHACL). W3C Recommendation, 2017.
  https://www.w3.org/TR/shacl/
- JSON-LD 1.1. W3C Recommendation, 2020. https://www.w3.org/TR/json-ld11/
- PROV-O: The PROV Ontology. W3C Recommendation, 2013.
  https://www.w3.org/TR/prov-o/
- OntoLex-Lemon: Lexicon Model for Ontologies. W3C Ontology-Lexica Community
  Group Report, 2016. https://www.w3.org/2016/05/ontolex
- OntoLex-Morph: The OntoLex Module for Morphology (community draft).
  https://ontolex.github.io/morph/
- LexInfo 3.0. https://www.lexinfo.net/ontology/3.0/lexinfo
- Cimiano, P., Buitelaar, P., McCrae, J., Sintek, M. (2011). LexInfo: A
  declarative model for the lexicon-ontology interface. *Web Semantics*.
  https://www.sciencedirect.com/science/article/abs/pii/S1570826810000892
- GOLD (General Ontology for Linguistic Description), 2010.
  https://linguistics-ontology.org/
- Farrar, S., & Langendoen, D. T. (2003). A Linguistic Ontology for the
  Semantic Web. *GLOT International* 7(3), 97–100.
- UniMorph schema and data. https://unimorph.github.io/schema
- Batsuren, K., et al. (2022). UniMorph 4.0: Universal Morphology. LREC 2022.
  https://aclanthology.org/2022.lrec-1.89.pdf
- GiellaLT `lang-crk`. https://github.com/giellalt/lang-crk
- Khan, A. F., et al. (2022). When linguistics meets web technologies. Recent
  advances in modelling linguistic linked data. *Semantic Web*.
  https://journals.sagepub.com/doi/full/10.3233/SW-222859

LLM-assisted ontology and knowledge-graph work:

- Thoughtworks. An ontology-LLM approach to data modernization.
  https://www.thoughtworks.com/en-ca/insights/blog/legacy-modernization/an-ontology-LLM-approach-to-data-modernization
- Li, J., Garijo, D., & Poveda-Villalón, M. (2026). Large Language Models for
  Ontology Engineering: A Systematic Literature Review. *Semantic Web:
  Interoperability, Usability, Applicability* 17(4).
  https://doi.org/10.1177/22104968261465514
- Doumanas, D., Bouchouras, G., Soularidis, A., Kotis, K., & Vouros, G. (2024).
  From Human- to LLM-Centered Collaborative Ontology Engineering. *Applied
  Ontology* 19(4). https://doi.org/10.1177/15705838241305067
- Knowledge graph validation by integrating LLMs and human-in-the-loop (2025).
  *Information Processing & Management*.
  https://www.sciencedirect.com/science/article/pii/S030645732500086X
- Ontology Generation Using Large Language Models (ESWC 2025).
  https://doi.org/10.1007/978-3-031-94575-5_18

Graph representation learning (not implemented here):

- Bordes, A., Usunier, N., Garcia-Durán, A., West, R., & Yakhnenko, O. (2013).
  Translating Embeddings for Modeling Multi-relational Data. NeurIPS.
- Hamilton, W. L., Ying, R., & Leskovec, J. (2017). Inductive Representation
  Learning on Large Graphs. NeurIPS.
- Schlichtkrull, M., et al. (2018). Modeling Relational Data with Graph
  Convolutional Networks. ESWC.

Project artefacts:

- `data/gold/gold_heldout_benchmark.jsonl`
- `data/gold/gold_train_types.jsonl.gz`
- `data/human_key/cree_splits_v2.csv`
- `results/train_morph_counts.json`
- `results/allomorph_clusters.json`
- `results/human_key_eval.json`
- `website/assets/data/figures.json`
