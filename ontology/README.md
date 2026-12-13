# Plains Cree Morphology Research Ontology

Version **1.0.0**, created 2026-12-08.

This package is the formal, evidence-first description of what the Cree
Morphology Without A Key project can actually say about Plains Cree morphology.
It is deliberately narrower than a general linguistic ontology and more
demanding than a graph of co-occurring strings.

The central rule is simple:

> A recurring character sequence is not a morpheme. A boundary is not a
> morpheme. An FST analysis is evidence of the analyser's analysis, not
> independent linguistic truth.

The released knowledge graph therefore contains **zero validated morphemes**.
It contains 7,559 observed FST morph surfaces, 4,105 candidate morphemes, 1,578
benchmark word forms, 903 human-key rows, and a reified evidence record for
each segmentation. The empty `crm:ValidatedMorpheme` class is a deliberate
epistemic boundary, not an omission.

## Files

| File | Purpose |
| --- | --- |
| `cree-morphology.ttl` | OWL 2 / RDFS ontology: classes, properties, vocabulary, constraints entry points |
| `shapes.ttl` | SHACL 1.0 shapes for the released graph |
| `context.jsonld` | JSON-LD 1.1 context used by the instance graph and the website payload |
| `README.md` | This human-readable specification and modelling rationale |
| `RESEARCH.md` | Research and architecture note: standards, alternatives, references, limitations |
| `CHANGELOG.md` | Version history and the reason for each modelling change |
| `queries.rq` | Auditable SPARQL queries over the graph |
| `../cree_morphology/ontology/build.py` | Deterministic extractor from released artefacts |
| `../cree_morphology/ontology/validate.py` | Structural validator and optional SHACL runner |
| `../data/ontology/knowledge_graph.jsonld` | Released JSON-LD instance graph |
| `../data/ontology/summary.json` | Counts, graph analysis, source/method inventory, limitations |
| `../data/ontology/review_queue.json` | Pending human/LLM review items; nothing here is a fact |

## Why RDF/OWL and JSON-LD?

The project already has heterogeneous artefacts: JSONL gold data, gzipped
training types, CSV human-key rows, JSON inventories, experiment outputs, and a
website build. It needs stable identifiers, explicit relations, and provenance
that survives a format change. RDF gives globally identifiable nodes and
predicates; OWL gives a declarative class/property layer; SHACL gives executable
constraints; JSON-LD gives a browser-friendly serialisation of the same graph.
The ontology does not require a reasoner or a triple store to be useful. The
released files can be opened in Protégé, Apache Jena, GraphDB, or read directly
by the website.

A property graph (for example Neo4j) was considered. It would be convenient for
traversal, but the project's central requirement is not traversal alone: it is
to preserve the distinction between an observed string, a segmentation
occurrence, an inventory surface, a candidate hypothesis, and a validated
morpheme, with source/method/status on every assertion. Reified RDF evidence
records express that directly and keep the data portable. A bespoke JSON schema
would be smaller, but it would lose interoperability with OntoLex-Lemon and
LexInfo and would make validation project-specific. OntoLex-Lemon alone was
also insufficient: its core `Form`/`LexicalEntry` model does not by itself carry
the character offsets, the analyser/human source, or the epistemic status of
each component. OntoLex-Morph's descriptive morphology is a useful alignment,
but it is an emerging community module, not a final W3C Recommendation, and it
does not solve this project's evidence problem without reification.

## The five-level distinction

The same visible string can play several roles. The ontology never collapses
them:

1. **`crm:SurfaceString`** — an exact written character sequence in a stated
   orthography. Identity is string identity after NFC, not linguistic identity.
2. **`crm:MorphemeSurface`** — a recurring surface in the released FST morph
   inventory, with training token/type frequencies and observed positions.
3. **`crm:SegmentationComponent`** — one ordered occurrence inside a particular
   segmentation, with index and half-open character offsets.
4. **`crm:CandidateMorpheme`** — a hypothesis that a surface is a morphological
   unit, with a deterministic basis and an explicit `unvalidated` status.
5. **`crm:ValidatedMorpheme`** — a unit with an independent validation record
   and a source-supported role. The released graph has no instances.

The classes are intentionally not arranged as a single chain of subclasses.
A surface can occur as a component, and a component can point to a surface, but
neither relation licenses the claim that the string is a morpheme. A candidate
is a separate hypothesis node, not the same node retyped.

## Core classes

### Surface and lexical entities

| Class | What it means here |
| --- | --- |
| `crm:SurfaceString` | Exact written string, with orthography and dialect |
| `crm:WordForm` | A word-sized form in a released dataset; may carry several segmentations |
| `crm:Segmentation` | Reified analysis dividing one word into ordered components |
| `crm:BenchmarkSegmentation` | An FST-derived segmentation of a benchmark item |
| `crm:HumanKeyRow` | A human-printed split row, with audit status and source |
| `crm:SegmentationComponent` | One occurrence with index and offsets |
| `crm:MorphemeSurface` | Recurring FST inventory surface, with frequencies |
| `crm:Allomorph` | Source-validated surface variant; no instances asserted |
| `crm:LexicalEntry` | Analyser-supplied lemma; no dictionary sense asserted |
| `crm:CandidateMorpheme` | Hypothesis about a surface; always unvalidated here |
| `crm:Morpheme` | Abstract class kept for interoperability; no instances |
| `crm:ValidatedMorpheme` | Independently validated unit; no instances |

### Morphological roles

`crm:Root`, `crm:Stem`, `crm:Prefix`, `crm:Preverb`, `crm:Suffix`,
`crm:InflectionalMorpheme`, and `crm:DerivationalMorpheme` exist as classes,
but **no inventory surface is assigned one of these roles by this graph**.
Position in a word is represented separately as `crm:SurfacePosition`
(`initial`, `medial`, `final`, `only`). Word-initial position is not evidence
for prefix status, and word-final position is not evidence for suffix status.
The project's mechanical `stem` in `website/build_data.py` is not automatically
a linguistic `crm:Stem`.

### Interpretation and research entities

`crm:MorphologicalCategory`, `crm:PartOfSpeech`, `crm:AnalysisTag`,
`crm:MorphosyntacticFeature`, `crm:Gloss`, `crm:SemanticFunction`,
`crm:GrammaticalFunction`, `crm:Dialect`, `crm:Orthography`,
`crm:CompositionBucket`, `crm:SourceDocument`, `crm:Dataset`,
`crm:AnalysisMethod`, `crm:Experiment`, `crm:ValidationRecord`,
`crm:EvidenceRecord`, `crm:EvidenceStatus`, and `crm:ResearchQuestion`.

Raw analyser tags are `crm:AnalysisTag`, not `crm:MorphosyntacticFeature`.
The project has not mapped its tag set to LexInfo or UniMorph, and this ontology
does not pretend otherwise. Part-of-speech codes are preserved verbatim. Glosses
are copied only from human-key rows; no gloss is generated.

## Core properties

| Property | Domain → range | Notes |
| --- | --- | --- |
| `crm:hasSurfaceString` | surface-bearing entity → `SurfaceString` | Functional; string identity only |
| `crm:writtenRep` | `SurfaceString` → `xsd:string` | Exact NFC string |
| `crm:hasDialect` | word/segmentation/surface string → `Dialect` | Plains, Woods and Swampy are separate |
| `crm:hasOrthography` | `SurfaceString` → `Orthography` | Detected from characters; no transliteration |
| `crm:hasSegmentation` | `WordForm` → `Segmentation` | Not functional: sources can disagree |
| `crm:segments` | `Segmentation` → `WordForm` | Inverse of `hasSegmentation` |
| `crm:containsComponent` | `Segmentation` → `SegmentationComponent` | Order is carried by `componentIndex` |
| `crm:componentOf` | component → segmentation | Inverse of `containsComponent` |
| `crm:componentIndex` | component → `xsd:nonNegativeInteger` | Zero-based, contiguous |
| `crm:startOffset`, `crm:endOffset` | component → integer | Half-open character offsets |
| `crm:componentSurface` | component → `MorphemeSurface` | Occurrence to inventory link |
| `crm:surfacePosition` | component → `SurfacePosition` | Observed string position, not grammar |
| `crm:hasCompositionBucket` | word → `CompositionBucket` | Deterministic benchmark bucket |
| `crm:hasPartOfSpeech` | word → `PartOfSpeech` | Source code preserved |
| `crm:hasAnalysisTag` | word → `AnalysisTag` | Raw tag, no universal mapping |
| `crm:hasGloss` | word → `Gloss` | Human-key gloss only |
| `crm:hasLemma` | word → `LexicalEntry` | Analyser-supplied |
| `crm:hasEvidence` | assertion → `EvidenceRecord` | Not functional; multiple independent records |
| `crm:evidenceStatus` | evidence → `EvidenceStatus` | Observed / analyser-derived / human-attested / induced / … |
| `crm:producedBy` | evidence or segmentation → `AnalysisMethod` | Method is not validation |
| `crm:usedDataset` | evidence or segmentation → `Dataset` | Released artefact |
| `crm:derivedFrom` | evidence or experiment → source/document/dataset/experiment | Provenance |
| `crm:memberOfCluster` | surface → `SurfaceCluster` | Exploratory similarity; not allomorphy |
| `crm:hasClusterMember` | `SurfaceCluster` → surface | Explicit inverse for cluster-first queries |
| `crm:validatedBy` | validated entity or evidence → `ValidationRecord` | Never points to the FST |
| `crm:supports`, `crm:contradicts` | evidence → assertion | Conflicts remain visible |
| `crm:hasSourceDocument` | word/human key row/segmentation → source | Bibliographic trace |
| `crm:attestedInTraining` | word/surface → boolean | Only against the released training inventory |
| `crm:surfaceFrequency` | `MorphemeSurface` → integer | Training morph tokens |
| `crm:compositionItems` | `CompositionBucket` → integer | Published benchmark count for that bucket |
| `crm:sourceId` | `SourceDocument` → string | Short CSV source identifier |
| `crm:typeFrequency` | `MorphemeSurface` → integer | Distinct training word types |
| `crm:initialCount`, `medialCount`, `finalCount`, `onlyCount` | surface → integer | Observed training positions |

## Evidence model

Every segmentation and every word has at least one `crm:EvidenceRecord`.
An evidence record names:

- `crm:evidenceStatus` — one of `observed`, `analyser-derived`,
  `human-attested`, `induced`, `experiment-derived`, `unverified`, `contested`,
  `rejected`;
- `crm:producedBy` — an `AnalysisMethod` (FST, human printed split, surface
  clustering, BPE, Unigram, Morfessor, SAMDS, validation);
- `crm:usedDataset` — a released `Dataset`;
- `crm:derivedFrom` — a `SourceDocument`, `Dataset`, or `Experiment`;
- optional `crm:validatedBy` — a `ValidationRecord`, only when an independent
  validation exists.

The human-key `audit_status` is preserved verbatim on the row:
`verified_exact`, `citation_corrected`, `corrected`,
`reconstructed_from_table`, `unsupported_split`, `unverified`,
`starred_ungrammatical`, `not_cree`, `duplicate`, and any other recorded value.
The mapping to evidence status is conservative: verified/corrected rows are
`human-attested`; not-Cree/duplicate rows are `rejected`; unsupported and other
rows are `contested`. No row is silently promoted.

The FST evidence record is `analyser-derived` and has **no**
`crm:validatedBy`. The E26 human-key evaluation is recorded as an experiment
result, not as a validation of the analyser. The FST has incomplete coverage;
the released evaluation reports 166 Plains key words with no analysis. That
number is not hidden by the graph.

## Dialects and orthography

`crm:dialectPlains`, `crm:dialectWoods`, and `crm:dialectSwampy` are distinct
nodes. The graph preserves the row's dialect; Woods and Swampy rows are never
pooled into Plains counts. The human-key v2 file contains 469 Plains rows over
462 distinct Plains words, 432 Woods rows, and 2 Swampy rows. The 462 is a
finding: v2 keeps seven duplicate-word conflict rows, and the older summary
reports 463 distinct Plains words for `cree_splits.csv`. The graph records the
v2 row set and does not overwrite the older figure.

`crm:orthographySRO`, `crm:orthographySyllabics`, `crm:orthographyMixed`, and
`crm:orthographyUnknown` are detected from characters. No transliteration is
performed.

## Graph construction

The builder consumes only released artefacts:

| Source | Use |
| --- | --- |
| `data/gold/gold_heldout_benchmark.jsonl` | 1,578 word forms and FST segmentations |
| `data/gold/gold_train_types.jsonl.gz` | training type attestation and surface frequencies |
| `results/train_morph_counts.json` | 7,559 FST inventory surfaces and token counts |
| `results/morph_vocab.json` | 600-surface frequency excerpt (dataset metadata) |
| `data/human_key/cree_splits_v2.csv` | 903 human rows, audit statuses, glosses, dialects |
| `data/external/unimorph_cre.tsv`, `results/external_key_check.json` | UniMorph external comparison; no boundaries, zero benchmark overlap |
| `results/allomorph_clusters.json` | 499 clusters; only the published largest clusters become `SurfaceCluster` nodes |
| `website/assets/data/figures.json` | published composition counts, checked against recomputation |
| `data/gold/gold_stats.json`, `results/human_key_stats.json` | released counts used as checks |
| `results/human_key_eval.json`, `results/e31_key_eval.json`, `results/train_morph_counts.json` | experiment and coverage records; not separate validation |

The training graph is represented by aggregate surface attestations by default,
not 23,568 individual word nodes. This keeps the released JSON-LD at about 23 MB
rather than a much larger file while preserving type/token frequency and every
benchmark/key occurrence. `--include-training` adds all 23,568 training word
forms and their segmentations for consumers that need the full word-level graph.

The builder refuses to write if:

- a component sequence does not concatenate to its word;
- an index or offset is not contiguous;
- a reference is dangling;
- a candidate is typed as validated;
- a validated morpheme lacks a validation record;
- the recomputed composition buckets differ from the published
  `395 / 731 / 437 / 15 / 0`.

## Validation

```bash
make ontology                 # rebuild + stdlib validation
make ontology-full            # include all 23,568 training word forms
# optional, in a venv with: pip install -r ontology/requirements-optional.txt
make check-ontology
```

`make check-ontology` refuses to report a pass when `pyshacl`/`rdflib` are
missing. The stdlib validator is the default because the project's core
dependencies do not include an RDF engine.

The stdlib validator checks 31,543 nodes, every component join, every evidence
status, every human-key row, dialect separation, dangling references, the
composition counts, and the zero-validated boundary. It is not a general RDF
reasoner; it is a project-specific invariant checker. `shapes.ttl` contains the
SHACL shapes for consumers that have a full SHACL engine. If `pyshacl` is not
installed, `--shacl` reports that limitation rather than claiming a pass.

The ontology files are Turtle. They can be parsed by `rdflib`, Apache Jena,
Protégé, or any conforming RDF tool. The JSON-LD instance file embeds the
context from `context.jsonld` so it is self-contained in a browser.

## Example: a benchmark word

The following is a schematic of the released shape; concrete hashes are
omitted. It is not a new morphological claim; every value comes from the source
artefacts.

```turtle
crmd:word/… a crm:WordForm ;
    crm:hasSurfaceString crmd:surface/… ;
    crm:hasDialect crm:dialectPlains ;
    crm:inDataset crmd:dataset/… ;
    crm:hasSegmentation crmd:segmentation/… ;
    crm:hasCompositionBucket crm:bucketSuffixOnly ;
    crm:hasEvidence crmd:evidence/… .

crmd:segmentation/… a crm:Segmentation, crm:BenchmarkSegmentation ;
    crm:segments crmd:word/… ;
    crm:hasMethod crmd:method/… ;
    crm:usedDataset crmd:dataset/… ;
    crm:containsComponent crmd:component/… .
```

The component's `crm:startOffset` and `crm:endOffset` are half-open character
offsets into the word; its `crm:componentIndex` is zero-based. The component's
`crm:componentSurface` points to the recurring FST surface when one exists. The
component is **not** typed `crm:Morpheme`.

## Query examples

`queries.rq` contains runnable SPARQL for:

- all segmentations of a word, with ordered components and offsets;
- surfaces shared by the most benchmark words;
- the `suffix_only` reuse bucket with evidence;
- the evidence ledger by method and status;
- a dialect-separation guard;
- candidate morphemes that have no role/category;
- the asserted validated-morpheme count (zero);
- the human-key audit distribution with dialect kept separate.

## Known limitations

- The FST is a hand-built analyser, not a validated lexicon.
- The human key is a set of printed splits, not a set of lexical entries.
- The FST inventory is incomplete; the released evaluation reports 166 Plains
  key words without an analysis.
- The `suffix_only` bucket is defined by FST morph attestation, not by a
  linguistic theory of composition.
- Surface clusters are exploratory and are not allomorphy.
- Co-occurrence and shared components do not establish word families, paradigms,
  or grammatical rules.
- No graph embedding, link prediction, or GNN is implemented. Those are
  exploratory research directions, not results.
- No LLM-generated gloss, category, or role is stored as fact. The review queue
  is the only place for proposals, and it is explicitly pending.

## Citation and licence

Cite the repository and this ontology version. The ontology is released with the
project's repository; source-row licences are recorded on each
`crm:SourceDocument` and in `data/human_key/SOURCES.md`. The ontology does not
relicense the underlying Cree text, dictionary data, or publications.
