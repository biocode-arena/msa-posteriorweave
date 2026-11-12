# Design card: posteriorweave (msa)

> Algorithmic similarity and reference-relative distinctiveness only. Scores depend on the ontology version and the named reference library; they are not percentages, not evidence of code copying or of access to source code, and an unexplained component is not evidence of novelty. draft ontology, not reviewed by a domain expert

## Resemblance (method level)

| Reference | S at method level | Share of components explained alone |
|---|---|---|
| muscle | 0.710 | 0.619 |
| famsa | 0.369 | 0.381 |
| mafft | 0.475 | 0.595 |
| clustalo | 0.369 | 0.381 |
| kalign | 0.355 | 0.310 |

muscle explains the largest share of this tool's components alone (0.619).

## Outside the library

RUS is 0.143: the slot-weighted share of this tool's components whose method no reference tool uses.

Counting the 1 unmapped item as explained gives RUS 0.125; counting it as unexplained gives 0.250.

The reference tools score 0.083 to 0.357 against each other; this tool is within that range. Leave-one-out RUS of each reference, scored against the other references: muscle 0.083, famsa 0.321, mafft 0.333, clustalo 0.357, kalign 0.250. Each reference is scored against the other 4 references and this tool against all 5, so the two numbers are not on equal terms.

By prior-art tier: published_in_field 0.143, related_in_field 0.000, textbook 0.000, none_recorded 0.000. The tier none_recorded means that the prior-art file records no earlier use; it is not evidence that none exists.

Components that no reference tool explains:

| Slot | Concept | Prior-art tier | Basis | Evidence |
|---|---|---|---|---|
| guide_tree | `guide_tree/agglomerative_clustering/expected_accuracy_linkage/unlisted` | published_in_field | The ProbCons source code (1.12) joins the pair with the highest expected-accuracy similarity and sets the similarity of the new cluster to the sum of the two child similarities, times the similarity of the joined pair, divided by two; the paper's guide-tree section was behind a paywall and was not read. | msa.cpp:1045-1049; msa.cpp:1064-1064 |

## Not measured

Design choices with no ontology term. They are in neither the numerator nor the denominator of RUS:

| Slot | Description | Reason |
|---|---|---|
| sequence_weighting | Each sequence receives the inverse of the bounded sum of cubed initial pairwise similarities, including self-similarity, and these fixed redundancy weights enter consistency and profile-column scoring. | no family/method fits: these weights come from pairwise similarities before any guide tree or multiple alignment exists, not from tree branches or per-column residue frequencies. |

Slots in which the mapping found no component: auxiliary_evidence.

This card does not measure the effect of any component on benchmark results.

## Provenance

- Extractor: gpt-6-astra, prompt version extraction_v2, 185 anchors checked against the source.
- Mapper: gpt-6-astra, prompt version mapping_v2.
- Ontology: ontology_v1.yaml, version 1, sha256 0f6b59f18406.
- Reference library: msa_sota_v1 (muscle, famsa, mafft, clustalo, kalign).
- Prior-art file: prior_art_v1.yaml, version 1, status draft.
