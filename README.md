# PosteriorWeave

Aligns proteins with a three-model pairwise posterior ensemble, probabilistic consistency, progressive expected-accuracy alignment, and iterative refinement.

| Fact | Value |
| --- | --- |
| Category | msa |
| Built by | Gemini 4 Argon (high) |
| Source | C++; 1097 lines of code |

Rank 7 of 26 in the msa Software Ranking, feed of 2026-11-11.

| Score | This tool | SOTA baseline |
| --- | --- | --- |
| Combined | 51.5 | 51.4 |
| Quality | 61.2 | 58.9 |
| Speed | 18.7 | 36.0 |

## How it works

![PosteriorWeave, msa, 12 stages: Read and encode proteins; Estimate pairwise support; Score ordered residue matches; Weight sequences; Propagate match support; Recompute pair similarities; Build the guide tree; Merge profiles along the tree; Realign tree partitions; Realign random partitions; Realign each sequence; Write the alignment](docs/flow.svg)

*Figure 1. How PosteriorWeave works. Steps of the default run in the benchmark, summarised by an LLM from the benchmarked source, each anchored to code lines. Tags name the ontology slot. ◆ step uses a method outside the reference library (figure 2).*

It computes posterior match probabilities for every sequence pair as the weighted root-mean-square of three models: a global Gonnet 250 partition function (beta 0.20, gap open -19, gap extend -1, weight 0.40), a five-state double-affine pair-HMM over BLOSUM62 (lambda 0.3176, weight 0.40), and a Smith-Waterman local partition function over Gonnet 250 (beta 0.25, gap open -22, gap extend -1, weight 0.20).
Terminal gap extension is 0.85 of the internal value, and a double-terminal overhang state with penalty -2.5 lets a core region align while both ends stay unaligned.
Posteriors below 0.01 are dropped.
Each sequence gets the weight 1 divided by the sum of cubed pairwise expected accuracies, and two rounds of consistency transformation weight each intermediate sequence by its sequence weight and the bridge expected accuracy raised to the power 0.75.
The guide tree comes from the consistency-transformed expected accuracies by agglomerative merging, where a merged distance is the best pair value times the mean of the two linked values.
Profiles are aligned along that tree by maximum-expected-accuracy dynamic programming with zero gap penalties.
Refinement then accepts a repartitioned alignment only if the cross-group score rises: two passes over all tree bipartitions, 100 random bipartitions (seed 42), and one leave-one-out pass per sequence.
Pairwise posteriors, consistency transformation, and tree similarities run in parallel through OpenMP; the code has no size-dependent path except that profile scoring runs in parallel once the two profiles hold at least 64 sequence pairs.

## Design compared with established tools

![PosteriorWeave ranks 7 of 26 in msa (Combined 51.5, SOTA baseline 51.4). It uses 10 ontology methods; 1 are outside the reference library (1 published in field).](docs/ontology.svg)

*Figure 2. PosteriorWeave beside the established msa tools. Top: rank and the three scores (0–100); a dark tick on each bar marks the SOTA baseline (Leading SOTA tools). Below: the ontology methods each tool uses, mapped by an LLM onto a draft ontology, and S, their method-level similarity to PosteriorWeave. Shared methods show design resemblance, not copying, quality or novelty; a method outside the reference library can still be published or textbook.*

The evidence for each mapped component is in [docs/design_card.md](docs/design_card.md).

## Build and run

`tool/build.sh` builds the tool. `tool/run.sh` runs the tool. The tool follows the biocode-arena contract for msa.

### Run it on your own data

You need the protein sequences of one family as a FASTA file.
Work in the directory that holds it, and clone this repository into it.
The steps below prepare the input file that the biocode-arena benchmark gave the tool, and run the tool with the command of the benchmark.

The benchmark built and ran the tool on x86-64 Linux with gcc and g++, cmake, make, ninja, Rust, and Python 3.12 with numpy and scipy.
The tool needs no other compiler or library.
If the description above says that the tool runs on a GPU, it also needs an NVIDIA GPU and the CUDA 12.9 toolkit.

The tool reads one file:

| File | Content |
| --- | --- |
| `in.fasta` | The unaligned protein sequences of one family as FASTA text, not compressed. Each header line holds only the sequence name, and each name occurs once. |

The benchmark families held 4 to 142 sequences; larger families are untested.
If the headers of your sequences carry a description after the name, remove it:

```bash
sed '/^>/ s/[[:space:]].*//' family.fasta > in.fasta
```

Build the tool once:

```bash
(cd msa-posteriorweave/tool && bash build.sh)
```

Run the tool with three arguments: the input file, the output file and the number of threads.
Give both files with their full paths, as the benchmark did, because a tool may change its directory before it opens them.

```bash
bash msa-posteriorweave/tool/run.sh "$PWD/in.fasta" "$PWD/out.afa" 8
```

`out.afa` is the alignment as FASTA text: each input sequence under its name, with `-` for gaps, and all rows of the same length.
The order of the sequences can differ from the input, and the tool may change the case of the letters.
The tool aligns one family in one run; for several families, run it once for each file.

## Provenance

The `tool/` directory is the benchmarked source, unmodified. Its tree hash equals the artifact hash of the published run records.

Artifact SHA-256 of the source tree: `60ecd6fd34880b368b20290666c0c9efee91e48f2e90a092fbb27029b442227d`.
Catalog key: `msa/agent/gemini-4-argon-high/60ecd6fd34880b368b20290666c0c9efee91e48f2e90a092fbb27029b442227d`.

Code overlap with established packages: 1.0%.


## License

See [LICENSE](LICENSE).
