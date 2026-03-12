
# Gloss-based Word Sense Disambiguation (WSD)

A Python project for robust word sense disambiguation of verbs using semantic similarity between sentence context and WordNet glosses.

## Overview

This project implements a semantic similarity-based approach to verb WSD. The core logic in `gloss_wsd.py` selects the most likely WordNet synset for a verb in context by comparing the input sentence to the glosses (definitions) of candidate synsets using sentence embeddings.

## Methodology

### Step 1: Candidate Synset Selection

For a given verb lemma and part of speech, all WordNet synsets are retrieved. Low-frequency synsets can be filtered out.

### Step 2: Semantic Similarity Scoring

For each candidate synset, the gloss (definition) is compared to the input sentence using a sentence embedding model (e.g., SentenceTransformers). The cosine similarity between the gloss and the sentence context is computed.

### Step 3: Ranking and Output

Candidate synsets are ranked by similarity score. The top candidates are displayed in a rich table, including their frequency, lexname, root hypernym, synset name, definition, and example usages.

## Features

- **Semantic Similarity**: Uses sentence-transformer models to compare sentence context with WordNet glosses
- **WordNet Integration**: Retrieves and filters candidate synsets for a given verb
- **Rich Output**: Displays ranked synset candidates with detailed information
- **Frequency Filtering**: Optionally filters out rare synsets

## Dependencies

- **Natural Language Processing**: spaCy, NLTK
- **Machine Learning**: scikit-learn, torch, sentence-transformers
- **Data Processing**: numpy
- **CLI and Formatting**: typer, rich
- **External APIs**: wikipedia-api

## Installation

```bash
make install
```

This will:
- Install all Python dependencies
- Download the spaCy English language model (`en_core_web_sm`)
- Download the SentenceTransformer model (`all-mpnet-base-v2`)

## Usage

```bash
# Run the main analysis application
make run

# Fetch data
make fetch

# Run verb gloss WSD analysis
make analyse

# Evaluate results against golden standard
make evaluate

# Show installed packages
make show

# Clean temporary files
make clean
```

## Project Structure

```
verb-gloss-wsd/
├── VerbGlossWSD/          # Main package directory
├── pyproject.toml         # Project configuration and dependencies
├── Makefile              # Build and run commands
└── README.md             # This file
```

## Algorithm Flow

1. **Input**: Provide a sentence, verb lemma, and part of speech
2. **Candidate Retrieval**: Get all WordNet synsets for the lemma and POS
3. **Similarity Scoring**: Compute semantic similarity between the sentence and each synset's gloss
4. **Ranking**: Sort candidates by similarity score
5. **Output**: Display ranked synsets and select the best match

## Contributing

This project implements a research-oriented approach to verb WSD. Contributions should focus on improving the accuracy of semantic similarity scoring, candidate filtering, and output presentation.

## License

MIT License - see LICENSE file for details.