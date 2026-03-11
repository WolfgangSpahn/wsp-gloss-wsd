# Verb Gloss Word Sense Disambiguation (WSD)

A Python project for robust word sense disambiguation of verbs using syntactic parsing and WordNet frame matching.

## Overview

This project implements a novel approach to verb WSD through `verb_gloss_wsd(sentence, lemma)` that combines dependency parsing with WordNet frame templates to achieve accurate sense disambiguation.

## Methodology

### Step 1: Dependency Parsing and Clause Extraction

The sentence is dependency parsed and structured into a `VerbClause` object that captures all grammatical components:

```bash
ROOT verb
 ├── subject
 ├── object
 ├── iobject
 ├── complements
 ├── modifier
 ├── prepositional
 ├── auxiliary
 ├── negation
 ├── particle
 ├── coordination
 ├── discourse
 └── punctuation
```

### Step 2: WordNet Frame Template Conversion

WordNet frames are converted into standardized templates using placeholders:

- `{somebody} {verb}s {something} to {somebody}`
- `{somebody} {be} {verb} {something}`
- `{something} {verb}s`
- `{somebody} {verb}s {somewhere}`

### Step 3: Frame Template Matching

From the parsed `VerbClause`, we generate a WordNet frame template that represents the syntactic structure of the input sentence. This template is then compared against candidate templates derived from each synset in the lemma's synset list.

### Step 4: Gloss Adaptation

For each candidate template, we generate an adapted gloss where:
- The gloss definition serves as the verb
- Other placeholders are filled with components from the `VerbClause`
- This creates contextually relevant sense definitions

### Step 5: Best Match Selection

The candidate template that best matches the input sentence structure determines the correct word sense, providing robust disambiguation based on syntactic and semantic compatibility.

## Features

- **Syntactic Analysis**: Comprehensive dependency parsing with spaCy
- **Frame-based Matching**: WordNet frame templates for structural comparison
- **Contextual Glosses**: Dynamic gloss generation using sentence components
- **Robust Disambiguation**: Multi-layered approach combining syntax and semantics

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

1. **Input**: `verb_gloss_wsd(sentence, lemma)`
2. **Parse**: Extract `VerbClause` from dependency parse
3. **Template Generation**: Create frame templates from WordNet synsets
4. **Matching**: Compare sentence structure with candidate templates
5. **Gloss Adaptation**: Generate contextual glosses for each candidate
6. **Selection**: Return the best matching word sense

## Contributing

This project implements a research-oriented approach to verb WSD. Contributions should focus on improving the accuracy of syntactic parsing, frame template matching, and gloss adaptation techniques.

## License

MIT License - see LICENSE file for details.