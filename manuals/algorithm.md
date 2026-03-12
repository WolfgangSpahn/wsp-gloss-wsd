
## Noun Word Sense Disambiguation

Given a target word in a sentence, the system performs **unsupervised Word Sense Disambiguation (WSD)** by ranking the candidate **WordNet noun synsets** for that word.

It first retrieves candidate senses using `wn.synsets(lemma, pos='n')`. Instead of embedding the entire sentence, the system constructs a reduced **context representation**. This consists of two parts: a **dependency fragment** around the target word, obtained from the parse tree as the chain from the target token toward the root, and a set of **information-carrying nouns** (NOUN and PROPN) extracted from the sentence while excluding stopwords and the target word itself. These elements are combined into a compact context string.

Each candidate synset is then evaluated against this context using **sentence embeddings** and several semantic similarity signals.

* The **first signal** is **gloss similarity**. For each synset, a gloss text is created from the synset definition, optionally prefixed by the definition of its first hypernym. The gloss may be split into smaller parts at punctuation or disjunctions such as “or”. Each part is compared to the sentence context using cosine similarity, and the highest similarity is retained. The gloss text is also prefixed with the synset’s lemma names.

* The **second signal** is **lemma similarity**, which compares the embedding of the synset’s lemma names with the embedding of the sentence context. This captures cases where synonyms or closely related lexical forms align with the context.

* The **third signal** is **substitution plausibility**. The target word in the sentence is replaced with the first lemma of the synset, and the similarity between the original sentence and the substituted sentence is computed. If the replacement preserves meaning, the candidate sense receives a higher score.

These three signals are combined into a single **semantic score** using a weighted sum:

```
0.5 × gloss similarity
+ 0.3 × lemma similarity
+ 0.2 × substitution plausibility
```

In addition, the system applies a small **sense-frequency prior**. WordNet lists synsets roughly in order of frequency, so the candidate at rank *i* receives a small bonus proportional to `1/(i+1)`, scaled by `0.05`. This slightly favors more common senses without overwhelming the semantic signals.

All candidate synsets are ranked using this **final score**. The highest-scoring synset is selected as the predicted sense, while the **top 3 candidates** are retained for downstream processing.

**Current performance (SemCor):**

* **Accuracy**: 0.660
* **Top-3 Accuracy**: 0.920
* **MRR**: 0.778
