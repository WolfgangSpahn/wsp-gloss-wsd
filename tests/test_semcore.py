
import logging
import random

from nltk.corpus import semcor
import nltk
from nltk.corpus import wordnet as wn
from nltk.corpus import wordnet as wn

from rich.progress import Progress

from sentence_transformers import SentenceTransformer, util
model = SentenceTransformer('all-mpnet-base-v2')

from VerbGlossWSD.compare import noun_compare
from VerbGlossWSD.gloss_wsd import report_candidate_synsets
from VerbGlossWSD.log import logger, console
from VerbGlossWSD.utils import get_root_hypernym, get_root_chain

from tests.load_data import nlp


nltk.download('semcor')

test_samples = []
total_examples = 0
correct = 0
top3_correct = 0
reciprocal_ranks = []
scores = []

logger.info("Processing SemCor sentences and tagged sentences...")
sents = semcor.sents()
tagged = semcor.tagged_sents(tag='sem')

with Progress() as progress:
    task = progress.add_task("Processing SemCor", total=len(sents))
    for sent, tagged in zip(sents, tagged):
        for node in tagged:
            if isinstance(node, nltk.Tree):
                label = node.label()
                if hasattr(label, "synset"):
                    synset = label.synset()
                    if synset.pos() == wn.NOUN:
                        word = node.leaves()[0]
                        test_samples.append((word, synset, " ".join(sent)))
        progress.update(task, advance=1)

actual_test_samples = random.sample(test_samples, min(len(test_samples), 100))

for sample in actual_test_samples:
    word, synset, sentence = sample
    synset_lemma = synset.name().split('.')[0]
    logger.info(f"Testing word: '{word}' in sentence: '{sentence}' with gold synset: '{synset.name()}'")

    doc = nlp(sentence)

    # find lemma for the target word in the sentence
    lemma = None
    for token in doc:
        # Simplified lemma extraction: get lemma for first matching token, else fallback
        lemma = next((token.lemma_ for token in doc if token.text == word), synset_lemma)

    candidates = []
    for lsynset in wn.synsets(lemma, pos='n') :
        sim = noun_compare(nlp, model, lsynset, lemma, sentence)
        candidates.append((sim, lsynset))

    # sort by sim
    candidates.sort(key=lambda x: x[0], reverse=True)

    report_candidate_synsets(console, candidates, word, synset.name(), show_details=False)

    # statistics

    total_examples += 1
    sim, max_synset = candidates[0]
    # scores.append(sim)
    if max_synset.name() == synset.name():
        correct += 1
        top3_correct += 1
        reciprocal_ranks.append(1)
    else:
        top3_synsets = [cand[1].name() for cand in candidates[:3]]
        if synset.name() in top3_synsets:
            top3_correct += 1
            reciprocal_ranks.append(1 / (top3_synsets.index(synset.name()) + 1))
        else:
            reciprocal_ranks.append(0)


accuracy = correct / total_examples
top3_acc = top3_correct / total_examples
mrr = sum(reciprocal_ranks) / total_examples

console.print(f"Accuracy: {accuracy:.3f}")
console.print(f"Top-3 Accuracy: {top3_acc:.3f}")
console.print(f"MRR: {mrr:.3f}")