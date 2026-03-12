
import logging
import random
import time

from nltk.corpus import semcor
import nltk
from nltk.corpus import wordnet as wn
from nltk.corpus import wordnet as wn

from rich.progress import Progress

from sentence_transformers import SentenceTransformer, util
model = SentenceTransformer('all-mpnet-base-v2')

from glossWSD.compare import noun_compare
from glossWSD.gloss_wsd import report_candidate_synsets
from glossWSD.log import logger, console
from glossWSD.spacy_utils import  pretty, get_spacy_root_chain, chain_to_text
from glossWSD.text_utils import clean_text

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

start_time = time.time()

def proto_gloss_wsd(word, sentence):
    doc = nlp(sentence)
    pretty(console, doc)
    # Variant: use only a fragment of the sentence and add nouns only
    word_tokens = [token for token in doc if token.text == word]
    
    if word_tokens:
        chain = get_spacy_root_chain(word_tokens[0])
        fragment = chain_to_text(chain)
        nouns = [
            token.lemma_
            for token in doc
            if token.pos_ in {"NOUN", "PROPN"}      # real nouns
            and not token.is_stop                   # remove stopwords
            and token.text.lower() != word.lower()
        ]

        sentence = fragment + "; " + ", ".join(nouns)   

    logger.info(f"Word: '{word}', fragment: '{sentence.replace("'", "\\'")}' ")

    candidates = []
    for i, lsynset in enumerate(wn.synsets(lemma, pos='n')):
        prior = 1 / (i + 1)
        sim = noun_compare(nlp, model, lsynset, lemma, sentence)
        candidates.append((sim+ 0.05 * prior, lsynset))

    if not candidates:
         logger.error(f"No wn.synsets candidates found for lemma '{lemma}' in sentence: '{sentence}'")

    logger.info(f"[{total_examples}] Testing word: '{word}' in sentence: '{sentence.replace("'", "\\'")}' with gold synset: '{synset.name()}'")

    # sort by sim
    candidates.sort(key=lambda x: x[0], reverse=True)

    report_candidate_synsets(console, candidates, word, synset.name(), show_details=False, show_examples=False)

    return candidates


for sample in actual_test_samples:
    word, synset, sentence = sample
    logger.info(f"Testing word: '{word}' in sentence: '{sentence.replace("'", "\\'")}' with gold synset: '{synset.name()}'")
    console.rule(f"[bold yellow]Testing word: '{word}' in sentence: '{sentence.replace("'", "\\'")}' with gold synset: '{synset.name()}'")
    synset_lemma = synset.name().split('.')[0]
    sentence = clean_text(sentence)
    # sentence = sentence.replace(word, "")
    doc = nlp(sentence)
    pretty(console, doc)

    # find lemma for the target word in the sentence
    lemma = synset_lemma # 

    # Variant: use only a fragment of the sentence and add nouns only
    word_tokens = [token for token in doc if token.text == word]
    if word_tokens:
        chain = get_spacy_root_chain(word_tokens[0])
        fragment = chain_to_text(chain)
        nouns = [
            token.lemma_
            for token in doc
            if token.pos_ in {"NOUN", "PROPN"}      # real nouns
            and not token.is_stop                   # remove stopwords
            and token.text.lower() != word.lower()
        ]

        sentence = fragment + "; " + ", ".join(nouns)


    logger.info(f"Word: '{word}', fragment: '{sentence.replace("'", "\\'")}' with gold synset: '{synset.name()}'")

    candidates = []
    for i, lsynset in enumerate(wn.synsets(lemma, pos='n')):
        prior = 1 / (i + 1)
        sim = noun_compare(nlp, model, lsynset, lemma, sentence)
        candidates.append((sim+ 0.05 * prior, lsynset))

    if not candidates:
         logger.info(f"No wn.synsets candidates found for lemma '{lemma}' in sentence: '{sentence}'")
         continue

    logger.info(f"[{total_examples}] Testing word: '{word}' in sentence: '{sentence.replace("'", "\\'")}' with gold synset: '{synset.name()}'")

    # sort by sim
    candidates.sort(key=lambda x: x[0], reverse=True)

    report_candidate_synsets(console, candidates, word, synset.name(), show_details=False, show_examples=False)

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

end_time = time.time()
# in minutes
logger.info(f"Processed {total_examples} examples in ({(end_time - start_time)/60:.2f} minutes)")

accuracy = correct / total_examples
top3_acc = top3_correct / total_examples
mrr = sum(reciprocal_ranks) / total_examples

console.print(f"Accuracy: {accuracy:.3f}")
console.print(f"Top-3 Accuracy: {top3_acc:.3f}")
console.print(f"MRR: {mrr:.3f}")