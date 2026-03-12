"""
Simple focused test for VerbClause generation with emphasis on Subject-Verb-Object extraction.
This test specifically looks for clauses that have complete SVO structures.
"""
import sys
import os
import random

import logging

from nltk.corpus import wordnet as wn

from sentence_transformers import SentenceTransformer, util
model = SentenceTransformer('all-mpnet-base-v2')

from glossWSD.compare import noun_compare
from glossWSD.gloss_wsd import report_candidate_synsets
from glossWSD.log import setup_logger, console
from glossWSD.wordnet_utils import get_root_hypernym, get_root_chain

from tests.load_data import nlp

# Set up logging
logger = setup_logger(console, name=__name__, level=logging.INFO)

# Config
LIMIT = 100

root_synsets = [
    syn for syn in wn.all_synsets('n')
    if syn.name().endswith('.01') and syn.lexname() == 'noun.Tops'
]



def get_generation(synsets, depth):
    current = set(synsets)

    for _ in range(depth):
        next_level = set()
        for syn in current:
            next_level.update(syn.hyponyms())
        current = next_level

    return current

def accumulate_descendants(root_synsets, depth):
    """
    Return all synsets from root level down to `depth`.
    
    root_synsets : iterable of starting synsets
    depth        : number of generations to descend
    """
    visited = set(root_synsets)
    current = set(root_synsets)

    for _ in range(depth):
        next_level = set()
        for syn in current:
            next_level.update(syn.hyponyms())
            next_level.update(syn.instance_hyponyms())
        
        next_level -= visited
        visited |= next_level
        current = next_level

    return visited



def hyponym_chains(root_synsets, depth):
    """
    Return all hyponym chains starting from root_synsets
    down to depth n.
    
    Each chain is a list of synsets.
    """
    
    chains = [[root] for root in root_synsets]

    for _ in range(depth):
        new_chains = []

        for chain in chains:
            last = chain[-1]
            children = last.hyponyms()

            if not children:
                new_chains.append(chain)
                continue

            for child in children:
                new_chains.append(chain + [child])

        chains = new_chains

    return chains

def get_count(synset, lemma):
    """
    Get the count of a synset for a specific lemma
    """
    for l in synset.lemmas():
        if l.name() == lemma:
            return l.count()
    return 0

def test_bench_synsets(limit = LIMIT):
    """
    Simple test that focuses specifically on extracting Subject-Verb-Object structures
    from WordNet examples using VerbClause.
    """
    
    logger.info("Testing SVO extraction from WordNet noun examples")    # test_synsets = wn.all_synsets('v')

    total_examples = 0
    correct = 0
    top3_correct = 0
    reciprocal_ranks = []
    scores = []

    test_noun_chains = hyponym_chains(root_synsets, depth=3)

    # select ramdomly n elements from test_noun_chains
    random.seed(42)

    indices = random.sample(range(len(test_noun_chains)), limit)

    test_noun_chains = [test_noun_chains[i] for i in indices]
    logger.info(f"Randomly selected {len(test_noun_chains)} noun synset chains for testing")
    for chain in test_noun_chains:

        synset = chain[-1]

        synset_lemma = synset.name().split('.')[0]
        golden_synset_name = synset.name()
        logger.info(f"\n ===== Processing: {synset.name()} -{synset.lemma_names()}")
        # logger.info(" - "+" -> ".join(s.name() for s in chain))
        # logger.info(f" - Gloss: '{synset.definition()}'")


        candidates = []
        for lsynset in wn.synsets(synset_lemma, pos='n') :
            # logger.info(f" -  Lemma synsets: {lsynset.name()}")
            # logger.info(" - "+" -> ".join(s.name() for s in get_root_chain(lsynset)))
            # logger.info(f"   - Lemmas: {[l.name() for l in lsynset.lemmas()]}")
            # logger.info(f"   - Gloss: '{lsynset.definition()}'")
            # logger.info(f"   - Root: {get_root_hypernym(lsynset).name()}")
            sim = noun_compare(nlp, model, lsynset, synset_lemma, synset.definition())
            candidates.append((sim, lsynset))

        # sort by sim
        candidates.sort(key=lambda x: x[0], reverse=True)

        report_candidate_synsets(console, candidates, synset_lemma, golden_synset_name, show_details=False)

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

    console.print(f"\n=== Summary ===")
    console.print(f"Total examples processed: {total_examples}")
    # console.print(f"Average cosine similarity between original text and merged gloss text: {sum(scores)/len(scores):.4f}" )
    # console.print(f"Std dev of cosine similarity scores: { (sum((s - sum(scores)/len(scores))**2 for s in scores)/len(scores))**0.5:.4f}" )

    accuracy = correct / total_examples
    top3_acc = top3_correct / total_examples
    mrr = sum(reciprocal_ranks) / total_examples

    console.print(f"Accuracy: {accuracy:.3f}")
    console.print(f"Top-3 Accuracy: {top3_acc:.3f}")
    console.print(f"MRR: {mrr:.3f}")

if __name__ == "__main__":
    svo_results = test_bench_synsets()
    print(f"\nTest completed!")