"""
Simple focused test for VerbClause generation with emphasis on Subject-Verb-Object extraction.
This test specifically looks for clauses that have complete SVO structures.
"""

import logging

from nltk.corpus import wordnet as wn
import sys
import os

from VerbGlossWSD.log import setup_logger, console

from tests.load_data import nlp

# Set up logging
logger = setup_logger(console, name="svo_test", level=logging.INFO)

# Config
LIMIT = 10

def get_root_hypernym(synset):
    """
    Get the root hypernym of a synset, if it exists.
    """
    hypernyms = synset.hypernyms()
    if not hypernyms:
        return synset  # No hypernyms, we are already at the root
    # Traverse up to the root hypernym
    while hypernyms[0].hypernyms():
        hypernyms = hypernyms[0].hypernyms()
    return hypernyms[0]

def test_bench_synsets(limit = LIMIT):
    """
    Simple test that focuses specifically on extracting Subject-Verb-Object structures
    from WordNet examples using VerbClause.
    """
    
    logger.info("Benchmark of WordNet verb examples")

    test_root_synsets = [syn for syn in wn.all_synsets('v') if not syn.hypernyms()]
    for n, synset in enumerate(test_root_synsets):
        if n == limit: break
        synset_lemma = synset.name().split('.')[0]
        logger.info(f"\n -- Processing: {synset.name()} -{synset.lemma_names()}")
        logger.info(f" - Gloss: '{synset.definition()}'")

        for lsynset in wn.synsets(synset_lemma, pos='v') :
            logger.info(f" -  Lemma synsets: {lsynset.name()}")
            logger.info(f"   - Lemmas: {[l.name() for l in lsynset.lemmas()]}")
            logger.info(f"   - Gloss: '{lsynset.definition()}'")
            logger.info(f"   - Root: {get_root_hypernym(lsynset).name()}")

            for example in lsynset.examples():
                logger.info(f"   - Example: '{example.replace("'","\\'")}'")

if __name__ == "__main__":
    test_bench_synsets()
    print(f"\nTest completed!")