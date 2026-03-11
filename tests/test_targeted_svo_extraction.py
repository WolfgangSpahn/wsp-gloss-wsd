"""
Enhanced test case specifically targeting WordNet examples that generate 
complete Subject-Verb-Object (SVO) VerbClause structures.
"""

import logging
import spacy
import nltk
from nltk.corpus import wordnet as wn
from nltk.corpus.reader.wordnet import Synset
from typing import List
import sys
import os

# Add the parent directory to the path so we can import from VerbGlossWSD
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from VerbGlossWSD.VerbClause import extract_verb_clauses, VerbClause
from VerbGlossWSD.log import setup_logger, console


def find_svo_examples(limit: int = 50) -> List[dict]:
    """
    Search through WordNet verb synsets to find examples that result in 
    complete Subject-Verb-Object structures when parsed with VerbClause.
    
    Args:
        limit: Maximum number of synsets to check
        
    Returns:
        List of dictionaries containing successful SVO extractions
    """
    # Set up logging
    logger = setup_logger(console, name="svo_finder", level=logging.INFO)
    
    # Load spaCy model
    try:
        nlp = spacy.load("en_core_web_sm")
    except OSError:
        logger.error("spaCy English model not found. Please install it with: python -m spacy download en_core_web_sm")
        return []
    
    # Download NLTK data if needed
    try:
        nltk.data.find('corpora/wordnet')
    except LookupError:
        nltk.download('wordnet')
    
    logger.info(f"Searching for SVO structures in WordNet verb examples (checking up to {limit} synsets)")
    
    svo_results = []
    processed_count = 0
    
    for synset in wn.all_synsets('v'):
        if processed_count >= limit:
            break
            
        if not synset.examples():
            continue
            
        processed_count += 1
        lemmas = [l.name().replace('_', ' ') for l in synset.lemmas()]
        
        logger.info(f"\n--- {processed_count}. {synset.name()} - {synset.definition()} ---")
        
        for example in synset.examples():
            logger.info(f"Example: '{example}'")
            
            # Ensure it ends with punctuation
            if not example.strip().endswith(('.', '!', '?')):
                example = example.strip() + '.'
            
            # Parse with spaCy
            doc = nlp(example)
            
            # Extract verb clauses
            clauses = extract_verb_clauses(doc)
            
            for clause_idx, clause in enumerate(clauses):
                # Check for complete SVO structure
                has_subject = len(clause.subject) > 0
                has_verb = clause.root is not None
                has_object = len(clause.object) > 0
                
                if has_subject and has_verb and has_object:
                    # Found a complete SVO structure!
                    svo_info = {
                        'synset_name': synset.name(),
                        'synset_definition': synset.definition(),
                        'example_text': example,
                        'lemmas': lemmas,
                        'clause_index': clause_idx,
                        'subject_tokens': [t.text for t in clause.subject],
                        'subject_lemmas': [t.lemma_ for t in clause.subject],
                        'verb_token': clause.root.text,
                        'verb_lemma': clause.root.lemma_,
                        'object_tokens': [t.text for t in clause.object],
                        'object_lemmas': [t.lemma_ for t in clause.object],
                        'auxiliary': [t.text for t in clause.auxiliary] if clause.auxiliary else [],
                        'modifiers': [t.text for t in clause.modifier] if clause.modifier else [],
                        'negation': [t.text for t in clause.negation] if clause.negation else []
                    }
                    
                    svo_results.append(svo_info)
                    
                    logger.info(f"  ✓ COMPLETE SVO FOUND!")
                    logger.info(f"    Subject: {' '.join(svo_info['subject_tokens'])}")
                    logger.info(f"    Verb: {svo_info['verb_token']} (lemma: {svo_info['verb_lemma']})")
                    logger.info(f"    Object: {' '.join(svo_info['object_tokens'])}")
                    
                    if svo_info['auxiliary']:
                        logger.info(f"    Auxiliary: {' '.join(svo_info['auxiliary'])}")
                    if svo_info['modifiers']:
                        logger.info(f"    Modifiers: {' '.join(svo_info['modifiers'])}")
                    if svo_info['negation']:
                        logger.info(f"    Negation: {' '.join(svo_info['negation'])}")
                        
                    print('✓', end='', flush=True)
                    
                elif has_subject and has_verb:
                    logger.info(f"  ○ SV structure (no object): '{' '.join([t.text for t in clause.subject])}' {clause.root.text}")
                    print('○', end='', flush=True)
                else:
                    logger.info(f"  △ Incomplete structure")
                    print('△', end='', flush=True)
    
    print()  # New line
    logger.info(f"\n" + "="*60)
    logger.info(f"SVO SEARCH COMPLETE")
    logger.info(f"="*60)
    logger.info(f"Processed {processed_count} synsets")
    logger.info(f"Found {len(svo_results)} complete SVO structures")
    
    return svo_results


def display_svo_results(svo_results: List[dict]):
    """Display the found SVO structures in a nice format."""
    logger = setup_logger(console, name="svo_display", level=logging.INFO)
    
    logger.info(f"\n" + "="*60)
    logger.info(f"COMPLETE SVO STRUCTURES FOUND")
    logger.info(f"="*60)
    
    for i, svo in enumerate(svo_results, 1):
        logger.info(f"\n{i}. {svo['synset_name']}: {svo['synset_definition']}")
        logger.info(f"   Example: '{svo['example_text']}'")
        logger.info(f"   Structure: {' '.join(svo['subject_tokens'])} {svo['verb_token']} {' '.join(svo['object_tokens'])}")
        
        if svo['auxiliary']:
            logger.info(f"   With auxiliary: {' '.join(svo['auxiliary'])}")
        if svo['modifiers']:
            logger.info(f"   With modifiers: {' '.join(svo['modifiers'])}")


def test_targeted_svo_extraction():
    """
    Main test function that searches for and demonstrates 
    complete SVO VerbClause extraction from WordNet examples.
    """
    logger = setup_logger(console, name="targeted_svo_test", level=logging.INFO)
    
    logger.info("TARGETED SVO EXTRACTION TEST")
    logger.info("Searching WordNet verb examples for complete Subject-Verb-Object structures")
    
    # Search for SVO examples
    svo_results = find_svo_examples(limit=100)  # Check more synsets
    
    if svo_results:
        # Display results
        display_svo_results(svo_results)
        
        logger.info(f"\n✓ SUCCESS: Found {len(svo_results)} complete SVO structures from WordNet examples!")
        
        # Return some examples for programmatic use
        return svo_results
    else:
        logger.warning("No complete SVO structures found in the checked synsets.")
        logger.info("This might indicate that:")
        logger.info("1. Most WordNet verb examples use intransitive or complex structures")
        logger.info("2. The parsing may need adjustment for certain sentence patterns") 
        logger.info("3. We may need to check more synsets to find transitive verb examples")
        return []


if __name__ == "__main__":
    results = test_targeted_svo_extraction()
    print(f"\nTest completed! Found {len(results)} complete SVO structures.")
    
    if results:
        print("\nFirst few examples:")
        for i, svo in enumerate(results[:3], 1):
            print(f"{i}. {' '.join(svo['subject_tokens'])} {svo['verb_token']} {' '.join(svo['object_tokens'])}")
            print(f"   From: '{svo['example_text']}'")