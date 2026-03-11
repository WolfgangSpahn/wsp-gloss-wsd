"""
Test case for generating VerbClauses from WordNet root verb examples.
This test demonstrates extracting grammatical structures (subject, object, verb) 
from WordNet synset examples using the VerbClause class.
"""

import spacy
import nltk
from nltk.corpus import wordnet as wn
import sys
import os
from rich.console import Console

from sentence_transformers import SentenceTransformer, util
model = SentenceTransformer('all-mpnet-base-v2')

# Add the parent directory to the path so we can import from VerbGlossWSD
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from VerbGlossWSD.VerbClause import extract_verb_clause, clean_example, merge_clauses, MVerbClause
from VerbGlossWSD.report import pretty
from VerbGlossWSD.analyse import is_complete, is_imperative, is_negation, is_passive
from VerbGlossWSD.rewrite import rewrite_sentence, promote_xcomp_sentence
from VerbGlossWSD.utils import normalize_frame, get_synset_frames
from VerbGlossWSD.gloss_wsd import verb_compare, gloss_wsd
# Create console instance
console = Console()


# Create console instance
console = Console()

# Frequency threshold (set to 1 to show all, or increase to filter more)
FREQ_THRESHOLD = 10

def test_verb_clause_generation():
    """
    Generate VerbClause from WordNet examples and test text reconstruction.
    """
    # Download NLTK data if needed
    try:
        nltk.data.find('corpora/wordnet')
    except LookupError:
        nltk.download('wordnet')
    
    nlp = spacy.load("en_core_web_sm")
    
    console.print("Testing VerbClause generation on WordNet examples")
    console.print("=" * 60)
    
    total_examples = 0
    correct = 0
    top3_correct = 0
    reciprocal_ranks = []
    scores = []
       
    # Iterate over all verb synsets
    # verb_synsets = list(wn.all_synsets('v'))
    verb_synsets = [syn for syn in wn.all_synsets('v') if not syn.hypernyms()]
    # get root_verbs
    
    console.print(f"Iterating over WordNet verb synsets {len(verb_synsets)}...")
    for synset in verb_synsets[:1000]:
        if not synset.examples():
            continue
        # Rule out rare one
        if sum(lemma.count() for lemma in synset.lemmas()) < FREQ_THRESHOLD:
            continue
        target_verb = synset.name().split('.')[0]
        # draw a rich rule
        synset_lemma = synset.name().split('.')[0]
        console.rule(f"Synset: {synset.name()} (lemma: {synset_lemma})")
        
            
        for example in synset.examples():
            doc = nlp(example)
            root = [token for token in doc if token.head == token][0]

            # rule out examples
            if root.lemma_.lower() != target_verb.lower() and root.pos_ in {"VERB", "AUX"}:
                # console.print(f"⚠️  Root verb '{root.lemma_}' does not match target verb '{target_verb}', skipping clause extraction")
                continue 
                            # Skip non-VERB/AUX roots - we only want verb clauses with VERB or AUX roots
            if root.pos_ not in {"VERB", "AUX"}:
                # console.print(f"⚠️  Skipping {root.pos_} root - not a verb clause")
                continue
                
            total_examples += 1

            # Clean and rewrite the example sentence
            text = example.strip()
            cleaned_text = clean_example(text)
            cleaned_text = rewrite_sentence(nlp(cleaned_text), target_form="normative")
            
            console.print(f"\n[{total_examples}] {synset.name()}: {synset.definition()} --- {text}")
 
            if cleaned_text != text:
                console.print(f"   Cleaned: {cleaned_text}")

            cosine_sim = verb_compare(nlp, model, synset, target_verb, cleaned_text)
            scores.append(cosine_sim)
            console.print(f"Cosine similarity between original text and merged gloss text: {cosine_sim:.4f}")
                
            # Get candidate synsets and their scores
            candidates  = gloss_wsd(nlp, model, target_verb, wn.VERB, cleaned_text, console,
                                              golden_synset_name=synset.name(), FREQ_THRESHOLD=FREQ_THRESHOLD)
            sim, max_synset = candidates[0]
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
            console.print(f"Best matching synset: {max_synset.name()} - {max_synset.definition()} (score: {sim:.4f})")
    
    console.print(f"\n=== Summary ===")
    console.print(f"Total examples processed: {total_examples}")
    console.print(f"Average cosine similarity between original text and merged gloss text: {sum(scores)/len(scores):.4f}" )
    console.print(f"Std dev of cosine similarity scores: { (sum((s - sum(scores)/len(scores))**2 for s in scores)/len(scores))**0.5:.4f}" )

    # caculate loss recall precision for find the best matching synset

    accuracy = correct / total_examples
    top3_acc = top3_correct / total_examples
    mrr = sum(reciprocal_ranks) / total_examples

    console.print(f"Accuracy: {accuracy:.3f}")
    console.print(f"Top-3 Accuracy: {top3_acc:.3f}")
    console.print(f"MRR: {mrr:.3f}")

if __name__ == "__main__":
    test_verb_clause_generation()