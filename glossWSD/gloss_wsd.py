import logging
import re

from nltk.corpus import wordnet as wn
from rich import get_console
from rich.table import Table

from glossWSD.compare import verb_compare, noun_compare
from glossWSD.wordnet_utils import get_root_chain
from glossWSD.spacy_utils import get_spacy_root_chain, chain_to_text

logger = logging.getLogger(__name__)

# ##########################################################################################################################################
# Main WSD function
# ##########################################################################################################################################

def gloss_wsd(nlp, model, word, pos, sentence, console, golden_synset_name=None, FREQ_THRESHOLD=10):
    """
    For a given synset and text, compare against all synsets for the target verb, print a rich table, and return the results.
    Returns: rows (list of tuples), gold synset name, and the table object.
    """
    if pos == wn.VERB:
        candidates = get_candidate_synsets_verb(nlp, model, word, pos, sentence, FREQ_THRESHOLD)
    elif pos == wn.NOUN:
        candidates = get_candidate_synsets_noun(nlp, model, word, pos, sentence)
    else:
        logging.warning(f"Unsupported POS '{pos}' for word '{word}'. Only NOUN and VERB are supported.")
        candidates = []

    report_candidate_synsets(console, candidates, word, golden_synset_name)

    return candidates

# ##########################################################################################################################################
# Helper functions for candidate generation and reporting
# ##########################################################################################################################################

def get_candidate_synsets_verb(nlp, model, lemma, pos, text, FREQ_THRESHOLD=10):
    """
    For a given verb lemma and text, get candidate synsets for the verb, compute similarity scores, 
    and return sorted candidates.
    """
   
    synsets = wn.synsets(lemma, pos)

    candidates = []

    for syn in synsets:
        syn_lemma = syn.name().split('.')[0]
        freq = sum(lemma.count() for lemma in syn.lemmas())
        if freq < FREQ_THRESHOLD: continue

        similarity = verb_compare(nlp, model, syn, syn_lemma, text)
        candidates.append((similarity, syn))

    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates

def get_candidate_synsets_noun(nlp, model, word, pos, text, FREQ_THRESHOLD=10):
    doc = nlp(sentence)

    word_tokens = [token for token in doc if token.text == word]
    lemma = word_tokens[0].lemma_ if word_tokens else word

    # Variant: use only a fragment of the sentence and add nouns only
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
    # Use prior based on synset order in WordNet (most frequent first) to help disambiguation, as a simple heuristic
    for i, lsynset in enumerate(wn.synsets(lemma, pos='n')):
        prior = 1 / (i + 1)
        sim = noun_compare(nlp, model, lsynset, lemma, sentence)
        candidates.append((sim+ 0.05 * prior, lsynset))

    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates

def report_candidate_synsets(console, candidates, lemma, golden_synset_name, show_details = True, show_examples = True):
    table = Table(title=f"Cosine Similarity for '{lemma}' Synsets", show_header=True, header_style="bold magenta")
    table.add_column("Score", style="cyan", justify="right")
    if show_details:
        table.add_column("Frequency", style="green", justify="right")
    table.add_column("Lexname", style="magenta")
    table.add_column("Root Hypernym", style="blue")
    table.add_column("Synset Name", style="yellow")
    table.add_column("Definition", style="white")
    table.add_column("Example/Chain", style="white")

    for cand in candidates:
        sim, syn = cand
        if show_details:
            freq = sum(lemma.count() for lemma in syn.lemmas())
        lexname = syn.lexname() if hasattr(syn, 'lexname') else ""
        root_syn = list(syn.root_hypernyms())[0].name() if syn.root_hypernyms() else ""
        is_gold = (syn.name() == golden_synset_name)
        style = "bold red" if is_gold else ""
        marker = "*" if is_gold else ""
        if show_examples:
            example = syn.examples()[0] if syn.examples() else " -> ".join(s.name() for s in get_root_chain(syn))
        else:
            example = " -> ".join(s.name() for s in get_root_chain(syn))
        if show_details:
            table.add_row(f"{sim:.4f}", str(freq), lexname, root_syn, syn.name()+marker, syn.definition(), example, style=style)
        else:
            table.add_row(f"{sim:.4f}", lexname, root_syn, syn.name()+marker, syn.definition(), example, style=style)

    console.print(table)

        


