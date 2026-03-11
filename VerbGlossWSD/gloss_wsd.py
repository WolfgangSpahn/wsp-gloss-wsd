
import re

from nltk.corpus import wordnet as wn
from rich import get_console
from rich.table import Table
from rich.console import Console
from sentence_transformers import util


from VerbGlossWSD.VerbClause import extract_verb_clause, merge_clauses
from VerbGlossWSD.compare import verb_compare
from VerbGlossWSD.utils import get_root_hypernym, get_root_chain

def get_candidate_synsets(nlp, model, lemma, pos, text, FREQ_THRESHOLD=10):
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


def gloss_wsd(nlp, model, lemma, pos, text, console, golden_synset_name=None, FREQ_THRESHOLD=10):
    """
    For a given synset and text, compare against all synsets for the target verb, print a rich table, and return the results.
    Returns: rows (list of tuples), gold synset name, and the table object.
    """

    candidates = get_candidate_synsets(nlp, model, lemma, pos, text, FREQ_THRESHOLD)

    report_candidate_synsets(console, candidates, lemma, golden_synset_name)

    return candidates


def report_candidate_synsets(console, candidates, lemma, golden_synset_name, show_details = True):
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
        example = syn.examples()[0] if syn.examples() else " -> ".join(s.name() for s in get_root_chain(syn))
        if show_details:
            table.add_row(f"{sim:.4f}", str(freq), lexname, root_syn, syn.name()+marker, syn.definition(), example, style=style)
        else:
            table.add_row(f"{sim:.4f}", lexname, root_syn, syn.name()+marker, syn.definition(), example, style=style)

    console.print(table)

        


