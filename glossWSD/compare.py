import logging

from rich import get_console

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

import re

from rich import get_console
from sentence_transformers import util


from glossWSD.VerbClause import extract_verb_clause, merge_clauses

# model = SentenceTransformer("all-MiniLM-L6-v2")

logger = logging.getLogger(__name__)

# --------------------- VERB - compare a verb and its sentence with a candidate synset

def verb_compare(nlp, model, synset, word, text, console=None):
    """
    Compare a text example with a synset gloss using clause extraction and sentence embeddings.

    Args:
        nlp: The spaCy language model for tokenization and parsing.
        model: The sentence-transformers model for embeddings.
        synset: The WordNet synset object.
        text: The example sentence to compare.

    Returns:
        float: Cosine similarity between the original text and the merged gloss text.
    """
    # get console from context
    console = get_console()

    # get synset lemma from synset name before the '.' (e.g., 'run.v.01' -> 'run')
    synset_lemma = word
    

    # Clean and parse the input text
    text = text.strip()

    template = text.replace(synset_lemma, "{gloss}")
    template_gloss = template.replace("{gloss}", synset.definition())

    doc = nlp(text)

    # Find the syntactic root of the sentence
    root = [token for token in doc if token.head == token][0]

    # Extract the verb clause from the root
    text_clause = extract_verb_clause(root)

    # Get the gloss (definition) from the synset and parse it

    glosses = re.split(r'[;,]| or|or ', synset.definition())

    scores = []
    for gloss in glosses:

        # Strip parenthetical information from the gloss (e.g., "(usually followed by 'to')") to focus on the core definition
        gloss = re.sub(r"\(.*?\)", "", gloss).strip()

        # Delete leading 'be' and 'to'
        gloss = re.sub(r"^(be|to)\s+", "", gloss).strip()

        # print(f"Comparing text clause: '{text}' with gloss clause: '{gloss}'")
        if not gloss.strip():
            continue
        gloss_doc = nlp(gloss)
        gloss_root = [token for token in gloss_doc if token.head == token][0]

        # Extract the verb clause from the gloss root
        gloss_clause = extract_verb_clause(gloss_root)

        # find example where synset_lemma appears in the text and replace it with {gloss}
        examples = synset.examples()

        # Merge the gloss clause and the text clause
        merged_clause = merge_clauses(gloss_clause, text_clause)

        # get a score for each example and average
        collect = []

        # Compute sentence embeddings for both texts
        
        # extract the verb phrases per example
        for example in examples:
            verb_clause = extract_verb_clause([token for token in nlp(example) if token.head == token][0])
            verb_clause.pretty(console)
        
            console.print(example, "::::", verb_clause.no_subj_phrase())

        merged_gloss_text = ' '.join( [merged_clause.to_text()] + examples[:1])
        text_embedding  = model.encode(text, convert_to_tensor=True)
        gloss_embedding = model.encode(merged_gloss_text, convert_to_tensor=True)
        collect.append(util.pytorch_cos_sim(text_embedding, gloss_embedding).item())

        # Also compute similarity with the merged gloss + example text
        # for example in examples:
        #     merged_gloss_text = ' '.join( [merged_clause.to_text(), example] )

        #     # Compute sentence embeddings for both texts
        #     text_embedding  = model.encode(text, convert_to_tensor=True)
        #     gloss_embedding = model.encode(merged_gloss_text, convert_to_tensor=True)
        #     collect.append(util.pytorch_cos_sim(text_embedding, gloss_embedding).item())

        average = sum(collect)/len(collect)
        scores.append(average)

    # Calculate cosine similarity between the embeddings
    return max(scores) if scores else 0.0

# --------------------- NOUN - compare a noun and its sentence with a candidate synset


def combined_similarity(model, synset, sentence):
    hypernym = synset.hypernyms()
    if hypernym:
        gloss = hypernym[0].definition() + ";" + synset.definition()
    else:
        gloss = synset.definition()
    glosses = re.split(r'[;,]| or|or ', gloss)
    sims = []
    for gloss in glosses:
        # Strip parenthetical information from the gloss (e.g., "(usually followed by 'to')") to focus on the core definition
        gloss = re.sub(r"\(.*?\)", "", gloss).strip()

        lemmas = " ".join(l.name().replace("_", " ") for l in synset.lemmas())
        e1 = model.encode([f"{lemmas}. {gloss}"])
        e2 = model.encode([f"{lemmas}. {sentence}"])
        sims.append(cosine_similarity(e1, e2)[0][0])
    return max(sims) if sims else 0.0

def gloss_similarity(model, synset, sentence):
    gloss = synset.definition()
    e1 = model.encode([f"{gloss}"])
    e2 = model.encode([f"{sentence}"])
    return cosine_similarity(e1, e2)[0][0]

def hypernym_similarity(model, synset, sentence):
    hypernym = synset.hypernyms()
    if not hypernym:
        return 0.0
    gloss = hypernym[0].definition()
    e1 = model.encode([gloss])
    e2 = model.encode([sentence])
    return cosine_similarity(e1, e2)[0][0]

def lemma_similarity(model, synset, sentence):
    lemmas = [l.name().replace("_", " ") for l in synset.lemmas()]
    text = " ".join(lemmas)
    e1 = model.encode([text])
    e2 = model.encode([sentence])
    
    return cosine_similarity(e1, e2)[0][0]

def substitution_plausibility(model, synset, word, sentence):
    lemma = synset.lemmas()[0].name().replace("_"," ")
    replaced = sentence.replace(word, lemma)
    
    e1 = model.encode([sentence])
    e2 = model.encode([replaced])
    
    return cosine_similarity(e1, e2)[0][0]

def noun_compare(nlp, model, synset, word, sentence, console=None):
    c = combined_similarity(model, synset, sentence)
    g = gloss_similarity(model, synset, sentence)
    l = lemma_similarity(model, synset, sentence)
    s = substitution_plausibility(model, synset, word, sentence)

    # return 0.5*c + 0.3*l + 0.2*s # 0.66
    # return 0.6*c + 0.4*l         # 0.62
    # return c                       # 0.53-62
    return g