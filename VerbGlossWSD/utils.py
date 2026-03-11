"""
Utility functions for VerbGlossWSD processing.
"""

from typing import Set
from nltk.corpus.reader.wordnet import Synset
from nltk.corpus import wordnet as wn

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

def get_root_chain(synset):
    """
    Get the chain of hypernyms from the given synset up to the root.
    Returns a list of synsets starting from the given synset up to the root.
    """
    chain = [synset]
    while synset.hypernyms():
        synset = synset.hypernyms()[0]  # Assuming single inheritance for simplicity
        chain.append(synset)
    return chain[::-1]

def normalize_frame(frame_text: str, verb_lemma: str = "") -> str:
    """
    Normalize WordNet frame text to standard format with placeholders in curly braces.
    
    Args:
        frame_text (str): Raw frame text from WordNet
        verb_lemma (str): Specific verb lemma to replace (optional)
        
    Returns:
        str: Normalized frame text with standardized placeholders
        
    Examples:
        "Somebody ----s something" -> "{somebody} {verb} {something}"
        "Something ----s Adjective/Noun" -> "{something} {verb} {adjective}"
    """
    # Normalize to lowercase and replace common patterns
    frame_text = frame_text.lower()
    
    # Replace verb placeholders
    if verb_lemma:
        frame_text = frame_text.replace(verb_lemma, "{verb}")
    frame_text = frame_text.replace("----s", "{verb}")
    
    # Replace argument placeholders
    frame_text = frame_text.replace("somebody", "{somebody}")
    frame_text = frame_text.replace("something", "{something}")
    frame_text = frame_text.replace("infinitive", "{infinitive}")
    frame_text = frame_text.replace("pp", "{pp}")
    frame_text = frame_text.replace("adjective", "{adjective}")
    frame_text = frame_text.replace("noun", "{noun}")
    frame_text = frame_text.replace("adjective/noun", "{adjective}")
    
    # Handle common patterns
    frame_text = frame_text.replace("it is", "it is")
    frame_text = frame_text.replace("somebody's (body part)", "somebody's (bodypart)")
    
    return frame_text


def get_synset_frames(synset: Synset) -> Set[str]:
    """
    Extract and normalize all frame strings from a synset.
    
    Args:
        synset (Synset): WordNet synset to extract frames from
        
    Returns:
        Set[str]: Set of normalized frame strings
        
    Examples:
        synset = wn.synsets('give')[0]
        frames = get_synset_frames(synset)
        # Returns: {"{somebody} {verb} {somebody} {something}", "{somebody} {verb} {something}"}
    """
    synset_frames = set()
    for lemma in synset.lemmas():
        for frame_text in lemma.frame_strings():
            normalized_frame = normalize_frame(frame_text, lemma.name())
            synset_frames.add(normalized_frame)
    return synset_frames

def merge_gloss_with_text(nlp, gloss: str, text: str, target_verb: str) -> str:
    """
    Merge gloss with original text by replacing the target verb in the text with the gloss definition.
    
    Args:
        nlp: The spaCy language model
        gloss (str): The gloss definition to merge
        text (str): The original example sentence
        target_verb (str): The verb lemma to replace in the text
        
    Returns:
        str: The merged text with the gloss integrated
        
    Examples:
        gloss = "to give something to someone"
        text = "She gives him a gift."
        target_verb = "give"
        merged = merge_gloss_with_text(gloss, text, target_verb)
        # Returns: "She to give something to someone him a gift."
    """

    pass
