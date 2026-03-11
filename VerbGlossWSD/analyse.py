"""
Text analysis functions for grammatical properties.

This module provides functions to analyze sentences for various grammatical properties
such as completeness, voice, mood, and polarity.
"""

from typing import List, Tuple
import spacy
from spacy.tokens import Doc, Token


def is_complete(text: str, doc: Doc) -> bool:
    """
    Check if a sentence is grammatically complete.
    
    Args:
        text (str): The text to analyze
        doc (spacy.tokens.Doc): The spaCy parsed document
        
    Returns:
        bool: True if the sentence is complete, False if it's a fragment
    """
    # Very short sentences are likely fragments
    if len(text.split()) <= 2:
        return False
    
    # Check if there's a subject in the dependency tree
    has_subject = any(token.dep_ in {"nsubj", "nsubjpass", "csubj", "expl"} for token in doc)
    
    # If it's imperative, it's complete even without explicit subject
    if is_imperative(text, doc):
        return True
    
    # If no subject and it's a short sentence, it's likely a fragment
    if not has_subject and len(text.split()) <= 4:
        return False
    
    # Check for common fragment patterns
    fragment_patterns = [
        # Verb + object only (no subject, not imperative)
        lambda: len([t for t in doc if t.dep_ == "ROOT" and t.pos_ == "VERB"]) > 0 and not has_subject,
        # Just adjectives or nouns
        lambda: all(token.pos_ in {"ADJ", "NOUN", "DET"} for token in doc if not token.is_punct),
    ]
    
    # If any fragment pattern matches, it's incomplete
    return not any(pattern() for pattern in fragment_patterns)


def is_imperative(text: str, doc: Doc) -> bool:
    """
    Check if a sentence is in imperative mood.
    
    Args:
        text (str): The text to analyze
        doc (spacy.tokens.Doc): The spaCy parsed document
        
    Returns:
        bool: True if the sentence is imperative, False otherwise
    """
    # Check for explicit imperative markers
    imperative_markers = {"please", "let's", "let us"}
    words = text.lower().split()
    if any(marker in " ".join(words) for marker in imperative_markers):
        return True
    
    # Find the root verb
    root_verb = None
    for token in doc:
        if token.dep_ == "ROOT" and token.pos_ == "VERB":
            root_verb = token
            break
    
    if not root_verb:
        return False
    
    # Check if root verb has no explicit subject (typical of imperatives)
    has_explicit_subject = any(child.dep_ in {"nsubj", "nsubjpass"} for child in root_verb.children)
    
    # Imperative characteristics:
    # 1. Root verb with no explicit subject
    # 2. Root verb is in base form (lemma == text for regular verbs)
    # 3. Not a question
    if (not has_explicit_subject and 
        not is_question(text, doc) and
        root_verb.tag_ in {"VB", "VBP"}):  # Base form or present tense (non-3rd person)
        return True
    
    return False


def is_negation(text: str, doc: Doc) -> bool:
    """
    Check if a sentence contains negation.
    
    Args:
        text (str): The text to analyze
        doc (spacy.tokens.Doc): The spaCy parsed document
        
    Returns:
        bool: True if the sentence contains negation, False otherwise
    """
    # Check for negation tokens in the dependency tree
    negation_deps = {"neg", "advmod"}
    negation_words = {"not", "n't", "never", "no", "nothing", "nobody", "nowhere", "neither", "nor"}
    
    for token in doc:
        if (token.dep_ in negation_deps and token.text.lower() in negation_words) or token.text.lower() in negation_words:
            return True
    
    # Check for negative contractions
    negative_contractions = {
        "don't", "doesn't", "didn't", "won't", "wouldn't", "can't", "cannot", "couldn't",
        "shouldn't", "mustn't", "needn't", "daren't", "shan't", "ain't", "isn't", "aren't",
        "wasn't", "weren't", "haven't", "hasn't", "hadn't"
    }
    
    words = text.lower().split()
    return any(word in negative_contractions for word in words)


def is_passive(text: str, doc: Doc) -> bool:
    """
    Check if a sentence is in passive voice.
    
    Args:
        text (str): The text to analyze
        doc (spacy.tokens.Doc): The spaCy parsed document
        
    Returns:
        bool: True if the sentence is in passive voice, False otherwise
    """
    # Look for passive constructions in the dependency tree
    for token in doc:
        # Check for passive subject (nsubjpass)
        if token.dep_ == "nsubjpass":
            return True
        
        # Check for auxiliary + past participle pattern  
        if (token.pos_ == "AUX" and token.lemma_ in {"be", "get"} and 
            any(child.tag_ == "VBN" for child in token.children)):
            return True
    
    # Additional check: look for "by" + agent pattern
    for token in doc:
        if token.text.lower() == "by" and token.dep_ == "agent":
            return True
    
    return False


def is_question(text: str, doc: Doc) -> bool:
    """
    Check if a sentence is a question.
    
    Args:
        text (str): The text to analyze
        doc (spacy.tokens.Doc): The spaCy parsed document
        
    Returns:
        bool: True if the sentence is a question, False otherwise
    """
    # Check for question mark
    if text.strip().endswith('?'):
        return True
    
    # Check for interrogative pronouns/adverbs at the start
    wh_words = {"what", "who", "whom", "whose", "which", "when", "where", "why", "how"}
    words = text.lower().split()
    if words and words[0] in wh_words:
        return True
    
    # Check for auxiliary verb inversion (yes/no questions)
    # Look for auxiliary verbs at the beginning
    aux_verbs = {"do", "does", "did", "will", "would", "can", "could", "should", "shall", 
                 "may", "might", "must", "is", "are", "was", "were", "am", "have", "has", "had"}
    
    for token in doc:
        if token.i == 0 and token.text.lower() in aux_verbs:
            # Check if there's a subject after the auxiliary
            for other_token in doc:
                if other_token.dep_ in {"nsubj", "nsubjpass"} and other_token.i > token.i:
                    return True
    
    return False


def analyze_sentence(text: str, nlp=None) -> dict:
    """
    Perform comprehensive grammatical analysis of a sentence.
    
    Args:
        text (str): The text to analyze
        nlp: spaCy language model (if None, will load default)
        
    Returns:
        dict: Analysis results with boolean values for each property
    """
    if nlp is None:
        nlp = spacy.load("en_core_web_sm")
    
    doc = nlp(text)
    
    return {
        "text": text,
        "is_complete": is_complete(text, doc),
        "is_imperative": is_imperative(text, doc),
        "is_negation": is_negation(text, doc),
        "is_passive": is_passive(text, doc),
        "is_question": is_question(text, doc),
        "word_count": len(text.split()),
        "token_count": len(doc)
    }


def analyze_with_flags(text: str, doc: Doc) -> Tuple[dict, List[str]]:
    """
    Analyze sentence properties and return formatted analysis flags.
    
    Args:
        text (str): The text to analyze
        doc (spacy.tokens.Doc): The spaCy parsed document
        
    Returns:
        tuple: (analysis_counts, analysis_flags)
            - analysis_counts: dict with counts for each property
            - analysis_flags: list of formatted flag strings for display
    """
    # Analyze sentence properties
    complete = is_complete(text, doc)
    imperative = is_imperative(text, doc)
    negation = is_negation(text, doc)
    passive = is_passive(text, doc)
    
    # Build analysis flags
    analysis_flags = []
    analysis_counts = {
        'incomplete': 0,
        'imperative': 0,
        'negation': 0,
        'passive': 0
    }
    
    if not complete:
        analysis_flags.append("⚠️ Incomplete/fragment")
        analysis_counts['incomplete'] = 1
    if imperative:
        analysis_flags.append("📢 Imperative")
        analysis_counts['imperative'] = 1
    if negation:
        analysis_flags.append("🚫 Negation")
        analysis_counts['negation'] = 1
    if passive:
        analysis_flags.append("🔄 Passive")
        analysis_counts['passive'] = 1
    
    return analysis_counts, analysis_flags


# Example usage and testing
if __name__ == "__main__":
    import spacy
    from rich.console import Console
    from rich.table import Table
    
    console = Console()
    nlp = spacy.load("en_core_web_sm")
    
    test_sentences = [
        "She quickly gave him the book.",           # Complete, active
        "The book was given to him by her.",       # Complete, passive
        "Please wake me at 6 AM.",                 # Complete, imperative
        "Don't go there.",                         # Complete, imperative, negation
        "Can you help me?",                        # Complete, question
        "What time is it?",                        # Complete, question
        "Will they come?",                         # Complete, question
        "make enemies",                            # Incomplete fragment
        "The door was opened.",                    # Complete, passive
        "She doesn't like coffee.",               # Complete, negation
        "Run!",                                    # Complete, imperative
        "Never again will I do that.",            # Complete, negation
        "very interesting book"                    # Incomplete fragment
    ]
    
    table = Table(title="Sentence Analysis", show_header=True, header_style="bold magenta")
    table.add_column("Sentence", style="cyan", width=30)
    table.add_column("Complete", style="green")
    table.add_column("Imperative", style="yellow")
    table.add_column("Negation", style="red")
    table.add_column("Passive", style="blue")
    table.add_column("Question", style="purple")
    
    for sentence in test_sentences:
        analysis = analyze_sentence(sentence, nlp)
        table.add_row(
            sentence,
            "✓" if analysis["is_complete"] else "✗",
            "✓" if analysis["is_imperative"] else "✗",
            "✓" if analysis["is_negation"] else "✗",
            "✓" if analysis["is_passive"] else "✗",
            "✓" if analysis["is_question"] else "✗"
        )
    
    console.print(table)