"""
Sentence rewriting functions for grammatical transformations.

This module provides functions to transform sentences between different grammatical forms,
such as converting imperative to declarative, passive to active, and completing fragments.
All functions work with spaCy Doc objects and use parse tree analysis.
"""

import spacy
from spacy.tokens import Doc, Token
from typing import Optional, List, Tuple
import re

from glossWSD.spacy_utils import pretty

## helpers

def _get_subject(token: Token) -> Optional[Token]:
    """
    Get the subject of a given token.
    
    Args:
        token (spacy.tokens.Token): Token to find subject for
        
    Returns:
        Optional[spacy.tokens.Token]: Subject token if found, None otherwise
    """
    # First check direct children
    for child in token.children:
        if child.dep_ in {"nsubj", "nsubjpass", "csubj"}:
            return child
    
    # Check all tokens that have this token as head
    for t in token.doc:
        if t.dep_ in {"nsubj", "nsubjpass", "csubj"} and t.head == token:
            return t
    
    # For xcomp (open clausal complement), inherit subject from parent
    if token.dep_ == "xcomp" and token.head:
        return _get_subject(token.head)
    
    # For other dependent clauses, check if parent has a subject we can use
    if token.dep_ in {"ccomp", "advcl"} and token.head:
        parent_subject = _get_subject(token.head)
        if parent_subject:
            return parent_subject
    
    return None

def _get_object(token: Token) -> Optional[Token]:
    """
    Get the direct object of a given token.
    
    Args:
        token (spacy.tokens.Token): Token to find object for
        
    Returns:
        Optional[spacy.tokens.Token]: Object token if found, None otherwise
    """
    for child in token.children:
        if child.dep_ in {"dobj", "iobj", "pobj"}:
            return child
    return None

## main rewriting functions

def imperative_to_spo(doc: Doc, expand_contractions_flag: bool = True) -> str:
    """
    Convert imperative sentences to Subject-Predicate-Object (declarative) form.
    
    Args:
        doc (spacy.tokens.Doc): Parsed imperative sentence
        expand_contractions_flag (bool): Whether to expand contractions
        
    Returns:
        str: Declarative sentence with explicit subject "you"
        
    Examples:
        "Please wake me at 6 AM." -> "You wake me at 6 AM."
        "Don't go there." -> "You do not go there."
        "Run!" -> "You run."
    """
    # First expand contractions if requested
    if expand_contractions_flag:
        expanded_text = expand_contractions(doc)
        words = expanded_text.split()
        expanded_text = words[0].lower() + " " + " ".join(words[1:]) 
        # Re-parse the expanded text
        nlp = spacy.load("en_core_web_sm")
        doc = nlp(expanded_text)
    
    # Find root verb
    root_verb = None
    for token in doc:
        if token.dep_ == "ROOT":
            root_verb = token
            break
    
    if not root_verb:
        return doc.text
    
    # Collect all tokens except "please" and "punct" (except sentence-ending punctuation)
    sentence_tokens = []
    for token in doc:
        if (token.text.lower() not in ["please"] and 
            (token.dep_ != "punct" or token.text in ".!?")):
            sentence_tokens.append(token)
    
    # Sort by position to maintain order
    sentence_tokens.sort(key=lambda t: t.i)
    
    # Build new sentence: "you" + rest (contractions already expanded)
    result_parts = ["you"]
    
    # Add all tokens (contractions already handled)
    for token in sentence_tokens:
        if token.text.lower() not in ["please"]:
            # Convert first verb to lowercase if it was capitalized at start
            if token == root_verb and token.i == 0:
                result_parts.append(token.text.lower())
            else:
                result_parts.append(token.text)
    
    result = " ".join(result_parts)
    
    # Capitalize first word
    if result:
        result = result[0].upper() + result[1:]
    
    # Fix punctuation spacing
    result = re.sub(r'\s+([.!?])', r'\1', result)
    
    return result


def question_to_spo(doc: Doc, expand_contractions_flag: bool = True) -> str:
    """
    Convert questions to Subject-Predicate-Object (declarative) form.
    
    Args:
        doc (spacy.tokens.Doc): Parsed question sentence
        expand_contractions_flag (bool): Whether to expand contractions
        
    Returns:
        str: Declarative sentence from question
        
    Examples:
        "Will not they come?" -> "They will not come."
        "Can you help me?" -> "You can help me."
        "Do you know him?" -> "You do know him."
    """
    # First expand contractions if requested
    if expand_contractions_flag:
        expanded_text = expand_contractions(doc)
        # Re-parse the expanded text
        nlp = spacy.load("en_core_web_sm")
        doc = nlp(expanded_text)
    
    # Find auxiliary verb (usually first word in yes/no questions)
    aux_verb = None
    subject = None
    negation = None
    other_tokens = []
    
    for token in doc:
        if token.dep_ == "aux" and token.i == 0:  # Auxiliary at start
            aux_verb = token
        elif token.dep_ in {"nsubj", "nsubjpass"}:
            subject = token
        elif token.dep_ == "neg":
            negation = token
        elif not token.is_punct or token.text in ".":  # Keep periods, remove question marks
            other_tokens.append(token)
    
    if not aux_verb or not subject:
        # Not a standard yes/no question, return as is with period
        result = doc.text.rstrip('?') + '.'
        return result
    
    # Build declarative sentence: Subject + Auxiliary + (Negation) + Rest
    result_parts = []
    
    # Add subject
    result_parts.append(subject.text.capitalize() if subject.i == 0 else subject.text)
    
    # Add auxiliary verb (lowercase unless it was originally capitalized)
    if aux_verb.text[0].isupper() and aux_verb.i == 0:
        result_parts.append(aux_verb.text.lower())
    else:
        result_parts.append(aux_verb.text)
    
    # Add negation if present
    if negation:
        result_parts.append(negation.text)
    
    # Add remaining tokens in order, excluding aux, subject, and negation
    excluded_tokens = {aux_verb, subject}
    if negation:
        excluded_tokens.add(negation)
    
    remaining_tokens = [token for token in other_tokens if token not in excluded_tokens]
    remaining_tokens.sort(key=lambda t: t.i)
    
    for token in remaining_tokens:
        result_parts.append(token.text)
    
    result = " ".join(result_parts)
    
    # Ensure proper punctuation (period instead of question mark)
    result = result.rstrip('?').rstrip()
    if not result.endswith('.'):
        result += '.'
    
    # Fix punctuation spacing
    result = re.sub(r'\s+([.!])', r'\1', result)
    
    return result


def passive_to_active(doc: Doc, expand_contractions_flag: bool = True) -> str:
    """
    Convert passive voice sentences to active voice using parse tree.
    
    Args:
        doc (spacy.tokens.Doc): Parsed passive sentence
        expand_contractions_flag (bool): Whether to expand contractions
        
    Returns:
        str: Active voice sentence with expanded contractions
        
    Examples:
        "The book was given to him by her." -> "She gave the book to him."
        "The door wasn't opened." -> "Someone did not open the door."
    """
    # First expand contractions if requested
    if expand_contractions_flag:
        expanded_text = expand_contractions(doc)
        # Re-parse the expanded text
        nlp = spacy.load("en_core_web_sm")
        doc = nlp(expanded_text)
    
    # Find passive construction elements
    passive_subj = None
    passive_verb = None
    aux_pass = None
    agent = None
    agent_obj = None
    negation = None
    
    for token in doc:
        if token.dep_ == "nsubjpass":
            passive_subj = token
        elif token.dep_ == "auxpass":
            aux_pass = token
            # Find the main verb (should be the head of the auxiliary)
            if token.head.pos_ == "VERB":
                passive_verb = token.head
        elif token.dep_ == "agent":
            agent = token
            # Find the object of the agent preposition (actual agent)
            for child in token.children:
                if child.dep_ == "pobj":
                    agent_obj = child
                    break
        elif token.dep_ == "neg":
            negation = token
    
    if not passive_verb or not passive_subj:
        return doc.text  # Not a clear passive construction
    
    # Determine new subject (agent)
    if agent_obj:
        new_subject = reconstruct_subtree_text(agent_obj)
        new_subject = new_subject.capitalize()
    else:
        new_subject = "Someone"
    
    # Convert verb to active form and handle negation
    verb_lemma = passive_verb.lemma_
    if aux_pass:
        if aux_pass.text.lower() in {"was", "were"}:
            if negation:
                active_verb = f"did not {verb_lemma}"
            else:
                active_verb = convert_to_past_tense(verb_lemma)
        elif aux_pass.text.lower() in {"is", "are"}:
            if negation:
                if new_subject.lower() in {"he", "she", "it", "someone"}:
                    active_verb = f"does not {verb_lemma}"
                else:
                    active_verb = f"do not {verb_lemma}"
            else:
                active_verb = convert_to_present_tense(verb_lemma, new_subject.lower() in {"he", "she", "it", "someone"})
        else:
            active_verb = verb_lemma
    else:
        active_verb = verb_lemma
    
    # Get direct object (former subject)
    direct_object = reconstruct_subtree_text(passive_subj)
    
    # Collect other elements (excluding agent phrase, auxiliary, and negation)
    other_elements = []
    excluded_tokens = set()
    if agent_obj:
        excluded_tokens.update(agent_obj.subtree)
    if agent:
        excluded_tokens.update(agent.subtree)
    if aux_pass:
        excluded_tokens.add(aux_pass)
    if passive_verb:
        excluded_tokens.add(passive_verb)
    if negation:
        excluded_tokens.add(negation)
    if passive_subj:
        excluded_tokens.update(passive_subj.subtree)
    
    for token in doc:
        if (token.dep_ in {"dobj", "iobj", "prep", "advmod", "npadvmod", "dative"} and 
            token not in excluded_tokens):
            other_elements.append((token.i, reconstruct_subtree_text(token)))
    
    # Sort other elements by position
    other_elements.sort(key=lambda x: x[0])
    other_text = " ".join(elem[1] for elem in other_elements)
    
    # Reconstruct active sentence
    result_parts = [new_subject, active_verb, direct_object]
    if other_text:
        result_parts.append(other_text)
    
    result = " ".join(result_parts).strip()
    
    # Ensure proper punctuation
    if not result.endswith(('.', '!', '?')):
        result += '.'
    
    return result


def incomplete_to_complete(doc: Doc, expand_contractions_flag: bool = True) -> str:
    """
    Convert incomplete sentences/fragments to complete sentences using parse tree.
    
    Args:
        doc (spacy.tokens.Doc): Parsed fragment
        expand_contractions_flag (bool): Whether to expand contractions
        
    Returns:
        str: Complete sentence using "one" as generic subject with expanded contractions
        
    Examples:
        "make enemies" -> "One makes enemies."
        "can't breathe" -> "One can not breathe."
    """
    # First expand contractions if requested
    if expand_contractions_flag:
        expanded_text = expand_contractions(doc)
        # Re-parse the expanded text
        nlp = spacy.load("en_core_web_sm")
        doc = nlp(expanded_text)
    
    # Check if it already has a subject
    has_subject = any(token.dep_ in {"nsubj", "nsubjpass", "csubj", "expl"} for token in doc)
    
    if has_subject:
        return doc.text  # Already complete
    
    # Find the main verb
    main_verb = None
    for token in doc:
        if token.dep_ == "ROOT":
            main_verb = token
            break
    
    if main_verb and main_verb.pos_ == "VERB":
        # We have a verb, add subject "One"
        result_parts = ["One"]
        
        # Convert verb to third person singular if needed
        if main_verb.tag_ == "VB":  # Base form
            conjugated_verb = convert_to_present_tense(main_verb.lemma_, third_person=True)
            result_parts.append(conjugated_verb)
        else:
            result_parts.append(main_verb.text)
        
        # Collect all other tokens except the main verb, preserving order
        other_tokens = []
        for token in doc:
            if token != main_verb and not token.is_punct:
                other_tokens.append(token)
        
        # Sort by position
        other_tokens.sort(key=lambda t: t.i)
        
        # Add other tokens
        for token in other_tokens:
            result_parts.append(token.text)
        
    else:
        # No main verb found, add generic predicate
        all_tokens = [token.text for token in doc if not token.is_punct]
        
        if any(token.pos_ in {"ADJ"} for token in doc):
            result_parts = ["One", "is"] + all_tokens
        elif any(token.pos_ in {"NOUN"} for token in doc):
            result_parts = ["One", "has"] + all_tokens
        else:
            result_parts = ["One", "does"] + all_tokens
    
    result = " ".join(result_parts)
    
    # Fix punctuation
    result = re.sub(r'\s+([.!?])', r'\1', result)
    if not result.endswith(('.', '!', '?')):
        result += '.'
    
    return result


def expand_contractions(doc: Doc) -> str:
    """
    Expand contractions using spaCy's lemmatization.
    
    Args:
        doc (spacy.tokens.Doc): Parsed document with contractions
        
    Returns:
        str: Text with expanded contractions using lemmas only for contractions
        
    Examples:
        "shan't" -> "shall not" (spaCy: 'Sha'[shall] + 'n't'[not])
        "don't" -> "do not" (spaCy: 'do'[do] + 'n't'[not]) 
        "I'm" -> "I am" (spaCy: 'I'[I] + "'m"[be])
    """
    expanded_tokens = []
    
    for token in doc:
        # Use lemma when apostrophe in text or when token is truncated contraction base
        if ("'" in token.text.lower() or 
            token.text.lower() in {"ca", "wo", "sha"}):
            # This is a contraction, use lemma
            lemma = token.lemma_
            if token.text[0].isupper() and lemma[0].islower():
                lemma = lemma.capitalize()
            expanded_tokens.append(lemma)
        else:
            # Not a contraction, keep original text
            expanded_tokens.append(token.text)
    
    # Reconstruct text with proper spacing
    result = " ".join(expanded_tokens)
    
    # Fix punctuation spacing
    result = re.sub(r'\s+([.!?,;:])', r'\1', result)
    
    return result


def reconstruct_subtree_text(token: Token) -> str:
    """
    Reconstruct text from a token's subtree maintaining original order.
    
    Args:
        token (spacy.tokens.Token): Root token of subtree
        
    Returns:
        str: Reconstructed text span
    """
    subtree_tokens = list(token.subtree)
    subtree_tokens.sort(key=lambda t: t.i)
    text = " ".join(t.text for t in subtree_tokens)
    
    # Fix punctuation spacing
    text = re.sub(r'\s+([.!?,;:])', r'\1', text)
    
    return text


def convert_to_past_tense(verb: str) -> str:
    """Convert verb to simple past tense."""
    irregular_verbs = {
        "give": "gave", "see": "saw", "go": "went", "come": "came",
        "take": "took", "get": "got", "make": "made", "know": "knew",
        "think": "thought", "say": "said", "tell": "told", "find": "found",
        "leave": "left", "feel": "felt", "bring": "brought", "begin": "began",
        "run": "ran", "write": "wrote", "sit": "sat", "stand": "stood"
    }
    
    if verb in irregular_verbs:
        return irregular_verbs[verb]
    elif verb.endswith('e'):
        return verb + 'd'
    elif verb.endswith('y'):
        return verb[:-1] + 'ied'
    else:
        return verb + 'ed'


def convert_to_present_tense(verb: str, third_person: bool = False) -> str:
    """Convert verb to present tense, optionally third person singular."""
    if third_person:
        if verb in {"go", "do"}:
            return verb + "es"
        elif verb.endswith(('s', 'x', 'z', 'ch', 'sh')):
            return verb + "es"
        elif verb.endswith('y'):
            return verb[:-1] + "ies"
        else:
            return verb + "s"
    else:
        return verb


def rewrite_sentence(doc: Doc, target_form: str = "normative") -> str:
    """
    Rewrite a sentence to the target grammatical form using parse tree.
    
    Args:
        doc (spacy.tokens.Doc): Parsed input sentence
        target_form (str): Target form ("normative", "complete", "active", "declarative", "question")
        
    Returns:
        str: Rewritten sentence
    """
    from .analyse import is_complete, is_imperative, is_passive, is_question
    
    # Load spacy model for re-parsing in normative mode
    nlp = spacy.load("en_core_web_sm")
    
    if target_form == "complete":
        if not is_complete(doc.text, doc):
            return incomplete_to_complete(doc)
    elif target_form == "active":
        if is_passive(doc.text, doc):
            return passive_to_active(doc)
    elif target_form == "declarative":
        if is_imperative(doc.text, doc):
            return imperative_to_spo(doc)
    elif target_form == "question":
        if is_question(doc.text, doc):
            return question_to_spo(doc)
        
    # Do all
    if target_form == "normative":
        if is_imperative(doc.text, doc):
            doc = nlp(imperative_to_spo(doc))
        if is_passive(doc.text, doc):
            doc = nlp(passive_to_active(doc))
        if not is_complete(doc.text, doc):
            doc = nlp(incomplete_to_complete(doc))
        if is_question(doc.text, doc):
            doc = nlp(question_to_spo(doc))
        return doc.text
    
    return doc.text

def promote_xcomp_sentence(sent):
    """
    Promote an xcomp verb to the main predicate.

    Example:
        She started to cry → She cry
    """

    root = None
    for t in sent:
        if t.dep_ == "ROOT":
            root = t
            break

    if root is None:
        return sent.text

    # find embedded verb
    xverb = None
    for child in root.children:
        if child.dep_ == "xcomp" and child.pos_ == "VERB":
            xverb = child
            break

    if xverb is None:
        return sent.text

    # find subject
    subj = None
    for child in root.children:
        if child.dep_ in {"nsubj", "nsubjpass"}:
            subj = child
            break

    if subj is None:
        return sent.text

    # collect subtree of xcomp verb
    pieces = []
    for t in sorted(xverb.subtree, key=lambda x: x.i):
        if t.dep_ not in {"aux", "mark"}:
            pieces.append(t.text)

    return subj.text + " " + " ".join(pieces)

def subordinate_to_main(doc: Doc, target_lemma: str) -> str:
    """
    Rewrite sentence to extract the clause containing target lemma as a standalone sentence.
    
    Args:
        doc (spacy.tokens.Doc): Parsed document
        target_lemma (str): Target verb lemma to make main
        
    Returns:
        str: Extracted clause with target verb, or original text if already main
        
    Examples:
        "When you have to hiccup, drink water" -> "You have to hiccup." (if target_lemma="hiccup")
        "You hiccup often" -> "You hiccup often." (already main, no change)
    """
    # Find the target verb token
    target_verb_token = None
    root_token = [token for token in doc if token.head == token][0]
    
    # Look for target verb in the doc
    for token in doc:
        if token.lemma_.lower() == target_lemma.lower() and token.pos_ == "VERB":
            target_verb_token = token
            break
    
    # If target verb not found or is already root, return original
    if not target_verb_token or target_verb_token == root_token:
        return doc.text
    
    # Find the clause head that contains our target verb
    clause_head = target_verb_token
    
    # If target verb is xcomp, ccomp, etc., find its clause head
    if target_verb_token.dep_ in {"xcomp", "ccomp"}:
        clause_head = target_verb_token.head
    
    # If the clause head is in a subordinate clause, extract that clause
    if clause_head.dep_ in {"advcl", "ccomp"}:
        # Collect all tokens from the clause head's subtree
        clause_tokens = []
        
        # Get all tokens in the clause head's subtree
        for token in clause_head.subtree:
            # Skip subordinating markers like "when", "if", "that" 
            if token.dep_ == "mark" and token.text.lower() in {"when", "if", "while", "because", "that"}:
                continue
            clause_tokens.append(token)
        
        if clause_tokens:
            # Sort by position and reconstruct
            clause_tokens.sort(key=lambda t: t.i)
            clause_text = " ".join(t.text for t in clause_tokens)
            
            # Clean up and ensure proper sentence ending
            clause_text = clause_text.strip()
            if clause_text and not clause_text.endswith(('.', '!', '?')):
                clause_text += '.'
                
            return clause_text
    
    # If not extractable, return original
    return doc.text


# Example usage and testing
if __name__ == "__main__":
    import spacy
    from rich.console import Console
    from rich.table import Table
    
    console = Console()
    nlp = spacy.load("en_core_web_sm")
    
    test_cases = [
        ("Please wake me at 6 AM.", "imperative_to_spo"),
        ("Don't go there.", "imperative_to_spo"),
        ("Can't run fast.", "imperative_to_spo"), 
        ("Run!", "imperative_to_spo"),
        ("Will not they come?", "question_to_spo"),
        ("Can you help me?", "question_to_spo"),
        ("Do you know him?", "question_to_spo"),
        ("Are they coming?", "question_to_spo"),
        ("The book was given to him by her.", "passive_to_active"),
        ("The door wasn't opened by anyone.", "passive_to_active"),
        ("He's been promoted.", "passive_to_active"),
        ("make enemies", "incomplete_to_complete"),
        ("can't breathe", "incomplete_to_complete"),
        ("very interesting book", "incomplete_to_complete"),
        ("won't listen", "incomplete_to_complete"),
    ]
    
    table = Table(title="Sentence Rewriting Examples (with Contraction Expansion)", show_header=True, header_style="bold magenta")
    table.add_column("Original", style="cyan", width=25)
    table.add_column("Type", style="yellow", width=18)
    table.add_column("Rewritten", style="green", width=30)
    
    for sentence, rewrite_type in test_cases:
        doc = nlp(sentence)
        
        if rewrite_type == "imperative_to_spo":
            rewritten = imperative_to_spo(doc)
        elif rewrite_type == "question_to_spo":
            rewritten = question_to_spo(doc)
        elif rewrite_type == "passive_to_active":
            rewritten = passive_to_active(doc)
        elif rewrite_type == "incomplete_to_complete":
            rewritten = incomplete_to_complete(doc)
        else:
            rewritten = sentence
            
        table.add_row(sentence, rewrite_type.replace("_", " ").title(), rewritten)
    
    console.print(table)
    
    # Test contraction expansion separately
    console.print("\n")
    expansion_table = Table(title="Contraction Expansion Examples", show_header=True, header_style="bold blue")
    expansion_table.add_column("Original", style="cyan", width=20)
    expansion_table.add_column("Expanded", style="green", width=25)
    
    contraction_examples = [
        "Don't go there.",
        "Can't you see?",  
        "Won't they come?",
        "I'm ready now.",
        "They're coming home.",
        "We've finished the work.",
        "He's been waiting.",
        "I'd like some coffee.",
        "Shan't we dance?",
    ]
    
    for example in contraction_examples:
        doc = nlp(example)
        # pretty(console,doc)
        expanded = expand_contractions(doc)
        expansion_table.add_row(example, expanded)
    
    console.print(expansion_table)