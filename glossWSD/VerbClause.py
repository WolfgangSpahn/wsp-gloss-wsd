import logging
if __name__ == "__main__":
    # config rich local logging for test demonstration
    from rich.console import Console
    from rich.logging import RichHandler
    console = Console()
    handler = RichHandler(console=console)
    logging.basicConfig(level=logging.INFO, handlers=[handler], format="%(message)s")

from typing import List, Dict, Tuple, Set
from pydantic import BaseModel, ConfigDict, computed_field
import spacy
from spacy.tokens import Token
from nltk.corpus import wordnet as wn

logger = logging.getLogger(__name__)

from .MVerbClause import MToken, MVerbClause

class VerbClause(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    root: Token

    # core arguments
    subject: List[Token] = []
    object: List[Token] = []
    iobject: List[Token] = []

    # copular predicate (adjective or noun)
    predicate: List[Token] = []

    # predicate complements
    complement: List[Token] = []

    # modifiers
    advmod: List[Token] = []  # adverb modifiers like "quickly", "here"
    advcl: List[Token] = []   # adverbial clauses like "though it's not comfortable"
    npadvmod: List[Token] = []  # noun phrase adverbial modifiers
    prepositional: List[Token] = []

    # auxiliaries and polarity
    auxiliary: List[Token] = []
    negation: List[Token] = []

    # phrasal verbs
    particle: List[Token] = []

    # coordination
    coordination: List[Token] = []

    # discourse
    discourse: List[Token] = []

    # punctuation
    punctuation: List[Token] = []
    
    def get_all_tokens(self) -> List[Token]:
        """Get all tokens from all fields."""
        all_tokens = []
        
        for field_name, field_info in self.__class__.model_fields.items():
            field = getattr(self, field_name)
            if field_name == 'root' and field:
                # root is a single token, get its subtree
                all_tokens.append(field)
            elif isinstance(field, list):
                for token in field:
                    # get all subtree tokens for this token
                    subtree_tokens = list(token.subtree)
                    all_tokens.extend(subtree_tokens)       
        return all_tokens
    def to_text(self) -> str:
        """Reconstruct the text of the clause from all tokens."""
        all_tokens = self.get_all_tokens()
        # sort tokens by their position in the original sentence
        all_tokens.sort(key=lambda t: t.i)
        text = " ".join(t.text for t in all_tokens)
        # Fix spacing for punctuation and contractions
        text = text.replace(" .", ".").replace(" ,", ",").replace(" !", "!").replace(" ?", "?")
        text = text.replace(" '", "'")  # Fix contractions: "I 've" -> "I've"
        text = text.replace(" n't", "n't")  # Fix negative contractions: "do n't" -> "don't"
        return text
    
    def to_frame(self) -> Dict[str, str]:
        """Convert verb clause to semantic frame with somebody/something classification.
        
        Returns:
            Dict[str, str]: Frame representation with semantic role classifications
        """
        frame = {}
        
        # Classify root verb
        frame['predicate'] = self.root.lemma_
        
        # Classify subject
        if self.subject:
            subject_tokens = []
            for subj_token in self.subject:
                subject_tokens.extend(subj_token.subtree)
            subject_text = " ".join(t.text for t in sorted(subject_tokens, key=lambda x: x.i))
            frame['subject'] = self._classify_entity(self.subject[0], subject_text)
        
        # Classify object
        if self.object:
            object_tokens = []
            for obj_token in self.object:
                object_tokens.extend(obj_token.subtree)
            object_text = " ".join(t.text for t in sorted(object_tokens, key=lambda x: x.i))
            frame['object'] = self._classify_entity(self.object[0], object_text)
            
        # Classify indirect object
        if self.iobject:
            iobj_tokens = []
            for iobj_token in self.iobject:
                iobj_tokens.extend(iobj_token.subtree)
            iobj_text = " ".join(t.text for t in sorted(iobj_tokens, key=lambda x: x.i))
            frame['indirect_object'] = self._classify_entity(self.iobject[0], iobj_text)
            
        return frame
    
    def to_mutable(self) -> MVerbClause:
        """Convert this VerbClause with spaCy Tokens to an MVerbClause with MTokens."""
        def token_to_mtoken(token: Token) -> MToken:
            """Convert a spaCy Token to MToken with only the required fields, including children indexes and stree text."""
            return MToken(
                text=token.text,
                lemma_=token.lemma_,
                pos_=token.pos_,
                tag_=token.tag_,
                dep_=token.dep_,
                morph=token.morph.to_dict(),  # Convert MorphAnalysis to dict
                i=token.i,
                children=[child.i for child in token.children],
                stree=" ".join(t.text for t in token.subtree)
            )
        
        return MVerbClause(
            root=token_to_mtoken(self.root),
            subject=[token_to_mtoken(t) for t in self.subject],
            object=[token_to_mtoken(t) for t in self.object],
            iobject=[token_to_mtoken(t) for t in self.iobject],
            predicate=[token_to_mtoken(t) for t in self.predicate],
            complement=[token_to_mtoken(t) for t in self.complement],
            advmod=[token_to_mtoken(t) for t in self.advmod],
            advcl=[token_to_mtoken(t) for t in self.advcl],
            npadvmod=[token_to_mtoken(t) for t in self.npadvmod],
            prepositional=[token_to_mtoken(t) for t in self.prepositional],
            auxiliary=[token_to_mtoken(t) for t in self.auxiliary],
            negation=[token_to_mtoken(t) for t in self.negation],
            particle=[token_to_mtoken(t) for t in self.particle],
            coordination=[token_to_mtoken(t) for t in self.coordination],
            discourse=[token_to_mtoken(t) for t in self.discourse],
            punctuation=[token_to_mtoken(t) for t in self.punctuation]
        )
    
    def to_frame_template(self) -> str:
        """Convert verb clause to frame template string.
        
        Returns:
            str: Frame template like "{somebody} {verb} {somebody} {something}"  
        """
        frame = self.to_frame()
        
        # Build template parts
        template_parts = []
        
        # Add subject with curly braces
        if 'subject' in frame:
            template_parts.append("{" + frame['subject'] + "}")
            
        # Add verb
        template_parts.append("{verb}")
        
        # Add indirect object first (recipient), then object with curly braces
        if 'indirect_object' in frame:
            template_parts.append("{" + frame['indirect_object'] + "}")
        if 'object' in frame:
            template_parts.append("{" + frame['object'] + "}")
            
        return " ".join(template_parts)
    
    def match(self, synset_frames: Set[str]) -> bool:
        """Check if this clause matches any of the provided synset frames.
        
        Args:
            synset_frames (Set[str]): Set of normalized frame templates to match against
            
        Returns:
            bool: True if the clause's frame template matches any synset frame
            
        Examples:
            frames = {"{somebody} {verb} {something}", "{somebody} {verb} {somebody} {something}"}
            clause.match(frames)  # Returns True if clause matches either pattern
        """
        clause_frame = self.to_frame_template()
        return clause_frame in synset_frames
    
    def _classify_entity(self, token: Token, text: str) -> str:
        """Classify entity as somebody/something using WordNet.
        
        Args:
            token (Token): Head token of the entity
            text (str): Full text of the entity
            
        Returns:
            str: 'somebody', 'something', or the original text if classification fails
        """
        # Handle pronouns first
        if token.pos_ == "PRON":
            person_pronouns = {"i", "you", "he", "she", "we", "they", "who", "whom", "him", "her", "them", "us", "me"}
            if token.text.lower() in person_pronouns:
                return "somebody"
            else:
                return "something"
                
        # Handle proper nouns (likely people/organizations)
        if token.pos_ == "PROPN":
            return "somebody"  # Most proper nouns are people or entities acting as agents
            
        # Use WordNet for common nouns
        if token.pos_ == "NOUN":
            lemma = token.lemma_.lower()
            try:
                synsets = wn.synsets(lemma, pos=wn.NOUN)
                if synsets:
                    # Check if any synset is a person/human - be more restrictive
                    for synset in synsets:
                        # Check direct hypernyms first for efficiency
                        hypernyms = list(synset.closure(lambda s: s.hypernyms()))
                        for hypernym in hypernyms:
                            hypernym_name = hypernym.name().split('.')[0]
                            # Only classify as somebody if clearly human-related
                            if hypernym_name in {'person', 'individual', 'human_being', 'adult', 'child',
                                               'man', 'woman', 'boy', 'girl', 'people'}:
                                return "somebody"
                    # Default to something if not clearly human
                    return "something"
                else:
                    # No synsets found, make educated guess
                    if lemma in {'person', 'people', 'man', 'woman', 'child', 'boy', 'girl', 
                                'someone', 'anybody', 'everybody', 'nobody'}:
                        return "somebody"
                    return "something"
            except Exception:
                # WordNet lookup failed, return original text
                return text
                
        # For other POS tags, return original text
        return text
    
    def verb_phrase(self) -> str:
        """Get the verb phrase of the clause, including auxiliaries and particles."""
        verb_tokens = [self.root] + self.auxiliary + self.particle
        verb_tokens.sort(key=lambda t: t.i)
        return " ".join(t.text for t in verb_tokens)
    
    def no_subj_phrase(self) -> str:
        """Get everything except subject"""
        pred_obj_tokens = [self.root] + self.object + self.iobject + self.complement + self.advmod + self.advcl + self.npadvmod + self.prepositional +\
              self.auxiliary + self.negation + self.particle + self.coordination + self.discourse + self.punctuation
        pred_obj_tokens.sort(key=lambda t: t.i)
        return " ".join(t.text for t in pred_obj_tokens)
    
    def pretty(self, console):
        """Pretty print the VerbClause with rich formatting, including token index."""
        from rich.table import Table
        table = Table(title="VerbClause", show_header=True, header_style="bold magenta")
        table.add_column("Field", style="dim", width=12)
        table.add_column("Index", style="yellow", width=6)
        table.add_column("Tokens", style="cyan")
        lines = []
        for field_name, field_info in self.__class__.model_fields.items():
            field = getattr(self, field_name)
            if field:
                if field_name == 'root':
                    token_texts = str(field.text)
                    index = field.i
                elif field_name == 'extras':
                    token_texts = "; ".join(str(t.text) for t in field)
                    index = 9999
                else:
                    token_groups = []
                    max_index = 0
                    for token in field:
                        subtree_text = " ".join(t.text for t in token.subtree)
                        token_groups.append(subtree_text)
                        max_index = max(max_index, token.i)
                    token_texts = "; ".join(token_groups)
                    index = max_index
                lines.append((index, field_name, token_texts))
        lines.sort(key=lambda x: x[0])
        for index, field_name, token_texts in lines:
            table.add_row(str(field_name), str(index), str(token_texts))
        console.print(table)


def clean_example(text: str) -> str:
    """
    Clean example text to improve spaCy parsing.
    
    Handles cases where spaCy doesn't understand compound words well,
    such as hyphenated words like "ex-husband", "co-worker", etc.
    Also normalizes punctuation patterns that confuse parsing.
    
    Args:
        text (str): Original example text
        
    Returns:
        str: Cleaned text with better parsing compatibility
    """
    import re
    
    cleaned_text = text.strip()
    
    # Remove hyphens from hyphenated words using regex
    # Keep applying until no more hyphens between letters are found
    # This handles cases like "mother-in-law" -> "motherinlaw"
    while True:
        original = cleaned_text
        cleaned_text = re.sub(r'([a-zA-Z]+)-([a-zA-Z]+)', r'\1\2', cleaned_text)
        if cleaned_text == original:  # No more changes
            break
    
    # Replace double dashes with commas for better clause separation
    cleaned_text = cleaned_text.replace("--", ", as ")
    
    # Additional cleaning
    # Remove extra whitespace
    cleaned_text = " ".join(cleaned_text.split())
    
    # Ensure text ends with proper punctuation if it doesn't already
    if cleaned_text and not cleaned_text[-1] in ".!?":
        cleaned_text += "."
    
    return cleaned_text


def extract_verb_clause(root: Token) -> VerbClause:
    clause = VerbClause(root=root)

    for child in root.children:

        if child.dep_ in {"nsubj", "nsubjpass", "csubj", "expl"}:
            clause.subject.append(child)

        elif child.dep_ == "dobj":
            clause.object.append(child)

        elif child.dep_ in {"iobj", "dative"}:
            clause.iobject.append(child)

        elif child.dep_ in {"attr", "oprd", "ccomp", "xcomp", "advmod", "advcl", "acomp"}:
            clause.complement.append(child)

        elif child.dep_ == "npadvmod":
            clause.npadvmod.append(child)

        elif child.dep_ in {"obl", "prep", "agent"}:
            clause.prepositional.append(child)

        elif child.dep_ in {"aux", "auxpass", "cop"}:
            clause.auxiliary.append(child)

        elif child.dep_ == "neg":
            clause.negation.append(child)

        elif child.dep_ == "prt":
            clause.particle.append(child)

        elif child.dep_ in {"cc", "conj", "preconj"}:
            clause.coordination.append(child)

        elif child.dep_ in {"intj", "parataxis", "mark", "meta"}:
            clause.discourse.append(child)

        elif child.dep_ == "punct":
            clause.punctuation.append(child)

    return clause

def merge_clauses(clause1: VerbClause, clause2: VerbClause) -> MVerbClause:
    """
    Merge two VerbClauses into one, combining their fields. Where clause1 provides the root verb, 
    and clause2 provides the rest. Root of clause1 will be converted to the tense/aspect/mood of 
    clause2 if they differ.
    
    Args:
        clause1 (VerbClause): First clause to merge
        clause2 (VerbClause): Second clause to merge
        
    Returns:
        MVerbClause: Merged clause containing combined fields from both clauses
        
    """
    # Start with clause1's root verb
    def token_to_mtoken(token: Token) -> MToken:
        """Convert a spaCy Token to MToken with only the required fields, including children indexes and stree text."""
        return MToken(
            text=token.text,
            lemma_=token.lemma_,
            pos_=token.pos_,
            tag_=token.tag_,
            dep_=token.dep_,
            morph=token.morph.to_dict(),  # Convert MorphAnalysis to dict
            i=token.i,
            children=[child.i for child in token.children],
            stree=" ".join(t.text for t in token.subtree)
        )
    
    mclause1 = MVerbClause(root=token_to_mtoken(clause1.root))

    # set mclause1 root subtree to full clause1 text
    mclause1.root.stree = clause1.to_text()
    mclause1.root.i = clause2.root.i
    
    #  add all fields from claause2 except root by iterating over the model fields and appending tokens to the mutable clause
    for field_name, field_info in clause2.__class__.model_fields.items():
        if field_name == 'root':
            continue  # skip root, we will handle it separately
        field_value = getattr(clause2, field_name)
        if field_value:
            # exclude clause field
            if field_name == 'clause':
                continue
            mutable_field = getattr(mclause1, field_name)
            mutable_field.extend(token_to_mtoken(t) for t in field_value)

    # Convert clause1's root verb to the tense/form of clause2's root verb
    clause2_tag = clause2.root.tag_
    if clause1.root.tag_ != clause2_tag:
        from lemminflect import getInflection
        inflections = getInflection(clause1.root.lemma_, tag=clause2_tag)
        if inflections:
            mclause1.root.text = inflections[0]
        mclause1.root.tag_ = clause2_tag
    mclause1.root.morph = clause2.root.morph.to_dict()

    return mclause1




# ----------------------
# Example usage
# ----------------------

if __name__ == "__main__":
    from glossWSD.spacy_utils import pretty

    nlp = spacy.load("en_core_web_sm")

    text = "She has not quickly given him the book in London."
    console.print(f"Input text: {text}")
    doc = nlp(text)

    pretty(console, doc)

    root = [token for token in doc if token.head == token][0]

    clause = extract_verb_clause(root)

    clause.pretty(console)

    # === tests

    # original text is equal to the reconstructed text from the clause tokens

    if clause.to_text() == text:
        console.print("✓ Reconstructed text matches original")
    else:
        console.print("✗ Reconstructed text does NOT match original")
        console.print(f"Original: {text}")
        console.print(f"Reconstructed: {clause.to_text()}")
    
    # === Smoke test for to_frame function ===
    console.print("\n--- Smoke Test: to_frame() function ---")
    
    test_sentences = [
        "She gives him the book.",
        "Bob gives up the fight.",
        "The dog chases the cat.",
        "John met Mary yesterday.",
        "I love chocolate.",
        "They built a house.",
    ]
    
    for test_text in test_sentences:
        console.print(f"\nTesting: '{test_text}'")
        test_doc = nlp(test_text)
        test_root = [token for token in test_doc if token.head == token][0]
        
        if test_root.pos_ in {"VERB", "AUX"}:
            test_clause = extract_verb_clause(test_root)
            frame_template = test_clause.to_frame_template()
            console.print(f"Frame: {frame_template}")
            test_clause.pretty(console)
        else:
            console.print(f"Skipped: Root is {test_root.pos_}, not VERB/AUX")
    
    console.print("--- End Smoke Test ---")

