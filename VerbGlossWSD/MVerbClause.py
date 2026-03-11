from typing import List, Dict
from pydantic import BaseModel, ConfigDict
from rich.table import Table

class MToken(BaseModel):
    """ Mutable token representation for easier manipulation and merging of clauses. 
    This is necessary because spaCy tokens are immutable and we may want to create new tokens
    with modified text or morphology when merging clauses or converting to different tenses.
    """
    text: str
    lemma_: str
    pos_: str
    tag_: str
    dep_: str
    morph: Dict[str, str]
    i: int  # token index in the sentence
    children: list[int] = []  # indexes of children tokens
    stree: str = ""  # text of the token's subtree

class MVerbClause(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    root: MToken
    extras: List[MToken] = []  # all other tokens in the clause for easy access

    # core arguments
    subject: List[MToken] = []
    object: List[MToken] = []
    iobject: List[MToken] = []

    # copular predicate (adjective or noun)
    predicate: List[MToken] = []

    # predicate complements
    complement: List[MToken] = []

    # modifiers
    advmod: List[MToken] = []  # adverb modifiers like "quickly", "here"
    advcl: List[MToken] = []   # adverbial clauses like "though it's not comfortable"
    npadvmod: List[MToken] = []  # noun phrase adverbial modifiers
    prepositional: List[MToken] = []

    # auxiliaries and polarity
    auxiliary: List[MToken] = []
    negation: List[MToken] = []

    # phrasal verbs
    particle: List[MToken] = []

    # coordination
    coordination: List[MToken] = []

    # discourse
    discourse: List[MToken] = []

    # punctuation
    punctuation: List[MToken] = []

    def get_all_tokens(self) -> List[MToken]:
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
                    all_tokens.append(token)            
        return all_tokens
    def to_text(self) -> str:
        """Reconstruct the text of the clause by collecting all unique tokens from all stree segments, then outputting them strictly in order of their token index."""
        """Reconstruct the text of the clause from all tokens."""
        all_tokens = self.get_all_tokens()
        # sort tokens by their position in the original sentence
        all_tokens.sort(key=lambda t: t.i)
        text = " ".join(t.stree for t in all_tokens)
        # Fix spacing for punctuation and contractions
        text = text.replace(" .", ".").replace(" ,", ",").replace(" !", "!").replace(" ?", "?")
        text = text.replace(" '", "'")
        text = text.replace(" n't", "n't")
        return text

    def pretty(self, console):
        """Pretty print the MVerbClause with rich formatting, including token index. For root, show full stree."""
        from rich.table import Table
        table = Table(title="MVerbClause", show_header=True, header_style="bold magenta")
        table.add_column("Field", style="dim", width=12)
        table.add_column("Index", style="yellow", width=6)
        table.add_column("Tokens", style="cyan")
        lines = []
        for field_name, field_info in self.__class__.model_fields.items():
            field = getattr(self, field_name)
            if field:
                if field_name == 'root':
                    token_texts = str(field.stree) if hasattr(field, 'stree') and field.stree else str(field.text)
                    index = field.i
                elif field_name == 'extras':
                    token_texts = "; ".join(str(t.text) for t in field)
                    index = 9999
                else:
                    token_groups = []
                    max_index = 0
                    for token in field:
                        token_groups.append(str(token.stree) if token.stree else token.text)
                        max_index = max(max_index, token.i)
                    token_texts = "; ".join(token_groups)
                    index = max_index
                lines.append((index, field_name, token_texts))
        lines.sort(key=lambda x: x[0])
        for index, field_name, token_texts in lines:
            table.add_row(str(field_name), str(index), str(token_texts))
        console.print(table)
