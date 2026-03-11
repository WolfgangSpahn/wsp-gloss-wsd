def replace_token_text(token, new_text):
    doc = token.doc

    words = [t.text for t in doc]
    words[token.i] = new_text

    return " ".join(words)