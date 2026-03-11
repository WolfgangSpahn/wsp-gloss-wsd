import re

def clean_text(text: str) -> str:
    """
    Clean text to improve spaCy parsing.
    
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

def escape_quote(text):
    return text.replace("'", "\\'").replace('"', '\\"')