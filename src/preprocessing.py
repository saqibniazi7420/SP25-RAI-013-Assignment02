"""
Text preprocessing pipeline matching Khan et al. (Scientific Reports, 2025):
1. Variant-specific emoji/emoticon handling (remove / inbuilt tag / EMOJIXT).
2. Removal of URLs, user handles, digits, special symbols, and punctuation.
3. NLTK tokenization, stop-word removal, stemming, and lemmatization.
"""

import re
import string
from typing import Literal

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize

from src.emoji_dictionaries import (
    remove_emojis_and_emoticons,
    replace_with_emojixt,
    replace_with_inbuilt_dictionary,
)

VariantType = Literal["variant_1", "variant_2", "variant_3"]

LABEL_MAP = {"negative": 0, "neutral": 1, "positive": 2}
ID_TO_LABEL = {0: "negative", 1: "neutral", 2: "positive"}


def ensure_nltk_resources() -> None:
    """Download required NLTK corpora quietly if not already present."""
    resources = [
        (["tokenizers/punkt", "tokenizers/punkt.zip"], "punkt"),
        (["tokenizers/punkt_tab", "tokenizers/punkt_tab.zip"], "punkt_tab"),
        (["corpora/stopwords", "corpora/stopwords.zip"], "stopwords"),
        (["corpora/wordnet", "corpora/wordnet.zip"], "wordnet"),
        (["corpora/omw-1.4", "corpora/omw-1.4.zip"], "omw-1.4"),
    ]
    for paths, name in resources:
        found = False
        for path in paths:
            try:
                nltk.data.find(path)
                found = True
                break
            except LookupError:
                continue
        if not found:
            nltk.download(name, quiet=True)


class TextPreprocessor:
    """Configurable preprocessor supporting all three paper variants."""

    def __init__(self, variant: VariantType = "variant_3", apply_stemming: bool = True):
        ensure_nltk_resources()
        self.variant = variant
        self.apply_stemming = apply_stemming
        self.stop_words = set(stopwords.words("english"))
        self.stemmer = PorterStemmer()
        self.lemmatizer = WordNetLemmatizer()

    def apply_emoji_strategy(self, text: str) -> str:
        if self.variant == "variant_1":
            return remove_emojis_and_emoticons(text)
        if self.variant == "variant_2":
            return replace_with_inbuilt_dictionary(text)
        if self.variant == "variant_3":
            return replace_with_emojixt(text)
        raise ValueError(f"Unknown variant: {self.variant}")

    def clean_for_ml(self, text: str) -> str:
        """
        Full paper preprocessing for ML classifiers:
        emoji handling -> remove URLs/@mentions/digits/punctuation ->
        tokenize -> stopword removal -> lemmatize -> stem.
        """
        if not isinstance(text, str):
            return ""

        text = self.apply_emoji_strategy(text)
        text = text.lower()
        # Strip URLs and Twitter @mentions
        text = re.sub(r"http\S+|www\.\S+", " ", text)
        text = re.sub(r"@\w+", " ", text)
        # Strip digits
        text = re.sub(r"\d+", " ", text)

        # In Variant II, preserve underscores inside emoji tag words (e.g. red_heart)
        if self.variant == "variant_2":
            punct_to_remove = string.punctuation.replace("_", "")
            text = text.translate(str.maketrans(punct_to_remove, " " * len(punct_to_remove)))
            text = re.sub(r"[^a-z_\s]", " ", text)
        else:
            text = text.translate(str.maketrans(string.punctuation, " " * len(string.punctuation)))
            text = re.sub(r"[^a-z\s]", " ", text)

        tokens = word_tokenize(text)
        cleaned_tokens = []
        for tok in tokens:
            if self.variant == "variant_2":
                tok = tok.strip("_")
            if not tok or tok in self.stop_words or len(tok) <= 1:
                continue
            lemma = self.lemmatizer.lemmatize(tok)
            if self.apply_stemming:
                lemma = self.stemmer.stem(lemma)
            cleaned_tokens.append(lemma)

        return " ".join(cleaned_tokens)

    def clean_for_bert(self, text: str) -> str:
        """
        BERT-friendly preprocessing: applies the exact variant emoji strategy
        and removes URLs, handles, digits, and noise while keeping natural word forms
        so BERT WordPiece tokenization retains full contextual meaning.
        """
        if not isinstance(text, str):
            return ""

        text = self.apply_emoji_strategy(text)
        text = re.sub(r"http\S+|www\.\S+", " ", text)
        text = re.sub(r"@\w+", " ", text)
        text = re.sub(r"\d+", " ", text)
        if self.variant == "variant_2":
            text = text.replace("_", " ")
        text = re.sub(r"[^\w\s']", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text
