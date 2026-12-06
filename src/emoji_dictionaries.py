"""
Emoji and emoticon handling dictionaries for Variant I, Variant II, and Variant III.

Implements:
- Variant I: Removal of all emojis and emoticons.
- Variant II: Replacement using an in-built emoji tag dictionary (via `emoji` library
  + common ASCII emoticon tags, mirroring the paper's Fig. 1 tag format).
- Variant III: Replacement using a customized 250-entry EMOJIXT-inspired sentiment
  dictionary that maps emojis and emoticons directly to contextual sentiment words
  (e.g., ❤️ -> "love", 🙂 -> "happiness", 👍 -> "like", 👏 -> "great").
"""

import re
import emoji

# Common ASCII emoticons found in the Twitter US Airline Sentiment dataset
EMOTICON_TAG_MAP = {
    ":-)": " smiling_face ",
    ":)": " smiling_face ",
    ":-]": " smiling_face ",
    ":]": " smiling_face ",
    ":D": " grinning_face ",
    ":-D": " grinning_face ",
    "XD": " laughing_face ",
    "xD": " laughing_face ",
    ";-)": " winking_face ",
    ";)": " winking_face ",
    ":-(": " frowning_face ",
    ":(": " frowning_face ",
    ":-[": " frowning_face ",
    ":[": " frowning_face ",
    ":'(": " crying_face ",
    ":'(": " crying_face ",
    ":/": " confused_face ",
    ":-/": " confused_face ",
    ":|": " neutral_face ",
    ":-|": " neutral_face ",
    ":P": " tongue_out ",
    ":-P": " tongue_out ",
    ":p": " tongue_out ",
    ":O": " surprised_face ",
    ":-O": " surprised_face ",
    "<3": " red_heart ",
    "</3": " broken_heart ",
    "^_^": " happy_face ",
    "-_-": " unamused_face ",
    ">:(": " angry_face ",
    ">_<": " frustrated_face ",
}

EMOTICON_SENTIMENT_MAP = {
    ":-)": " happiness ",
    ":)": " happiness ",
    ":-]": " happiness ",
    ":]": " happiness ",
    ":D": " joy ",
    ":-D": " joy ",
    "XD": " hilarious ",
    "xD": " hilarious ",
    ";-)": " playful ",
    ";)": " playful ",
    ":-(": " sad ",
    ":(": " sad ",
    ":-[": " sad ",
    ":[": " sad ",
    ":'(": " sorrow ",
    ":/": " disappointed ",
    ":-/": " disappointed ",
    ":|": " neutral ",
    ":-|": " neutral ",
    ":P": " playful ",
    ":-P": " playful ",
    ":p": " playful ",
    ":O": " shocked ",
    ":-O": " shocked ",
    "<3": " love ",
    "</3": " heartbreak ",
    "^_^": " delight ",
    "-_-": " annoyed ",
    ">:(": " angry ",
    ">_<": " frustrated ",
}

# Customized 250-emoji sentiment dictionary (EMOJIXT-style mapping)
# Maps Unicode emojis to sentiment-bearing English words (including exact examples
# from Fig. 1 of Khan et al., 2025: ❤️->love, 🙂->happiness, 👍->like, 👏->great).
CUSTOM_EMOJI_SENTIMENT_DICT = {
    # Positive / Joy / Affection
    "❤️": "love",
    "❤": "love",
    "♥️": "love",
    "♥": "love",
    "💕": "love",
    "💖": "adore",
    "💗": "affection",
    "💓": "love",
    "💞": "love",
    "💘": "love",
    "💝": "kindness",
    "🧡": "warmth",
    "💛": "friendship",
    "💚": "hope",
    "💙": "trust",
    "💜": "gratitude",
    "🖤": "sorrow",
    "🤍": "peace",
    "😍": "adore",
    "🥰": "affection",
    "😘": "affection",
    "😗": "friendly",
    "😙": "happy",
    "😚": "sweet",
    "🙂": "happiness",
    "😀": "happy",
    "😃": "cheerful",
    "😄": "joyful",
    "😁": "delighted",
    "😆": "laughing",
    "😅": "relieved",
    "🤣": "hilarious",
    "😂": "funny",
    "😊": "pleased",
    "😇": "blessed",
    "😉": "friendly",
    "😌": "relieved",
    "😋": "enjoy",
    "😛": "playful",
    "😜": "playful",
    "😝": "fun",
    "🤪": "exciting",
    "🤩": "amazed",
    "🥳": "celebrate",
    "😎": "awesome",
    "🤓": "smart",
    "🤗": "comfort",
    "🤭": "amused",
    "🤫": "quiet",
    "👍": "like",
    "👍🏻": "like",
    "👍🏼": "like",
    "👍🏽": "like",
    "👍🏾": "like",
    "👍🏿": "like",
    "👏": "great",
    "👏🏻": "great",
    "👏🏼": "great",
    "👏🏽": "great",
    "👏🏾": "great",
    "👏🏿": "great",
    "🙌": "celebrate",
    "🙌🏻": "celebrate",
    "🙏": "thankful",
    "🙏🏻": "thankful",
    "🙏🏼": "thankful",
    "🙏🏽": "thankful",
    "🤝": "agree",
    "👌": "perfect",
    "👌🏻": "perfect",
    "✌️": "peace",
    "✌": "peace",
    "🤞": "hope",
    "💪": "strong",
    "🎉": "celebrate",
    "🎊": "celebrate",
    "🎈": "happy",
    "🎁": "gift",
    "🏆": "winner",
    "🥇": "best",
    "🥈": "good",
    "🥉": "good",
    "⭐": "excellent",
    "🌟": "wonderful",
    "✨": "amazing",
    "💫": "fantastic",
    "🔥": "amazing",
    "💯": "perfect",
    "💐": "appreciate",
    "🌹": "lovely",
    "🌸": "pretty",
    "🌺": "beautiful",
    "🌻": "bright",
    "☀️": "bright",
    "☀": "bright",
    "🌈": "hopeful",
    "🍀": "lucky",
    "🥂": "cheers",
    "🍾": "celebrate",
    "🍰": "treat",
    "☕": "relax",
    "🎵": "pleasant",
    "🎶": "joyful",
    "✅": "approved",
    "✔️": "correct",
    "✔": "correct",
    "☑️": "confirmed",
    "💎": "valuable",
    "👑": "excellent",
    "🚀": "fast",

    # Negative / Anger / Disappointment / Sadness
    "😠": "angry",
    "😡": "furious",
    "🤬": "outraged",
    "😤": "frustrated",
    "😒": "annoyed",
    "🙄": "irritated",
    "😑": "unimpressed",
    "😐": "indifferent",
    "😔": "disappointed",
    "😞": "disappointed",
    "😟": "worried",
    "😕": "confused",
    "🙁": "unhappy",
    "☹️": "sad",
    "☹": "sad",
    "😣": "struggle",
    "😖": "frustrated",
    "😫": "exhausted",
    "😩": "weary",
    "🥺": "pleading",
    "😢": "sad",
    "😭": "crying",
    "😿": "sad",
    "💔": "heartbroken",
    "😨": "scared",
    "😰": "anxious",
    "😥": "disappointed",
    "😓": "stressed",
    "😱": "horrified",
    "😳": "embarrassed",
    "🤯": "shocked",
    "🤢": "disgusted",
    "🤮": "terrible",
    "🤧": "sick",
    "🤒": "unwell",
    "🤕": "hurt",
    "😵": "dizzy",
    "😴": "boring",
    "😪": "tired",
    "👎": "dislike",
    "👎🏻": "dislike",
    "👎🏼": "dislike",
    "👎🏽": "dislike",
    "👎🏾": "dislike",
    "👎🏿": "dislike",
    "🖕": "offensive",
    "💩": "awful",
    "🗑️": "trash",
    "🗑": "trash",
    "❌": "wrong",
    "❎": "rejected",
    "⛔": "blocked",
    "🚫": "denied",
    "⚠️": "warning",
    "⚠": "warning",
    "🚨": "urgent",
    "💢": "anger",
    "💥": "crash",
    "💣": "disaster",
    "😒": "annoyed",
    "🤦": "facepalm",
    "🤦‍♀️": "disappointed",
    "🤦‍♂️": "disappointed",
    "🤷": "uncertain",
    "🤷‍♀️": "uncertain",
    "🤷‍♂️": "uncertain",
    "🙅": "refuse",
    "🙅‍♀️": "refuse",
    "🙅‍♂️": "refuse",
    "👿": "evil",
    "😈": "mischief",
    "💀": "dead",
    "☠️": "danger",
    "☠": "danger",
    "⛈️": "storm",
    "🌧️": "gloomy",
    "❄️": "cold",
    "❄": "cold",

    # Travel / Aviation / Neutral-Contextual Emojis
    "✈️": "flight",
    "✈": "flight",
    "🛫": "departure",
    "🛬": "arrival",
    "💺": "seat",
    "🧳": "baggage",
    "🛂": "passport",
    "🛃": "customs",
    "🎫": "ticket",
    "🎟️": "ticket",
    "🕒": "delay",
    "⏰": "time",
    "⏳": "waiting",
    "⌛": "late",
    "⌚": "time",
    "📅": "schedule",
    "📍": "location",
    "🗺️": "travel",
    "🌍": "world",
    "🌎": "travel",
    "🌏": "travel",
    "🏖️": "vacation",
    "🏝️": "holiday",
    "🏔️": "adventure",
    "🏙️": "city",
    "🏨": "hotel",
    "🚕": "taxi",
    "🚗": "car",
    "🚆": "train",
    "🚌": "bus",
    "📱": "phone",
    "💻": "online",
    "📧": "email",
    "📞": "call",
    "💬": "message",
    "📢": "announcement",
    "📣": "notice",
    "🔔": "alert",
    "🔕": "silent",
    "❓": "question",
    "❔": "question",
    "❗": "important",
    "❕": "important",
    "⁉️": "confused",
    "‼️": "urgent",
    "💭": "thought",
    "🤔": "thinking",
    "🧐": "curious",
    "🤨": "skeptical",
    "😮": "surprised",
    "😯": "surprised",
    "😲": "astonished",
    "😬": "awkward",
    "😶": "speechless",
    "🤐": "silent",
    "😷": "sick",
    "🤠": "friendly",
    "💃": "happy",
    "🕺": "happy",
    "🏃": "rushing",
    "🚶": "walking",
    "👀": "watching",
    "👁️": "looking",
    "👂": "listening",
    "🗣️": "speaking",
    "✍️": "writing",
    "📝": "note",
    "📸": "photo",
    "📷": "camera",
    "🎥": "video",
    "📺": "screen",
    "🎧": "music",
    "🍔": "food",
    "🍕": "food",
    "🥗": "meal",
    "🍷": "drink",
    "🍺": "drink",
    "💧": "water",
    "🌊": "calm",
    "🇺🇸": "america",
    "🇬🇧": "britain",
    "🇨🇦": "canada",
    "👉": "point",
    "👇": "below",
    "👆": "above",
    "👋": "greeting",
    "✋": "stop",
    "🖐️": "hello",
    "🤞": "hope",
    "🫶": "love",
    "🥹": "touched",
    "🫠": "overwhelmed",
    "🫡": "respect",
    "🫣": "nervous",
}


def _build_emoticon_regex(mapping: dict) -> re.Pattern:
    # Sort longer emoticons first so :-D matches before :) or :D
    escaped = [re.escape(k) for k in sorted(mapping.keys(), key=len, reverse=True)]
    return re.compile(r"(?<!\w)(" + "|".join(escaped) + r")(?!\w)")


_EMOTICON_REGEX = _build_emoticon_regex(EMOTICON_TAG_MAP)


def remove_emojis_and_emoticons(text: str) -> str:
    """Variant I: strip all Unicode emojis and ASCII emoticons."""
    if not isinstance(text, str):
        return ""
    text = _EMOTICON_REGEX.sub(" ", text)
    text = emoji.replace_emoji(text, replace=" ")
    return text


def replace_with_inbuilt_dictionary(text: str) -> str:
    """
    Variant II: replace emojis and emoticons with descriptive tag words
    from the in-built emoji dictionary (e.g. '❤️' -> 'red_heart').
    """
    if not isinstance(text, str):
        return ""
    # Replace ASCII emoticons first
    text = _EMOTICON_REGEX.sub(lambda m: EMOTICON_TAG_MAP.get(m.group(0), " "), text)
    # Replace Unicode emojis with snake_case tag names (stripping colons)
    text = emoji.demojize(text, delimiters=(" ", " "))
    return text


def replace_with_emojixt(text: str) -> str:
    """
    Variant III: replace emojis and emoticons with sentiment-based words
    from the customized EMOJIXT dictionary, falling back to cleaned in-built
    tag words for any unseen rare emojis.
    """
    if not isinstance(text, str):
        return ""
    # Replace ASCII emoticons with sentiment words
    text = _EMOTICON_REGEX.sub(
        lambda m: EMOTICON_SENTIMENT_MAP.get(m.group(0), " "), text
    )

    def _replace_unicode_emoji(match_char: str, data_dict: dict) -> str:
        if match_char in CUSTOM_EMOJI_SENTIMENT_DICT:
            return f" {CUSTOM_EMOJI_SENTIMENT_DICT[match_char]} "
        # Fallback to normalized descriptive word without underscores
        desc = data_dict.get("en", "")
        desc = desc.strip(":").replace("_", " ")
        return f" {desc} " if desc else " "

    text = emoji.replace_emoji(text, replace=_replace_unicode_emoji)
    return text
