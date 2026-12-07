"""Deterministic text features for the DS 6021 tweet-pattern model.

Turns each account's tweets into 14 numbers ("descriptors") that describe how the
account posts, such as its retweet rate, link rate and how often it reuses the same
wording. The other scripts in src/ build on these numbers.

This file has no command line. tweet_pca.py, tweet_pca_knn.py and
evaluate_tweet_scores.py import it.
"""
# AI-assisted: written with Claude Code (Anthropic). See "AI Disclosure" in the main README.

import csv
import html
import io
import re
import unicodedata
from itertools import groupby

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Folder inside the TwiBot-20 data ZIP that holds the CSV files.
CSV_ROOT = "Twibot-20 Data"
# Per account: scan at most 96 tweets, keep at most 24 English posts, and
# require at least 8 English posts to measure the account at all.
TWEET_LIMIT = 24
MIN_TWEETS = 8
SCAN_LIMIT = 96
# Patterns for the parts of a tweet that are stripped or counted.
RETWEET = re.compile(r"^RT\s+@\w+\s*:?\s*", re.IGNORECASE)
URL = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
HANDLE = re.compile(r"(?<!\w)@\w+")
WORD = re.compile(r"[^\W\d_]+", re.UNICODE)
NUMBER = re.compile(r"\d+")
REPEATED_PUNCTUATION = re.compile(r"[!?]{2,}")
# An approximation over common emoji blocks, measured in code points rather than graphemes.
EMOJI_SYMBOL = re.compile(
    r"[\u2600-\u26ff\u2700-\u27bf\U0001f1e6-\U0001f1ff"
    r"\U0001f300-\U0001f6ff\U0001f7e0-\U0001f7eb\U0001f900-\U0001faff]"
)
# First- and second-person words, used for personal_word_rate.
PERSONAL = frozenset("i me my mine myself we us our ours you your yours".split())
# The 14 base descriptors, in the order summarize() returns them.
NAMES = (
    "retweet_rate", "link_rate", "mention_prefix_rate", "hashtag_rate",
    "template_reuse", "exact_template_rate", "word_diversity",
    "mean_length", "length_cv", "punctuation_rate",
    "personal_word_rate", "question_rate", "function_word_rate", "mean_word_length",
)
# Extra descriptors used only with --extended: typography and posting sequence.
STYLE_NAMES = (
    "emoji_post_rate", "emoji_codepoint_rate", "em_dash_post_rate", "exclamation_post_rate",
    "ellipsis_post_rate", "repeated_punctuation_post_rate", "uppercase_letter_rate",
    "uppercase_word_rate", "title_case_post_rate",
)
ACTIVITY_PROXY_NAMES = (
    "link_retweet_post_rate", "broadcast_switch_rate", "longest_broadcast_run_share",
)
EXTENDED_NAMES = NAMES + STYLE_NAMES + ACTIVITY_PROXY_NAMES


def csv_rows(archive, filename, fields):
    """Stream the rows of one CSV inside the data ZIP after checking its columns."""
    with archive.open(f"{CSV_ROOT}/{filename}") as entry:
        reader = csv.DictReader(io.TextIOWrapper(entry, encoding="utf-8-sig", newline=""))
        if not set(fields).issubset(reader.fieldnames or []):
            raise ValueError(f"Missing required fields in {filename}.")
        yield from reader


def style_features(bodies):
    """Return the 9 typography descriptors for one account's posts.

    They cover emoji, em dashes, exclamation marks, ellipses, repeated punctuation
    and capital letters. `bodies` keeps the original capitalization.
    """
    emoji_counts = [
        sum(unicodedata.category(symbol) in {"So", "Sk"} for symbol in EMOJI_SYMBOL.findall(body))
        for body in bodies
    ]
    words_by_post = [[word for word in WORD.findall(body) if len(word) > 1] for body in bodies]
    words = [word for post_words in words_by_post for word in post_words]
    uppercase = sum(char.isupper() for body in bodies for char in body)
    lowercase = sum(char.islower() for body in bodies for char in body)
    return (
        np.mean([count > 0 for count in emoji_counts]),
        sum(emoji_counts) / max(1, sum(map(len, bodies))),
        np.mean(["\u2014" in body for body in bodies]),
        np.mean(["!" in body for body in bodies]),
        np.mean(["..." in body for body in bodies]),
        np.mean([bool(REPEATED_PUNCTUATION.search(body)) for body in bodies]),
        uppercase / max(1, uppercase + lowercase),
        sum(word.isupper() for word in words) / max(1, len(words)),
        np.mean([
            len(post_words) >= 4 and sum(word.istitle() for word in post_words) >= 0.6 * len(post_words)
            for post_words in words_by_post
        ]),
    )


def activity_proxies(flags):
    """Return 3 posting-sequence descriptors from each post's retweet and link flags.

    A "broadcast" post is a retweet or a post with a link. The descriptors are the
    share of posts that are both, how often the account switches between broadcast
    and other posts, and its longest run of broadcast posts.
    """
    # Eligibility-filtered tweet index order describes transitions, not elapsed time.
    broadcasts = [retweet or link for retweet, link, _, _ in flags]
    longest_run = max((sum(1 for _ in run) for broadcast, run in groupby(broadcasts) if broadcast), default=0)
    return (
        np.mean([retweet and link for retweet, link, _, _ in flags]),
        np.mean([left != right for left, right in zip(broadcasts, broadcasts[1:])]),
        longest_run / len(broadcasts),
    )


def summarize(timeline, *, extended=False):
    """Turn one account's timeline ({tweet index: text}) into its descriptor vector.

    Returns 14 values (26 with extended=True), or all NaN when the account has
    fewer than MIN_TWEETS English posts.
    """
    texts, words_by_tweet, flags, case_preserved = [], [], [], []
    # Read tweets in index order and keep the first TWEET_LIMIT English posts.
    for _, raw in sorted(timeline.items())[:SCAN_LIMIT]:
        # Clean the text: decode HTML entities, normalize Unicode and lowercase it,
        # then remove the retweet prefix, links and @handles.
        normalized = unicodedata.normalize("NFKC", html.unescape(raw)).strip()
        raw = normalized.casefold()
        is_retweet = bool(RETWEET.match(raw))
        body = " ".join(HANDLE.sub(" ", URL.sub(" ", RETWEET.sub("", raw))).split())
        words = WORD.findall(body)
        # Skip posts that don't look like English: fewer than 3 words, fewer than
        # 2 common English words, or under 85% plain-ASCII words.
        if len(words) < 3 or sum(word in ENGLISH_STOP_WORDS for word in words) < 2:
            continue
        if sum(word.isascii() for word in words) < 0.85 * len(words):
            continue
        texts.append(body)
        words_by_tweet.append(words)
        # Per post: is a retweet, has a link, starts with a mention, has a hashtag.
        flags.append((is_retweet, bool(URL.search(raw)), raw.startswith("@"), "#" in raw))
        if extended:
            # Keep a copy with original capitals for the typography descriptors.
            visible = RETWEET.sub("", normalized)
            case_preserved.append(" ".join(HANDLE.sub(" ", URL.sub(" ", visible)).split()))
        if len(texts) == TWEET_LIMIT:
            break

    # Too little English text: every descriptor is missing (NaN).
    if len(texts) < MIN_TWEETS:
        return np.full(len(EXTENDED_NAMES if extended else NAMES), np.nan)

    # Template reuse: replace numbers, cut each post into 4-character pieces,
    # and record how similar it is (Jaccard) to its closest other post.
    templates = [" ".join(WORD.findall(NUMBER.sub(" number ", text))) for text in texts]
    grams = [{text[i:i + 4] for i in range(len(text) - 3)} for text in templates]
    nearest = np.zeros(len(grams))
    for index, left in enumerate(grams):
        for other in range(index + 1, len(grams)):
            right = grams[other]
            score = len(left & right) / len(left | right) if left or right else 0.0
            nearest[index] = max(nearest[index], score)
            nearest[other] = max(nearest[other], score)

    # Build the descriptors in the same order as NAMES.
    words = [word for group in words_by_tweet for word in group]
    lengths = np.array([len(text) for text in texts], dtype=float)
    base_features = np.array([
        *np.mean(flags, axis=0),  # retweet, link, mention-prefix and hashtag rates
        nearest.mean(),  # template_reuse
        1 - len(set(templates)) / len(templates),  # exact_template_rate
        len(set(words)) / len(words),  # word_diversity
        lengths.mean(),  # mean_length
        lengths.std() / lengths.mean(),  # length_cv
        sum(sum(char in "!?,.;:" for char in text) for text in texts) / lengths.sum(),  # punctuation_rate
        sum(word in PERSONAL for word in words) / len(words),  # personal_word_rate
        sum("?" in text for text in texts) / len(texts),  # question_rate
        sum(word in ENGLISH_STOP_WORDS for word in words) / len(words),  # function_word_rate
        sum(map(len, words)) / len(words),  # mean_word_length
    ])
    if extended:
        return np.concatenate((base_features, style_features(case_preserved), activity_proxies(flags)))
    return base_features


def timelines(rows):
    """Group tweet rows by account and yield (account ID, {tweet index: text}).

    Each account's rows must be next to each other, as in the TwiBot-20 CSVs.
    """
    seen = set()
    for account, group in groupby(rows, lambda row: (row["ID"] or "").strip()):
        if not account or account in seen:
            raise ValueError("Tweets must have a nonblank, contiguous account ID.")
        seen.add(account)
        timeline = {}
        for row in group:
            index = int(row["tweet_idx"])
            if index < 0 or index in timeline:
                raise ValueError("Tweets must have unique, nonnegative indices per account.")
            timeline[index] = row["text"] or ""
        yield account, timeline


def extract(archive, ids, split="train", *, extended=False):
    """Compute descriptors for every account in `ids` from {split}_tweets.csv.

    Returns one row per account, in the order of `ids`. Accounts with no tweets
    get a row of NaN.
    """
    rows = csv_rows(archive, f"{split}_tweets.csv", ("ID", "tweet_idx", "text"))
    expected = set(ids)
    values = {}
    for account, timeline in timelines(rows):
        if account not in expected:
            raise ValueError(f"{split} tweet account ID is absent from the profile table.")
        values[account] = summarize(timeline, extended=extended)
    missing = np.full(len(EXTENDED_NAMES if extended else NAMES), np.nan)
    return np.vstack([values.get(account, missing) for account in ids])
