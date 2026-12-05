"""Character-level BPE tokenizer: learns merges from a corpus and splits text into tokens."""

from collections import Counter
from itertools import pairwise


class BPETokenizer:
    def __init__(self, num_merges):
        self.num_merges = num_merges
        self.merges = []

    def train(self, corpus):
        # Work on unique words with their counts, so each merge step loops over
        # tens of thousands of words instead of every character in the corpus.
        word_counts = Counter(corpus.split())
        vocab = {word: list(word) for word in word_counts}

        for _ in range(self.num_merges):
            pair_counts = Counter()
            for word, tokens in vocab.items():
                for pair in pairwise(tokens):
                    pair_counts[pair] += word_counts[word]

            # No pairs left: every word is already a single token
            if not pair_counts:
                break

            best_pair = max(pair_counts, key=pair_counts.get)
            self.merges.append(best_pair)
            vocab = {word: self._merge(tokens, best_pair) for word, tokens in vocab.items()}

        base = sorted(set(corpus))
        merged = [a + b for a, b in self.merges]
        # Two different merges can produce the same string, e.g. ('t','he') and ('th','e'), so drop repeats
        tokens = list(dict.fromkeys(base + merged))

        self.token_to_id = {tok: i for i, tok in enumerate(tokens)}
        self.id_to_token = {i: tok for tok, i in self.token_to_id.items()}

    def _tokenize(self, text):
        words = text.split()

        # Each unique word is split once and reused, since the merges are applied in order per word
        vocab = {}
        for word in set(words):
            tokens = list(word)
            for pair in self.merges:
                tokens = self._merge(tokens, pair)
            vocab[word] = tokens

        tokens = [token for word in words for token in vocab[word]]
        return tokens

    def _merge(self, tokens, pair):
        new_tokens = []
        i = 0
        while i < len(tokens):
            if i < len(tokens) - 1 and (tokens[i], tokens[i + 1]) == pair:
                new_tokens.append(tokens[i] + tokens[i + 1])
                i += 2
            else:
                new_tokens.append(tokens[i])
                i += 1
        return new_tokens

    def encode(self, text):
        return [self.token_to_id[tok] for tok in self._tokenize(text)]

    def decode(self, ids):
        return "".join(self.id_to_token[i] for i in ids)
