import sys
import os
import re
import urllib.request

# Resolve the base directory whether running as a script or PyInstaller bundle.
if getattr(sys, 'frozen', False):
    BASE_DIR = os.path.dirname(sys.executable)
else:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))


class _TrieNode:
    __slots__ = ('children', 'is_end')
    def __init__(self):
        self.children = {}
        self.is_end = False

class _Trie:
    def __init__(self):
        self.root = _TrieNode()

    def insert(self, word: str):
        node = self.root
        for ch in word:
            node = node.children.setdefault(ch, _TrieNode())
        node.is_end = True

    def completions(self, prefix: str, max_results: int = 5) -> list:
        """Return up to max_results words that start with prefix."""
        node = self.root
        for ch in prefix:
            if ch not in node.children:
                return []
            node = node.children[ch]
        results = []
        self._dfs(node, prefix, results, max_results)
        return results

    def _dfs(self, node, current, results, max_results):
        if len(results) >= max_results:
            return
        if node.is_end:
            results.append(current)
        for ch in node.children:
            self._dfs(node.children[ch], current + ch, results, max_results)


# Common English bigrams for next-word prediction.
# Format: { last_word: [most_likely_next, second_choice, ...] }
BIGRAMS = {
    "i":        ["am", "have", "will", "can", "was", "think", "know", "want", "need", "feel", "just", "dont", "cant", "would", "really"],
    "you":      ["are", "have", "can", "will", "know", "want", "need", "should", "get", "dont", "cant", "might", "would"],
    "it":       ["is", "was", "can", "will", "has", "should", "might", "looks", "seems", "feels", "doesnt"],
    "we":       ["are", "have", "can", "will", "should", "need", "want", "must", "were", "could", "would"],
    "they":     ["are", "have", "can", "will", "were", "should", "might", "would", "need", "dont"],
    "he":       ["is", "was", "has", "will", "can", "would", "had", "got", "said", "went"],
    "she":      ["is", "was", "has", "will", "can", "would", "had", "got", "said"],
    "im":       ["fine", "okay", "good", "tired", "hungry", "cold", "hot", "in", "not", "sorry", "feeling", "having"],
    "its":      ["fine", "okay", "good", "not", "a", "the", "time", "working"],
    "the":      ["same", "best", "first", "last", "most", "only", "new", "other", "next", "whole", "right"],
    "a":        ["lot", "good", "great", "few", "new", "bit", "little", "big", "long", "short", "quick"],
    "my":       ["name", "life", "work", "home", "family", "phone", "back", "head", "pain", "doctor", "medicine"],
    "your":     ["name", "help", "phone", "home", "family", "hand"],
    "is":       ["a", "the", "not", "very", "really", "so", "quite", "too", "good", "that", "fine"],
    "are":      ["you", "we", "they", "not", "very", "really", "so", "there", "fine"],
    "was":      ["a", "the", "not", "very", "really", "quite", "good"],
    "have":     ["a", "the", "not", "been", "had", "to", "you", "some", "done"],
    "had":      ["a", "the", "not", "been", "to", "some"],
    "do":       ["you", "we", "they", "not", "it", "that", "this", "need"],
    "did":      ["you", "we", "they", "not", "it", "that"],
    "dont":     ["know", "think", "want", "have", "need", "worry", "understand", "feel"],
    "cant":     ["do", "go", "move", "speak", "eat", "hear", "see", "breathe", "sleep"],
    "can":      ["you", "we", "they", "not", "be", "do", "help", "get", "go", "make"],
    "will":     ["be", "not", "have", "do", "get", "go", "make", "take", "come", "help"],
    "would":    ["be", "like", "not", "have", "do", "get", "go", "make", "help", "you"],
    "could":    ["be", "not", "have", "do", "get", "go", "you", "help"],
    "should":   ["be", "not", "have", "do", "get", "go", "help", "we", "you"],
    "must":     ["be", "not", "have", "do", "go"],
    "need":     ["to", "help", "you", "more", "some", "a", "water", "food", "medicine", "rest"],
    "want":     ["to", "you", "more", "some", "a", "help", "water", "food"],
    "feel":     ["like", "good", "better", "well", "sick", "tired", "fine", "pain"],
    "get":      ["the", "a", "to", "up", "out", "back", "some", "better", "me", "help"],
    "got":      ["the", "a", "to", "it", "some", "out", "up", "hurt"],
    "go":       ["to", "out", "back", "home", "there", "here", "now"],
    "going":    ["to", "out", "back", "home", "well", "there", "here"],
    "come":     ["back", "here", "on", "to", "in", "home", "soon", "please"],
    "make":     ["the", "a", "sure", "it", "me"],
    "take":     ["the", "a", "some", "care", "me", "it"],
    "see":      ["you", "the", "a", "if", "that", "me"],
    "know":     ["you", "the", "if", "that", "what", "how", "its"],
    "think":    ["about", "you", "the", "so", "that", "its", "we"],
    "look":     ["at", "like", "good", "the", "out"],
    "looks":    ["good", "fine", "okay", "like"],
    "help":     ["me", "you", "the", "with", "please"],
    "hurts":    ["a", "lot", "please", "bad"],
    "call":     ["me", "the", "doctor", "nurse", "family", "home"],
    "turn":     ["on", "off", "up", "down", "the"],
    "open":     ["the", "window", "door", "please"],
    "close":    ["the", "window", "door", "please"],
    "in":       ["the", "a", "this", "my", "your", "our", "general", "fact", "pain"],
    "to":       ["be", "go", "get", "do", "have", "make", "see", "know", "come", "take", "stay"],
    "for":      ["the", "a", "you", "me", "this", "that", "help", "now"],
    "of":       ["the", "a", "this", "my", "your", "our", "their", "all", "course", "time"],
    "on":       ["the", "a", "this", "my", "your", "it"],
    "with":     ["the", "a", "you", "me", "this", "that", "help"],
    "at":       ["the", "a", "this", "home", "work", "school", "me"],
    "from":     ["the", "a", "this", "my", "your", "home", "work"],
    "about":    ["the", "this", "that", "you", "me", "it"],
    "and":      ["the", "a", "in", "to", "you", "it", "we", "they", "he", "she", "also"],
    "not":      ["sure", "really", "the", "a", "too", "very", "quite", "yet", "working"],
    "so":       ["much", "good", "well", "happy", "nice", "sorry", "many", "far", "long"],
    "just":     ["the", "a", "got", "want", "need", "checking", "saying", "in"],
    "still":    ["have", "not", "going", "the", "waiting", "here", "there", "need"],
    "right":    ["now", "here", "the", "away", "there", "back"],
    "very":     ["good", "well", "much", "nice", "happy", "sorry", "tired", "hungry", "cold", "hot"],
    "really":   ["good", "well", "sorry", "need", "want", "happy", "tired", "hungry"],
    "too":      ["much", "many", "hot", "cold", "loud", "tired", "tight"],
    "more":     ["time", "help", "water", "food", "please", "rest", "medicine"],
    "already":  ["done", "have", "got", "been", "checked"],
    "how":      ["are", "is", "was", "do", "can", "much", "many", "long", "about"],
    "what":     ["is", "are", "was", "do", "can", "you", "happened", "about", "time"],
    "where":    ["are", "is", "was", "do", "can", "you", "we"],
    "when":     ["you", "we", "they", "he", "she", "it", "is", "can", "will"],
    "why":      ["do", "did", "are", "is", "was", "cant", "dont", "not"],
    "who":      ["is", "are", "was", "did", "has", "have", "can"],
    "good":     ["morning", "afternoon", "evening", "night", "luck", "job", "idea", "time", "day"],
    "thank":    ["you", "god"],
    "thanks":   ["for", "again", "so", "a", "everyone"],
    "please":   ["help", "let", "dont", "come", "call", "bring", "turn", "open", "close"],
    "sorry":    ["for", "about", "i", "to"],
    "yes":      ["please", "sir", "of", "i", "that"],
    "no":       ["more", "longer", "time", "way", "one", "need", "thank"],
    "ok":       ["thanks", "great", "fine", "good", "i", "sounds"],
    "okay":     ["thanks", "great", "fine", "good", "i", "sounds"],
    "hi":       ["there", "everyone", "how"],
    "hello":    ["there", "everyone", "how"],
    "love":     ["you", "the", "it", "this", "everyone"],
    "pain":     ["in", "relief", "medication", "is", "bad"],
    "water":    ["please", "bottle", "glass", "cold"],
    "food":     ["please", "now", "water"],
    "medicine": ["please", "now", "needed", "time"],
    "doctor":   ["please", "call", "needed"],
    "nurse":    ["please", "call"],
    "tired":    ["please", "now", "of", "help", "today"],
    "cold":     ["please", "water", "now", "blanket"],
    "hot":      ["please", "water", "now", "fan"],
    "hungry":   ["please", "now", "food"],
    "thirsty":  ["please", "water"],
    "back":     ["to", "home", "soon", "the", "again", "pain", "hurts"],
    "home":     ["soon", "now", "the", "from", "please"],
    "here":     ["to", "for", "is", "are", "now", "please"],
    "there":    ["is", "are", "was", "were", "might", "should"],
    "now":      ["please", "i", "the", "its", "what"],
    "time":     ["to", "for", "the", "a", "now"],
    "better":   ["now", "today", "please", "soon", "help"],
    "worse":    ["now", "today", "please", "help"],
}


class SmartPredictor:
    def __init__(self):
        self.dict_file = os.path.join(BASE_DIR, "common_words.txt")
        self.trie = _Trie()
        self._load_dictionary()
        print("[SmartPredictor] Ready.")

    def _load_dictionary(self):
        if not os.path.exists(self.dict_file):
            url = ("https://raw.githubusercontent.com/first20hours/"
                   "google-10000-english/master/google-10000-english-no-swears.txt")
            print("[Dictionary] Downloading word list...")
            urllib.request.urlretrieve(url, self.dict_file)

        with open(self.dict_file, 'r') as f:
            words = [w.strip() for w in f if len(w.strip()) > 1][:2000]

        for word in words:
            self.trie.insert(word)

        print(f"[Dictionary] Loaded top {len(words)} words into Trie.")

    def get_suggestion(self, text_context: str) -> str:
        if not text_context:
            return ""

        match = re.search(r'([a-zA-Z]+)$', text_context)
        if match:
            partial_word = match.group(1).lower()

            skip_words = {"my", "me", "is", "to", "do", "he", "we", "be",
                          "it", "in", "on", "as", "at", "or", "if", "by"}
            if partial_word in skip_words:
                return ""

            if len(partial_word) >= 2:
                completions = self.trie.completions(partial_word, max_results=5)
                candidates = [w for w in completions if w != partial_word]
                if candidates:
                    best = sorted(candidates, key=len)[0]
                    return best[len(partial_word):]
            return ""

        words = text_context.strip().split()
        if not words:
            return ""

        last_word = words[-1].lower()
        next_words = BIGRAMS.get(last_word, [])
        return (" " + next_words[0]) if next_words else ""
