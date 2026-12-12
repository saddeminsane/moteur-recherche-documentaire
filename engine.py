"""Moteur de recherche documentaire : prétraitement, index inversé, TF-IDF, BM25, booléen."""
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from nltk.stem.snowball import FrenchStemmer

# ---------------------------------------------------------------- 1. Prétraitement
STOPWORDS = set("""
a à au aux avec ce ces cette cet dans de des du elle elles en et est être sont sa son ses
il ils je tu nous vous on la le les l un une d s c j m n qu que qui quoi dont où ou par pour
pas plus sur sous se si ne mais donc or ni car comme aussi ainsi entre vers chez leur leurs
lors tout tous toute toutes même peut peuvent après avant selon tandis puis très ont fait
y été ceux celui celle ci là sans afin être avoir
""".split())

_stemmer = FrenchStemmer()
_TOKEN = re.compile(r"[a-zàâäçéèêëîïôöùûüœ]+")


def preprocess(text: str) -> list[str]:
    """minuscules -> tokenisation -> suppression des mots vides -> racinisation."""
    tokens = _TOKEN.findall(text.lower())
    tokens = [t for t in tokens if len(t) > 1 and t not in STOPWORDS]
    return [_stemmer.stem(t) for t in tokens]


# ---------------------------------------------------------------- 2. Moteur
class SearchEngine:
    def __init__(self, corpus_dir):
        self.docs = self._load(Path(corpus_dir))
        self._build_index()

    @staticmethod
    def _load(folder):
        docs = []
        for i, f in enumerate(sorted(folder.glob("*.txt"))):
            title, _, body = f.read_text(encoding="utf-8").partition("\n")
            docs.append({"id": i, "file": f.name, "title": title.strip(), "text": body.strip()})
        return docs

    def _build_index(self):
        """Index inversé : terme -> {doc_id: fréquence du terme}."""
        self.index = defaultdict(dict)
        self.doc_len = {}
        for d in self.docs:
            tokens = preprocess(d["title"] + " " + d["text"])
            self.doc_len[d["id"]] = len(tokens)
            for term, tf in Counter(tokens).items():
                self.index[term][d["id"]] = tf
        self.N = len(self.docs)
        self.avgdl = sum(self.doc_len.values()) / self.N
        # IDF et poids TF-IDF (tf log-normalisé) des documents
        self.idf = {t: math.log(self.N / len(p)) + 1 for t, p in self.index.items()}
        self.norm = defaultdict(float)
        for t, postings in self.index.items():
            for did, tf in postings.items():
                self.norm[did] += ((1 + math.log(tf)) * self.idf[t]) ** 2
        self.norm = {d: math.sqrt(v) for d, v in self.norm.items()}

    # ------------------------------------------------------------ modèles
    def _tfidf(self, q_terms):
        q_tf = Counter(t for t in q_terms if t in self.index)
        q_w = {t: (1 + math.log(tf)) * self.idf[t] for t, tf in q_tf.items()}
        q_norm = math.sqrt(sum(w * w for w in q_w.values()))
        scores = defaultdict(float)
        for t, wq in q_w.items():
            for did, tf in self.index[t].items():
                scores[did] += wq * (1 + math.log(tf)) * self.idf[t]
        return {d: s / (q_norm * self.norm[d]) for d, s in scores.items()}

    def _bm25(self, q_terms, k1=1.5, b=0.75):
        scores = defaultdict(float)
        for t in set(q_terms):
            if t not in self.index:
                continue
            df = len(self.index[t])
            idf = math.log((self.N - df + 0.5) / (df + 0.5) + 1)
            for did, tf in self.index[t].items():
                den = tf + k1 * (1 - b + b * self.doc_len[did] / self.avgdl)
                scores[did] += idf * tf * (k1 + 1) / den
        return dict(scores)

    def _boolean(self, q_terms, mode):
        sets = [set(self.index.get(t, {})) for t in set(q_terms)]
        if not sets:
            return {}
        res = set.intersection(*sets) if mode == "AND" else set.union(*sets)
        return {d: None for d in sorted(res)}

    def search(self, query, model="tfidf", top_k=10):
        q_terms = preprocess(query)
        if model == "tfidf":
            scores = self._tfidf(q_terms)
        elif model == "bm25":
            scores = self._bm25(q_terms)
        else:
            scores = self._boolean(q_terms, "AND" if model == "and" else "OR")
        ranked = sorted(scores.items(), key=lambda x: (-(x[1] or 0), x[0]))[:top_k]
        return [(self.docs[d], s) for d, s in ranked], q_terms


# ---------------------------------------------------------------- 3. Extrait
def _stem_of(word):
    p = preprocess(word)
    return p[0] if p else None


def make_snippet(text, q_terms, max_len=260):
    """Phrase contenant le plus de termes de la requête, mots trouvés en gras."""
    qs = set(q_terms)
    sentences = re.split(r"(?<=[.!?])\s+", text)
    hits = lambda s: sum(_stem_of(w) in qs for w in _TOKEN.findall(s.lower()))
    best = max(sentences, key=hits)
    if len(best) > max_len:
        best = best[:max_len].rsplit(" ", 1)[0] + "…"
    return re.sub(r"[A-Za-zÀ-ÿœ]+", lambda m: f"**{m.group(0)}**" if _stem_of(m.group(0)) in qs else m.group(0), best)
