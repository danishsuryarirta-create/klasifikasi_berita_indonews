import re
from functools import lru_cache
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.Stemmer.Stemmer import Stemmer
from Sastrawi.Dictionary.ArrayDictionary import ArrayDictionary
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

# kamus diubah ke set agar pencarian kata cepat
_kamus = ArrayDictionary(StemmerFactory().get_words())
_kamus.words = set(_kamus.words)
_stemmer = Stemmer(_kamus)
_stopwords = set(StopWordRemoverFactory().get_stop_words())

@lru_cache(maxsize=None)
def _stem(kata):
    return _stemmer.stem(kata)

def preprocess(teks):
    teks = str(teks).strip()
    # buang pembuka seperti "Liputan6.com, Jakarta -"
    teks = re.sub(r"^(?:(?:Liputan6\.com|Fokus|Patroli Indosiar)[^-–—\n]{0,30}[-–—]|Jakarta\s*[-–—])", " ", teks)
    teks = re.sub(r"^Liputan6\.com,\s*\w+", " ", teks)
    teks = teks.lower()
    teks = re.sub(r"https?://\S+|www\.\S+|liputan6\.com", " ", teks)
    teks = re.sub(r"[^a-z\s]", " ", teks)
    kata = [k for k in teks.split() if len(k) > 1 and k not in _stopwords]
    return " ".join(_stem(k) for k in kata)
