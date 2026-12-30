from nltk.stem import PorterStemmer
from nltk.tokenize import wordpunct_tokenize
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

FAQS = {
    "What are the library timings?": "The library is open from 9 AM to 5 PM.",
    "How many books can I issue?": "You can issue 3 books at a time.",
    "For how many days can I keep a book?": "You can keep a book for 14 days.",
    "What is the fine for late return?": "The fine is 2 rupees per day.",
    "How do I get a library card?": "Submit a form and your college ID at the library desk.",
    "What if I lose a book?": "You have to replace the book or pay its price.",
}

stemmer = PorterStemmer()

def clean(text):
    words = wordpunct_tokenize(text.lower())
    result = []
    for w in words:
        if w.isalnum() and w not in ENGLISH_STOP_WORDS:
            result.append(stemmer.stem(w))
    return " ".join(result)
