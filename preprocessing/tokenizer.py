import nltk

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)


class SentenceTokenizer:

    @staticmethod
    def split_sentences(text):

        return nltk.sent_tokenize(text)