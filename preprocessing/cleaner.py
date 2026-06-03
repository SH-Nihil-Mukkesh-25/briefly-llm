import re


class TextCleaner:

    @staticmethod
    def clean_text(text: str):

        if not text:
            return ""

        text = re.sub(
            r"http\S+|www\S+",
            "",
            text
        )

        text = re.sub(
            r"\s+",
            " ",
            text
        )

        return text.strip()