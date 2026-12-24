import tempfile
from pathlib import Path
import unittest

from tokenizers import (
    Tokenizer,
    models,
    trainers,
    pre_tokenizers,
    decoders,
)


SPECIAL_TOKENS = [
    "[PAD]",
    "[UNK]",
    "[BOS]",
    "[EOS]",
    "[SEP]",
    "[MASK]",
]


def create_test_tokenizer():

    tokenizer = Tokenizer(
        models.BPE(unk_token="[UNK]")
    )

    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(
        add_prefix_space=False
    )

    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=1000,
        min_frequency=1,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )

    training_sentences = [
        "The Supreme Court of India interprets the Constitution.",
        "A legal judgment must include accurate citations.",
        "भारत का सर्वोच्च न्यायालय संविधान की व्याख्या करता है।",
        "कानूनी निर्णय में सही संदर्भ होना चाहिए।",
        "ભારતની સર્વોચ્ચ અદાલત બંધારણનું અર્થઘટન કરે છે.",
        "કાનૂની ચુકાદામાં સાચા સંદર્ભ હોવા જોઈએ.",
    ]

    tokenizer.train_from_iterator(
        training_sentences,
        trainer=trainer,
    )

    return tokenizer


class TestMultilingualTokenizer(unittest.TestCase):

    def setUp(self):
        self.tokenizer = create_test_tokenizer()

    def test_multilingual_encoding(self):

        sentences = [
            "Indian law",
            "भारतीय कानून",
            "ભારતીય કાયદો",
        ]

        for sentence in sentences:
            with self.subTest(sentence=sentence):
                encoded = self.tokenizer.encode(sentence)

                self.assertGreater(len(encoded.ids), 0)

    def test_multilingual_decoding(self):

        sentences = [
            "The Supreme Court of India.",
            "भारत का संविधान।",
            "ભારતનું બંધારણ.",
        ]

        for sentence in sentences:
            with self.subTest(sentence=sentence):
                encoded = self.tokenizer.encode(sentence)

                decoded = self.tokenizer.decode(
                    encoded.ids,
                    skip_special_tokens=True,
                )

                self.assertEqual(decoded, sentence)

    def test_special_tokens(self):

        token_ids = []

        for token in SPECIAL_TOKENS:
            with self.subTest(token=token):
                token_id = self.tokenizer.token_to_id(token)

                self.assertIsNotNone(token_id)
                token_ids.append(token_id)

        self.assertEqual(
            len(token_ids),
            len(set(token_ids)),
            "Special tokens must have unique IDs.",
        )

    def test_vocabulary_size(self):

        vocab_size = self.tokenizer.get_vocab_size()

        self.assertGreater(vocab_size, len(SPECIAL_TOKENS))
        self.assertLessEqual(vocab_size, 1000)

    def test_save_and_reload(self):

        sentences = [
            "The Constitution of India.",
            "भारत का संविधान।",
            "ભારતનું બંધારણ.",
        ]

        with tempfile.TemporaryDirectory() as temp_dir:

            tokenizer_path = (
                Path(temp_dir) / "tokenizer.json"
            )

            self.tokenizer.save(str(tokenizer_path))

            self.assertTrue(tokenizer_path.exists())

            loaded_tokenizer = Tokenizer.from_file(
                str(tokenizer_path)
            )

            for sentence in sentences:
                with self.subTest(sentence=sentence):

                    encoded = loaded_tokenizer.encode(
                        sentence
                    )

                    decoded = loaded_tokenizer.decode(
                        encoded.ids,
                        skip_special_tokens=True,
                    )

                    self.assertEqual(decoded, sentence)

            self.assertEqual(
                loaded_tokenizer.get_vocab_size(),
                self.tokenizer.get_vocab_size(),
            )
if __name__ == "__main__":
    unittest.main(verbosity=2)