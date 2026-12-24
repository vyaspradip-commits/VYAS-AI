
import unittest

from tokenizers import (
    Tokenizer,
    models,
    trainers,
    pre_tokenizers,
    decoders,
)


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
        special_tokens=[
            "[PAD]",
            "[UNK]",
            "[BOS]",
            "[EOS]",
            "[SEP]",
            "[MASK]",
        ],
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

        special_tokens = [
            "[PAD]",
            "[UNK]",
            "[BOS]",
            "[EOS]",
            "[SEP]",
            "[MASK]",
        ]

        for token in special_tokens:
            with self.subTest(token=token):
                token_id = self.tokenizer.token_to_id(token)
                self.assertIsNotNone(token_id)


if __name__ == "__main__":
    unittest.main(verbosity=2)