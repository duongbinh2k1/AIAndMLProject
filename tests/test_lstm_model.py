import torch
from omegaconf import OmegaConf

from lstm_model import BiLSTMClassifier, Vocabulary


def test_vocabulary_keeps_most_frequent_words_and_pads_at_end():
    vocab = Vocabulary(size=3).fit(["a a a b b c", "a b"])
    assert vocab.index == {"a": 1, "b": 2}  # size 3 = padding + 2 words; "c" dropped
    ids = vocab.encode(["c a b a", "b"], max_len=3)
    assert ids.tolist() == [[1, 2, 1], [2, 0, 0]]


def test_classifier_output_shape():
    p = OmegaConf.create(
        {
            "vocab_size": 20,
            "emb_dim": 8,
            "hidden": 4,
            "spatial_dropout": 0.5,
            "dropout": 0.5,
            "dense": 6,
        }
    )
    model = BiLSTMClassifier(p, n_classes=5).eval()
    x = torch.tensor([[1, 2, 3, 0, 0], [4, 5, 6, 7, 8]])
    assert model(x).shape == (2, 5)
