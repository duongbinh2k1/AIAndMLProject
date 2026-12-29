"""Bidirectional LSTM in Keras, based on Main_DL.py (smaller, no recurrent dropout)."""

import keras
from keras import layers


def build_model(p, texts, n_classes: int) -> keras.Model:
    # The vocabulary is learned here, so `texts` must be training texts only.
    vectorizer = layers.TextVectorization(
        max_tokens=p.vocab_size, output_sequence_length=p.max_len, standardize=None
    )
    vectorizer.adapt(texts)
    model = keras.Sequential(
        [
            keras.Input(shape=(), dtype="string"),
            vectorizer,
            layers.Embedding(p.vocab_size, p.emb_dim, mask_zero=True),
            layers.SpatialDropout1D(p.spatial_dropout),
            layers.Bidirectional(layers.LSTM(p.hidden)),
            layers.Dropout(p.dropout),
            layers.Dense(p.dense, activation="relu"),
            layers.Dropout(p.dropout),
            layers.Dense(n_classes, activation="softmax"),
        ]
    )
    model.compile(
        optimizer=keras.optimizers.Adam(p.lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
