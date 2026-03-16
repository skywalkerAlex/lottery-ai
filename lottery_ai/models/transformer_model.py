import os
import logging
import numpy as np

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Dense, Dropout, LayerNormalization,
    MultiHeadAttention, GlobalAveragePooling1D
)
from tensorflow.keras.callbacks import EarlyStopping

tf.get_logger().setLevel(logging.ERROR)

from .base import BaseModel
from ..utils.logger import LottoLogger


class TransformerBlock(tf.keras.layers.Layer):
    def __init__(self, d_model, num_heads, ff_dim, dropout_rate=0.1, **kwargs):
        super().__init__(**kwargs)
        self.d_model = d_model
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.dropout_rate = dropout_rate
        self.att = MultiHeadAttention(num_heads=num_heads, key_dim=d_model // num_heads)
        self.ffn = tf.keras.Sequential([
            Dense(ff_dim, activation='relu'),
            Dense(d_model)
        ])
        self.norm1 = LayerNormalization(epsilon=1e-6)
        self.norm2 = LayerNormalization(epsilon=1e-6)
        self.drop1 = Dropout(dropout_rate)
        self.drop2 = Dropout(dropout_rate)

    def call(self, x, training=False):
        attn = self.att(x, x, training=training)
        attn = self.drop1(attn, training=training)
        x = self.norm1(x + attn)
        ffn = self.ffn(x, training=training)
        ffn = self.drop2(ffn, training=training)
        return self.norm2(x + ffn)

    def get_config(self):
        config = super().get_config()
        config.update({
            'd_model': self.d_model,
            'num_heads': self.num_heads,
            'ff_dim': self.ff_dim,
            'dropout_rate': self.dropout_rate,
        })
        return config


class TransformerModel(BaseModel):
    @property
    def name(self):
        return "transformer"

    def compute_probabilities(self, binary_data, raw_data, meta_data, features):
        LottoLogger.silent("info", "⚡ Transformer: Self-attention sequence modeling...")

        enriched = features['enriched_data']
        n_features = enriched.shape[1]
        hs = self.config.history_size

        X, y = [], []
        for i in range(hs, len(enriched)):
            X.append(enriched[i - hs:i])
            y.append(binary_data[i])

        X, y = np.array(X), np.array(y)

        d_model = 64
        inp = Input(shape=(hs, n_features))
        x = Dense(d_model)(inp)
        x = TransformerBlock(d_model=d_model, num_heads=self.config.transformer_heads, ff_dim=128)(x)
        x = TransformerBlock(d_model=d_model, num_heads=self.config.transformer_heads, ff_dim=128)(x)
        x = GlobalAveragePooling1D()(x)
        x = Dense(128, activation='relu')(x)
        x = Dropout(0.3)(x)
        out = Dense(self.config.max_number, activation='sigmoid')(x)

        model = Model(inputs=inp, outputs=out)
        model.compile(optimizer='adam', loss='binary_crossentropy')

        early_stop = EarlyStopping(monitor='loss', patience=5, restore_best_weights=True)
        model.fit(
            X, y,
            epochs=self.config.transformer_epochs,
            batch_size=self.config.lstm_batch_size,
            verbose=0,
            callbacks=[early_stop]
        )

        last_seq = enriched[-hs:].reshape(1, hs, n_features)
        probs = model.predict(last_seq, verbose=0)[0]
        return probs
