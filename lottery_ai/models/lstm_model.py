import os
import logging
import numpy as np

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, LSTM, Dense, Dropout, BatchNormalization, Bidirectional, Layer
)
from tensorflow.keras.callbacks import EarlyStopping

tf.get_logger().setLevel(logging.ERROR)

from .base import BaseModel
from ..utils.logger import LottoLogger


class AttentionLayer(Layer):
    def build(self, input_shape):
        self.W = self.add_weight(
            shape=(input_shape[-1], 1),
            initializer='glorot_uniform',
            name='att_w'
        )
        self.b = self.add_weight(
            shape=(input_shape[1], 1),
            initializer='zeros',
            name='att_b'
        )

    def call(self, x):
        e = tf.nn.tanh(tf.matmul(x, self.W) + self.b)
        a = tf.nn.softmax(e, axis=1)
        return tf.reduce_sum(x * a, axis=1)

    def get_config(self):
        return super().get_config()


class LstmModel(BaseModel):
    @property
    def name(self):
        return "lstm"

    def compute_probabilities(self, binary_data, raw_data, meta_data, features):
        LottoLogger.silent("info", "🧠 LSTM+Attention: Bidirectional on enriched features...")

        enriched = features['enriched_data']
        n_features = enriched.shape[1]
        hs = self.config.history_size

        X, y = [], []
        for i in range(hs, len(enriched)):
            X.append(enriched[i - hs:i])
            y.append(binary_data[i])

        X, y = np.array(X), np.array(y)

        inp = Input(shape=(hs, n_features))
        x = Bidirectional(LSTM(128, return_sequences=True))(inp)
        x = Dropout(0.2)(x)
        x = Bidirectional(LSTM(64, return_sequences=True))(x)
        x = BatchNormalization()(x)
        x = Dropout(0.2)(x)
        x = AttentionLayer()(x)
        x = Dense(128, activation='relu')(x)
        x = Dropout(0.3)(x)
        out = Dense(self.config.max_number, activation='sigmoid')(x)

        model = Model(inputs=inp, outputs=out)
        model.compile(optimizer='adam', loss='binary_crossentropy')

        early_stop = EarlyStopping(monitor='loss', patience=5, restore_best_weights=True)
        model.fit(
            X, y,
            epochs=self.config.lstm_epochs,
            batch_size=self.config.lstm_batch_size,
            verbose=0,
            callbacks=[early_stop]
        )

        last_seq = enriched[-hs:].reshape(1, hs, n_features)
        probs = model.predict(last_seq, verbose=0)[0]
        return probs
