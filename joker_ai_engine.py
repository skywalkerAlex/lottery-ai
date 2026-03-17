from joker_ai.engine.predictor import Predictor
from joker_ai.config import JokerConfig
import tensorflow as tf
import os
import warnings
import logging

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
warnings.filterwarnings("ignore")

tf.get_logger().setLevel(logging.ERROR)


if __name__ == "__main__":
    config = JokerConfig()
    predictor = Predictor(config)

    predictor.validate(test_draws=10)
    predictor.predict()
