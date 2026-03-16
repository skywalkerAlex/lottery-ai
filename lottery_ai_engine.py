from lottery_ai.engine.predictor import Predictor
from lottery_ai.config import LotteryConfig
import tensorflow as tf
import os
import warnings
import logging

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
warnings.filterwarnings("ignore")

tf.get_logger().setLevel(logging.ERROR)


if __name__ == "__main__":
    config = LotteryConfig(total_balls=7)
    predictor = Predictor(config)

    predictor.validate(test_draws=10)
    predictor.predict()
