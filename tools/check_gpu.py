"""
GPU 학습 환경 점검: TensorFlow가 GPU를 인식하고 cuDNN LSTM을 실행하는지 확인

사용법: .venv-gpu\\Scripts\\python.exe tools\\check_gpu.py
"""

import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import tensorflow as tf


def main():
    print(f"TensorFlow {tf.__version__}")
    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        sys.exit("실패: GPU를 찾지 못했습니다. setup_gpu.bat을 다시 실행해주세요.")
    
    details = tf.config.experimental.get_device_details(gpus[0])
    print(f"GPU: {details.get('device_name')}")
    
    tf.config.set_soft_device_placement(False)
    with tf.device("/GPU:0"):
        output = tf.keras.layers.LSTM(8)(tf.random.normal((2, 30, 126)))
    print(f"LSTM 실행 장치: {output.device}")
    print("성공: GPU 학습을 할 수 있습니다.")


if __name__ == "__main__":
    main()
