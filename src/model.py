"""
ML 모델 정의
LSTM, GRU, Transformer 기반 수화 인식 모델
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
import numpy as np


# 모델은 Functional API로 만든다. subclassed Model은 .h5로 저장할 수 없고,
# .h5는 학습 환경(TensorFlow 2.10)과 추론 환경(2.15)이 모두 읽을 수 있는 형식이다.


def _classifier_head(x, config):
    """공통 분류 레이어"""
    x = layers.Dense(config['hidden_dim'], activation='relu')(x)
    x = layers.Dropout(config['dropout'])(x)
    return layers.Dense(config['num_classes'], activation='softmax')(x)


def _build_rnn_model(rnn_layer, config, input_shape):
    """LSTM/GRU 기반 수화 인식 모델"""
    num_layers = config['num_layers']
    
    inputs = keras.Input(shape=input_shape)
    x = inputs
    for i in range(num_layers):
        x = rnn_layer(
            config['hidden_dim'],
            return_sequences=(i < num_layers - 1),  # 마지막 레이어만 False
            dropout=config['dropout'],
            recurrent_dropout=config.get('recurrent_dropout', 0.0)  # 0이어야 cuDNN 사용
        )(x)
    
    return Model(inputs, _classifier_head(x, config))


def _build_transformer_model(config, input_shape):
    """Transformer 기반 수화 인식 모델"""
    hidden_dim = config['hidden_dim']
    
    inputs = keras.Input(shape=input_shape)
    x = layers.Dense(hidden_dim)(inputs)
    x = PositionalEncoding(hidden_dim)(x)
    for _ in range(config['num_layers']):
        x = TransformerEncoderLayer(
            hidden_dim, config.get('num_heads', 4), config['dropout']
        )(x)
    x = layers.GlobalAveragePooling1D()(x)
    
    return Model(inputs, _classifier_head(x, config))


@keras.utils.register_keras_serializable(package='kosign')
class PositionalEncoding(layers.Layer):
    """Positional Encoding for Transformer"""
    
    def __init__(self, d_model, max_len=5000, **kwargs):
        super(PositionalEncoding, self).__init__(**kwargs)
        self.d_model = d_model
        self.max_len = max_len
        
        # Positional encoding 생성
        position = np.arange(max_len)[:, np.newaxis]
        div_term = np.exp(np.arange(0, d_model, 2) * -(np.log(10000.0) / d_model))
        
        pe = np.zeros((max_len, d_model))
        pe[:, 0::2] = np.sin(position * div_term)
        pe[:, 1::2] = np.cos(position * div_term)
        
        self.pe = tf.constant(pe, dtype=tf.float32)
    
    def call(self, x):
        seq_len = tf.shape(x)[1]
        return x + self.pe[:seq_len, :]
    
    def get_config(self):
        config = super().get_config()
        config.update({'d_model': self.d_model, 'max_len': self.max_len})
        return config


@keras.utils.register_keras_serializable(package='kosign')
class TransformerEncoderLayer(layers.Layer):
    """Transformer Encoder Layer"""
    
    def __init__(self, d_model, num_heads, dropout, **kwargs):
        super(TransformerEncoderLayer, self).__init__(**kwargs)
        self.d_model = d_model
        self.num_heads = num_heads
        self.dropout_rate = dropout
        
        self.attention = layers.MultiHeadAttention(num_heads=num_heads, 
                                                   key_dim=d_model)
        self.ffn = keras.Sequential([
            layers.Dense(d_model * 4, activation='relu'),
            layers.Dense(d_model)
        ])
        
        self.layernorm1 = layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = layers.LayerNormalization(epsilon=1e-6)
        
        self.dropout1 = layers.Dropout(dropout)
        self.dropout2 = layers.Dropout(dropout)
    
    def call(self, x, training=False):
        # Multi-head attention
        attn_output = self.attention(x, x, training=training)
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(x + attn_output)
        
        # Feed forward
        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output, training=training)
        out2 = self.layernorm2(out1 + ffn_output)
        
        return out2
    
    def get_config(self):
        config = super().get_config()
        config.update({
            'd_model': self.d_model,
            'num_heads': self.num_heads,
            'dropout': self.dropout_rate
        })
        return config


def create_model(config, input_shape):
    """
    설정에 따라 모델 생성
    
    Args:
        config: 모델 설정 딕셔너리
        input_shape: (sequence_length, 특징 차원)
    
    Returns:
        model: Keras 모델
    """
    model_type = config['type'].lower()
    
    if model_type == 'lstm':
        model = _build_rnn_model(layers.LSTM, config, input_shape)
    elif model_type == 'gru':
        model = _build_rnn_model(layers.GRU, config, input_shape)
    elif model_type == 'transformer':
        model = _build_transformer_model(config, input_shape)
    else:
        raise ValueError(f"지원하지 않는 모델 타입: {model_type}")
    
    return model


def compile_model(model, config):
    """
    모델 컴파일
    
    Args:
        model: Keras 모델
        config: 학습 설정 딕셔너리
    
    Returns:
        compiled_model: 컴파일된 모델
    """
    optimizer_name = config['optimizer'].lower()
    
    if optimizer_name == 'adam':
        optimizer = keras.optimizers.Adam(learning_rate=config['learning_rate'])
    elif optimizer_name == 'sgd':
        optimizer = keras.optimizers.SGD(learning_rate=config['learning_rate'])
    elif optimizer_name == 'rmsprop':
        optimizer = keras.optimizers.RMSprop(learning_rate=config['learning_rate'])
    else:
        raise ValueError(f"지원하지 않는 옵티마이저: {optimizer_name}")
    
    model.compile(
        optimizer=optimizer,
        loss=config['loss'],
        metrics=['accuracy']
    )
    
    return model


# 테스트 코드
if __name__ == "__main__":
    # 테스트 설정
    config = {
        'type': 'LSTM',
        'input_dim': 63,
        'hidden_dim': 128,
        'num_layers': 2,
        'dropout': 0.3,
        'num_classes': 10
    }
    
    training_config = {
        'optimizer': 'adam',
        'learning_rate': 0.001,
        'loss': 'categorical_crossentropy'
    }
    
    # 모델 생성 및 컴파일
    model = create_model(config, input_shape=(30, 63))
    model = compile_model(model, training_config)
    
    # 샘플 데이터로 테스트
    sample_input = np.random.rand(32, 30, 63)  # (batch, seq_len, features)
    output = model(sample_input, training=False)
    
    print("모델 출력 shape:", output.shape)
    print("모델 요약:")
    model.summary()
