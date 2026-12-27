"""
모델 학습 스크립트
"""

import csv
import json
import os
import sys
import argparse
import yaml
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import tensorflow as tf
from tensorflow import keras

# 프로젝트 루트를 path에 추가
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.model import create_model, compile_model
from src.preprocessing import LandmarkPreprocessor, create_sequences
from src.sequence import load_sample
from utils.visualization import visualize_training_history


class SignLanguageTrainer:
    """수화 인식 모델 학습 클래스"""
    
    def __init__(self, config):
        """
        Args:
            config: YAML 설정 딕셔너리
        """
        self.config = config
        self.preprocessor = LandmarkPreprocessor()
        self.label_encoder = LabelEncoder()
        
        # 디렉토리 생성
        os.makedirs(config['training']['checkpoint_path'], exist_ok=True)
        os.makedirs(config['training']['model_save_path'], exist_ok=True)
    
    def load_data(self, data_path):
        """
        데이터 로드
        
        Args:
            data_path: 데이터 디렉토리 경로
        
        Returns:
            X, y: 데이터와 라벨
        """
        print(f"\n데이터 로드 중: {data_path}")
        
        # AI Hub 좌표는 전체 길이로 저장되어 있어 앞 30프레임에 동작이 없다.
        # 무작위로 나누면 같은 동작의 다른 각도가 학습과 검증에 함께 들어간다.
        for folder, _, files in os.walk(data_path):
            if any(name.startswith('NIA_SL_') for name in files):
                sys.exit(f"오류: {folder}에 AI Hub 샘플이 있습니다. --manifest로 목록 파일을 지정해 학습하세요.")
        
        X_data = []
        y_labels = []
        
        # 각 라벨 폴더에서 데이터 로드
        for label in os.listdir(data_path):
            label_path = os.path.join(data_path, label)
            if not os.path.isdir(label_path):
                continue
            
            print(f"  라벨: {label}")
            sample_count = 0
            
            for filename in os.listdir(label_path):
                if not filename.endswith('.npy'):
                    continue
                
                filepath = os.path.join(label_path, filename)
                data = np.load(filepath)
                
                X_data.append(data)
                y_labels.append(label)
                sample_count += 1
            
            print(f"    샘플 수: {sample_count}")
        
        print(f"\n총 샘플 수: {len(X_data)}")
        print(f"총 클래스 수: {len(set(y_labels))}")
        
        return X_data, y_labels
    
    def preprocess_data(self, X_data, y_labels):
        """
        데이터 전처리
        
        Args:
            X_data: 원본 데이터 리스트
            y_labels: 라벨 리스트
        
        Returns:
            X_train, X_val, y_train, y_val: 전처리된 데이터
        """
        print("\n데이터 전처리 중...")
        
        # 시퀀스 길이 맞추기
        sequence_length = self.config['data']['sequence_length']
        processed_X = []
        
        for sample in X_data:
            if len(sample) < sequence_length:
                # 패딩
                padding = np.zeros((sequence_length - len(sample), sample.shape[1]))
                sample = np.vstack([sample, padding])
            elif len(sample) > sequence_length:
                # 자르기
                sample = sample[:sequence_length]
            
            # 정규화
            normalized_sample = []
            for frame in sample:
                normalized_frame = self.preprocessor.normalize_landmarks(frame)
                normalized_sample.append(normalized_frame)
            
            processed_X.append(np.array(normalized_sample))
        
        X = np.array(processed_X)
        
        # 라벨 인코딩
        y_encoded = self.label_encoder.fit_transform(y_labels)
        y = keras.utils.to_categorical(y_encoded)
        
        # Train/Validation 분할
        train_split = self.config['data']['train_split']
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, train_size=train_split, random_state=42, stratify=y_encoded
        )
        
        print(f"  학습 데이터: {X_train.shape}")
        print(f"  검증 데이터: {X_val.shape}")
        
        return X_train, X_val, y_train, y_val
    
    def train(self, X_train, X_val, y_train, y_val, class_weight=None):
        """
        모델 학습
        
        Args:
            X_train, X_val: 학습/검증 데이터
            y_train, y_val: 학습/검증 라벨
            class_weight: 클래스 번호별 가중치
            X_val이 None이면 검증 없이 학습 손실로 종료 시점을 정한다
        
        Returns:
            model: 학습된 모델
            history: 학습 히스토리
        """
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            print(f"\n학습 장치: GPU {len(gpus)}개")
        else:
            print("\n학습 장치: CPU (GPU를 찾지 못했습니다)")
        
        print("\n모델 생성 중...")
        
        # 모델 설정 업데이트
        model_config = self.config['model'].copy()
        model_config['num_classes'] = y_train.shape[1]
        
        # 모델 생성 및 컴파일
        model = create_model(model_config, input_shape=X_train.shape[1:])
        model = compile_model(model, self.config['training'])
        
        model.summary()
        
        # 콜백 설정
        callbacks = self._create_callbacks(has_validation=X_val is not None)
        
        # 학습
        print("\n학습 시작...")
        history = model.fit(
            X_train, y_train,
            validation_data=None if X_val is None else (X_val, y_val),
            class_weight=class_weight,
            batch_size=self.config['training']['batch_size'],
            epochs=self.config['training']['epochs'],
            callbacks=callbacks,
            verbose=1
        )
        
        return model, history
    
    def _create_callbacks(self, has_validation=True):
        """학습 콜백 생성"""
        callbacks = []
        
        # Model Checkpoint
        checkpoint_path = os.path.join(
            self.config['training']['checkpoint_path'],
            'model_epoch_{epoch:02d}_val_acc_{val_accuracy:.4f}.h5'
        )
        checkpoint_callback = keras.callbacks.ModelCheckpoint(
            checkpoint_path,
            monitor='val_accuracy',
            save_best_only=True,
            save_weights_only=False,
            verbose=1
        )
        if has_validation:
            callbacks.append(checkpoint_callback)
        monitor = 'val_loss' if has_validation else 'loss'
        
        # Early Stopping
        early_stopping = keras.callbacks.EarlyStopping(
            monitor=monitor,
            patience=self.config['training']['early_stopping_patience'],
            restore_best_weights=True,
            verbose=1
        )
        callbacks.append(early_stopping)
        
        # ReduceLROnPlateau
        reduce_lr = keras.callbacks.ReduceLROnPlateau(
            monitor=monitor,
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1
        )
        callbacks.append(reduce_lr)
        
        # TensorBoard
        log_dir = os.path.join(self.config['training']['checkpoint_path'], 'logs')
        tensorboard = keras.callbacks.TensorBoard(log_dir=log_dir)
        callbacks.append(tensorboard)
        
        return callbacks
    
    def save_model(self, model):
        """
        모델 및 관련 파일 저장
        
        Args:
            model: 학습된 모델
        """
        save_path = self.config['training']['model_save_path']
        
        # 모델 저장
        model_path = os.path.join(save_path, 'sign_language_model.h5')
        model.save(model_path)
        print(f"\n모델 저장: {model_path}")
        
        # 라벨 인코더 저장
        label_encoder_path = os.path.join(save_path, 'label_encoder.pkl')
        with open(label_encoder_path, 'wb') as f:
            pickle.dump(self.label_encoder, f)
        print(f"라벨 인코더 저장: {label_encoder_path}")
        
        # 전처리기 저장
        preprocessor_path = os.path.join(save_path, 'preprocessor.pkl')
        self.preprocessor.save(preprocessor_path)
        
        # 클래스 정보 저장
        class_info_path = os.path.join(save_path, 'classes.txt')
        with open(class_info_path, 'w', encoding='utf-8') as f:
            for i, label in enumerate(self.label_encoder.classes_):
                f.write(f"{i}: {label}\n")
        print(f"클래스 정보 저장: {class_info_path}")
    
    def train_from_manifest(self, manifest_path, output_dir, normalization='sequence', seed=42):
        """
        목록 파일의 'train' 샘플로 학습하고 'check' 샘플로 오류를 찾는다.
        
        'check'은 같은 수어자의 같은 동작일 수 있다. 결과를 인식 정확도로 보고하지 않는다.
        
        Args:
            manifest_path: tools/make_sample_manifest.py가 만든 .csv
            output_dir: 모델과 결과를 저장할 폴더
        """
        with open(manifest_path, encoding='utf-8-sig', newline='') as f:
            rows = list(csv.DictReader(f))
        length = self.config['data']['sequence_length']
        X = np.stack([load_sample(r['path'], r['segment'], length, normalization) for r in rows])
        labels = np.array([r['label'] for r in rows])
        is_train = np.array([r['use'] == 'train' for r in rows])
        
        y = self.label_encoder.fit(labels[is_train]).transform(labels)
        classes = self.label_encoder.classes_
        print(f"\n학습 {is_train.sum()}개, 확인 {(~is_train).sum()}개, 클래스 {len(classes)}개, 입력 {X.shape[1:]}")
        
        # "동작 없음"이 단어보다 많아 클래스마다 같은 비중을 준다
        counts = np.bincount(y[is_train])
        weights = {i: is_train.sum() / (len(classes) * n) for i, n in enumerate(counts)}
        
        keras.utils.set_random_seed(seed)
        model, history = self.train(
            X[is_train], None, keras.utils.to_categorical(y[is_train], len(classes)), None, weights)
        
        probabilities = model.predict(X, verbose=0)
        predicted = probabilities.argmax(axis=1)
        results = {}
        print("\n=== 샘플 검증 결과 (인식 정확도가 아님) ===")
        for name, mask in (('train', is_train), ('check', ~is_train)):
            results[name] = {'correct': int((predicted == y)[mask].sum()), 'total': int(mask.sum())}
            print(f"{name}: {results[name]['correct']}/{results[name]['total']}")
        for i in np.flatnonzero(predicted != y):
            print(f"  틀림 [{rows[i]['use']}] {os.path.basename(rows[i]['path'])} {rows[i]['segment']}: "
                  f"{labels[i]} → {classes[predicted[i]]} ({probabilities[i].max():.2f})")
        
        os.makedirs(output_dir, exist_ok=True)
        self.config['training']['model_save_path'] = output_dir
        self.save_model(model)
        np.savez_compressed(os.path.join(output_dir, 'predictions.npz'), probabilities=probabilities)
        metadata = {
            'purpose': '샘플 검증용. 수어자 1명의 샘플로 과정만 확인한 모델이며 인식 성능을 뜻하지 않는다',
            'manifest': manifest_path, 'normalization': normalization, 'sequence_length': length,
            'feature_dim': int(X.shape[2]), 'seed': seed, 'epochs_run': len(history.history['loss']),
            'classes': list(classes), 'model': self.config['model'], 'training': self.config['training'],
            'results': results,
        }
        with open(os.path.join(output_dir, 'metadata.json'), 'w', encoding='utf-8') as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)
        return model, history, results
    
    def evaluate(self, model, X_val, y_val):
        """
        모델 평가
        
        Args:
            model: 학습된 모델
            X_val: 검증 데이터
            y_val: 검증 라벨
        """
        print("\n모델 평가 중...")
        loss, accuracy = model.evaluate(X_val, y_val, verbose=0)
        
        print(f"  검증 손실: {loss:.4f}")
        print(f"  검증 정확도: {accuracy:.4f}")
        
        # 혼동 행렬 계산
        y_pred = model.predict(X_val)
        y_pred_classes = np.argmax(y_pred, axis=1)
        y_true_classes = np.argmax(y_val, axis=1)
        
        from sklearn.metrics import classification_report, confusion_matrix
        
        print("\n분류 리포트:")
        print(classification_report(
            y_true_classes, y_pred_classes,
            target_names=self.label_encoder.classes_
        ))
        
        print("\n혼동 행렬:")
        cm = confusion_matrix(y_true_classes, y_pred_classes)
        print(cm)


def main():
    parser = argparse.ArgumentParser(description='수화 인식 모델 학습')
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='설정 파일 경로')
    parser.add_argument('--data', type=str, default='data/raw',
                       help='데이터 디렉토리 경로')
    
    args = parser.parse_args()
    
    # 설정 로드
    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # 학습 파이프라인
    trainer = SignLanguageTrainer(config)
    
    # 1. 데이터 로드
    X_data, y_labels = trainer.load_data(args.data)
    
    # 2. 전처리
    X_train, X_val, y_train, y_val = trainer.preprocess_data(X_data, y_labels)
    
    # 3. 학습
    model, history = trainer.train(X_train, X_val, y_train, y_val)
    
    # 4. 평가
    trainer.evaluate(model, X_val, y_val)
    
    # 5. 저장
    trainer.save_model(model)
    
    # 6. 학습 히스토리 시각화
    history_plot_path = os.path.join(
        config['training']['model_save_path'],
        'training_history.png'
    )
    visualize_training_history(history, save_path=history_plot_path)
    
    print("\n학습 완료!")


if __name__ == "__main__":
    main()
