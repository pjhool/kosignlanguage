"""
모델 학습 스크립트
"""

import hashlib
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
from src.artifacts import (MODEL_FILE, SEGMENT_PREPROCESSING, WEBCAM_PREPROCESSING,
                           create_run_dir, runtime_settings, write_metadata)
from src.dataset import augmented_features, dataset_version, load_features, read_manifest
from utils.visualization import visualize_training_history


SEED = 42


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
        digest = hashlib.sha256()
        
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
                
                digest.update(f'{label}/{filename}'.encode('utf-8') + data.tobytes())
                X_data.append(data)
                y_labels.append(label)
                sample_count += 1
            
            print(f"    샘플 수: {sample_count}")
        
        print(f"\n총 샘플 수: {len(X_data)}")
        print(f"총 클래스 수: {len(set(y_labels))}")
        self.data_info = {'dataset': data_path, 'dataset_version': digest.hexdigest()[:12]}
        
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
        
        # 설정과 다른 방식으로 모은 데이터로 학습하면 추론과 맞지 않는 모델이 된다
        expected = runtime_settings(self.config, WEBCAM_PREPROCESSING)['raw_feature_dim']
        wrong = {sample.shape[1] for sample in X_data} - {expected}
        if wrong:
            sys.exit(f"오류: 현재 설정의 좌표는 {expected}차원인데 {sorted(wrong)}차원 샘플이 있습니다. "
                     "mediapipe 설정을 확인하세요.")
        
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
            X, y, train_size=train_split, random_state=SEED, stratify=y_encoded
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
    
    def save_model(self, model, preprocessing=WEBCAM_PREPROCESSING, **details):
        """
        모델 및 관련 파일을 <model_save_path>/<학습 시각>/에 저장한다. 이전 모델은 그대로 남는다.
        
        Args:
            model: 학습된 모델
            preprocessing: 전처리 버전. 추론할 때 비교한다
            details: metadata.json에 함께 기록할 항목 (데이터 버전, 시드, 결과 등)
        
        Returns:
            저장한 폴더
        """
        save_path = create_run_dir(self.config['training']['model_save_path'])
        
        model.save(os.path.join(save_path, MODEL_FILE))
        with open(os.path.join(save_path, 'label_encoder.pkl'), 'wb') as f:
            pickle.dump(self.label_encoder, f)
        self.preprocessor.save(os.path.join(save_path, 'preprocessor.pkl'))
        with open(os.path.join(save_path, 'classes.txt'), 'w', encoding='utf-8') as f:
            for i, label in enumerate(self.label_encoder.classes_):
                f.write(f"{i}: {label}\n")
        write_metadata(save_path, self.config, preprocessing,
                       input_dim=int(model.input_shape[-1]), seed=SEED,
                       classes=self.label_encoder.classes_.tolist(), **details)
        print(f"\n모델 저장: {save_path}")
        return save_path
    
    def run_folder(self, data_path):
        """웹캠으로 녹화한 폴더로 학습, 평가, 저장까지 한다."""
        X_data, y_labels = self.load_data(data_path)
        if len(X_data) == 0:
            sys.exit("오류: 데이터가 없습니다. 먼저 데이터를 수집해주세요.")
        X_train, X_val, y_train, y_val = self.preprocess_data(X_data, y_labels)
        keras.utils.set_random_seed(SEED)
        model, history = self.train(X_train, X_val, y_train, y_val)
        accuracy = self.evaluate(model, X_val, y_val)
        folder = self.save_model(model, **self.data_info, results={
            'random_split_val_accuracy': accuracy, 'epochs_run': len(history.history['loss'])})
        visualize_training_history(history, save_path=os.path.join(folder, 'training_history.png'))
        return folder
    
    def run_manifest(self, manifest_path, normalization='sequence', augment=None, boundaries='detected'):
        """
        목록 파일의 'train' 샘플로 학습하고 'check' 샘플로 오류를 찾는다.
        
        'check'은 같은 수어자의 같은 동작일 수 있다. 결과를 인식 정확도로 보고하지 않는다.
        
        Args:
            manifest_path: tools/make_sample_manifest.py가 만든 .csv
            augment: 증강 사용 여부. None이면 설정 파일을 따른다
            boundaries: 'detected'는 실시간 추론과 같은 방법으로 찾은 구간, 'label'은 형태소 구간
        
        Returns:
            (저장한 폴더, 결과)
        """
        augmentation = self.config['training']['augmentation']
        if augment is not None:
            augmentation['enabled'] = augment
        if augmentation['enabled'] and normalization != 'sequence':
            raise ValueError("증강은 sequence 정규화에서만 쓸 수 있습니다")
        if boundaries not in ('detected', 'label'):
            raise ValueError(f"지원하지 않는 구간: {boundaries}")
        segmentation = self.config['inference']['segmentation'] if boundaries == 'detected' else None
        
        rows = read_manifest(manifest_path)
        length = self.config['data']['sequence_length']
        X = load_features(rows, length, normalization, segmentation)
        labels = np.array([r['label'] for r in rows])
        is_train = np.array([r['use'] == 'train' for r in rows])
        y = self.label_encoder.fit(labels[is_train]).transform(labels)
        classes = self.label_encoder.classes_
        
        X_train, y_train = X[is_train], y[is_train]
        if augmentation['enabled']:
            train_rows = [r for r in rows if r['use'] == 'train']
            extra, source = augmented_features(train_rows, augmentation, length, SEED, segmentation)
            X_train = np.concatenate([X_train, extra])
            y_train = np.concatenate([y_train, y_train[source]])
        print(f"\n학습 {is_train.sum()}개(증강 포함 {len(X_train)}개), 확인 {(~is_train).sum()}개, "
              f"클래스 {len(classes)}개, 입력 {X.shape[1:]}")
        
        # "동작 없음"이 단어보다 많아 클래스마다 같은 비중을 준다
        counts = np.bincount(y_train)
        weights = {i: len(y_train) / (len(classes) * n) for i, n in enumerate(counts)}
        
        keras.utils.set_random_seed(SEED)
        model, history = self.train(
            X_train, None, keras.utils.to_categorical(y_train, len(classes)), None, weights)
        
        probabilities = model.predict(X, verbose=0)
        predicted = probabilities.argmax(axis=1)
        results = {'epochs_run': len(history.history['loss'])}
        print("\n=== 샘플 검증 결과 (인식 정확도가 아님) ===")
        for name, mask in (('train', is_train), ('check', ~is_train)):
            results[name] = {'correct': int((predicted == y)[mask].sum()), 'total': int(mask.sum())}
            print(f"{name}: {results[name]['correct']}/{results[name]['total']}")
        for i in np.flatnonzero(predicted != y):
            print(f"  틀림 [{rows[i]['use']}] {os.path.basename(rows[i]['path'])} {rows[i]['segment']}: "
                  f"{labels[i]} → {classes[predicted[i]]} ({probabilities[i].max():.2f})")
        
        folder = self.save_model(
            model, SEGMENT_PREPROCESSING[normalization], normalization=normalization,
            boundaries=boundaries, segmentation=segmentation,
            purpose='샘플 검증용. 과정만 확인한 모델이며 인식 성능을 뜻하지 않는다',
            dataset=manifest_path, dataset_version=dataset_version(rows), results=results)
        np.savez_compressed(os.path.join(folder, 'predictions.npz'), probabilities=probabilities)
        return folder, results
    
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
        return float(accuracy)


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
    
    SignLanguageTrainer(config).run_folder(args.data)
    print("\n학습 완료!")


if __name__ == "__main__":
    main()
