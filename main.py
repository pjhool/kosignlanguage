"""
MediaPipe 수화 인식 시스템 메인 실행 파일
"""

import os
import sys
import argparse
import yaml

# 프로젝트 루트를 path에 추가
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# 모드별 모듈은 각 함수에서 import한다. 학습 환경(.venv-gpu)에는 MediaPipe와 TTS가 없다.


def print_banner():
    """배너 출력"""
    banner = """
    ╔═══════════════════════════════════════════════════╗
    ║   MediaPipe 수화 인식 시스템                      ║
    ║   Sign Language Recognition System                 ║
    ╚═══════════════════════════════════════════════════╝
    """
    print(banner)


def collect_data_mode(config, args):
    """데이터 수집 모드"""
    print("\n[모드] 데이터 수집")
    
    if not args.label:
        print("오류: 라벨을 지정해주세요. (--label)")
        return
    
    from src.data_collection import DataCollector
    collector = DataCollector(config, args.label, args.output_dir)
    collector.collect(args.num_samples, args.frames_per_sample)


def train_mode(config, args):
    """학습 모드"""
    print("\n[모드] 모델 학습")
    
    from src.train import SignLanguageTrainer
    trainer = SignLanguageTrainer(config)
    
    if args.manifest:
        for name in ('epochs', 'batch_size'):
            if getattr(args, name):
                config['training'][name] = getattr(args, name)
        trainer.run_manifest(args.manifest, args.normalization, args.augment, args.boundaries)
    else:
        trainer.run_folder(args.data_dir)
    
    print("\n학습 완료!")


def inference_mode(config, args):
    """추론 모드"""
    print("\n[모드] 실시간 추론")
    
    from src.artifacts import latest_model
    root = config['training']['model_save_path']
    model_path = args.model_path or latest_model(root)
    
    if not model_path or not os.path.exists(model_path):
        print(f"오류: 모델 파일을 찾을 수 없습니다: {model_path or root}")
        print("먼저 모델을 학습시켜주세요.")
        return
    print(f"모델: {model_path}")
    
    from src.inference import SignLanguageInference
    inference = SignLanguageInference(config, model_path)
    inference.run()


def main():
    print_banner()
    
    parser = argparse.ArgumentParser(
        description='MediaPipe 수화 인식 시스템',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
사용 예시:
  데이터 수집:
    python main.py collect --label "안녕하세요" --samples 100
  
  모델 학습:
    python main.py train --data data/raw
  
  실시간 추론:
    python main.py inference
        """
    )
    
    # 공통 인자
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='설정 파일 경로')
    
    # 서브커맨드
    subparsers = parser.add_subparsers(dest='mode', help='실행 모드')
    
    # 데이터 수집 모드
    collect_parser = subparsers.add_parser('collect', help='데이터 수집')
    collect_parser.add_argument('--label', type=str, required=True,
                               help='수집할 수화 단어 라벨')
    collect_parser.add_argument('--samples', type=int, default=100,
                               dest='num_samples',
                               help='수집할 샘플 개수')
    collect_parser.add_argument('--frames', type=int, default=30,
                               dest='frames_per_sample',
                               help='샘플당 프레임 수')
    collect_parser.add_argument('--output', type=str, default='data/raw',
                               dest='output_dir',
                               help='출력 디렉토리')
    
    # 학습 모드
    train_parser = subparsers.add_parser('train', help='모델 학습')
    train_parser.add_argument('--data', type=str, default='data/raw',
                             dest='data_dir',
                             help='웹캠으로 녹화한 데이터 디렉토리 경로')
    train_parser.add_argument('--manifest', type=str,
                             help='AI Hub 샘플 목록 파일(.csv). 지정하면 --data 대신 사용')
    train_parser.add_argument('--augment', action=argparse.BooleanOptionalAction, default=None,
                             help='--manifest 학습의 증강. 지정하지 않으면 설정 파일을 따름')
    train_parser.add_argument('--normalization', choices=('sequence', 'frame'), default='sequence',
                             help='--manifest 학습의 정규화 방식. frame은 비교용')
    train_parser.add_argument('--boundaries', choices=('detected', 'label'), default='detected',
                             help='--manifest 학습의 동작 구간. detected는 실시간 추론과 같은 방법으로 찾은 구간, '
                                  'label은 형태소 구간')
    train_parser.add_argument('--epochs', type=int, help='--manifest 학습의 최대 에폭')
    train_parser.add_argument('--batch-size', type=int, help='--manifest 학습의 배치 크기')
    
    # 추론 모드
    inference_parser = subparsers.add_parser('inference', help='실시간 추론')
    inference_parser.add_argument('--model', type=str,
                                 dest='model_path',
                                 help='모델 파일 경로. 지정하지 않으면 가장 최근 모델')
    
    args = parser.parse_args()
    
    # 설정 로드
    if not os.path.exists(args.config):
        print(f"오류: 설정 파일을 찾을 수 없습니다: {args.config}")
        return
    
    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # 모드에 따라 실행
    if args.mode == 'collect':
        collect_data_mode(config, args)
    elif args.mode == 'train':
        train_mode(config, args)
    elif args.mode == 'inference':
        inference_mode(config, args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
