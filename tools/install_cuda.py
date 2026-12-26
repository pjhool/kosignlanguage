"""
로컬 GPU 학습용 CUDA 11.2 / cuDNN 8.1 라이브러리 설치

TensorFlow 2.10이 요구하는 DLL을 conda-forge 패키지에서 꺼내 현재 가상환경의
cuda/bin 폴더에 둔다. 시스템에 설치된 CUDA나 PATH 설정은 바꾸지 않는다.

사용법: .venv-gpu\\Scripts\\python.exe tools\\install_cuda.py
"""

import hashlib
import os
import shutil
import sys
import sysconfig
import tarfile
import urllib.request
from concurrent.futures import ProcessPoolExecutor

BASE_URL = "https://conda.anaconda.org/conda-forge/win-64/"

# (파일 이름, MD5, 설치 확인용 DLL)
PACKAGES = [
    ("cudatoolkit-11.2.2-h933977f_10.tar.bz2", "5c65b51a94da58e3da8686de05e88dca", "cudart64_110.dll"),
    ("cudnn-8.1.0.77-h3e0f4f4_0.tar.bz2", "65d59c1d0a4e2915ab8ed30a1bc0c50b", "cudnn64_8.dll"),
]

# 가상환경의 python이 시작될 때 DLL 폴더를 PATH 맨 앞에 넣는다.
# TensorFlow는 PATH에서 CUDA DLL을 찾으므로 os.add_dll_directory로는 부족하다.
SITECUSTOMIZE = '''\
"""tools/install_cuda.py가 생성한 파일: CUDA DLL 폴더를 PATH에 추가"""
import os
import sys

_cuda_bin = os.path.join(sys.prefix, "cuda", "bin")
if os.path.isdir(_cuda_bin):
    os.environ["PATH"] = _cuda_bin + os.pathsep + os.environ.get("PATH", "")
'''


def install_package(name, md5, marker, bin_dir):
    """패키지 하나를 내려받아 검증한 뒤 DLL만 bin_dir에 복사"""
    if os.path.exists(os.path.join(bin_dir, marker)):
        print(f"  이미 설치됨: {name}", flush=True)
        return

    archive = os.path.join(bin_dir, name + ".part")
    print(f"  다운로드: {name}", flush=True)
    digest = hashlib.md5()
    with urllib.request.urlopen(BASE_URL + name) as response, open(archive, "wb") as f:
        while chunk := response.read(1 << 20):
            digest.update(chunk)
            f.write(chunk)
    if digest.hexdigest() != md5:
        os.remove(archive)
        raise RuntimeError(f"체크섬이 맞지 않습니다: {name}")

    print(f"  압축 해제: {name}", flush=True)
    marker_tmp = None
    with tarfile.open(archive, "r|bz2") as tar:
        for member in tar:
            filename = os.path.basename(member.name)
            if not (member.isfile() and filename.lower().endswith(".dll")):
                continue
            target = os.path.join(bin_dir, filename)
            # 확인용 DLL은 마지막에 이름을 바꿔, 중간에 끊긴 설치를 완료로 보지 않게 한다
            if filename == marker:
                target = marker_tmp = target + ".tmp"
            with tar.extractfile(member) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
    if marker_tmp is None:
        raise RuntimeError(f"{name} 안에서 {marker}를 찾지 못했습니다.")
    os.replace(marker_tmp, os.path.join(bin_dir, marker))
    os.remove(archive)
    print(f"  완료: {name}", flush=True)


def main():
    if sys.prefix == sys.base_prefix:
        sys.exit("오류: 가상환경(.venv-gpu)의 python으로 실행해주세요.")

    bin_dir = os.path.join(sys.prefix, "cuda", "bin")
    os.makedirs(bin_dir, exist_ok=True)

    with ProcessPoolExecutor(max_workers=len(PACKAGES)) as pool:
        for job in [pool.submit(install_package, *p, bin_dir) for p in PACKAGES]:
            job.result()

    path = os.path.join(sysconfig.get_paths()["purelib"], "sitecustomize.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(SITECUSTOMIZE)
    print(f"CUDA 라이브러리 준비 완료: {bin_dir}")


if __name__ == "__main__":
    main()
