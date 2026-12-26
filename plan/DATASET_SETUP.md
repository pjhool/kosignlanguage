# AI Hub 수어 데이터셋 다운로드와 셋업

> 버전: 0.1 (초안) · 작성일: 2026-12-26 · 관련 문서: [DATASET_REVIEW.md](./DATASET_REVIEW.md), [DATA_SPEC.md](../specs/DATA_SPEC.md)

AI Hub "수어 영상"에서 MVP 단어 영상을 받아 `dataset_aihub/`에 배치하고, 좌표 추출을 시작할 수 있는지 확인하는 데까지 다룬다. Windows 11과 PowerShell 기준이며 WSL은 필요 없다.

## 1. 한눈에 보기

| 항목 | 값 |
|---|---|
| 데이터셋 | [수어 영상](https://aihub.or.kr/aihubdata/data/view.do?currMenu=115&topMenu=100&aihubDataSe=realm&dataSetSn=103) (번호 103, 전체 2.63TB) |
| 받을 것 | 단어 영상 zip 약 16~32개(개당 28~36GB), 검증용 단어 영상 1개(118GB), 형태소 zip 2개(124MB) |
| 남길 것 | 단어 20개의 영상 약 540개, 약 2.5GB (수어자 18명 기준 추정) |
| 작업 방식 | zip을 **하나 받고 → 필요한 영상만 꺼내고 → zip을 지우고** 다음으로 넘어간다 |
| MVP 단어 | 힘 1508, 낚시 1511, 노래 1514, 놀다 1515, 누나 1516 |

```
1. 신청과 승인 → 2. 폴더 준비 → 3. 형태소 배치 → 4. 첫 zip으로 구성 확인
  → 5. 영상을 하나씩 받아 추출 → 6. 검증용 zip → 7. 최종 확인
```

문서에서 **[확인 필요]**는 아직 실제로 확인하지 못한 내용이다.

## 2. 지켜야 할 것

[AI Hub 이용정책](https://aihub.or.kr/intrcn/guid/usagepolicy.do?currMenu=151&topMenu=105) 요약이다. 신청할 때 원문을 직접 읽는다.

- 승인 없이 다른 사람에게 제공하거나 보여 주지 않는다. 국외 반출에는 별도 합의가 필요하다.
- 결과물에 한국지능정보사회진흥원의 사업결과임을 밝힌다.
- 데이터에서 개인정보를 발견하면 AI Hub에 신고하고 받은 데이터를 삭제한다.

이 프로젝트에서는 다음을 지킨다.

- 영상, 형태소, 추출한 좌표를 GitHub나 클라우드 저장소에 올리지 않는다. **이 저장소는 공개다.**
- AI Hub API 키를 코드, 문서, 커밋에 넣지 않는다.

## 3. 신청과 승인

1. AI Hub에 로그인하고 마이페이지의 회원정보에서 휴대폰 번호를 인증한다. 데이터 신청은 **내국인만** 할 수 있다.
2. [데이터셋 페이지](https://aihub.or.kr/aihubdata/data/view.do?currMenu=115&topMenu=100&aihubDataSe=realm&dataSetSn=103)에서 `다운로드`를 눌러 신청한다.
3. 마이페이지의 신청 내역에서 승인 여부를 확인한다.

형태소 zip을 이미 받았으므로 승인은 끝났을 가능성이 높다. 신청 내역에 `다운로드`가 보이면 이 단계는 건너뛴다.

## 4. 어떤 파일을 받나

페이지의 `파일 목록 (API 다운로드)` 탭에서 2026-12-26에 확인한 값이다.

| 위치 | 파일 | 용량 | 파일키 | 받기 |
|---|---|---|---|---|
| Training / 라벨링데이터 / REAL / WORD | `01_real_word_morpheme.zip` | 110.01MB | 39601 | **완료** |
| Validation / 라벨링데이터 / REAL / WORD | `01_real_word_morpheme.zip` | 13.77MB | 39478 | 받는다 |
| Training / 원천데이터 / REAL / WORD | `01_real_word_video.zip` ~ `32_real_word_video.zip` | 합계 982GB | 39546 ~ 39577 | 필요한 것만 (7절) |
| Validation / 원천데이터 / REAL | `01_real_word_video.zip` | 117.79GB | 39483 | 받는다 |

- 32개의 파일키는 순서대로 이어진다. `NN_real_word_video.zip`의 파일키는 `39545 + NN`이다.
- **Training과 Validation에 이름이 같은 파일이 있다.** 덮어쓰지 않도록 폴더를 나눠 저장한다.
- `keypoint`, `sen`(문장), `crowd`, `syn`이 들어간 파일은 받지 않는다. 키포인트는 OpenPose 형식이라 쓰지 않는다.

### 수어자는 16명 + 2명으로 보인다

- 가이드 문서에는 20명으로 나와 있지만, 받아 둔 Training 형태소 zip은 폴더 `01` ~ `16`, 즉 16명분이다.
- Training 영상이 32개이므로 **한 명이 zip 2개**일 가능성이 높다. 한 명당 평균 61GB다. **[확인 필요]**
- Validation 영상(118GB)과 형태소(13.77MB)는 모두 Training 한 명분의 약 2배다. 그래서 **2명**으로 추정한다. **[확인 필요]**
- 나머지 2명의 파일은 공개된 목록에 없다. 따라서 20명이 아니라 **18명**을 전제로 준비한다. 수어자 분할(14/3/3명)은 데이터를 확인한 뒤 다시 정한다.

## 5. 폴더 준비

### 5.1 저장 공간

2026-12-26 기준 남은 공간은 C 12GB, E 149GB, **F 261GB**다. zip은 F에 받고 필요한 영상만 E의 프로젝트 폴더로 옮긴다. **C에는 받지 않는다.** 다운로드 창의 저장 위치를 반드시 확인한다.

### 5.2 커밋 방지

프로젝트의 `.gitignore`에 다음 줄을 추가한다. `*.zip`은 이미 제외되지만 `.mp4`와 `.json`은 제외되지 않는다.

```text
/dataset_aihub/
```

확인한다. `.gitignore`가 포함된 줄이 출력되면 정상이고, 아무것도 나오지 않으면 추가되지 않은 것이다.

```powershell
git -C E:\Project_2026_Sign\kosignlanguage check-ignore -v dataset_aihub/test.mp4
```

### 5.3 작업 변수와 폴더

PowerShell을 새로 열 때마다 먼저 실행한다. 뒤의 명령은 모두 이 변수를 쓴다.

```powershell
$work = "F:\aihub_work"
$proj = "E:\Project_2026_Sign\kosignlanguage"
$root = "$proj\dataset_aihub"
$videoRoot = "$root\원천데이터\REAL\WORD"
$labelRoot = "$root\라벨링데이터\REAL\WORD"
$mvp = 1508, 1511, 1514, 1515, 1516
New-Item -ItemType Directory -Force "$work\training", "$work\validation", $videoRoot, $labelRoot | Out-Null
```

셋업이 끝나면 다음과 같은 구조가 된다. `dataset_sample/`과 같은 배치라 `tools/extract_trial.py`를 그대로 쓸 수 있다.

```text
dataset_aihub/
├── 원천데이터/REAL/WORD/
│   ├── 01/NIA_SL_WORD1508_REAL01_F.mp4 ...
│   └── 02/ ...
└── 라벨링데이터/REAL/WORD/morpheme/
    ├── 01/NIA_SL_WORD1508_REAL01_F_morpheme.json ...
    └── 02/ ...
```

파일 이름은 `단어 번호_수어자_각도` 순서다. 각도는 F(정면), L, R, U, D다.

## 6. 형태소 파일 배치

단어 이름과 동작의 시작, 종료 시각이 들어 있다.

1. Validation의 `01_real_word_morpheme.zip`(13.77MB)을 받아 `F:\aihub_work\validation`에 둔다. 받는 방법은 7.1절과 같다.
2. 두 zip에서 MVP 단어의 파일만 꺼낸다.

```powershell
$zips = "$proj\dataset_sample\01_real_word_morpheme.zip", "$work\validation\01_real_word_morpheme.zip"
$patterns = $mvp | ForEach-Object { "*WORD${_}_*_morpheme.json" }
foreach ($z in $zips) { tar -xf $z -C $labelRoot $patterns }
```

3. 단어 이름을 확인한다. 이 데이터는 3,000개 단어 중 274개의 이름이 수어자마다 다르므로 번호만 믿지 않는다.

```powershell
Get-ChildItem $labelRoot -Recurse -Filter *_F_morpheme.json | ForEach-Object {
    $j = Get-Content -LiteralPath $_.FullName -Raw -Encoding UTF8 | ConvertFrom-Json
    $names = foreach ($d in $j.data) { foreach ($a in $d.attributes) { $a.name } }
    [pscustomobject]@{ 단어 = $_.Name.Substring(7, 8); 이름 = $names -join "+" }
} | Group-Object 단어, 이름 | Sort-Object Name | ForEach-Object { "$($_.Name): $($_.Count)명" }
```

단어마다 한 줄이고 끝의 인원이 수어자 수와 같아야 한다. Training만 넣었다면 16, Validation까지 넣으면 18로 예상한다. 한 단어가 여러 줄로 나오면 이름이 다른 수어자를 확인한다.

Validation zip의 내부 폴더가 `morpheme/<수어자>/` 형식이 아니면 배치가 위 구조와 달라질 수 있다. **[확인 필요]**

## 7. 영상 받기

### 7.1 zip 하나 받기

AI Hub의 전용 프로그램(INNORIX EX)을 쓴다. WSL 없이 원하는 파일만 골라 받을 수 있다.

1. 마이페이지의 신청 내역에서 `다운로드`를 누른다. 프로그램이 없으면 설치 안내가 나온다.
2. 폴더를 펼쳐 받을 파일만 선택하고 `선택 다운로드`를 누른다.
3. 저장 위치를 `F:\aihub_work\training`으로 바꾸고 전송을 시작한다.
4. 멈출 때는 **정지 버튼**을 쓰고 이어받기로 재개한다. 창을 X로 닫으면 기록이 지워져 처음부터 다시 받을 수 있다.

파일 목록이 뜨지 않으면 [설치 설명서](https://sftp.aihub.or.kr/install/INNORIX-EX-windows_프로그램설치_사용설명서.pdf)를 따라 프로그램을 지우고 다시 설치한다.

30GB를 받는 데 100Mbps로는 약 45분, 500Mbps로는 약 9분이 최소다. 실제 속도는 AI Hub 서버에 따라 더 느릴 수 있다.

### 7.2 첫 zip으로 구성 확인 (먼저 할 것)

zip 하나에 어떤 수어자와 단어가 들어 있는지 아직 모른다. `01_real_word_video.zip`과 `02_real_word_video.zip`을 받아 아래 명령으로 목록만 확인한다. 압축은 풀지 않는다.

```powershell
$zip = "$work\training\01_real_word_video.zip"
$list = tar -tf $zip
$list | Select-Object -First 3
$list | ForEach-Object { if ($_ -match 'WORD(\d+)_(REAL\d+)_[FLRUD]\.mp4$') { [pscustomobject]@{ S = $Matches[2]; W = [int]$Matches[1] } } } |
    Group-Object S | ForEach-Object {
        $m = $_.Group | Measure-Object W -Minimum -Maximum
        "$($_.Name): 단어 $($m.Minimum) ~ $($m.Maximum), 영상 $($_.Count)개"
    }
```

두 zip의 결과로 나머지 중 무엇을 받을지 정한다.

| 01번 | 02번 | 해석 | 받을 파일 |
|---|---|---|---|
| REAL01의 절반 | REAL01의 나머지 절반 | 두 개가 한 명 | 1501번 이후가 든 쪽의 홀수 또는 짝수 번호 16개 |
| REAL01의 절반 | REAL02의 같은 절반 | 앞 16개와 뒤 16개로 나뉨 | 1501번 이후가 든 쪽의 연속된 16개 |
| 그 밖의 결과 | | 추정이 틀림 | 멈추고 목록을 보고 다시 정한다 |

MVP 단어는 모두 1501번 이후라, 추정이 맞으면 32개 중 **16개(약 490GB)**만 받으면 된다. 받아 둔 샘플이 REAL01의 1501번부터 시작하는 점이 근거지만 확정은 아니다. **[확인 필요]**

### 7.3 필요한 영상만 꺼내기

`$zip`만 바꿔 가며 zip마다 한 번 실행한다.

```powershell
$zip = "$work\training\01_real_word_video.zip"
$tmp = "$work\_extract"
New-Item -ItemType Directory -Force $tmp | Out-Null

# MVP 단어 5개는 정면과 좌우, 1501~1520의 나머지 단어는 정면만
$patterns  = foreach ($w in $mvp) { foreach ($v in "F", "L", "R") { "*WORD${w}_*_${v}.mp4" } }
$patterns += 1501..1520 | Where-Object { $mvp -notcontains $_ } | ForEach-Object { "*WORD${_}_*_F.mp4" }
tar -xf $zip -C $tmp $patterns

# 수어자 번호 폴더로 옮긴다
Get-ChildItem $tmp -Recurse -Filter *.mp4 | ForEach-Object {
    if ($_.Name -match '_REAL(\d+)_') {
        $dest = Join-Path $videoRoot $Matches[1]
        New-Item -ItemType Directory -Force $dest | Out-Null
        Move-Item -LiteralPath $_.FullName -Destination $dest -Force
    }
}
Remove-Item -LiteralPath $tmp -Recurse
```

**나머지 15개 단어도 꺼내는 이유**: 검토서 4절에서 MVP에 없는 단어의 영상을 "동작 없음" 학습에 쓰기로 했다. zip을 지운 뒤에 필요해지면 수백 GB를 다시 받아야 하므로 이때 함께 꺼낸다. 단어 범위와 정면만 쓰는 것은 제안이며, 예비 단어(권투 1505, 꿈 1510, 골키퍼 1502)도 이 안에 있다.

`tar`가 `Not found in archive`를 출력하면 그 단어가 zip에 없다는 뜻이다. 모든 단어에서 나오면 다른 절반의 zip을 받은 것이다.

### 7.4 개수를 확인하고 zip 지우기

```powershell
Get-ChildItem $videoRoot -Directory | ForEach-Object {
    $f = Get-ChildItem $_.FullName -Filter *.mp4
    $m = $f | Where-Object { $_.Name -match 'WORD(\d+)_' -and $mvp -contains [int]$Matches[1] }
    $empty = @($f | Where-Object Length -eq 0).Count
    "REAL$($_.Name): 전체 $(@($f).Count)/30, MVP $(@($m).Count)/15, 빈 파일 $empty"
}
```

한 명당 전체 30개(MVP 15개 + 나머지 15개)이고 빈 파일이 0이면 정상이다. **숫자가 맞을 때만** zip을 지운다.

```powershell
Remove-Item -LiteralPath $zip
```

숫자가 모자라면 zip을 지우지 말고 `tar -tf $zip | Select-String "WORD1508"`로 원본에도 없는지 확인한다.

## 8. 검증용(Validation) 영상

`Validation/원천데이터/REAL`의 `01_real_word_video.zip`은 118GB라 F에 다른 zip이 없을 때 받는다.

1. `F:\aihub_work\validation`에 받는다.
2. 7.2절의 명령으로 수어자 번호를 확인한다. `$zip`은 `"$work\validation\01_real_word_video.zip"`로 바꾼다.
3. 수어자 번호가 Training과 겹치지 않으면 7.3절과 7.4절을 그대로 실행한다. **겹치면 같은 이름의 파일을 덮어쓰므로 멈추고 확인한다.**

이 수어자들은 학습에 넣지 않고 평가용으로 남겨 두는 것을 권장한다.

## 9. 최종 확인

영상을 읽고 좌표를 추출할 수 있는지 각도마다 1개씩 시험한다.

```powershell
cd $proj
.\.venv\Scripts\python tools\extract_trial.py --root dataset_aihub --limit 1
```

`실패` 없이 끝나고 손 검출 비율이 나오면 된다. 결과는 `dataset_aihub/_trial/`에 저장된다. `--limit`을 빼면 전체를 처리하며, 영상 하나에 약 8.5초가 걸린다.

- [ ] `git status`에 `dataset_aihub`가 보이지 않는다
- [ ] 수어자마다 영상이 30개이고 빈 파일이 없다 (7.4절)
- [ ] MVP 단어의 이름이 수어자 사이에 일치한다 (6절)
- [ ] 추출 시험이 실패 없이 끝났다
- [ ] `F:\aihub_work`의 영상 zip을 지웠다

여기까지가 셋업이다. 전체 좌표를 `data/raw/<단어>/`에 저장하는 정식 추출 스크립트는 아직 없다(검토서 9절 5번).

## 10. 문제가 생겼을 때

| 증상 | 해결 |
|---|---|
| `다운로드`를 눌러도 받아지지 않음 | 승인 상태와 휴대폰 인증을 확인한다 |
| `tar: Error opening archive` | 다운로드가 덜 됐거나 손상됐다. 파일 크기를 4절의 용량과 비교하고 다시 받는다 |
| `.zip.part0` 같은 파일이 여러 개 생김 | 분할 파일이다. 아래 명령으로 합친다 |
| 공간 부족 | 처리한 zip을 지웠는지, 저장 위치가 F인지 확인한다 |

### 분할 파일 합치기 (WSL 없이)

파일 목록 탭의 `다운로드`(API 다운로드)로 받으면 분할 파일로 저장된다. AI Hub는 리눅스 명령을 안내하지만 PowerShell로도 합칠 수 있다. 조각은 이름순이 아니라 **번호순**으로 합쳐야 한다. 원본 조각만큼 공간이 더 필요하다.

```powershell
$dir  = "$work\training"
$name = "01_real_word_video.zip"

$parts = @(Get-ChildItem -LiteralPath $dir -File |
    Where-Object { $_.Name -match ('^' + [regex]::Escape($name) + '\.part\d+$') } |
    Sort-Object { [int64]($_.Name -replace '^.*\.part', '') })
$out = [IO.File]::Create((Join-Path $dir $name))
try {
    foreach ($p in $parts) {
        $in = [IO.File]::OpenRead($p.FullName)
        try { $in.CopyTo($out, 4MB) } finally { $in.Dispose() }
    }
} finally { $out.Dispose() }

$sum = ($parts | Measure-Object Length -Sum).Sum
$got = (Get-Item -LiteralPath (Join-Path $dir $name)).Length
"조각 $($parts.Count)개, 합계 $sum, 병합 $got, 일치: $($got -gt 0 -and $sum -eq $got)"
```

`일치: True`이고 `tar -tf`로 목록이 나오면 조각을 지운다. 크기가 같아도 중간 조각이 빠졌을 수 있으므로 목록까지 확인한다.

### 명령줄 도구(aihubshell)를 쓰지 않는 이유

[aihubshell](https://aihub.or.kr/devsport/apishell/list.do?currMenu=403)은 파일키를 지정해 받을 수 있지만 리눅스 셸용이고, AI Hub는 Windows에서 WSL이 필요하다고 안내한다. 이 PC에는 WSL2가 없다. 받은 뒤 압축을 전부 풀고 zip을 지우므로 데이터의 2~3배 공간이 필요하다는 점도 이 작업에 맞지 않는다. 나중에 리눅스에서 받는다면 형식은 다음과 같다.

```bash
aihubshell -mode l -datasetkey 103
aihubshell -mode d -datasetkey 103 -filekey 39546 -aihubapikey '<발급받은 키>'
```

## 11. 이 문서에서 확인한 것

| 내용 | 상태 |
|---|---|
| 파일 이름, 용량, 파일키, 저장 공간 | 2026-12-26 AI Hub 페이지와 이 PC에서 확인 |
| 형태소 zip의 수어자와 폴더 구조, 이 PC의 `tar`로 zip 목록 조회 | 이 PC에서 확인 |
| 추출, 이동, 이름 확인, 개수 확인, 병합 명령 | 가짜 파일로 다른 환경(PowerShell 7)에서 시험. 실제 영상 zip과 이 PC에서는 아직 실행하지 않음 |
| 영상 zip의 내부 구성, Validation 수어자 수 | 추정 |
| INNORIX 화면의 메뉴 이름 | AI Hub 설명서 기준. 실제 화면과 다를 수 있음 |
