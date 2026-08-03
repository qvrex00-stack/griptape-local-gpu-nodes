# Griptape Local GPU Nodes

FLUX.2-klein, FLUX.1-Kontext, LaMa, Real-ESRGAN을 Griptape Nodes에서 로컬 GPU로 실행하기 위한 노드 패키지입니다.

## 포함된 노드

| 노드 | 라이브러리 | 설명 |
|------|-----------|------|
| **Local Image Generation** | Local GPU Model Server | FLUX.2-klein으로 이미지 생성 (Txt2Img / Img2Img) |
| **Local Image Inpaint** | Local GPU Model Server | FLUX.2-klein으로 인페인팅 (마스크 영역 교체) |
| **Local Image Kontext** | Local GPU Model Server | FLUX.1-Kontext-dev로 레퍼런스 이미지 스타일 유지 편집 |
| **Local Object Remover** | Local GPU Model Server | LaMa AI로 오브젝트 제거 (프롬프트 불필요) |
| **Image Upscaler** | Local GPU Model Server | Real-ESRGAN으로 이미지 업스케일 (2x / 4x) |
| **Depth Extractor** | Local GPU Tools | Depth Anything V2로 깊이맵 추출 |
| **Pose Extractor** | Local GPU Tools | DWPose/OpenPose로 포즈 스켈레톤 추출 |
| **Pose Smoothing** | Local GPU Tools | 비디오 포즈 키포인트 스무딩 |
| **Blend Videos** | Local GPU Tools | Depth+Pose 비디오 블렌딩 |

## 아키텍처

```
Griptape Desktop
└── Node (HTTP 요청만)
        ↓
    Model Server  (FastAPI, port 8088)   ← FLUX, LaMa, Real-ESRGAN, Kontext
    Tool Server   (FastAPI, port 8089)   ← Depth, Pose 추출
    Video Server  (FastAPI, port 8090)   ← Wan2.1 비디오 생성
```

각 서버가 독립된 `.venv`로 실행되어 패키지 충돌 없이 안정적으로 동작합니다.

---

## 요구사항

- **OS**: Windows 10/11
- **Python**: 3.12
- **GPU**: NVIDIA GPU 권장 (RTX 5090 Blackwell 최적화)
  - RTX 5000 series (Blackwell sm_120): CUDA 12.8 Nightly PyTorch 자동 설치
  - RTX 4000/3000 series: CUDA 12.1 stable PyTorch 자동 설치
- **VRAM**: 최소 8GB (FLUX Klein 4B 기준), 24GB 권장 (Kontext int8 양자화)
- **Griptape Nodes Desktop**: 설치되어 있어야 함
- **uv**: [설치 링크](https://docs.astral.sh/uv/getting-started/installation/)

---

## 설치

### 1. 이 레포 클론

```bash
git clone https://github.com/qvrex00-stack/griptape-local-gpu-nodes.git
cd griptape-local-gpu-nodes
```

### 2. 설치 스크립트 실행

```powershell
python install.py --griptape-dir "C:\Foundry\Griptape"
```

설치 스크립트가 자동으로:
1. GPU 감지 및 적절한 PyTorch 버전 설치
2. Model Server 가상환경 생성 및 패키지 설치
3. diffusers Qwen3 패치 적용
4. 노드 파일을 Griptape 라이브러리 경로에 복사
5. Griptape 시작 시 서버 자동 실행 설정

### 3. Griptape 설정

1. **Griptape Nodes** 실행
2. **Settings → Libraries → Add Library** 에서 등록:
   ```
   <griptape_dir>\libraries\griptape-nodes-library-model-server
   <griptape_dir>\libraries\griptape-nodes-library-tools
   ```
3. **Griptape 재시작**

---

## 모델 서버 엔드포인트 (port 8088)

| 엔드포인트 | 설명 |
|-----------|------|
| `GET  /health`  | 서버 상태, 로드된 모델, busy 여부 확인 |
| `POST /generate` | FLUX.2-klein 이미지 생성 (Txt2Img / Img2Img) |
| `POST /inpaint`  | FLUX.2-klein 인페인팅 |
| `POST /remove`   | LaMa 오브젝트 제거 |
| `POST /upscale`  | Real-ESRGAN 업스케일 (2x/4x, torch only) |
| `POST /kontext`  | FLUX.1-Kontext 스타일 유지 편집 |
| `POST /cancel`   | 실행 중인 작업 취소 |

---

## Real-ESRGAN 업스케일

**외부 패키지 없이 torch만으로 구현** (`basicsr`, `realesrgan` 설치 불필요)

| 모델 | 배율 | 용도 |
|------|------|------|
| `RealESRGAN_x4plus` | 4x | 일반 사진/렌더 (권장) |
| `RealESRGAN_x4plus_anime_6B` | 4x | 애니/일러스트 |
| `RealESRGAN_x2plus` | 2x | 일반 사진 (빠름) |

- 모델 가중치 첫 실행 시 자동 다운로드 (GitHub releases, ~67MB)
- `tile_size=512`, `tile_pad=32` 기본 설정으로 타일 이음매 없음
- GPU fp16 추론, 5분 미사용 시 자동 CPU 언로드

---

## GPU 메모리 관리

- 요청 없이 **5분**이 지나면 자동으로 GPU 메모리 해제
- 다음 요청 시 자동으로 GPU에 다시 로드
- `/health` 엔드포인트에서 현재 상태 확인 가능

---

## 수동 서버 실행

```powershell
# Model Server
& "C:\Foundry\Griptape\model_server\.venv\Scripts\python.exe" "C:\Foundry\Griptape\model_server\server.py"

# Tool Server
& "C:\Foundry\Griptape\tool_server\.venv\Scripts\python.exe" "C:\Foundry\Griptape\tool_server\server.py"
```

---

## 트러블슈팅

### diffusers Qwen3 오류
```
Could not import module 'Qwen3ForCausalLM'
```
패치를 다시 적용하세요:
```bash
python patches/apply_patches.py "C:\Foundry\Griptape\model_server\.venv"
```

### GPU 인식 안 됨 (CPU로 실행)
```powershell
uv pip install --python "C:\Foundry\Griptape\model_server\.venv\Scripts\python.exe" --pre --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/nightly/cu128
```

---

## 변경 이력

| 날짜 | 버전 | 내용 |
|------|------|------|
| 2026-07-21 | v1.0 | 초기 구축 (FLUX.2-klein + LaMa) |
| 2026-07-28 | v1.1 | `/cancel` 엔드포인트, 취소 콜백, Tool Server (Depth/Pose) 추가 |
| 2026-08-01 | v1.2 | FLUX.1-Kontext-dev (`/kontext`) 추가, int8 양자화 |
| 2026-08-03 | v1.3 | Real-ESRGAN (`/upscale`) 추가 — torch only 구현, 2x/4x 지원 |

---

## 라이선스

MIT License
