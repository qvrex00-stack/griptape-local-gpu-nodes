# Griptape Local GPU Nodes

FLUX.2-klein, FLUX.1-Kontext, LaMa, Real-ESRGAN을 Griptape Nodes에서 로컬 GPU로 실행하기 위한 노드 패키지입니다.

> **Tool 노드 (Depth Extractor, Pose Extractor 등)는 별도 레포를 사용하세요:**
> [griptape-local-gpu-tool](https://github.com/qvrex00-stack/griptape-local-gpu-tool)

## 포함된 노드

| 노드 | 설명 |
|------|------|
| **Local Image Generation** | FLUX.2-klein으로 이미지 생성 (Txt2Img / Img2Img) |
| **Local Image Inpaint** | FLUX.2-klein으로 인페인팅 (마스크 영역 교체) |
| **Local Image Kontext** | FLUX.1-Kontext-dev로 레퍼런스 이미지 스타일 유지 편집 |
| **Local Object Remover** | LaMa AI로 오브젝트 제거 (프롬프트 불필요) |
| **Image Upscaler** | Real-ESRGAN으로 이미지 업스케일 (2x / 4x) |

## 아키텍처

```
Griptape Desktop
└── Node (HTTP 요청만)
        ↓
    Model Server (FastAPI, port 8088)
        ├── FLUX.2-klein (GPU)   — /generate, /inpaint
        ├── LaMa (GPU)           — /remove
        ├── Real-ESRGAN (GPU)    — /upscale
        └── FLUX.1-Kontext (GPU) — /kontext
```

Griptape와 모델이 별도 프로세스 + 별도 `.venv`로 실행되어 torch 버전 충돌 없이 안정적으로 동작합니다.

---

## 요구사항

- **OS**: Windows 10/11
- **Python**: 3.12
- **GPU**: NVIDIA GPU 권장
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
   ```
3. **Griptape 재시작**

---

## 모델 서버 엔드포인트 (port 8088)

| 엔드포인트 | 설명 |
|-----------|------|
| `GET  /health`   | 서버 상태, 로드된 모델, busy 여부 확인 |
| `POST /generate` | FLUX.2-klein 이미지 생성 (Txt2Img / Img2Img) |
| `POST /inpaint`  | FLUX.2-klein 인페인팅 |
| `POST /remove`   | LaMa 오브젝트 제거 |
| `POST /upscale`  | Real-ESRGAN 업스케일 (2x/4x, torch only) |
| `POST /kontext`  | FLUX.1-Kontext 스타일 유지 편집 |
| `POST /cancel`   | 실행 중인 작업 취소 |

---

## Local Image Kontext 사용 예제 (Flux.1-Kontext)

FLUX.1-Kontext-dev 모델을 활용하여 원본 이미지의 레퍼런스 스타일을 유지하면서 편집을 수행하는 예제 워크플로우([fluxkontext.py](workflows/fluxkontext.py))입니다.

* **전체 워크플로우 개요**: [여기](workflows/fluxkontext_overview.png)에서 확인하실 수 있습니다.
* **이미지 출처**: 본 예제에 사용된 모든 입력(원본) 이미지는 [Pixabay](https://pixabay.com/)의 상업적 이용 가능 프리 라이선스 이미지를 사용했습니다.

### 각 그룹별 테스트 목적 및 결과 예시

#### 1. Group (인페인팅 테스트)
* **설명**: 입력된 이미지의 일부만 변형 및 생성하는 테스트 (고양이 머리에 마녀 모자를 자연스럽게 씌우기)
* **비교**:
  
  | 원본 이미지 | 결과 이미지 (마녀 모자 추가) |
  | :---: | :---: |
  | ![du_q90_hm.jpg](workflows/assets/du_q90_hm.jpg) | ![kontext_output_v020.png](workflows/assets/kontext_output_v020.png) |

#### 2. Group_1 (캐릭터 유지 동작 변경 테스트)
* **설명**: 입력된 이미지의 캐릭터 스타일과 디테일을 그대로 유지한 채로 동작을 변경하는 테스트
  - (테스트 A: 마녀 모자 쓴 고양이 기지개 켜기)
  - (테스트 B: 인물 동양화 걷는 포즈로 변경)
* **비교**:

  | 원본 이미지 | 결과 이미지 (포즈 변경) |
  | :---: | :---: |
  | ![kontext_output_v020.png](workflows/assets/kontext_output_v020.png) | ![kontext_output_v021.png](workflows/assets/kontext_output_v021.png) |
  | ![whyxing-chinese-painting-10006608_640.png](workflows/assets/whyxing-chinese-painting-10006608_640.png) | ![kontext_output_v022.png](workflows/assets/kontext_output_v022.png) |

#### 3. Group_2 (색상 정밀 변경 테스트)
* **설명**: 입력된 이미지의 구도와 스타일은 완전히 유지하면서, 특정 대상의 색상만 정확하게 변경하는 테스트 (파란 장미를 빨간 장미로 변경)
* **비교**:

  | 원본 이미지 | 결과 이미지 (빨간 장미로 변경) |
  | :---: | :---: |
  | ![bjarstin-rose-9917575_640.jpg](workflows/assets/bjarstin-rose-9917575_640.jpg) | ![kontext_output_v023.png](workflows/assets/kontext_output_v023.png) |

#### 4. Group_3 (컬러 복원 테스트)
* **설명**: 흑백 이미지의 구도와 디테일을 유지하면서 자연스러운 컬러를 복원(흑백 -> 컬러)하는 테스트
* **비교**:

  | 원본 이미지 | 결과 이미지 (컬러 복원) |
  | :---: | :---: |
  | ![myrichagnon-concert-10226175_640.jpg](workflows/assets/myrichagnon-concert-10226175_640.jpg) | ![kontext_output_v025.png](workflows/assets/kontext_output_v025.png) |

#### 5. Group_4 (인물 시선/각도 변경 테스트)
* **설명**: 측면을 바라보고 있는 인물 사진을 정면을 바라보며 미소 짓도록 각도를 변형하는 테스트
* **비교**:

  | 원본 이미지 | 결과 이미지 (정면 시선 및 미소) |
  | :---: | :---: |
  | ![ghostw1997-aodai-6004289_640.jpg](workflows/assets/ghostw1997-aodai-6004289_640.jpg) | ![kontext_output_v026.png](workflows/assets/kontext_output_v026.png) |

---

## Real-ESRGAN 업스케일

**외부 패키지 없이 torch만으로 구현** (`basicsr`, `realesrgan` 설치 불필요)

| 모델 | 배율 | 용도 |
|------|------|------|
| `RealESRGAN_x4plus` | 4x | 일반 사진/렌더 (권장) |
| `RealESRGAN_x4plus_anime_6B` | 4x | 애니/일러스트 |
| `RealESRGAN_x2plus` | 2x | 일반 사진 (빠름) |

- 모델 가중치 첫 실행 시 자동 다운로드 (GitHub releases, ~67MB)
- `tile_pad=32` 기본값으로 타일 이음매 없음
- GPU fp16 추론, 5분 미사용 시 자동 CPU 언로드

---

## GPU 메모리 관리

- 요청 없이 **5분**이 지나면 자동으로 GPU 메모리 해제
- 다음 요청 시 자동으로 GPU에 다시 로드
- `/health` 엔드포인트에서 현재 상태 확인 가능

---

## 수동 서버 실행

```powershell
& "C:\Foundry\Griptape\model_server\.venv\Scripts\python.exe" "C:\Foundry\Griptape\model_server\server.py"
```

서버 상태 확인:
```
http://127.0.0.1:8088/health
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
| 2026-07-28 | v1.1 | `/cancel` 엔드포인트, 취소 콜백 추가 |
| 2026-08-01 | v1.2 | FLUX.1-Kontext-dev (`/kontext`) 추가, int8 양자화 |
| 2026-08-03 | v1.3 | Real-ESRGAN (`/upscale`) 추가 — torch only 구현, 2x/4x 지원 |

---

## 라이선스

MIT License
