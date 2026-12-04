# Dataset storage / live / resume audit — 2026-12-03

원본 데이터와 운영 코드를 수정하지 않았고 새 테스트 파일·학습·대량 생성을 실행하지 않았다. 인라인 읽기 및 `/tmp`의 작은 복사본으로만 재현했다. 원시 수치와 재현 결과는 `storage.json`에 있다.

현재 `live_bw`는 수집 중이다. 읽기 전용 shared nonblocking flock은 기존 exclusive writer 때문에 실패했다. 11:35:53.813899 UTC 스캔에서 `[0,2396)`이 커밋되어 있었고 계속 증가한다. 감사의 고정 범위는 부모 감사와 맞춘 `[0,2333)`이다. 과거 `generation-*`/`live-*`의 2,000장 기록은 과거 완료 기록이다. 기존 프로세스를 종료하거나 다른 생성기를 시작하지 않았다.

## 번호별 확인 사항

1. **P2 — 생성 정책 코드가 manifest 지문에서 빠진다.** `src/robot1/robot1/dataset.py:143`의 `renderer_sources`는 render/geometry/raster 계열과 C/C++, paths.py, 선택적 mj_backend.py만 기록한다. 물리 배치 seed, 외관 seed, split은 같은 파일의 `seed_for`/`sample_keys`(127,132행), noisy depth와 PNG 직렬화도 이 파일에 있다. 메모리에서 `seed_for(master, domain, index)`를 기존 함수의 `domain+'-revised'` 호출로 교체하고 manifest를 다시 구성했다. manifest는 완전히 같고 `check_manifest_compatibility`가 허용했지만 sample 0의 seed는 `14253761983829960506`에서 `7663446724092095249`, split은 test에서 train으로 변했다. 현재 원본에 이 변조가 발생한 증거는 없다. 확인된 결함은 정책 변경을 재개 전에 거절하지 못하는 것이다. 기존 레코드 독자는 411행에서 키 불일치로 실패할 수 있다. **권장:** 생성 정책을 별도 버전/지문으로 포함하고 현재 manifest에는 명시적 호환 경로를 만든다. 기존 manifest를 덮어쓰지 않는다.

2. **P2 — README의 대표 live 명령은 현재 기본 출력 경로와 호환되지 않는다.** `README.md:43`의 `live --trials 20 --variants 1`은 `prepare_mujoco.sh:141`에 의해 현재 `live_bw`를 연다. 저장된 설정은 variants=10, shard_size=1, seed=20261202다. 읽기 전용 manifest 비교는 `ValueError: manifest differs; only the exact reviewed legacy-color source changes are compatible; use a new output root`를 재현했다. README 명령은 variants=1이고 누적 목표도 기존 개수보다 낮다. 실제 수집 중에는 writer lock 거절이 먼저 발생한다. 옵션을 모두 생략해도 config/generation.yaml의 variants=2이므로 이 경로를 재개할 수 없다. **권장:** 기존 데이터 재개 예시를 variants=10과 더 큰 누적 목표로 바꾸고 variants=1 데모에는 새 `--out`을 명시한다. 누적 목표 의미 자체는 정상이다.

3. **P3 — live 실행 보고서가 다음 writer의 프레임까지 포함할 수 있다.** `dataset.generate`의 writer lock은 반환 시 해제되지만 `live.py:205`의 cleanup 이후 212–217행에서 다시 전체 데이터를 읽는다. `/tmp`에 demo의 manifest와 첫 shard를 복사하여 실제 no-op `run_live`(count=1)를 실행하고, `LiveRun.close` 동안 별도의 writer lock을 정상 취득한 뒤 demo의 두 번째 shard를 복사했다. generation 보고서는 target=1/committed=1이지만 live 보고서는 target=1/committed=2/status=complete였다. 데이터 커밋은 정상이며 보고서의 실행별 귀속 문제다. **권장:** lock을 보유한 마지막 snapshot을 보고서로 넘기거나 generation이 반환한 커밋 수와 나중 관찰된 수를 별도 필드로 기록한다.

4. **P3 — 사용자 정의 객체 개수의 유효성 규칙이 두 단계에서 다르고 실패 메시지가 틀리다.** `render.py:97`은 1–13개 범위를 허용하지만 `dataset.py:282`는 무조건 4–6개를 요구한다. scene.json을 메모리에서 min_objects=max_objects=1로 바꾸면 Renderer가 (1,1)을 받아 실제 한 물체를 렌더링했지만 dataset.validate는 `visible instance ids disagree with object records`로 거절했다. 이 인라인 CPU 렌더링과 검증에는 6.65초가 걸렸다. 기본 4–6개 설정은 정상이다. **권장:** 현재 과제 범위를 유지한다면 초기 scene 검증에서 4–6개만 허용하고 정확한 오류를 낸다. 범위를 확장할 때에만 데이터 검증 정책도 함께 바꾼다.

## 정상 동작과 증거 범위

- `--trials`는 누적 배치 수이고 `--count`는 정확한 누적 이미지 수다. `count=2333, variants=10`은 완전한 233개 배치와 다음 배치의 3개 외관이다. 물리 배치 2,333개를 뜻하지 않는다.
- `sample_keys`는 scene_id로 split을 정하므로 한 물리 배치의 모든 외관은 같은 split이다. 고정 범위의 프레임 split은 JSON에 기록했다. 부모 감사가 실제 모든 프레임의 배열·메타데이터 무결성을 검사한다.
- 커밋 경로는 archive fsync → receipt atomic write+directory fsync → shard directory rename → shards fsync 순서다(`dataset.py:374`). 잠금 보유 worker, parent-death signal, 제한된 in-flight shard가 있다(321,416행). 실패한 `.pending-*`는 스캔에서 제외되고 writer lock 획득 후 재개 시 정리한다(477행).
- PNG view는 archived RGB 바이트를 atomic replace로 공개하고 재개 때 전부 비교·복원한다(`live.py:21,78`). 뷰어는 저장 metadata에서 다시 준비한 자세·재질·카메라와 대조하고 같은 sample_id의 ACK를 기다린다(`live_view.py:28,149,355`). 저장 RGB에는 스티커가 포함되며 화면 inset이 그 파일을 보여준다.
- 보존된 `output/runs/mujoco/recovery-check.json`은 예전 다색 6장 복구 실행 증거다. 이번 감사에서 새 복구 생성은 수행하지 않았다. BW desktop 2,000장 viewer ACK와 offscreen 6장 ACK는 해당 기존 live 보고서에서 확인했다.

## 용량과 시간

고정 2,333장 범위에서 RGB-D archive+복사 PNG+receipt의 논리적 크기는 **1,141,918,660 B**, 장당 **489,464 B**였다. live의 PNG 복사본 때문에 archive만으로 예산을 잡으면 약 70.6%가 빠진다. 파일시스템 할당·QA·학습용 export·학습 결과는 아래 수치에 추가된다.

| 목표 이미지 | live 원본+PNG+receipt 추정 | BW headless archive만 추정 | 과거 live 속도 기준 | BW headless 3-worker 소규모 실측 기준 |
|---|---:|---:|---:|---:|
| 100,000 | 48.95 GB | 29.05 GB | 95.31시간 | 7.15시간 |
| 500,000 | 244.73 GB | 145.23 GB | 19.86일 | 1.49일 |
| 1,000,000 | 489.46 GB | 290.46 GB | 39.71일 | 2.98일 |

시간은 각각 과거 live 2,000장/6,862.34초(0.29145장/초)와 BW headless 100장/25.73초(3.88618장/초)를 선형 외삽한 계획값이다. 현재 active collection의 속도를 측정한 새 벤치마크가 아니다. live는 이미지당 archive·receipt·PNG 3개와 shard 디렉토리 1개이므로 100만 장이면 데이터 파일 약 300만 개와 shard 디렉토리 100만 개가 된다. shard_size=20인 별도 headless root는 같은 이미지 수에 shard 파일 10만 개와 디렉토리 5만 개다.

재현 환경은 현재 NumPy 2.5.5/OpenCV 4.14.0을 요구하는 manifest와 로컬 wheel 해시 목록으로 보존되어 있다. `config/requirements/mujoco.txt:3`의 범위 지정은 새 캐시에서 동일 버전을 고정하지 않으므로 환경을 옮길 때 `.cache/downloads/mujoco-cp312/SHA256SUMS`와 해당 wheel을 같이 보존하거나 정확한 버전 lock을 추가하는 편이 좋다. 현재 캐시만으로 재설치하는 경로는 있다.

현재 writer가 끝난 뒤 기존 흑백 데이터를 **누적 3,000장**으로 늘리는 예시는 다음과 같다. 감사에서는 실행하지 않았다. 이미 3,000장을 넘겼다면 더 큰 목표를 정해야 한다.

```bash
bash src/robot1/scripts/prepare_mujoco.sh live --count 3000 --variants 10 --seed 20261202 --shard-size 1 --workers 1 --out output/datasets/mujoco/live_bw
```

10만 장 이상은 위 live 실행과 분리한 새 output root에서 headless 대량 생성으로 계획하는 것을 권장한다. 현재 수집이 진행 중인 동안 원본 root에 새 writer를 실행하지 않는다.
