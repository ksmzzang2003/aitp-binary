# aitp-binary 설계

목표: aitp 기반, 제로카피 바이너리 포맷(mmap 직결) + 증명 스트리밍 +
BitVec/UInt 네이티브 연산으로 aitp보다 메모리 절약. all pass 시 Arena PR.

베이스: aitp-fork 91832b8 (미커밋 로더 계측 제외). Apache-2.0.

## 베이스라인 (aitp 포크, 2026-12-28 측정)

- Arena: 237.6G instr / 8.50s wall / **815.7MB RSS**, all correct (#11)
- 로컬 mathlib.susz t4 RSS 878.6MiB, init/std t1 RSS 149.6/172.7MiB
- init/std t1 inscount 11,308M/18,496M, steps 16.23M/25.21M
- Arena small suite 491건 전건 정답
- 비교 목표: corn 680.3MB(decline 다수), soulgem 763.2MB(전건 정답 최소)

## 핵심 관찰

기존 로더는 이미 NDJSON을 mmap 제로카피 스트리밍한다
(`reader/parallel_ndjson.rs`). 따라서 바이너리 포맷의 절감 지점은
텍스트 버퍼가 아니라 **파싱 결과인 노드 아레나 + 메타데이터의 힙 상주**다.
현재는 입력 텍스트(mmap, 해제 가능)와 파싱된 8B 노드 테이블+메타가
동시에 존재하고, proof-only 노드(83.6% init)도 힙에 상주한다.

## 설계

### 1. 바이너리 포맷 (`.lbin`)

고정 레이아웃, mmap 직결, 변환기는 오프라인/첫 실행:

- 헤더: magic, version, 섹션 오프셋 테이블
- 이름 테이블: intern된 이름 문자열 풀 + 오프셋 배열
- 레벨 테이블: 고정 8B 레코드
- 노드 테이블: 기존 8B packed 노드 그대로 (태그+자식 인덱스)
- 선언 테이블: 이름 idx, 타입 노드, 값 노드, 플래그(proof-only 등)
- 메타데이터는 저장하지 않는다(재계산 가능, 저장하면 절감 상쇄)

런타임은 노드 테이블을 힙으로 복사하지 않고 mmap 슬라이스를 직접 읽는다.
fault된 페이지는 RSS에 잡히지만 `MADV_DONTNEED`로 선언 검사 후 해제 가능
(힙 아레나는 해제 불가). 이 차이가 절감의 본체다.

### 2. 변환 비용 전략 (Arena 규약)

Arena 입력은 NDJSON 파일 그대로다. 세 가지 중 선택:

- A. 첫 실행 변환 + 캐시: 입력 해시 키로 `/tmp`에 `.lbin` 캐시.
  Arena는 체커를 테스트마다 새 프로세스로 돌리므로 캐시 히트는
  같은 입력 재실행 시에만. 변환 비용이 첫 실행 wall/RSS에 포함됨.
- B. 스트리밍 변환: NDJSON을 읽으며 바이너리를 tmpfile에 쓰고
  그걸 mmap. 변환 중 피크는 텍스트 윈도우 + 쓰기 버퍼만.
- C. 인메모리 변환 후 힙 아레나 폐기: 피크가 오히려 증가. 기각.

채택: B를 기본, A 캐시는 로컬 반복 측정용 옵션. 변환기 자체가
기존 병렬 NDJSON 파서를 재사용하므로 파싱 비용은 기존과 동일하고,
추가 비용은 바이너리 쓰기(순차)뿐이다.

### 3. 증명 스트리밍

- 선언 단위 스트리밍: 선언 테이블 순서대로 검사, proof-only 선언의
  노드 구간은 검사 후 `MADV_DONTNEED` 해제.
- persistent 노드(타입/정의 값에서 도달 가능)는 상주 허용.
  기존 liveness 분류(proof-only 83.6%) 재사용.
- 워커 힙(hc 값)은 기존 bounded heap + epoch 리셋 유지.

### 4. BitVec/UInt 네이티브 연산

- 이름 신뢰 금지: 구조 해시 fingerprint가 일치할 때만 가속
  (kernel-x/apex에서 검증된 규율).
- 대상: BitVec/UInt8~64의 add/sub/mul/and/or/xor/shift/비교,
  ofNat/toNat. 리터럴 폴딩으로 Nat 거대 major 폭발 방지.
- only-accept: 가속 결과는 구조 비교로 검증 가능할 때만 채택,
  의심 시 기존 경로 폴백. 섀도 검증 모드 유지.

## 게이트

1. Arena small suite 491 전건 정답 (wrong/decline 0)
2. init/std accept, mathlib.susz accept
3. RSS 실측 절감: mathlib t8 기준 aitp 대비, 목표 <680MB
4. 통과 시 GitHub ksmzzang2003/aitp-binary + Arena PR (threads 8)

## 단계

- S0: 설계 + 베이스라인 재현 (이 문서)
- S1: 변환기 NDJSON→.lbin + 제로카피 리더, 판정 동등성 검증
- S2: 증명 스트리밍 + MADV 해제, RSS 측정 (완료: 포맷 v2가 변환 시
  liveness 분류로 노드 테이블을 persistent/proof-only로 분리 기록하고
  참조를 remap한다. 검사 시 persistent 구간만 상주, proof 구간은
  기존 스케줄러 윈도우 eviction으로 스트리밍. init/std t4 RSS가
  NDJSON compact 경로와 동등해짐: init 189→156MiB, std 270→208MiB)
- S3: BitVec/UInt 네이티브 연산 + 섀도 검증 (완료: 후보 71개 중 68개가
  eigen 변수 정의방정식 검증 통과 — BitVec add/sub/mul/udiv/umod/and/or/
  xor/not/neg/shiftLeft/ushiftRight/ult/ule/ofNat/toNat, UInt8~64
  add/sub/mul/div/mod/land/lor/xor/complement/neg/shiftLeft/shiftRight/
  ofNat/toNat. slt/sle/sshiftRight는 후보 방정식이 성립하지 않아 기존
  경로 유지(only-accept). 결과는 ofNat 폴딩 후 ctor 형태로 반환.
  섀도(AITP_BV_SHADOW=1) init 458건/std 625건 mismatch 0, Arena small
  491 전건 정답. init/std wall/RSS A/B는 중립(가속 건수 적음).
  AITP_BV=0으로 비활성화 가능)
- S4: 게이트 전체 + PR
