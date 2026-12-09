# 원인재역 인천 1호선·수인분당선의 다음 날 승차 인원 예측 비교

원인재역에서 인천 1호선과 수인분당선의 다음 날 승차 인원을 각각 예측했다. 직전 4주 동안 예측일과 같은 요일에 기록된 승차 인원의 평균을 비교 기준으로 삼았다. 선형 회귀와 랜덤 포레스트가 이 기준보다 예측 오차를 줄이는지, 감소 폭은 두 노선에서 얼마나 다른지 살펴봤다.

## 실행

압축을 푼 뒤 `analysis.py`가 있는 폴더에서 실행한다. Python 3.11 이상을 권장하며, Python 3.12.16에서 결과를 검증했다.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe analysis.py
.\.venv\Scripts\python.exe plot_results.py
```

기존 Python 환경을 쓰는 경우에는 해당 환경에서 `python -m pip install -r requirements.txt`, `python analysis.py`, `python plot_results.py`를 차례대로 실행한다. `woninjae_analysis.ipynb`에서도 같은 분석 함수를 호출해 전처리와 평가를 따라갈 수 있다.

## 데이터 출처와 전처리

- **인천 1호선**은 인천교통공사의 일별 역별 시간대별 이용인원현황을 사용했다. 원본 76,464행에서 1호선, 역번호 3130, 원인재, 승차를 골라 시간대 20개 열을 더했다. [공공데이터포털 원본](https://www.data.go.kr/data/15159353/fileData.do)
- **수인분당선**은 서울 열린데이터광장의 지하철호선별 역별 승하차 인원 정보를 사용했다. 2025년 1월~2026년 6월 월별 파일 18개와 원본 336,952행에서 `수인선`과 `원인재`를 골라 일별 승차총승객수를 사용했다. 대다수 파일은 UTF-8이고 2025년 2월 파일은 CP949다. 월별 CSV는 필요한 네 열을 이름으로 읽는다. [서울 열린데이터광장 원본](https://data.seoul.go.kr/dataList/OA-12914/S/1/datasetView.do)
- 원인재역의 노선 연결은 [인천교통공사 역정보](https://www.ictr.or.kr/main/subway/subwayStation.do?line_no=1&station_no=130)에서 확인했다.
- `data/calendar_days.csv`에는 공휴일, 임시공휴일 및 노동절을 기록했다. 보통 토요일과 일요일은 요일 변수에서 처리했다. [공식 월력요항](https://astro.kasi.re.kr/life/post/almanac) · [2025년 1월 27일 임시공휴일](https://www.gov.kr/portal/ntcItm/111712) · [2025년 대통령 선거일](https://www.gov.kr/portal/ntcItm/115509) · [2026년 지방선거일](https://mnd.go.kr/bbs/mnd/11066/I_13195409/download.do) · [공휴일에 관한 법률](https://www.law.go.kr/LSW/lsInfoP.do?lsiSeq=285439)

두 노선에서 2025년 1월 1일~2026년 6월 30일의 546일을 맞췄다. 날짜 중복, 누락과 승차값 결측 및 음수를 검사했고, 1,092개 노선·일 기록을 확보했다.

## 실험

예측 날짜의 요일과 휴일 여부, 7·14·21·28일 전의 승차 기록을 사용했다. 4주 요일 평균은 이 네 실적을 단순 평균한 기준이다. 예측 입력을 모두 만들 수 있는 2025년 1월 29일부터 2026년 3월 31일까지 노선당 427일을 학습에 쓰고, 2026년 4월 1일부터 6월 30일까지 노선당 91일을 최종 평가에 사용했다. 평가일마다 날짜가 앞선 실제 기록을 입력으로 쓰는 하루 앞 모의 예측이며, 평가 시 모델은 고정했다.

두 노선에 지난주 같은 요일, 4주 요일 평균, 선형 회귀, 랜덤 포레스트를 적용했다. 랜덤 포레스트의 깊이와 최소 잎 표본 수는 학습 기간 안에서 56일씩 세 번 순차 검증해 골랐다. 트리 120개, 최대 깊이 8, 최소 잎 표본 3개, 난수 시드 42가 최종 설정이다. MAE는 실제와 예측의 절대 차이를 평균한 값이고 RMSE는 큰 오차에 더 민감한 지표다. 두 값 모두 단위는 명이다.

| 노선 | 4주 평균 MAE | 랜덤 포레스트 MAE | MAE 감소율 |
| --- | ---: | ---: | ---: |
| 인천 1호선 | 246.7명 | 145.2명 | 41.1% |
| 수인분당선 | 295.4명 | 228.6명 | 22.6% |

수인분당선 일반 주말 24일에는 4주 평균의 MAE가 255.9명, 랜덤 포레스트의 MAE가 285.1명이었다. 두 노선의 휴일 비교는 평가 기간에 속한 여섯 날짜를 기준으로 한다.

## 파일

- `analysis.py`, `woninjae_analysis.ipynb`는 데이터 처리와 실험의 실행 진입점이다.
- `data/raw/`에는 두 기관에서 받은 원본을 담았다.
- `results/model_metrics.csv`는 전체 성능, `results/metrics_by_day_type.csv`는 날짜 유형별 성능이다.
- `results/test_predictions.csv`에는 각 날짜의 실제 승차와 예측 결과가 있다.
- `results/calendar_sensitivity.csv`는 같은 랜덤 포레스트에서 휴일 입력을 제외한 실험을 보여 준다.
- `results/validation_settings.csv`, `results/validation_folds.csv`에는 학습 기간의 검증 기록이 있다.
- `발표_대본과_QA.md`에는 발표에서 말할 내용과 예상 질문을 담았다.
