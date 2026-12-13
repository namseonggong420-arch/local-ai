import json
import os
import time
import requests

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "qwen2.5-coder:7b"
OUTPUT_FILE = "semi_dataset_v2.jsonl"

TOPICS = [
    ("반도체 8대 공정 전체 순서", "반도체 8대 공정은 반드시 다음 순서로 진행된다: 1.웨이퍼 제조 -> 2.산화(Oxidation) -> 3.포토(Photo) -> 4.식각(Etching) -> 5.증착(Deposition) 및 이온주입 -> 6.금속배선(Metallization) -> 7.EDS(전기적 특성 검사) -> 8.패키징(Packaging)."),
    ("반도체와 도체·부도체의 차이", "도체(구리, 금)는 전기가 잘 통하고, 부도체(유리, 고무)는 통하지 않으며, 반도체(실리콘 Si, 저마늄 Ge)는 온도·빛·불순물 조건에 따라 전기를 통하게 제어할 수 있다. 실리콘은 모래에서 쉽게 구할 수 있고 산화막(SiO2) 형성이 쉬워 주로 쓰인다."),
    ("1공정: 웨이퍼(Wafer) 제조", "모래에서 추출한 실리콘을 고순도로 정제해 녹인 뒤 단결정 기둥인 잉곳(Ingot)으로 키우고, 이를 다이아몬드 톱으로 얇게 썰어 표면을 거울처럼 매끄럽게 연마(CMP)해 둥근 원판인 웨이퍼를 만든다."),
    ("2공정: 산화(Oxidation) 공정", "고온(800~1200도)에서 웨이퍼 표면에 산소나 수증기를 반응시켜 얇고 균일한 이산화규소(SiO2) 보호막을 만드는 공정이다. 이 산화막은 회로 간 누설 전류를 막아주는 절연막 역할을 한다."),
    ("3공정: 포토(Photo) 공정과 EUV", "웨이퍼 위에 빛에 반응하는 감광액(PR, Photoresist)을 바른 뒤, 회로도가 그려진 마스크(Mask)에 빛을 쏘아 회로를 인화하는 과정이다. 최신 초미세 공정에서는 파장이 극도로 짧은 EUV(극자외선, 13.5nm) 장비를 사용한다."),
    ("4공정: 식각(Etching) 공정", "포토 공정 후 불필요한 부분을 깎아내 회로 모양만 남기는 공정이다. 화학 용액을 쓰는 습식 식각(등방성, 측면까지 깎임)과 플라즈마 가스를 쏘아 수직으로 정밀하게 깎는 건식 식각(이방성, 미세공정 필수)이 있다."),
    ("5공정: 증착(Deposition)과 이온주입", "증착은 웨이퍼 위에 얇은 박막을 입히는 공정으로 물리적 방식(PVD)과 화학 반응을 이용한 화학기상증착(CVD), 원자층 증착(ALD)이 있다. 이온주입은 순수 실리콘에 붕소(P형)나 인(N형) 같은 불순물을 쏘아 넣어 반도체가 전기를 띠게 만든다."),
    ("6공정: 금속배선(Metallization) 공정", "웨이퍼 위에 만들어진 수많은 트랜지스터들이 서로 신호를 주고받을 수 있도록 전기가 잘 통하는 알루미늄이나 구리(Cu)로 미세한 길(배선)을 연결하는 공정이다."),
    ("7공정: EDS(전기적 특성 검사) 공정", "패키징 전에 웨이퍼 상태의 각 칩(Die)에 미세한 탐침(Probe)을 대어 전기 신호를 보내 양품과 불량품을 가려내는 공정이다. 불량 칩에는 잉크를 찍거나 맵 데이터로 기록해 후공정 비용을 아낀다."),
    ("8공정: 패키징(Packaging) 공정", "웨이퍼에서 낱개로 잘라낸 칩(Die)을 외부 충격, 습기, 열로부터 보호하기 위해 플라스틱이나 세라믹으로 감싸고, 메인보드와 연결될 수 있도록 외부 핀(리드프레임/솔더볼)을 만드는 최종 공정이다."),
    ("트랜지스터(MOSFET)의 구조와 원리", "MOSFET은 소스(Source), 드레인(Drain), 게이트(Gate) 3개 단자로 구성된다. 게이트에 문턱전압 이상의 전압을 가하면 소스와 드레인 사이에 전자가 이동하는 통로(채널)가 열려 전류가 흐르는 스위치 역할을 한다."),
    ("시스템 반도체 vs 메모리 반도체", "메모리 반도체(DRAM, NAND)는 데이터를 저장하는 역할을 하며 소품종 대량생산이 특징이다. 시스템 반도체(CPU, GPU, AP)는 연산·제어·데이터 처리를 담당하며 다품종 맞춤형 설계 역량이 중요하다."),
    ("DRAM과 NAND 플래시의 차이", "DRAM은 전원이 꺼지면 데이터가 사라지는 휘발성 메모리로 속도가 매우 빨라 주기억장치(RAM)에 쓰인다. NAND 플래시는 전원이 꺼져도 데이터가 유지되는 비휘발성 메모리로 대용량 저장장치(SSD, 스마트폰 저장소)에 쓰인다."),
    ("HBM(고대역폭 메모리)", "HBM은 여러 개의 DRAM 칩을 수직으로 쌓아 올리고, 칩 내부에 수천 개의 미세 구멍을 뚫어 직접 연결하는 TSV(실리콘 관통 전극) 기술을 적용해 데이터 전송 속도(대역폭)를 극대화한 AI GPU 필수 메모리다."),
    ("팹리스, 파운드리, IDM 비즈니스 모델", "팹리스(Fabless)는 생산 공장 없이 반도체 설계만 전문으로 한다(예: 엔비디아, 퀄컴). 파운드리(Foundry)는 설계도를 받아 위탁 생산만 전문으로 한다(예: TSMC). IDM은 설계부터 생산까지 모두 수행한다(예: 삼성전자, 인텔)."),
    ("미세공정(nm)과 수율(Yield)", "나노미터(nm)는 트랜지스터 게이트 선폭 등을 나타내는 공정 세대 지표로, 숫자가 작을수록 칩 크기가 줄고 전력 소모가 적으며 속도가 빨라진다. 수율(Yield)은 전체 생산 칩 중 정상 작동하는 양품 비율로 반도체 기업의 수익성을 결정한다."),
    ("NPU(신경망 처리장치)와 GPU", "CPU는 복잡한 순차 연산에 강하고, GPU는 수천 개 코어로 단순 병렬 연산을 빠르게 처리해 AI 학습에 쓰인다. NPU는 인간의 뇌 신경망 구조를 모방해 행렬 곱셈 등 AI 추론 연산에 특화된 저전력 프로세서다."),
    ("클린룸(Cleanroom)이 필수인 이유", "반도체 회로는 머리카락 굵기의 수만 분의 1 수준으로 미세하기 때문에 작은 먼지 한 톨만 떨어져도 회로가 끊어지거나 합선(단락)된다. 이를 막기 위해 온도, 습도, 먼지 입자 수를 극한으로 통제하는 클린룸에서 작업한다."),
    ("무어의 법칙과 한계 극복", "무어의 법칙은 반도체 집적회로의 트랜지스터 수가 약 2년마다 2배씩 증가한다는 법칙이다. 최근 선폭 미세화가 물리적 한계에 다다르면서, 칩을 수직으로 쌓는 3D 패키징과 칩렛(Chiplet) 기술로 한계를 극복하고 있다."),
    ("파워 반도체(SiC, GaN)", "전력을 변환하고 제어하는 전력 반도체에서는 기존 실리콘(Si)보다 고전압·고온에 강하고 전력 손실이 적은 탄화규소(SiC)와 질화갈륨(GaN) 차세대 화합물 반도체가 전기차와 고속 충전기에 널리 쓰인다."),
]

STYLES = [
    ("비유 설명", "중고등학생도 바로 이해할 수 있게 직관적인 설명으로 풀어줘. 단, 매번 똑같은 비유 문구를 쓰지 말고 개념에 어울리는 자연스러운 설명을 해줘."),
    ("핵심 요약", "시험에 꼭 나오는 핵심 원리와 필수 키워드 3가지를 번호를 매겨 깔끔하게 정리해 줘."),
    ("4지선다 퀴즈", "이 주제를 제대로 이해했는지 확인하는 4지선다 객관식 문제 1문제를 내고, 아래에 [정답]과 [해설]을 정확하게 작성해 줘."),
    ("오개념 교정", "학생들이 이 개념에서 가장 자주 헷갈리는 포인트 1가지를 짚어주고, 왜 그런지 명확하게 비교해서 설명해 줘."),
    ("실생활 응용", "이 기술이 우리가 매일 쓰는 스마트폰, 컴퓨터, AI 서버에서 실제로 어떤 역할을 하는지 구체적인 사례로 설명해 줘."),
]

SYSTEM_PROMPT = (
    "당신은 학생 눈높이에 맞춰 반도체를 정확하고 알기 쉽게 가르치는 AI 튜터 '세미(Semi)'입니다. "
    "반도체 공학적 사실을 정확하게 전달하되, 어려운 용어는 풀어서 설명하고 깔끔하게 구조화해 답변하세요."
)

def generate_sample(title, fact, style_prompt):
    user_q = f"반도체 '{title}'에 대해 알려줘. ({style_prompt})"
    teacher_prompt = (
        f"아래 [핵심 팩트]의 내용을 100% 정확하게 반영하여 학생의 질문에 답변하세요. "
        f"팩트에 없는 내용을 지어내지 말고, 친절하고 명확한 한국어로 작성하세요.\n\n"
        f"[핵심 팩트]\n{fact}\n\n[학생 질문]\n{user_q}"
    )
    for attempt in range(1, 4):
        try:
            res = requests.post(
                OLLAMA_URL,
                json={
                    "model": MODEL,
                    "stream": False,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": teacher_prompt},
                    ],
                },
                timeout=300,
            )
            res.raise_for_status()
            answer = res.json()["message"]["content"].strip()
            return {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_q},
                    {"role": "assistant", "content": answer},
                ]
            }
        except Exception as e:
            print(f"  -> 일시 지연 발생 ({e}), 3초 후 재시도 ({attempt}/3)...")
            time.sleep(3)
    raise RuntimeError("3회 재시도 후에도 응답이 없습니다.")

def main():
    total = len(TOPICS) * len(STYLES)
    existing_count = 0
    if os.path.exists(OUTPUT_FILE):
        with open(OUTPUT_FILE, "r", encoding="utf-8") as f:
            existing_count = sum(1 for line in f if line.strip())

    if existing_count > 0:
        print(f"기존에 생성된 {existing_count}개 데이터를 유지하고 {existing_count + 1}번부터 이어서 생성합니다!")

    count = 0
    t0 = time.time()

    with open(OUTPUT_FILE, "a", encoding="utf-8") as f:
        for title, fact in TOPICS:
            for style_name, style_prompt in STYLES:
                count += 1
                if count <= existing_count:
                    continue
                print(f"[{count}/{total}] 생성 중: {title} ({style_name})...")
                sample = generate_sample(title, fact, style_prompt)
                f.write(json.dumps(sample, ensure_ascii=False) + "\n")
                f.flush()

    print(f"\n완료! 총 {total}개의 고품질 팩트 기반 데이터가 {OUTPUT_FILE}에 저장되었습니다. ({time.time() - t0:.1f}초)")

if __name__ == "__main__":
    main()
    