Contrastive Loss는 머신 러닝, 특히 딥 러닝에서 두 샘플 간의 유사성을 학습하기 위해 사용되는 손실 함수입니다. 주로 쌍(pair)을 이루는 데이터를 다룰 때 사용됩니다. 이 함수는 두 샘플이 “비슷한지” 또는 “다른지”에 따라 손실을 계산하여, 모델이 유사성 혹은 차이점을 잘 학습하도록 합니다.

수학적 정의

Contrastive Loss는 두 샘플의 거리(주로 임베딩 공간에서의 거리)를 기반으로 정의됩니다. 손실 함수는 다음과 같이 표현됩니다:

￼

여기서:
	•	￼: 두 샘플이 비슷하면 ￼, 다르면 ￼
	•	￼: 두 샘플 간의 거리 (보통 유클리드 거리)
	•	￼: margin (거리 기준, 서로 다른 샘플이 얼마나 떨어져야 하는지를 정의)
	•	￼: 모델의 파라미터

핵심 아이디어
	1.	비슷한 샘플 (￼):
두 샘플 간의 거리를 최소화하려고 합니다. 즉, ￼가 작아지도록 학습합니다.
￼
	2.	다른 샘플 (￼):
두 샘플 간의 거리가 margin ￼ 이상 떨어지도록 학습합니다. ￼보다 가까워지면 페널티가 부여됩니다.
￼

사용 사례

Contrastive Loss는 다음과 같은 작업에서 주로 사용됩니다:
	1.	Siamese Networks:
두 입력 샘플 간의 유사성을 학습하는 네트워크 구조. 얼굴 인증, 필기체 비교 등에 사용됩니다.
	2.	Metric Learning:
데이터를 임베딩 공간에 매핑하면서 유사한 샘플은 가까이, 다른 샘플은 멀리 배치하도록 학습.
	3.	추천 시스템:
유사한 항목(예: 상품, 사용자 프로필)을 가까운 임베딩으로 학습.
	4.	이미지 검색:
이미지 간 유사성을 학습하여 검색 성능을 향상.

코드 예시 (PyTorch)

import torch
import torch.nn as nn
import torch.nn.functional as F

class ContrastiveLoss(nn.Module):
    def __init__(self, margin=1.0):
        super(ContrastiveLoss, self).__init__()
        self.margin = margin

    def forward(self, output1, output2, label):
        # 유클리드 거리 계산
        euclidean_distance = F.pairwise_distance(output1, output2)
        
        # Contrastive Loss 계산
        loss = torch.mean(
            (1 - label) * torch.pow(euclidean_distance, 2) +  # Similar pairs
            label * torch.pow(torch.clamp(self.margin - euclidean_distance, min=0.0), 2)  # Dissimilar pairs
        )
        return loss

장단점

장점
	•	간단하고 직관적.
	•	임베딩 공간에서 유사성과 차이를 명확히 정의 가능.
	•	적은 양의 데이터로도 효과적인 학습 가능.

단점
	•	Margin ￼ 값 선택이 어렵고, 데이터에 따라 최적값이 달라짐.
	•	쌍(pair) 데이터를 구성해야 하므로, 데이터 전처리나 학습 시간이 길어질 수 있음.

Contrastive Loss는 Triplet Loss 등과 함께 딥 러닝 기반 유사성 학습에서 중요한 역할을 합니다. 추가 질문이 있으면 알려주세요!