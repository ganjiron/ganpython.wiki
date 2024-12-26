Self-Attention의 정의와 응용: 기초부터 고급까지 코드 중심으로 설명

1. Self-Attention의 기초

Self-Attention은 입력 데이터의 각 요소가 동일한 입력의 다른 모든 요소와의 관계(유사성)를 계산하여 중요도를 학습하는 메커니즘입니다. 이는 시퀀스 데이터(예: 텍스트, 시간 시리즈)에서 특히 유용하며, Transformer 모델의 핵심 구성 요소로 사용됩니다.

수학적 정의

입력 시퀀스 ￼에 대해:
	1.	Query (￼), Key (￼), **Value (￼)**를 생성:
￼
여기서 ￼는 학습 가능한 가중치 행렬입니다.
	2.	**유사성(Attention Score)**를 계산:
￼
￼: Key 벡터의 차원 (스케일링 용도).
	3.	Softmax로 가중치 계산:
￼

2. Self-Attention 구현 (PyTorch)

아래는 간단한 Self-Attention 메커니즘을 구현한 코드입니다:

import torch
import torch.nn as nn
import torch.nn.functional as F

class SelfAttention(nn.Module):
    def __init__(self, embed_dim):
        super(SelfAttention, self).__init__()
        self.query = nn.Linear(embed_dim, embed_dim)
        self.key = nn.Linear(embed_dim, embed_dim)
        self.value = nn.Linear(embed_dim, embed_dim)
        self.scale = torch.sqrt(torch.FloatTensor([embed_dim]))

    def forward(self, x):
        # Query, Key, Value 계산
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)
        
        # Attention Score 계산
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        attn_weights = F.softmax(attn_scores, dim=-1)
        
        # Weighted Sum
        output = torch.matmul(attn_weights, V)
        return output, attn_weights

# 테스트
embed_dim = 8
seq_len = 5
x = torch.rand((1, seq_len, embed_dim))  # (batch_size, seq_len, embed_dim)

self_attention = SelfAttention(embed_dim)
output, attn_weights = self_attention(x)

print("Output Shape:", output.shape)  # (1, seq_len, embed_dim)
print("Attention Weights Shape:", attn_weights.shape)  # (1, seq_len, seq_len)

3. Self-Attention의 주요 사용 사례

(1) Transformer

Transformer 구조에서 Self-Attention은 시퀀스 간 관계를 학습하는 데 핵심 역할을 합니다.
	•	코드 예시 (간단한 Transformer 블록):

class TransformerBlock(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super(TransformerBlock, self).__init__()
        self.attention = nn.MultiheadAttention(embed_dim, num_heads)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.ReLU(),
            nn.Linear(embed_dim * 4, embed_dim)
        )

    def forward(self, x):
        # Self-Attention
        attn_output, _ = self.attention(x, x, x)
        x = self.norm1(x + attn_output)  # Residual Connection

        # Feed-Forward Network
        ffn_output = self.ffn(x)
        x = self.norm2(x + ffn_output)  # Residual Connection
        return x

(2) BERT (Text Encoding)

BERT는 Self-Attention을 활용하여 문맥 정보를 학습합니다. 입력 시퀀스의 각 단어가 다른 단어들과의 관계를 통해 문맥 정보를 캡처합니다.
	•	코드 예시 (BERT 입력 준비 및 학습):

from transformers import BertModel, BertTokenizer

tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
model = BertModel.from_pretrained("bert-base-uncased")

# 입력 문장
sentence = "Self-attention is widely used in AI."
inputs = tokenizer(sentence, return_tensors="pt")

# BERT 출력
outputs = model(**inputs)
print("Last Hidden State Shape:", outputs.last_hidden_state.shape)

(3) Vision Transformer (ViT)

Self-Attention은 이미지 데이터를 처리하는 Vision Transformer에서도 사용됩니다. 이미지 패치를 토큰화하여 입력으로 사용합니다.
	•	코드 예시 (ViT 블록):

from torchvision.models.vision_transformer import vit_b_16

model = vit_b_16(pretrained=True)
image = torch.rand((1, 3, 224, 224))  # (batch_size, channels, height, width)
output = model(image)

print("Output Shape:", output.shape)  # (batch_size, num_classes)

4. Self-Attention의 장단점

장점
	•	문맥 학습: 시퀀스 데이터에서 관계를 효과적으로 학습.
	•	병렬 처리: RNN과 달리 입력 데이터 전체를 한 번에 처리 가능.
	•	확장성: 텍스트, 이미지, 시계열 데이터 등 다양한 데이터 유형에 적용 가능.

단점
	•	계산 복잡도: ￼, 시퀀스 길이가 길수록 메모리 및 계산 비용 증가.
	•	데이터 요구량: 효과적인 학습을 위해 대규모 데이터 필요.

5. 최적화된 Variants

(1) Multi-Head Attention

여러 Attention Head를 사용해 다양한 관계를 학습.

(2) Sparse Attention

길이가 긴 시퀀스 데이터를 효율적으로 처리하기 위해 일부 연결만 계산.

(3) Linear Attention

Self-Attention의 계산 복잡도를 줄여 더 빠르게 학습.

결론

Self-Attention은 텍스트, 이미지, 음성 등 다양한 분야에서 핵심 역할을 하고 있습니다. Transformer 구조를 기반으로 최신 AI 모델에서 널리 활용되며, PyTorch를 통해 직접 구현하거나 사전 학습 모델을 사용하는 방식으로 적용 가능합니다. 추가적인 코드나 구현 예시가 필요하면 알려주세요!