Positional Embedding (위치 임베딩)

Positional Embedding은 Transformer 기반 모델에서 입력 데이터의 위치 정보를 인코딩하기 위한 방법입니다. Transformer는 Self-Attention 메커니즘을 기반으로 작동하며, 시퀀스 데이터의 순서 정보를 내재적으로 처리하지 못하기 때문에, **위치 정보(Position)**를 명시적으로 추가해야 합니다.

1. 왜 Positional Embedding이 필요한가?

Transformer는 입력 데이터를 처리할 때 위치에 대한 고유 정보를 학습하지 않습니다. 예를 들어:
	•	“The cat sat on the mat”와 “On the mat sat the cat”은 같은 토큰이지만 순서가 다르므로 다른 의미를 가집니다.
	•	Transformer는 위치 정보 없이 이 두 문장을 동일하게 처리합니다.

따라서 입력 토큰의 순서나 위치 정보를 추가적으로 제공해야 합니다. 이를 위해 Positional Embedding이 사용됩니다.

2. Positional Embedding의 종류

(1) 고정형 Positional Encoding (Fixed Positional Encoding)

위치를 나타내는 값을 수학적으로 계산하여 고정된 형태로 사용합니다. Vaswani 등이 제안한 Transformer 논문에서 사용된 방법입니다.

￼
￼
	•	￼: 입력 토큰의 위치
	•	￼: 임베딩 차원의 인덱스
	•	￼: 임베딩 차원

이 방법은 위치에 대한 주기적 패턴을 제공하며, 모델이 각 위치를 고유하게 식별할 수 있게 합니다.

코드 예시 (PyTorch):

import torch
import math

def positional_encoding(seq_len, embed_dim):
    pe = torch.zeros(seq_len, embed_dim)
    for pos in range(seq_len):
        for i in range(0, embed_dim, 2):
            pe[pos, i] = math.sin(pos / (10000 ** ((2 * i) / embed_dim)))
            pe[pos, i + 1] = math.cos(pos / (10000 ** ((2 * i) / embed_dim)))
    return pe

# Example
seq_len = 50
embed_dim = 512
pe = positional_encoding(seq_len, embed_dim)
print(pe.shape)  # (50, 512)

(2) 학습형 Positional Embedding (Learnable Positional Embedding)

위치를 나타내는 임베딩 벡터를 학습 가능한 파라미터로 설정합니다. 모델이 훈련 데이터를 통해 순서 정보를 직접 학습합니다.
	•	더 유연하지만, 데이터 크기에 따라 학습이 충분히 이루어지지 않을 수도 있습니다.

코드 예시 (PyTorch):

import torch
import torch.nn as nn

class LearnablePositionalEmbedding(nn.Module):
    def __init__(self, seq_len, embed_dim):
        super().__init__()
        self.positional_embedding = nn.Embedding(seq_len, embed_dim)

    def forward(self, x):
        positions = torch.arange(0, x.size(1), device=x.device).unsqueeze(0)
        return self.positional_embedding(positions)

# Example
seq_len = 50
embed_dim = 512
pos_embed = LearnablePositionalEmbedding(seq_len, embed_dim)
x = torch.randn(1, seq_len, embed_dim)  # (batch_size, seq_len, embed_dim)
output = pos_embed(x)
print(output.shape)  # (1, seq_len, embed_dim)

3. CLIP에서의 Positional Embedding

CLIP 모델에서는 텍스트와 이미지를 처리할 때 positional embedding이 다르게 활용됩니다:

텍스트 처리

텍스트 입력은 순차적인 토큰으로 이루어져 있어, Transformer를 통해 처리하기 전에 각 토큰의 위치 정보를 추가합니다. CLIP에서는 학습형 Positional Embedding을 사용합니다.

이미지 처리

이미지는 텍스트와 달리 패치(patch) 단위로 나누어지며, 각 패치의 위치 정보를 추가하기 위해 2D 형태의 Positional Embedding이 사용됩니다. Vision Transformer(ViT) 구조와 비슷합니다.

4. CLIP에서 이미지에 적용된 Positional Embedding (Vision Transformer 기반)

이미지를 패치로 나눈 후, 각 패치에 고유한 위치 정보를 추가합니다. 이는 학습형 Positional Embedding으로 구현됩니다.

코드 예시:

import torch
import torch.nn as nn

class CLIPVisionPositionalEmbedding(nn.Module):
    def __init__(self, num_patches, embed_dim):
        super().__init__()
        self.positional_embedding = nn.Parameter(torch.randn(1, num_patches + 1, embed_dim))  # +1 for CLS token

    def forward(self, x):
        return x + self.positional_embedding

# Example
num_patches = 196  # For 14x14 patches
embed_dim = 768
x = torch.randn(1, num_patches + 1, embed_dim)  # (batch_size, num_patches + 1, embed_dim)

pos_embed = CLIPVisionPositionalEmbedding(num_patches, embed_dim)
output = pos_embed(x)
print(output.shape)  # (1, 197, 768)

5. Positional Embedding의 주요 장단점

장점
	1.	위치 정보를 명시적으로 추가하여 시퀀스 데이터 처리에 적합.
	2.	학습형 Positional Embedding은 데이터에 맞게 적응 가능.
	3.	고정형 Positional Encoding은 사전 계산 가능하고 간단.

단점
	1.	고정형 Positional Encoding은 복잡한 위치 정보를 표현하기 어렵다.
	2.	학습형 Positional Embedding은 데이터 의존적이며 추가 파라미터 필요.
	3.	입력 길이가 고정되지 않으면 처리하기 어려울 수 있음.

6. 주요 사용 사례
	1.	Transformer 모델 (NLP)
	•	BERT, GPT 등 모든 Transformer 기반 모델에서 사용.
	2.	Vision Transformer (ViT)
	•	이미지 패치를 처리할 때 2D Positional Embedding 사용.
	3.	CLIP
	•	텍스트와 이미지를 공통 임베딩 공간으로 매핑할 때 위치 정보를 추가.
	4.	음성 및 시간 시리즈 데이터
	•	순서가 중요한 데이터에서 효과적으로 활용.

Positional Embedding은 CLIP뿐 아니라 대부분의 Transformer 모델에서 필수적으로 사용됩니다. CLIP에서 사용된 Positional Embedding 구현이나 관련 질문이 더 있으면 알려주세요!