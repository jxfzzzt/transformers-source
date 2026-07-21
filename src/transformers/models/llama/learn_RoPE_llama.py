"""用一个极小的例子学习 Llama 中的 RoPE（旋转位置编码）。

这个脚本不需要下载任何模型权重。它会：

1. 构造形状为 ``[batch, heads, seq_len, head_dim]`` 的 Query/Key；
2. 调用 ``modeling_llama.py`` 中真正的 ``LlamaRotaryEmbedding``；
3. 把 RoPE 的每一步手工展开，并与源码结果比较；
4. 打印适合单步调试的中间张量。

在仓库根目录运行：

    PYTHONPATH=src python -m transformers.models.llama.learn_RoPE_llama

进入 Python 调试器（停在调用源码实现之前）：

    PYTHONPATH=src python -m transformers.models.llama.learn_RoPE_llama --debug

进入 pdb 后，可以先输入下面的命令，在源码的关键函数处设置断点：

    b LlamaRotaryEmbedding.forward
    b apply_rotary_pos_emb
    c
"""

import argparse

import torch

from transformers.models.llama.configuration_llama import LlamaConfig
from transformers.models.llama.modeling_llama import (
    LlamaRotaryEmbedding,
    apply_rotary_pos_emb,
    rotate_half,
)


def print_tensor(name: str, tensor: torch.Tensor) -> None:
    """统一打印张量名称、形状和数值，便于对照每个中间步骤。"""
    print(f"\n{name}: shape={tuple(tensor.shape)}")
    print(tensor)


def main(debug: bool = False) -> None:
    torch.set_printoptions(precision=6, sci_mode=False, linewidth=120)

    # 为了让数值和形状容易观察，这里使用一个“迷你 Llama”配置。
    # hidden_size / num_attention_heads = 8 / 2 = 4，所以每个注意力头的维度 head_dim=4。
    # RoPE 在每个注意力头内部进行旋转，而不是在整个 hidden_size=8 上一起旋转。
    config = LlamaConfig(
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=16,
        rope_theta=10_000.0,
    )
    batch_size, num_heads, seq_len, head_dim = 2, 2, 16, config.head_dim

    # position_ids 表示序列中每个 token 的绝对位置。
    # 第 0 个位置对应旋转角 0，因此该位置经过 RoPE 后不会改变。
    position_ids = torch.arange(seq_len).unsqueeze(0)

    # 用连续数构造 Q/K，固定数据比随机数据更适合逐项观察。
    # K 采用与 Q 不同的缩放，使我们可以确认同一组旋转角被同时作用在 Q 和 K 上。
    query = torch.arange(
        batch_size * num_heads * seq_len * head_dim, dtype=torch.float32
    ).reshape(batch_size, num_heads, seq_len, head_dim) / 10
    key = query * 0.5 + 1.0

    # LlamaRotaryEmbedding 本身只根据 position_ids 生成 cos/sin；
    # 参数 x 主要用于确定 device 和 dtype。
    rotary_embedding = LlamaRotaryEmbedding(config=config)
    rotary_embedding.eval()

    print("=== 1. 输入 ===")
    print(f"head_dim = {head_dim}, position_ids = {position_ids.tolist()}")
    print_tensor("query", query)

    with torch.no_grad():
        # 源码对应：LlamaRotaryEmbedding.forward。
        cos, sin = rotary_embedding(query, position_ids)

        # 源码对应：apply_rotary_pos_emb。
        query_rope, key_rope = apply_rotary_pos_emb(query, key, cos, sin)

    print("\n=== 2. LlamaRotaryEmbedding 生成旋转角 ===")
    print_tensor("inv_freq", rotary_embedding.inv_freq)

    # 默认 RoPE 的公式：inv_freq[i] = 1 / theta ** (2i / head_dim)。
    # head_dim=4 时，inv_freq=[1, 0.01]；不同维度以不同速度旋转。
    manual_inv_freq = 1.0 / (
        config.rope_theta
        ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    )
    # 外积把“位置”与“频率”组合起来：freqs[b, position, i] = position * inv_freq[i]。
    freqs = position_ids.to(torch.float32).unsqueeze(-1) * manual_inv_freq

    # Llama 当前实现使用 cat((freqs, freqs))，因此维度 0/2 使用相同角度，1/3 使用相同角度。
    angles = torch.cat((freqs, freqs), dim=-1)
    manual_cos = angles.cos()
    manual_sin = angles.sin()

    print_tensor("freqs = position_ids * inv_freq", freqs)
    print_tensor("angles = cat([freqs, freqs])", angles)
    print_tensor("cos", cos)
    print_tensor("sin", sin)

    print("\n=== 3. rotate_half 与旋转公式 ===")
    # 对 [x0, x1, x2, x3]，rotate_half 得到 [-x2, -x3, x0, x1]。
    # 这说明配对的是 (x0, x2) 和 (x1, x3)，不是相邻维度。
    query_rotated_half = rotate_half(query)
    print_tensor("rotate_half(query)", query_rotated_half)

    # cos/sin 的形状是 [batch, seq_len, head_dim]，增加 heads 这一维后即可广播到 Q/K。
    cos_for_heads = manual_cos.unsqueeze(1)
    sin_for_heads = manual_sin.unsqueeze(1)
    manual_query_rope = query * cos_for_heads + query_rotated_half * sin_for_heads
    manual_key_rope = key * cos_for_heads + rotate_half(key) * sin_for_heads

    print_tensor("query * cos", query * cos_for_heads)
    print_tensor("rotate_half(query) * sin", query_rotated_half * sin_for_heads)
    print_tensor("query_rope（两项相加）", query_rope)

    # 源码实现和手工计算必须一致；断言失败说明某一步的形状或公式理解有误。
    torch.testing.assert_close(rotary_embedding.inv_freq, manual_inv_freq)
    torch.testing.assert_close(cos, manual_cos)
    torch.testing.assert_close(sin, manual_sin)
    torch.testing.assert_close(query_rope, manual_query_rope)
    torch.testing.assert_close(key_rope, manual_key_rope)

    # 二维旋转不会改变每个 token、每个 head 的 L2 范数，
    # 这是检查 RoPE 是否正确的一个直观性质。
    torch.testing.assert_close(
        torch.linalg.vector_norm(query, dim=-1), torch.linalg.vector_norm(query_rope, dim=-1)
    )
    print("\n验证通过：手工公式与 modeling_llama.py 一致，且旋转前后的 L2 范数不变。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="逐步学习 Llama RoPE")
    parser.add_argument("--debug", action="store_true", help="调用源码实现前进入 pdb")
    args = parser.parse_args()
    main(debug=args.debug)
