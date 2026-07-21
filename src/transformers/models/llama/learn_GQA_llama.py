"""用一个极小的例子学习 Llama / Qwen3 中的 GQA（分组查询注意力）。

本脚本聚焦 ``modeling_llama.py`` 中 ``LlamaAttention`` 的前向流程，重点观察 GQA：
Query 头多、Key/Value 头少，靠 ``repeat_kv`` 把 K/V “复制”到与 Q 相同的头数，
再做标准的缩放点积注意力。它会：

1. 抄一份（等比例缩小的）Qwen3 配置，构造 ``[batch_size, seq_len, hidden_size]`` 的输入；
2. 调用源码里真正的 ``LlamaAttention.forward``；
3. 把前向的每一步（投影 -> 拆头 -> RoPE -> repeat_kv -> 打分 -> 掩码 -> softmax -> 加权求和 -> 输出投影）
   手工展开，并与源码结果 ``assert_close`` 对比；
4. 单独验证 ``repeat_kv`` 的“复制映射”，并对比 MHA / GQA / MQA 的 KV Cache 大小。

关于配置：Qwen3 全系的 KV 头都远少于 Q 头，例如 Qwen3-8B 是 32 个 Q 头 / 8 个 KV 头 = 4 组。
本脚本用 8 / 2 = 4 组，保持与 Qwen3-8B 相同的“组数（n_rep）”，只是把绝对头数缩小到能直接打印。

注意：Qwen3 的注意力相比 Llama 多了 QK-Norm（对每个头的 q、k 各做一次 RMSNorm），
并且去掉了 QKV bias；但 GQA 的核心机制（分组共享 + repeat_kv）与 Llama 完全一致，
所以这里直接调试 ``LlamaAttention`` 来理解 GQA 就够了。

在仓库根目录运行：

    PYTHONPATH=src python -m transformers.models.llama.learn_GQA_llama

进入 Python 调试器（停在调用源码实现之前）：

    PYTHONPATH=src python -m transformers.models.llama.learn_GQA_llama --debug

进入 pdb 后，可输入下面的命令，在源码关键位置设断点：

    b LlamaAttention.forward
    b repeat_kv
    c
"""

import argparse
import math

import torch

from transformers.models.llama.configuration_llama import LlamaConfig
from transformers.models.llama.modeling_llama import (
    LlamaAttention,
    LlamaRotaryEmbedding,
    apply_rotary_pos_emb,
    repeat_kv,
)


def print_tensor(name: str, tensor: torch.Tensor) -> None:
    """统一打印张量名称、形状和数值，便于对照每个中间步骤。"""
    print(f"\n{name}: shape={tuple(tensor.shape)}")
    print(tensor)


def build_causal_mask(seq_len: int, dtype: torch.dtype) -> torch.Tensor:
    """构造 4D 加性因果掩码，形状 [1, 1, seq_len, seq_len]。

    做法与 ``LlamaModel._prepare_4d_causal_attention_mask_with_cache_position`` 一致：
    上三角（未来位置）填 -inf，对角线及以下填 0；softmax 前相加即可屏蔽未来 token。
    """
    min_dtype = torch.finfo(dtype).min
    mask = torch.full((seq_len, seq_len), fill_value=min_dtype, dtype=dtype)
    mask = torch.triu(mask, diagonal=1)
    return mask[None, None, :, :]


def main(debug: bool = False) -> None:
    torch.set_printoptions(precision=4, sci_mode=False, linewidth=160)
    torch.manual_seed(0)

    # Qwen3 配置：核心是 num_attention_heads / num_key_value_heads 这一 GQA 比例。
    # hidden_size = num_attention_heads * head_dim = 8 * 4 = 32，因此 head_dim = 4。
    # rope_theta 沿用 Qwen3 的 1e6（Llama-2 默认是 1e4），attention_bias=False 也与 Qwen3 一致。
    config = LlamaConfig(
        hidden_size=4096,
        intermediate_size=16384,
        num_hidden_layers=1,
        num_attention_heads=32,
        num_key_value_heads=8,
        max_position_embeddings=4096,
        rope_theta=1_000_000.0,
        attention_bias=False,
        attention_dropout=0.0,
    )

    batch_size, seq_len = 3, 12
    num_heads = config.num_attention_heads
    num_kv_heads = config.num_key_value_heads
    head_dim = config.head_dim
    n_rep = num_heads // num_kv_heads  # 即 LlamaAttention.num_key_value_groups

    print("\n=== 1. Qwen3 配置与输入 ===")
    print(
        f"hidden_size={config.hidden_size}, num_heads(Q)={num_heads}, "
        f"num_kv_heads(K/V)={num_kv_heads}, head_dim={head_dim}, n_rep(组数)={n_rep}"
    )

    # 标准输入形状 [batch_size, seq_len, hidden_size]。用连续数构造，便于逐项观察。
    hidden_states = (
            torch.arange(batch_size * seq_len * config.hidden_size, dtype=torch.float32).reshape(
                batch_size, seq_len, config.hidden_size
            )
            / 100.0
    )
    print_tensor("hidden_states", hidden_states)

    # 每个 token 的绝对位置，供 RoPE 生成 cos/sin。
    position_ids = torch.arange(seq_len).unsqueeze(0)

    # RoPE 的 cos/sin 在整个模型内共享，这里预先算好并作为 position_embeddings 传入，
    # 以避开 LlamaAttention.forward 里“未来将移除 position_ids”的弃用告警。
    rotary_emb = LlamaRotaryEmbedding(config=config)
    rotary_emb.eval()

    # eager 版注意力：LlamaAttention 本身就是 attn_implementation="eager" 的实现。
    attn = LlamaAttention(config=config, layer_idx=0)
    attn.eval()

    # 4D 因果掩码，让第 i 个 token 只能看到 <= i 的 token（自回归）。
    causal_mask = build_causal_mask(seq_len, hidden_states.dtype)

    with torch.no_grad():
        position_embeddings = rotary_emb(hidden_states, position_ids)

    with torch.no_grad():
        # 源码对应：LlamaAttention.forward。output_attentions=True 便于取出注意力权重比对。
        attn_output, attn_weights, _ = attn(
            hidden_states=hidden_states,
            attention_mask=causal_mask,
            position_ids=position_ids,
            past_key_value=None,
            output_attentions=True,
            use_cache=False,
            position_embeddings=position_embeddings,
        )

    print("\n=== 2. 手工展开 LlamaAttention.forward 的每一步 ===")
    with torch.no_grad():
        # --- 2.1 三个投影：注意 Q 与 K/V 的输出维度不同（GQA 的起点）---
        # q_proj: hidden -> num_heads*head_dim ；k/v_proj: hidden -> num_kv_heads*head_dim（更小）。
        query = attn.q_proj(hidden_states)
        key = attn.k_proj(hidden_states)
        value = attn.v_proj(hidden_states)
        print_tensor("q_proj(hidden) 输出", query)  # 最后一维 = 8*4 = 32
        print_tensor("k_proj(hidden) 输出", key)  # 最后一维 = 2*4 = 8（比 Q 小 n_rep 倍）

        # --- 2.2 拆成多头：[b, seq, heads, head_dim] -> [b, heads, seq, head_dim] ---
        query = query.view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, seq_len, num_kv_heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, seq_len, num_kv_heads, head_dim).transpose(1, 2)
        print_tensor("query 拆头后", query)  # [1, 8, 4, 4]
        print_tensor("key 拆头后（头数只有 Q 的一半）", key)  # [1, 2, 4, 4]

        # --- 2.3 对 Q、K 施加 RoPE（V 不加）---
        cos, sin = position_embeddings
        query, key = apply_rotary_pos_emb(query, key, cos, sin)

        # --- 2.4 GQA 核心：repeat_kv 把 K/V 复制到与 Q 相同的头数 ---
        # 这里没有用 KV Cache（past_key_value=None），所以直接进入 repeat_kv。
        key_repeated = repeat_kv(key, n_rep)
        value_repeated = repeat_kv(value, n_rep)
        print_tensor("repeat_kv 后的 key（头数扩回 8）", key_repeated)  # [1, 8, 4, 4]

        # repeat_kv 等价于 torch.repeat_interleave（相邻复制），验证复制映射：
        key_interleave = torch.repeat_interleave(key, repeats=n_rep, dim=1)
        torch.testing.assert_close(key_repeated, key_interleave)
        print("\nrepeat_kv 的复制映射（哪个 Q 头共享哪个 KV 头）：")
        for q_head in range(num_heads):
            print(f"  query head {q_head}  <-  kv head {q_head // n_rep}")

        # --- 2.5 缩放点积打分 + 因果掩码 + softmax ---
        attn_scores = torch.matmul(query, key_repeated.transpose(2, 3)) / math.sqrt(head_dim)
        attn_scores = attn_scores + causal_mask[:, :, :, : key_repeated.shape[-2]]
        manual_weights = torch.softmax(attn_scores, dim=-1, dtype=torch.float32).to(query.dtype)
        print_tensor("注意力权重（每行和为 1，上三角被屏蔽为 0）", manual_weights)

        # --- 2.6 加权求和 V，再合并多头，最后 o_proj ---
        manual_context = torch.matmul(manual_weights, value_repeated)
        manual_context = manual_context.transpose(1, 2).contiguous().reshape(batch_size, seq_len, -1)
        manual_output = attn.o_proj(manual_context)
        print_tensor("attn_output（最终输出）", attn_output)

    # 源码实现与手工展开必须一致；断言失败说明某一步的形状或公式理解有误。
    torch.testing.assert_close(attn_weights, manual_weights)
    torch.testing.assert_close(attn_output, manual_output)
    print("\n验证通过：手工展开与 LlamaAttention.forward 完全一致。")

    print("\n=== 3. GQA 到底省了多少 KV Cache ===")

    # KV Cache 每层、每个 token 需要缓存的元素个数 = 2(K 和 V) * kv_heads * head_dim。
    # 只有 kv_heads 变化，head_dim 不变，所以缓存量与 kv_heads 成正比。
    def kv_cache_elems_per_token(kv_heads: int) -> int:
        return 2 * kv_heads * head_dim

    mha = kv_cache_elems_per_token(num_heads)  # 若退化为 MHA：kv_heads == num_heads
    gqa = kv_cache_elems_per_token(num_kv_heads)  # 当前 GQA：kv_heads == 2
    mqa = kv_cache_elems_per_token(1)  # 若退化为 MQA：kv_heads == 1
    print(f"MHA(kv_heads={num_heads}) 每 token 每层 KV 元素数 = {mha}（基准 100%）")
    print(f"GQA(kv_heads={num_kv_heads}) 每 token 每层 KV 元素数 = {gqa}（{gqa / mha:.0%}）")
    print(f"MQA(kv_heads=1) 每 token 每层 KV 元素数 = {mqa}（{mqa / mha:.0%}）")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="逐步学习 Llama / Qwen3 的 GQA")
    parser.add_argument("--debug", action="store_true", help="调用源码实现前进入 pdb")
    args = parser.parse_args()
    main(debug=args.debug)
