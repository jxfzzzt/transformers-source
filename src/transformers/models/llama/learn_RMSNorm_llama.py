"""用一个极小的例子学习 Llama 中的 RMSNorm。

脚本会调用 ``modeling_llama.py`` 中真正的 ``LlamaRMSNorm``，再手工计算
``平方 -> 均值 -> rsqrt -> 归一化 -> 可学习缩放``，最后比较两者结果。

在仓库根目录运行：

    PYTHONPATH=src python -m transformers.models.llama.learn_RMSNorm_llama

进入 Python 调试器（停在调用源码实现之前）：

    PYTHONPATH=src python -m transformers.models.llama.learn_RMSNorm_llama --debug

进入 pdb 后，可输入：

    b LlamaRMSNorm.forward
    c
"""

import argparse

import torch

from transformers.models.llama.modeling_llama import LlamaRMSNorm


def print_tensor(name: str, tensor: torch.Tensor) -> None:
    """统一打印张量名称、形状和数值，便于对照每个中间步骤。"""
    print(f"\n{name}: shape={tuple(tensor.shape)}")
    print(tensor)


def main(debug: bool = False) -> None:
    torch.set_printoptions(precision=6, sci_mode=False, linewidth=120)

    hidden_size = 4
    eps = 1e-6

    # hidden_states 的标准形状是 [batch_size, seq_len, hidden_size]。
    # RMSNorm 只在最后一个 hidden_size 维度内进行归一化；不同 token 之间互不影响。
    hidden_states = torch.tensor(
        [
            [
                [1.0, -2.0, 3.0, -4.0],
                [2.0, 2.0, 2.0, 2.0],
            ]
        ],
        dtype=torch.float32,
    )

    rms_norm = LlamaRMSNorm(hidden_size=hidden_size, eps=eps)
    rms_norm.eval()

    # weight（常写作 gamma）是可学习参数，形状为 [hidden_size]。
    # 真实模型从 checkpoint 加载它；这里故意设置成不同数值，
    # 以便看清最后一步的逐维缩放。
    with torch.no_grad():
        rms_norm.weight.copy_(torch.tensor([1.0, 0.5, 1.5, 2.0]))

    print("=== 1. 输入与参数 ===")
    print_tensor("hidden_states", hidden_states)
    print_tensor("rms_norm.weight (gamma)", rms_norm.weight)
    print(f"\neps = {rms_norm.variance_epsilon}")

    if debug:
        # 在这里停下后，可用上方 docstring 中的 b/c 命令进入 modeling_llama.py。
        breakpoint()

    with torch.no_grad():
        # 源码对应：LlamaRMSNorm.forward。
        output = rms_norm(hidden_states)

    print("\n=== 2. 手工展开 modeling_llama.py 中的每一步 ===")
    # 源码先转成 float32 再计算。这样即使模型以 float16/bfloat16 推理，统计量也更稳定。
    hidden_states_fp32 = hidden_states.to(torch.float32)
    squared = hidden_states_fp32.pow(2)

    # 注意：源码中的变量名是 variance，但它没有先减去均值；
    # 它实际计算的是 mean(x^2)，也就是“均方”，不是统计学中的方差。
    mean_square = squared.mean(dim=-1, keepdim=True)
    inverse_rms = torch.rsqrt(mean_square + eps)
    normalized = hidden_states_fp32 * inverse_rms

    # weight 通过广播作用在 batch 和 seq_len 中的每一个 token 上。
    manual_output = rms_norm.weight * normalized.to(hidden_states.dtype)

    print_tensor("x^2", squared)
    print_tensor("mean(x^2)", mean_square)
    print_tensor("1 / sqrt(mean(x^2) + eps)", inverse_rms)
    print_tensor("x * inverse_rms（尚未乘 weight）", normalized)
    print_tensor("output = weight * normalized", output)

    torch.testing.assert_close(output, manual_output)

    # RMSNorm 与 LayerNorm 的关键区别：RMSNorm 不做 x - mean(x)，所以输出通常不是零均值。
    token_means = normalized.mean(dim=-1)
    token_rms = torch.sqrt(normalized.pow(2).mean(dim=-1))
    print_tensor("归一化后每个 token 的均值（不要求为 0）", token_means)
    print_tensor("归一化后每个 token 的 RMS（约为 1）", token_rms)
    print(
        "\n验证通过：手工公式与 modeling_llama.py 一致。"
        "RMSNorm 缩放向量长度，但不做均值中心化。"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="逐步学习 Llama RMSNorm")
    parser.add_argument("--debug", action="store_true", help="调用源码实现前进入 pdb")
    args = parser.parse_args()
    main(debug=args.debug)
