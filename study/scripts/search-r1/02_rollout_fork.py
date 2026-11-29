"""概念二：Search-R1 的 group rollout 是一棵树，不是一批同构样本。

同一道题的第一轮，8 条轨迹共享同一个 prompt，因此可以一次
`num_samples=8` 采出 8 个分支。但只要第一轮发生了搜索：

    query_i 不同 → observation_i 不同 → 下一轮 prompt_i 不同

从第二轮开始，每条轨迹都必须用自己的 prompt 单独采 `num_samples=1`。
这个脚本用假的 tokenizer / sampler / 搜索客户端，直接驱动
`experiments/search-r1/rollout.py` 里真实的 `rollout_batch`，
把「一次 8 采样 + 八次 1 采样」和分叉后的 prompt 打印出来。

不联网、不消耗训练额度：搜索客户端是本地假实现。
"""

from pathlib import Path
import re
import sys
from unicodedata import east_asian_width


REPO = Path(__file__).resolve().parents[3]
SEARCH_R1 = REPO / "experiments/search-r1"
sys.path.insert(0, str(SEARCH_R1))

from data import SearchExample  # noqa: E402
from rollout import RolloutConfig, rollout_batch  # noqa: E402
from search import SearchItem, SearchResult  # noqa: E402


def display_width(text):
    return sum(2 if east_asian_width(char) in "WF" else 1 for char in text)


def pad(text, size):
    return text + " " * (size - display_width(text))


# 用 1000 + Unicode 码点表示普通字符，900–904 表示角色标记，999 表示 EOS。
BOS, SYSTEM, USER, ASSISTANT, TOOL, EOS = 900, 901, 902, 903, 904, 999
ROLE_TOKENS = {"system": SYSTEM, "user": USER, "assistant": ASSISTANT, "tool": TOOL}


class FakeTokenizer:
    """只做「字符 ↔ token」的确定性映射，够跑通 chat template 的前缀扩展。"""

    eos_token = "<eos>"

    def apply_chat_template(
        self,
        messages,
        tools=None,
        tokenize=True,
        add_generation_prompt=False,
        enable_thinking=False,
    ):
        tokens = [BOS]
        for message in messages:
            tokens.append(ROLE_TOKENS[message["role"]])
            tokens.extend(self.encode(message["content"]))
            tokens.append(EOS)
        if add_generation_prompt:
            tokens.append(ASSISTANT)
        return tokens

    def encode(self, text, add_special_tokens=False):
        return [1000 + ord(char) for char in text]

    def decode(self, tokens, skip_special_tokens=True):
        names = {BOS: "<bos>", SYSTEM: "<system>", USER: "<user>",
                 ASSISTANT: "<assistant>", TOOL: "<tool>", EOS: "<eos>"}
        return "".join(
            chr(token - 1000) if token >= 1000 else names.get(token, "")
            for token in tokens
        )


class FakeSequence:
    def __init__(self, text):
        self.tokens = [1000 + ord(char) for char in text]
        self.logprobs = [-0.5] * len(self.tokens)
        self.text = text


class FakeResponse:
    def __init__(self, sequences):
        self.sequences = sequences


class FakeSampler:
    """第一轮按分支编号生成不同 query；第二轮从 observation 里读答案。"""

    def __init__(self):
        self.calls = []

    async def sample_async(self, prompt, num_samples, sampling_params, return_text):
        prompt_tokens = prompt.to_ints()
        prompt_text = FakeTokenizer().decode(prompt_tokens)
        has_observation = "evidence-for-" in prompt_text
        self.calls.append((num_samples, len(prompt_tokens), has_observation))

        if not has_observation:
            sequences = []
            for index in range(num_samples):
                # 让每个 query 长度不同，分叉后的 prompt 长度也会不同。
                query = f"q{index}" + "x" * index
                text = (
                    "<tool_call>\n"
                    "<function=search>\n"
                    "<parameter=query>\n"
                    f"{query}\n"
                    "</parameter>\n"
                    "</function>\n"
                    "</tool_call>"
                )
                sequences.append(FakeSequence(text))
            return FakeResponse(sequences)

        assert num_samples == 1, "分叉之后每条轨迹只应采一个分支"
        match = re.search(r"evidence-for-(q\d+)", prompt_text)
        assert match is not None
        query = match.group(1)
        return FakeResponse([FakeSequence(f"Answer: {query}")])


class FakeSearchClient:
    """把 query 原样放进 observation，便于核对分叉。"""

    def search(self, query):
        return SearchResult(
            ok=True,
            items=[SearchItem(
                title="Fake document",
                content=f"OBS evidence-for-{query}",
                source="local",
                url="https://example.test",
            )],
            latency=0.001,
        )


def main():
    tokenizer = FakeTokenizer()
    sampler = FakeSampler()
    config = RolloutConfig(
        group_size=8,
        max_search_calls=1,
        max_assistant_turns=3,
        max_assistant_tokens=512,
        max_tool_response_tokens=512,
        max_trajectory_tokens=8192,
    )
    example = SearchExample(
        id="toy-1",
        question="Which branch carries the answer?",
        answers=["q3"],
        data_source="toy",
    )

    trajectories = rollout_batch(
        sampling_client=sampler,
        tokenizer=tokenizer,
        search_client=FakeSearchClient(),
        examples=[example],
        config=config,
    )

    print("一、模型采样请求")
    print()
    print(pad("请求", 6) + pad("num_samples", 15)
          + pad("prompt_tokens", 16) + "已有 observation")
    print("-" * 54)
    for index, (num_samples, prompt_length, has_observation) in enumerate(sampler.calls):
        print(pad(str(index), 6) + pad(str(num_samples), 15)
              + pad(str(prompt_length), 16)
              + ("是" if has_observation else "否"))
    print()
    print(f"8 条轨迹 × 2 轮 = 16 次 completion，但只发了 {len(sampler.calls)} 个采样请求：")
    print("  第一轮 1 个请求，num_samples=8；")
    print("  搜索后每条轨迹各 1 个请求，num_samples=1。")

    print()
    print("二、分叉证据")
    print()
    first_prompts = {tuple(item.turns[0].prompt_tokens) for item in trajectories}
    second_prompts = {tuple(item.turns[1].prompt_tokens) for item in trajectories}
    print(f"  第一轮 8 条轨迹的 prompt 是否完全相同：{len(first_prompts) == 1}")
    print(f"  第二轮 8 条轨迹的 prompt 是否两两不同：{len(second_prompts) == 8}")
    print(f"  第二轮 prompt 长度：{[len(item.turns[1].prompt_tokens) for item in trajectories]}")

    print()
    print("三、每条轨迹的结果")
    print()
    print(pad("轨迹", 6) + pad("query", 10) + pad("轮数", 6)
          + pad("搜索", 6) + pad("reward", 9) + pad("advantage", 12) + "final")
    print("-" * 72)
    for item in trajectories:
        query = re.search(r"query>\s*(q\d+)", item.turns[0].text).group(1)
        print(pad(str(item.group_index), 6) + pad(query, 10)
              + pad(str(len(item.turns)), 6) + pad(str(item.search_calls), 6)
              + pad(f"{item.reward:.1f}", 9)
              + pad(f"{item.advantage:+.3f}", 12) + item.final_text)

    rewards = [item.reward for item in trajectories]
    print()
    print(f"  组内 reward = {rewards}")
    print(f"  组均值 = {sum(rewards) / len(rewards):+.3f}；"
          "只有 q3 命中参考答案，所以它拿到正 advantage。")
    print()
    print("  注意：8 条轨迹来自同一个问题，只用于算组内相对 advantage；")
    print("  它们不是 8 条独立样本，也不能在搜索之后继续共享 prompt。")


if __name__ == "__main__":
    main()
