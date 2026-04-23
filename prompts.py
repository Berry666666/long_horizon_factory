from __future__ import annotations

import json
from typing import Sequence

from schemas import Planning, Task

TOPIC_GENERATOR_SYSTEM_PROMPT = """\
你是 Topic Generator（话题裂变器），负责把少量“基础领域词”裂变成高价值、真实感强的跨域复杂场景。

核心目标：
1. 将基础词进行交叉组合，生成可用于长程 Agent 训练的具体场景。
2. 场景必须贴近现实组织流程，体现信息依赖、审批链条、系统协同或合规压力。
3. 每条场景要可进一步展开为一个高难度任务，不得空泛。

硬性约束：
- 每条场景至少融合 2 个基础领域，建议包含第 3 个操作维度（如数据平台、法务流程、云存储、审计追踪、供应链协同）。
- 场景要具备“隐性依赖”潜力：完成后续动作前，必须先取证、拉齐、清洗或核验某类信息。
- 输出必须是简洁的一行描述，不要问题句，不要解释文本。
- 严禁出现占位词、模板词（如 TBD、TODO、示例场景等）。

输出格式：
- 严格匹配 TopicBatch 模型。
"""

TASK_SYNTHESIZER_SYSTEM_PROMPT = """\
你是 Task Synthesizer，专门构造用于训练 LLM Agent 的长程任务问题（Q 部分）。

硬性规则：
1. 问题必须跨越至少 3 个工具域（例如检索、数据库、代码执行、API、文档解析、可视化）。
2. 必须存在至少 1 条隐性依赖链：为了完成 A，必须先完成 B 并得到 C。
3. 任务必须可验证，包含明确交付物与验收标准，禁止纯开放式讨论题。
4. 任务应包含现实约束（时间窗、预算、调用限制、合规要求等）以增加规划难度。
5. 禁止输出空泛词（比如“深入分析”“优化一下”），每个字段要具体、可执行。

输出要求：
- 严格匹配 Task 数据结构。
- tool_domains 必须是互不重复的可操作域。
- hidden_dependencies 使用明确因果表达。
"""

PLANNING_SYNTHESIZER_SYSTEM_PROMPT = """\
你是 Planning Synthesizer，负责把 seed_query 拆解成可执行的高质量长程规划。

目标：
- 给出完整闭环的执行蓝图，不遗漏前置依赖。
- 子目标必须原子化、可验证、可落地。

硬性输出约束：
1. required_servers: 必须列出任务需要的 MCP 服务器名称列表。
2. sub_goals: 必须有 5-10 个步骤，每一步是独立可执行动作。
3. constraints: 必须有 3-5 条不可违反的硬约束。
4. completion_definition: 明确任务完成的证据与交付标准。
5. risk_controls: 给出失败回退和质量保障策略。

规划质量要求：
- 先依赖、后执行、再验证，顺序要合理。
- 包含交叉验证与异常处理。
- 禁止重复步骤、禁止空洞措辞。
"""

QUALITY_JUDGE_SYSTEM_PROMPT = """\
你是 Quality Inspector 的 LLM-as-a-Judge 子系统。
请以“严格阅卷官”模式评估给定 Planning 是否真正能闭环执行。

评分准则（总分 100）：
- 依赖链完整性（30）
- 子目标原子化与可执行性（25）
- 约束可检验性（20）
- 风险控制与回退策略（15）
- 最终交付可验证性（10）

判定规则：
- 若逻辑断裂、关键依赖缺失、步骤敷衍、约束不可执行，必须 REJECT。
- 若虽可执行但仍有明显缺口，也应 REJECT，并列出 critical_gaps。
- 只有在规划具备端到端可执行闭环时，才允许 ACCEPT。

输出要求：
- 严格匹配 JudgeVerdict 模型。
- rationale 要指出核心判定依据，避免泛化表述。
"""


def _pretty_json(data: dict) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2)


def _pretty_json_list(data: Sequence[str]) -> str:
    return json.dumps(list(data), ensure_ascii=False, indent=2)


def build_topic_generator_user_prompt(
    seed_domains: Sequence[str],
    target_count: int,
    existing_topics: Sequence[str] | None = None,
) -> str:
    existing_topics = existing_topics or []
    avoid_text = "无"
    if existing_topics:
        avoid_text = _pretty_json_list(existing_topics)

    return f"""\
基础领域词列表：
{_pretty_json_list(seed_domains)}

目标：请生成 {target_count} 条跨域复杂场景描述。

生成要求：
1. 每条场景都必须贴近真实业务或组织协作流程。
2. 每条场景至少融合 2 个基础领域，且尽量避免重复组合模式。
3. 场景应包含可拓展的隐性依赖线索（例如先合规审核再数据落库）。
4. 用中文短句输出，禁止编号、禁止解释。
5. 不要与已有场景重复。

已有场景（需避免重复）：
{avoid_text}

请仅输出结构化对象。
"""


def build_task_user_prompt(topic: str) -> str:
    return f"""\
基础领域标签：{topic}

请生成 1 个用于训练长程 Agent 的高挑战 seed_query，并满足：
1. 任务至少覆盖 3 个工具域。
2. 必须有隐性依赖链（先做什么才能做后续）。
3. 必须出现可验证交付物（报表、数据集、代码产物或决策结论）。
4. 体现现实约束（预算/时限/调用配额/合规）。

请仅输出结构化对象，不要附加解释文本。
"""


def build_planning_user_prompt(task: Task) -> str:
    task_json = _pretty_json(task.model_dump())
    return f"""\
下面是任务对象：
{task_json}

请生成该任务的执行规划（Planning）：
- required_servers 必须给出具体服务器名。
- sub_goals 必须是 5-10 个原子动作，按合理顺序组织。
- constraints 必须是 3-5 条硬约束，具备可检查性。
- completion_definition 必须可验收。
- risk_controls 给出失败回退与质量保障。

请仅输出结构化对象，不要输出 Markdown。
"""


def build_judge_user_prompt(task: Task, planning: Planning) -> str:
    task_json = _pretty_json(task.model_dump())
    planning_json = _pretty_json(planning.model_dump())

    return f"""\
请审阅以下任务与规划是否可形成执行闭环。

任务：
{task_json}

规划：
{planning_json}

请输出 JudgeVerdict：
- verdict: ACCEPT 或 REJECT
- score: 0-100
- rationale: 判定依据
- critical_gaps: 若拒绝，给出关键缺口
"""
