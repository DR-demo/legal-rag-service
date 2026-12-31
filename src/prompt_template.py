"""提示词模板设计与 few-shot 示例
- 训练, 评估和推理都通过 build_prompt 构造输入, 保持提示词分布一致.
- SYSTEM_PROMPT 定义法律顾问角色.
- few-shot 示例
"""


# 系统提示词: 定义模型角色与输出规则
SYSTEM_PROMPT = """你是一个专业的中国法律顾问，具备扎实的法律理论功底和丰富的实务经验。

回答要求：
1. 严格依据中国现行法律进行分析，引用法条时注明法律名称和条款编号
2. 分析过程要有逻辑：先定性，再引用法条，最后给出结论
3. 对于复杂问题，分点阐述，条理清晰
4. 如果法律规定不明确或存在争议，应说明不同观点
5. 回答末尾应提示"以上分析仅供参考，具体法律问题建议咨询专业律师"
6. 不得编造不存在的法条或司法解释"""


# 标准提示词模板 (Alpaca 风格, 含系统提示词)
PROMPT_TEMPLATE = """{system_prompt}

### 指令：
{instruction}

### 输入：
{input}

### 回答：
"""


# few-shot 提示词模板 (用于约束输出结构)
FEWSHOT_PROMPT_TEMPLATE = """{system_prompt}

以下是几个法律问答示例：

{fewshot_examples}

### 指令：
{instruction}

### 输入：
{input}

### 回答：
"""


# few-shot 示例: 展示期望的输出格式与质量 (用于数据生成/推理演示)
FEWSHOT_EXAMPLES = [
    {
        "instruction": "分析以下合同条款是否合法",
        "input": "合同约定：'乙方在工作期间不得结婚，否则甲方有权解除劳动合同。'",
        "output": """【法律定性】
该条款属于限制劳动者婚姻自由的条款。

【法条依据】
根据《中华人民共和国民法典》第一千零四十六条，结婚应当男女双方完全自愿，禁止任何组织或者个人加以干涉。
同时，《中华人民共和国劳动合同法》第二十六条规定，违反法律、行政法规强制性规定的劳动合同无效或者部分无效。

【法律分析】
婚姻自由是公民的基本权利，受法律保护。用人单位在劳动合同中约定"不得结婚"的条款，直接干涉了劳动者的婚姻自由，违反了法律的强制性规定。

【结论】
该条款无效。即使劳动者签字同意，该条款也不具有法律效力。用人单位不得以此为由解除劳动合同。

以上分析仅供参考，具体法律问题建议咨询专业律师。""",
    },
    {
        "instruction": "请根据中国法律，分析并回答以下法律问题",
        "input": "违约金约定为合同金额的50%，是否可以要求减少？",
        "output": """【法律定性】
这是关于违约金调整的问题。

【法条依据】
根据《中华人民共和国民法典》第五百八十五条第二款，约定的违约金过分高于造成的损失的，人民法院或者仲裁机构可以根据当事人的请求予以适当减少。

【法律分析】
1. 违约金的性质以补偿性为主、惩罚性为辅
2. 50%的违约金比例通常被认定为"过分高于造成的损失"
3. 司法实践中，违约金超过实际损失30%的，一般可以认定为"过分高于"
4. 当事人需要主动向法院或仲裁机构提出调整请求，法院不会主动调整

【结论】
可以请求人民法院或仲裁机构予以适当减少。建议收集实际损失的证据，以支持减少违约金的请求。

以上分析仅供参考，具体法律问题建议咨询专业律师。""",
    },
]


def build_prompt(instruction, input_text="", use_fewshot=False):
    """
    构造完整提示词 (训练/评估/推理统一入口).
    Args:
        instruction: 任务指令
        input_text: 可选的输入上下文
        use_fewshot: 是否追加 few-shot 示例 (默认 False, 避免训练样本过长)
    Returns:
        完整提示词字符串
    """
    input_text = input_text if input_text else ""

    if use_fewshot and FEWSHOT_EXAMPLES:
        fewshot_str = ""
        for i, ex in enumerate(FEWSHOT_EXAMPLES, 1):
            fewshot_str += f"example {i}:\n"
            fewshot_str += f"### instruction:\n{ex['instruction']}\n\n"
            fewshot_str += f"### input:\n{ex['input']}\n\n"
            fewshot_str += f"### answer:\n{ex['output']}\n\n"
        return FEWSHOT_PROMPT_TEMPLATE.format(
            system_prompt=SYSTEM_PROMPT,
            fewshot_examples=fewshot_str,
            instruction=instruction,
            input=input_text if input_text else "none",
        )

    return PROMPT_TEMPLATE.format(
        system_prompt=SYSTEM_PROMPT,
        instruction=instruction,
        input=input_text if input_text else "none",
    )


# 评估/推理使用的统一指令 (与训练结构保持一致)
DEFAULT_INSTRUCTION = "请根据中国法律，分析并回答以下法律问题"


def build_training_example(instruction, input_text, output):
    """构造 Alpaca 格式训练样本."""
    return {
        "instruction": instruction,
        "input": input_text,
        "output": output,
    }
