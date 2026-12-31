"""训练数据流水线: 数据集切分 + 弱监督数据生成.

模式 split
    把当前档位的训练池 (data/train_{profile}.json) 按比例切出 held-out 集.
    必须切的原因: PPL / ROUGE 衡量的是"模型输出分布与参考分布的贴合度", 只有参考答案与
    训练目标同分布时, 基座和微调的对比才公平. 拿风格不同的手写集算 PPL, 微调后模型学会了四段式结构反而会被判为"变差"
    切分后训练必须读 train_split.json, 否则 held-out 被模型背过, 指标失去意义.

模式 generate
    查询改写 -> RAG 检索法条 -> 老师模型(DeepSeek)生成四段式答案 -> 质量过滤
"""
import os
import json
import time
import random
import argparse
from concurrent.futures import ThreadPoolExecutor

import yaml
import httpx
from dotenv import load_dotenv

load_dotenv()
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(PROJECT_ROOT, "configs", "config.yaml"), "r", encoding="utf-8") as f:
    CONFIG = yaml.safe_load(f)

LLM_CFG = CONFIG.setdefault("llm", {})
LLM_CFG["base_url"] = os.getenv("DEEPSEEK_BASE_URL")
LLM_CFG["api_key"] = os.getenv("DEEPSEEK_API_KEY")

DATA_CFG = CONFIG["workspace"]
GEN_CFG = CONFIG.get("data_generation", {})

# 档位决定用哪份数据. 全量与快速验证的差别仅在于此, 代码路径完全一致.
PROFILE = os.getenv("PROJECT_PROFILE") or CONFIG["profile"]
TRAIN_POOL = os.path.join(PROJECT_ROOT, "data", "train_{}.json".format(PROFILE))
TEST_FILE = os.path.join(PROJECT_ROOT, "data", "test_{}.json".format(PROFILE))

from src.prompt_template import (
    SYSTEM_PROMPT,
    FEWSHOT_EXAMPLES,
    DEFAULT_INSTRUCTION,
    build_training_example,
)


def _abs(path):
    return path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)


def _load_json(path):
    with open(_abs(path), "r", encoding="utf-8") as f:
        return json.load(f)


def _save_json(path, data):
    path = _abs(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return path


# 老师模型调用
def call_teacher(prompt, max_tokens=2048, temperature=None, retries=3):
    """调用 DeepSeek, 失败重试, 全部失败则抛异常.

    咱们不做本地降级: 弱监督数据的质量完全依赖老师模型, 静默降级会污染训练集.
    """
    base_url = LLM_CFG.get("base_url")
    api_key = LLM_CFG.get("api_key")
    if not base_url or not api_key:
        raise RuntimeError(
            "未读取到 DEEPSEEK_BASE_URL / DEEPSEEK_API_KEY, 请在项目根目录 .env 中配置"
        )
    temperature = LLM_CFG.get("temperature", 0.3) if temperature is None else temperature
    last_error = None
    for attempt in range(1, retries + 1):
        try:
            resp = httpx.post(
                "{}/chat/completions".format(base_url.rstrip("/")),
                headers={"Authorization": "Bearer {}".format(api_key)},
                json={
                    "model": LLM_CFG["model"],
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                },
                timeout=120,
            )
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"].strip()
        except Exception as exc:
            last_error = exc
            if attempt < retries:
                time.sleep(2 * attempt)
    raise RuntimeError("老师模型调用失败 (重试 {} 次): {}".format(retries, last_error))


# 场景构造
# 领域情形种子: (所属领域, 具体情形). 领域决定用哪组提问模板.
# 覆盖民法典七编; 知识库已收录全部 1260 条, 各编场景都能检索到对应法条.
SCENARIO_SEEDS = [
    # ---- 总则 ----
    ("总则", "15 岁的未成年人独自购买了一部价值 8000 元的手机"),
    ("总则", "8 岁的小学生用家长手机给游戏充值了 2 万元"),
    ("总则", "一方以欺诈手段使对方在违背真实意思的情况下签订合同"),
    ("总则", "一方利用对方处于危困状态签订显失公平的合同"),
    ("总则", "合同双方恶意串通损害第三人利益"),
    ("总则", "当事人对合同内容存在重大误解"),
    ("总则", "附生效条件的合同中条件尚未成就"),
    ("总则", "附期限的合同中期限尚未届至"),
    ("总则", "代理人超越代理权限以被代理人名义签订合同"),
    ("总则", "代理人没有代理权仍以被代理人名义行事"),
    ("总则", "行为人没有代理权但相对人有理由相信其有代理权"),
    ("总则", "代理人以被代理人名义与自己签订合同"),
    ("总则", "委托代理终止后代理人继续以被代理人名义行事"),
    ("总则", "债权人超过三年未向债务人主张权利"),
    ("总则", "诉讼时效期间最后六个月发生不可抗力"),
    ("总则", "债务人未提出诉讼时效抗辩"),
    ("总则", "未成年人造成他人损害"),
    ("总则", "不能辨认自己行为的成年人实施的民事法律行为"),
    ("总则", "正当防卫超过必要限度造成不应有的损害"),
    ("总则", "紧急避险造成他人损害"),
    # ---- 物权 ----
    ("物权", "邻居搭建阳台遮挡自家采光"),
    ("物权", "楼上装修导致楼下房屋渗水"),
    ("物权", "邻居深夜持续装修噪音扰民"),
    ("物权", "购买的商品房被开发商抵押给银行"),
    ("物权", "不动产权属证书与不动产登记簿记载不一致"),
    ("物权", "房屋买受人未办理过户登记"),
    ("物权", "一房二卖时房屋所有权归属"),
    ("物权", "拾得他人遗失物拒不归还"),
    ("物权", "挖掘出埋藏物后拒不交出"),
    ("物权", "房屋按份共有人擅自出售共有房产"),
    ("物权", "共有人对共有物重大修缮意见不一致"),
    ("物权", "业主擅自将住宅改为经营性用房"),
    ("物权", "小区电梯广告收益归属争议"),
    ("物权", "业主拒缴物业费被物业服务人起诉"),
    ("物权", "业主大会决议侵害个别业主权益"),
    ("物权", "土地承包经营权到期后能否继续承包"),
    ("物权", "土地经营权流转未办理登记"),
    ("物权", "建设用地使用权期限届满"),
    ("物权", "宅基地使用权能否由城镇居民继承"),
    ("物权", "老人为保姆设立终身居住权"),
    ("物权", "居住权设立后房屋被出售"),
    ("物权", "地役权未经登记不得对抗善意第三人"),
    ("物权", "以动产抵押但未办理登记"),
    ("物权", "抵押期间抵押人转让抵押财产"),
    ("物权", "抵押物在抵押期间毁损"),
    ("物权", "同一动产上同时存在抵押权和质权"),
    ("物权", "最高额抵押担保的债权确定前部分债权转让"),
    ("物权", "债务人将祖传字画出质给债权人"),
    ("物权", "以应收账款出质但未登记"),
    ("物权", "修理厂因车主不付修理费留置车辆"),
    ("物权", "留置财产后债务人仍未履行债务"),
    ("物权", "占有的不动产被他人侵占"),
    ("物权", "善意购买他人无权处分的动产"),
    # ---- 合同 ----
    ("合同", "买卖合同签订后卖方迟迟不交货"),
    ("合同", "房屋租赁合同到期后租客拒不搬离"),
    ("合同", "租赁期限内房东将房屋出售给第三人"),
    ("合同", "租赁物在租赁期间需要维修"),
    ("合同", "承租人未经同意擅自转租房屋"),
    ("合同", "借款合同约定年利率 36%"),
    ("合同", "借条上未约定还款期限"),
    ("合同", "现金交付借款但无转账凭证"),
    ("合同", "保证合同未约定保证方式"),
    ("合同", "债权人未经保证人同意允许债务人转移债务"),
    ("合同", "建筑工程未验收即投入使用后发现质量问题"),
    ("合同", "建设工程施工合同无效但工程验收合格"),
    ("合同", "发包人未按约定支付工程价款"),
    ("合同", "服务合同中约定违约金为合同金额的 50%"),
    ("合同", "约定的违约金低于实际造成的损失"),
    ("合同", "定金与违约金同时约定"),
    ("合同", "收受定金方违约不履行债务"),
    ("合同", "合同中约定发生争议不得向人民法院起诉"),
    ("合同", "格式条款免除提供方责任加重对方责任"),
    ("合同", "对格式条款的理解发生争议"),
    ("合同", "因不可抗力导致合同无法履行"),
    ("合同", "合同签订后原材料价格暴涨三倍"),
    ("合同", "双方对合同条款的理解产生争议"),
    ("合同", "合同未约定质量标准产生争议"),
    ("合同", "债务人怠于行使其对第三人的债权"),
    ("合同", "债务人以明显不合理的低价转让财产"),
    ("合同", "债权人转让债权但未通知债务人"),
    ("合同", "债务人将债务转移给第三人"),
    ("合同", "当事人互负债务主张抵销"),
    ("合同", "因债权人原因导致债务人难以履行债务"),
    ("合同", "第三人代为履行合同义务"),
    ("合同", "债务人提前履行债务损害债权人利益"),
    ("合同", "买卖合同标的物在交付前毁损"),
    ("合同", "出卖人交付的货物存在质量瑕疵"),
    ("合同", "赠与人在赠与财产权利转移前反悔"),
    ("合同", "经过公证的赠与合同赠与人拒不交付"),
    ("合同", "运输过程中货物毁损承运人是否担责"),
    ("合同", "保管期间保管物毁损灭失"),
    ("合同", "委托人解除合同给受托人造成损失"),
    ("合同", "中介人促成合同成立后委托人拒付报酬"),
    ("合同", "中介人故意隐瞒重要事实"),
    ("合同", "合伙人擅自处理合伙事务"),
    ("合同", "无因管理人支出的必要费用能否请求偿还"),
    ("合同", "误将款项转入他人账户对方拒不返还"),
    ("合同", "误以为有给付义务而履行后能否请求返还"),
    # ---- 人格权 ----
    ("人格权", "网络上有人发布侮辱他人的言论"),
    ("人格权", "媒体未经核实报道失实信息损害他人名誉"),
    ("人格权", "商家未经同意使用顾客照片做广告"),
    ("人格权", "影楼擅自将客户婚纱照用于宣传"),
    ("人格权", "他人冒用自己姓名签订合同"),
    ("人格权", "企业擅自使用他人有一定影响的字号"),
    ("人格权", "未经同意公开他人私密信息"),
    ("人格权", "APP 过度收集用户个人信息"),
    ("人格权", "单位在办公室安装摄像头监控员工"),
    ("人格权", "为维护公共利益合理使用他人肖像"),
    ("人格权", "死者名誉受到侵害近亲属能否起诉"),
    ("人格权", "新闻报道影响他人名誉引发争议"),
    # ---- 婚姻家庭 ----
    ("婚姻家庭", "婚前一方父母出资购房登记在双方名下"),
    ("婚姻家庭", "一方婚前个人财产婚后增值部分归属"),
    ("婚姻家庭", "夫妻一方擅自赠与第三者财产"),
    ("婚姻家庭", "夫妻一方擅自出售共有房屋"),
    ("婚姻家庭", "夫妻共同债务的认定"),
    ("婚姻家庭", "一方以个人名义超出家庭日常生活需要负债"),
    ("婚姻家庭", "夫妻约定婚姻关系存续期间财产归各自所有"),
    ("婚姻家庭", "离婚时子女抚养权归属争议"),
    ("婚姻家庭", "离婚后不直接抚养子女一方的探望权"),
    ("婚姻家庭", "离婚时隐藏转移夫妻共同财产"),
    ("婚姻家庭", "一方婚前隐瞒重大疾病"),
    ("婚姻家庭", "因感情不和分居满两年起诉离婚"),
    ("婚姻家庭", "现役军人配偶要求离婚"),
    ("婚姻家庭", "女方怀孕期间男方提出离婚"),
    ("婚姻家庭", "实施家庭暴力导致离婚的损害赔偿"),
    ("婚姻家庭", "离婚时一方生活困难请求帮助"),
    ("婚姻家庭", "收养人未年满三十周岁申请收养"),
    ("婚姻家庭", "收养关系成立后解除收养"),
    ("婚姻家庭", "继父母与继子女之间的权利义务"),
    ("婚姻家庭", "非婚生子女的抚养义务"),
    ("婚姻家庭", "子女赡养父母的义务范围"),
    ("婚姻家庭", "老年人再婚遭到子女干涉"),
    # ---- 继承 ----
    ("继承", "被继承人未立遗嘱时遗产如何分配"),
    ("继承", "同一顺序继承人份额是否均等"),
    ("继承", "丧偶儿媳对公婆尽了主要赡养义务"),
    ("继承", "子女先于被继承人死亡由孙辈继承"),
    ("继承", "胎儿是否享有继承权"),
    ("继承", "自书遗嘱未注明年月日"),
    ("继承", "打印遗嘱缺少见证人签名"),
    ("继承", "立有多份遗嘱内容相互抵触"),
    ("继承", "受胁迫所立的遗嘱"),
    ("继承", "遗嘱处分了他人的财产"),
    ("继承", "继承人放弃继承后又反悔"),
    ("继承", "继承人故意杀害被继承人"),
    ("继承", "继承人隐匿遗嘱"),
    ("继承", "受遗赠人未在法定期限内作出表示"),
    ("继承", "遗产分割前未清偿被继承人债务"),
    ("继承", "继承人放弃继承时债务如何处理"),
    ("继承", "无人继承又无人受遗赠的遗产归属"),
    ("继承", "遗产分割时胎儿预留份"),
    # ---- 侵权 ----
    ("侵权", "高空抛物砸伤路人"),
    ("侵权", "小区电梯故障导致业主受伤"),
    ("侵权", "饲养的宠物犬咬伤邻居"),
    ("侵权", "禁止饲养的烈性犬造成他人损害"),
    ("侵权", "动物园的动物造成游客损害"),
    ("侵权", "医疗机构在诊疗中造成患者损害"),
    ("侵权", "医务人员未尽告知义务造成患者损害"),
    ("侵权", "医疗机构隐匿病历资料"),
    ("侵权", "产品缺陷导致消费者人身损害"),
    ("侵权", "产品投入流通后发现缺陷未及时召回"),
    ("侵权", "机动车交通事故造成行人受伤"),
    ("侵权", "借用他人车辆发生交通事故"),
    ("侵权", "盗窃的机动车发生交通事故"),
    ("侵权", "施工工地未设警示标志致行人摔伤"),
    ("侵权", "建筑物外墙脱落砸伤路人"),
    ("侵权", "堆放的物品倒塌造成他人损害"),
    ("侵权", "公共道路堆放物品妨碍通行致人损害"),
    ("侵权", "林木折断造成他人损害"),
    ("侵权", "窨井等地下设施造成他人损害"),
    ("侵权", "环境污染致周边农作物减产"),
    ("侵权", "两个以上污染者共同造成损害"),
    ("侵权", "从事高度危险作业造成他人损害"),
    ("侵权", "民用核设施发生事故造成损害"),
    ("侵权", "用人单位工作人员执行任务造成他人损害"),
    ("侵权", "劳务派遣期间被派遣人员造成他人损害"),
    ("侵权", "网络用户利用网络服务侵害他人权益"),
    ("侵权", "网络服务提供者未及时采取必要措施"),
    ("侵权", "限制民事行为能力人在学校受到人身损害"),
    ("侵权", "无民事行为能力人在幼儿园受到人身损害"),
    ("侵权", "自愿参加具有一定风险的文体活动受伤"),
    ("侵权", "受害人故意造成自身损害"),
    ("侵权", "第三人的行为造成损害"),
    ("侵权", "侵害他人人身权益造成财产损失"),
    ("侵权", "侵害他人人身权益造成严重精神损害"),
    # ---- 劳动 / 借贷（对应民法典合同编与侵权责任编）----
    ("劳动", "劳动合同约定员工在职期间不得结婚"),
    ("劳动", "用人单位未缴纳社会保险"),
    ("劳动", "员工离职后违反竞业限制协议"),
    ("劳动", "试用期被无理由辞退"),
    ("劳动", "加班费计算基数争议"),
    ("劳动", "用人单位强令冒险作业危及人身安全"),
    ("劳动", "劳务派遣单位与用工单位的责任划分"),
    ("借贷", "借款人未按约定用途使用借款"),
    ("借贷", "保证人未约定保证方式"),
    ("借贷", "债务人以名下唯一住房抵债"),
    ("借贷", "多个保证人之间未约定份额"),
    ("借贷", "借款利息预先在本金中扣除"),
    ("借贷", "债权人转让债权后保证人是否继续担责"),
    # ---- 其他 ----
    ("其他", "诉讼时效期间届满后债务人自愿履行"),
    ("其他", "不当得利的返还范围"),
    ("其他", "见义勇为者受到损害"),
    ("其他", "为保护他人民事权益使自己受到损害"),
    ("其他", "民事主体从事民事活动违背公序良俗"),
    ("其他", "按照习惯处理民事纠纷"),
    ("其他", "民事权益受到侵害时的自助行为"),
]

# 提问模板. 刻意全部采用"通用追问"句式, 不按领域细分.
QUESTION_TEMPLATES = [
    "{s}，这种情况在法律上应当如何认定？",
    "{s}，请分析其中涉及的法律关系。",
    "{s}，当事人的权利义务应当如何确定？",
    "{s}，遇到这种情况应当如何依法处理？",
    "{s}，请说明法律依据与处理结果。",
    "{s}，各方的法律责任应当如何划分？",
    "{s}，相关方可以主张哪些权利？",
    "{s}，应当如何认定其中的法律效力？",
]


def build_scenarios(num, seed=42, domains=None):
    """组合领域情形与提问模板, 生成去重的问题列表.

    同一情形只取每个领域的部分模板, 避免同一场景被反复改写成语义雷同的问题.
    """
    rng = random.Random(seed)
    seeds = SCENARIO_SEEDS
    if domains:
        seeds = [s for s in seeds if s[0] in domains] or SCENARIO_SEEDS

    combos = []
    for domain, scenario in seeds:
        # 每个情形取 2 种问法, 保证同一场景不重复又不至于语义雷同
        for t in rng.sample(QUESTION_TEMPLATES, 2):
            combos.append((domain, scenario, t))
    rng.shuffle(combos)

    out, seen = [], set()
    for domain, scenario, template in combos:
        question = template.format(s=scenario)
        if question in seen:
            continue
        seen.add(question)
        out.append({"domain": domain, "scenario": scenario, "question": question})
        if len(out) >= num:
            break
    return out


# Prompt 构造
def build_generation_prompt(question, contexts):
    """给老师模型的提示词: 检索到的法条 + few-shot 格式约束 + 待答问题."""
    context_str = ""
    for i, ctx in enumerate(contexts, 1):
        context_str += "\n[{}] {}\n{}\n".format(i, ctx["reference"], ctx["content"])

    fewshot_str = ""
    for i, ex in enumerate(FEWSHOT_EXAMPLES, 1):
        fewshot_str += "示例 {}:\n问题：{}\n回答：{}\n\n".format(i, ex["input"], ex["output"])

    return (
        "{system}\n\n"
        "以下是检索自《中华人民共和国民法典》的相关法条，你必须只依据这些法条作答，"
        "不得引用任何未出现在下述材料中的法条或司法解释：\n{contexts}\n\n"
        "输出格式必须严格如下（四个小标题缺一不可，末尾加免责声明）：\n"
        "【法律定性】\n【法条依据】\n【法律分析】\n【结论】\n\n"
        "参考示例：\n{fewshot}\n"
        "现在请回答下面的问题。\n\n问题：{question}\n\n回答："
    ).format(
        system=SYSTEM_PROMPT,
        contexts=context_str,
        fewshot=fewshot_str,
        question=question,
    )


# 老师模型在检索法条与问题不匹配时, 会在答案里写"检索材料中未提供…"这类元评论.
# 这些句子混进训练集会教会模型说废话, 混进测试集会让 ROUGE/PPL 完全失真, 必须过滤.
META_COMMENT_MARKS = [
    "检索材料", "未在检索", "未提供", "检索到的法条", "所给法条", "提供的法条",
    "材料中没有", "材料中无", "没有提供", "法条中未", "检索结果", "提供的材料",
    "给定材料", "材料未", "本回答仅依据", "材料中仅有",
]


# 查询改写
REWRITE_PROMPT = (
    "你是法律检索专家。请把下面的口语化法律咨询改写为用于检索法条的关键词序列。\n"
    "要求：\n"
    "1. 只输出检索关键词，用空格分隔，不要输出句子、标点或任何解释\n"
    "2. 必须使用法律专业术语，例如把「15 岁的孩子买电脑」改写为"
    "「限制民事行为能力人 民事法律行为 效力待定 追认 法定代理人」\n"
    "3. 覆盖问题涉及的核心法律要件与可能的请求权基础\n\n"
    "问题：{question}\n\n检索关键词："
)


def rewrite_query(question):
    """把口语化问题改写成法律术语检索词"""
    try:
        text = call_teacher(REWRITE_PROMPT.format(question=question),
                            max_tokens=64, temperature=0.0, retries=2)
    except Exception:
        return question
    text = text.strip().splitlines()[0].strip()
    return text if 2 <= len(text) <= 200 else question


# 质量过滤
def quality_filter(item, law_index, min_chars, max_chars):
    """弱监督标签过滤: 结构完整 / 有真实引用 / 长度合理 / 无自相矛盾的免责话术.

    law_index 为 None 时跳过引用真伪校验.
    """
    output = item.get("output", "")
    for mark in META_COMMENT_MARKS:
        if mark in output:
            return False, "含元评论({})".format(mark)
    for mark in GEN_CFG.get("required_marks", []):
        if mark not in output:
            return False, "缺少{}".format(mark)
    if not (min_chars <= len(output) <= max_chars):
        return False, "长度 {} 越界".format(len(output))

    from src.evaluate import extract_citations  # 延迟导入, 避免切分模式加载 torch

    cites = extract_citations(output)
    if not cites:
        return False, "无法条引用"
    if law_index:
        for law, num in cites:
            meta = law_index.get(law)
            if meta is None:
                continue
            if not (1 <= num <= meta["upper"]):
                return False, "引用越界 {}第{}条".format(law, num)
    return True, "通过"


def build_law_index_from_config():
    from src.evaluate import build_law_index  # 延迟导入

    eval_cfg = CONFIG["evaluation"]
    return build_law_index(
        eval_cfg["law_knowledge_file"], eval_cfg.get("law_total_articles")
    )


# 切分
def split_dataset(args):
    """把当前档位的训练池按比例切出 held-out 集"""
    source = _abs(args.source or TRAIN_POOL)
    data = _load_json(source)
    rng = random.Random(args.seed)
    rng.shuffle(data)

    ratio = args.ratio if args.ratio is not None else DATA_CFG.get("split_ratio", 0.13)
    n_held = max(1, int(round(len(data) * ratio)))
    heldout, train = data[:n_held], data[n_held:]

    held_path = _save_json(DATA_CFG["heldout_file"], heldout)
    train_path = _save_json(DATA_CFG["train_file"], train)

    print("[档位 {}] 训练池: {} 条 -> {}".format(PROFILE, len(data),
                                            os.path.relpath(source, PROJECT_ROOT)))
    print("  训练集:  {} 条 -> {}".format(len(train), os.path.relpath(train_path, PROJECT_ROOT)))
    print("  Held-out: {} 条 -> {}".format(n_held, os.path.relpath(held_path, PROJECT_ROOT)))
    return 0


# 生成
def generate_dataset(args):
    """RAG 检索 + 老师模型生成 + 质量过滤."""
    from src.rag_pipeline import RAGPipeline  # 延迟导入, 切分模式不需要加载嵌入模型

    # 指定问题文件时不自动构造场景. 用于给手写测试集配参考答案:
    # 问题由人工编写 (真实咨询口吻, 与训练集分布不同, 用于测泛化),
    # 答案由老师模型按四段式生成 (与训练目标同风格, 让 PPL/ROUGE 可比).
    if args.questions_file:
        raw = _load_json(args.questions_file)
        items = [{"domain": q.get("domain", "其他"),
                  "scenario": q.get("question", ""),
                  "question": q["question"]} for q in raw]
        print("读取指定问题 {} 条 -> {}".format(len(items), args.questions_file))
    else:
        items = build_scenarios(args.num, seed=args.seed)
        print("构造场景 {} 条".format(len(items)))

    law_index = build_law_index_from_config() if args.verify_citations else None
    top_k = args.top_k or CONFIG["rag"]["top_k"]
    min_chars = args.min_chars or GEN_CFG.get("min_output_chars", 200)
    max_chars = args.max_chars or GEN_CFG.get("max_output_chars", 2000)

    if args.dry_run:
        print("\n[dry_run] 加载 RAG 索引, 只展示前 {} 条构造好的 prompt, 不调用 API".format(
            args.preview))
        rag = RAGPipeline()
        rag.load_index()
        for item in items[: args.preview]:
            contexts = rag.retrieve(item["question"], top_k=top_k)
            print("\n" + "=" * 70)
            print("问题: {}".format(item["question"]))
            print("检索到 {} 条法条: {}".format(
                len(contexts), [c["reference"] for c in contexts]))
            print("-" * 70)
            print(build_generation_prompt(item["question"], contexts))
        print("\n[dry_run] 结束. 去掉 --dry_run 即真实调用老师模型.")
        return 0

    rag = RAGPipeline()
    rag.load_index()

    # 第一步: 并发把口语问题改写成法律术语检索词 (网络 IO)
    queries = {}
    if args.rewrite_query:
        print("\n改写检索词 ({} 条)...".format(len(items)))
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            for item, rewritten in zip(items, pool.map(
                    lambda it: rewrite_query(it["question"]), items)):
                queries[item["question"]] = rewritten
        shown = 0
        for item in items:
            if queries[item["question"]] != item["question"] and shown < 3:
                print("  示例: {}  ->  {}".format(
                    item["question"][:28], queries[item["question"]][:60]))
                shown += 1
    else:
        for item in items:
            queries[item["question"]] = item["question"]

    # 第二步: 用改写后的检索词检索法条 (本地计算, 串行)
    print("\n检索法条上下文 ({} 条, top_k={})...".format(len(items), top_k))
    prepared = []
    for i, item in enumerate(items, 1):
        prepared.append((item, rag.retrieve(queries[item["question"]], top_k=top_k)))
        if i % 100 == 0:
            print("  已检索 {}/{}".format(i, len(items)))

    # 第三步: 并发调用老师模型生成答案 (网络 IO)

    def _generate(pair):
        item, contexts = pair
        try:
            return item, contexts, call_teacher(
                build_generation_prompt(item["question"], contexts)), None
        except Exception as exc:
            return item, contexts, None, str(exc)

    accepted, rejects = [], []
    done = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for item, contexts, output, err in pool.map(_generate, prepared):
            done += 1
            if output is None:
                rejects.append("调用失败: {}".format(str(err)[:60]))
                print("  [{}/{}] 调用失败: {}".format(done, len(items), str(err)[:80]))
                continue

            sample = build_training_example(
                instruction=DEFAULT_INSTRUCTION,
                input_text=item["question"],
                output=output,
            )
            ok, reason = quality_filter(sample, law_index, min_chars, max_chars)
            if ok:
                sample["domain"] = item["domain"]
                sample["sources"] = [c["reference"] for c in contexts]
                accepted.append(sample)
                print("  [{}/{}] 通过 ({} 字)".format(done, len(items), len(output)))
            else:
                rejects.append(reason)
                print("  [{}/{}] 过滤: {}".format(done, len(items), reason))

    n_all = len(accepted) + len(rejects)
    print("\n生成 {} 条, 过滤 {} 条, 通过率 {}".format(
        len(accepted), len(rejects), round(len(accepted) / max(n_all, 1), 4)))

    if args.as_testset:
        # 测试集格式: question + reference_answer, 供 evaluate.py 直接读取
        accepted = [{"question": a["input"], "reference_answer": a["output"],
                     "domain": a.get("domain", "")} for a in accepted]

    target = _abs(args.output or TRAIN_POOL)
    if args.append and os.path.exists(target):
        exist = _load_json(target)
        seen = {d["input"] for d in exist}
        accepted = exist + [a for a in accepted if a["input"] not in seen]

    path = _save_json(target, accepted)
    print("已写入 {} 条 -> {}".format(len(accepted), os.path.relpath(path, PROJECT_ROOT)))
    return 0


def main():
    parser = argparse.ArgumentParser(description="训练数据流水线 (切分 / 弱监督生成)")
    parser.add_argument("--mode", choices=["split", "generate"], required=True)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--source", type=str, default=None, help="split: 源数据 (默认当前档位训练池)")
    parser.add_argument("--ratio", type=float, default=None, help="split: held-out 占比 (默认取配置)")

    parser.add_argument("--num", type=int, default=60, help="generate: 生成条数")
    parser.add_argument("--top_k", type=int, default=None, help="generate: 每问检索法条数")
    parser.add_argument("--output", type=str, default=None, help="generate: 输出文件 (默认当前档位训练池)")
    parser.add_argument("--append", action="store_true", help="generate: 追加而非覆盖")
    parser.add_argument("--dry_run", action="store_true", help="generate: 只预演不调 API")
    parser.add_argument("--preview", type=int, default=2, help="dry_run 展示条数")
    parser.add_argument("--workers", type=int, default=8, help="generate: 并发数")
    parser.add_argument("--no_rewrite_query", dest="rewrite_query",
                        action="store_false", default=True,
                        help="generate: 关闭查询改写 (口语问题会检索不到法条, 不推荐)")
    parser.add_argument("--questions_file", type=str, default=None,
                        help="generate: 从该文件读取问题, 不自动构造场景")
    parser.add_argument("--as_testset", action="store_true",
                        help="generate: 输出 question/reference_answer 测试集格式")
    parser.add_argument("--min_chars", type=int, default=None)
    parser.add_argument("--max_chars", type=int, default=None)
    parser.add_argument("--no_verify_citations", dest="verify_citations",
                        action="store_false", default=True,
                        help="generate: 不校验引用条号是否越界")
    args = parser.parse_args()

    if args.mode == "split":
        return split_dataset(args)
    return generate_dataset(args)


if __name__ == "__main__":
    raise SystemExit(main())
