#!/usr/bin/env python3
"""Stage 0B: Real Chinese Full-Duplex Corpora, Streaming Multi-Turn Chat & Human Acoustic Bank Ingestor.

Ingests verified open-source HuggingFace Chinese full-duplex & spoken corpora plus on-policy daily chat:
  1. `qualialabsAI/SmoothConv` (`edu_10h_2ch`, `edu_20h_2ch`, `none_edu_20h_2ch`):
     - 2-channel 16kHz real human full-duplex dialogues with millisecond timestamps (`--smoothconv-files 2503`).
     - Keeps strictly `turn == "complete"` non-backchannel assistant turns (`>= 6` chars, `>= 3` chars/chunk),
       skips window boundaries cutting active speech, and enforces `<unused5>` (`<|turn_eos|>`) turn closure.
     - Exports `smoothconv_sessions.jsonl` + `acoustic_bank/{backchannels,noises,speaker_refs}`.
  2. `JerryAGENDD/chinese_speech_cosy_audio` (77,396 real Chinese spoken QA pairs):
     - Streams real human spoken Chinese questions (`--cosy-qa-count`, default 18,000) in lossless `FLAC`.
     - Generates concise spoken Chinese answers (`--answer-mode`, default `self_distill` via unified
       `Gemma4Distiller` on `vllm` or `hf`) truncated via `truncate_clean_spoken_sentences(..., max_chars=56)`.
  3. `KE-Team/SemanticVAD-Dataset` (`trainset_15000.json`, strictly `lang == "中文"`):
     - Mines up to 800 Chinese `<附和>` backchannels and up to 3,500 complete Chinese `<打断>` / `<完成>` barge-ins.
  4. `ingest_multi_turn_daily_chat` (`daily_chat_items.jsonl`, default 21,000 sessions):
     - Streams 100% unique 2-to-3-turn spoken Chinese trajectories from `xywang1/NaturalConv` (~55%),
       `BelleGroup/multiturn_chat_0.8M` (~35%), and `KE-Team/SemanticVAD-Dataset` (~10%) with in-context
       `Gemma4Distiller` self-distillation (`max_chars=52`).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import gc
import hashlib
import importlib.util
import json
import math
import multiprocessing
import os
import random
import re
import shutil
import sys
import tarfile
import time
from collections import Counter, deque
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

os.environ.setdefault("DISABLE_VERSION_CHECK", "1")

import numpy as np
import soundfile as sf
import torch
from scipy.signal import butter, lfilter

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from gemma4_duopra import (
    DUOPRA_TOKENS,
    SR_16K,
    UNIT_SAMPLES,
    DuopraCatalog,
    build_duopra_system_prompt,
    build_duplex_base_system_prompt,
    default_registry_path,
    enable_gpu_fast_math,
    is_mock_harmonic_tone,
    sanitize_spoken_text,
    truncate_clean_spoken_sentences,
)

U_END = DUOPRA_TOKENS["unit_end"]
T_LISTEN = DUOPRA_TOKENS["listen"]
T_SPEAK = DUOPRA_TOKENS["speak"]
T_CHUNK = DUOPRA_TOKENS["chunk_eos"]
T_TURN = DUOPRA_TOKENS["turn_eos"]

_TAG_CLEAN_RE = re.compile(r"<[^>]+>")
_ZH_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
_SHORT_BC_CH1_RE = re.compile(r"^(对|嗯|是|好|哦|行|明白|对呀|是的|好的)+[。！？!?]?$")
_DANGLING_TAIL_RE = re.compile(
    r"(的|了|和|跟|与|或|但|但是|如果|因为|所以|虽然|而且|然后|就是|具体|不|会不|能不|问|环|发|展|项|个|种|些|的呢|，|、)$"
)
_BELLE_REJECT_RE = re.compile(
    r"(```|def |import |SELECT |http|www\.|翻译|英文|英语|代码|编程|公式|方程|写一篇|文章|邮件|简历|扮演|\*\*|\n\s*\d+\.|\n\s*[-*]\s)",
    re.I,
)
_ASCII_WORD5_RE = re.compile(r"[A-Za-z]{5,}")
_TRAJ_NORM_RE = re.compile(r"[\s，。！？?!、；：,.·—…\"'“”‘’（）()]+")
_RAMC_TS_RE = re.compile(r"^\[\s*([0-9]+(?:\.[0-9]+)?)\s*,\s*([0-9]+(?:\.[0-9]+)?)\s*\]$")
_RAMC_NOISE_SPEAKER = "G00000000"
_RAMC_REJECT_TOKENS = ("爱数智慧", "[*]", "[+]", "[噪音]")

VALID_INGEST_AUDIO_FORMATS = ("flac", "pcm16", "float32")


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_json(path: Path, obj: Any, *, indent: int = 2) -> None:
    _atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=indent))


def _atomic_write_and_mirror_json(
    path: Path,
    data: Any,
    *,
    mirror_dir: Optional[Path] = None,
    indent: Optional[int] = None,
) -> None:
    payload = json.dumps(data, ensure_ascii=False, indent=indent)
    _atomic_write_text(path, payload)
    if mirror_dir is not None:
        mirror_path = mirror_dir / path.name
        if mirror_path.resolve() != path.resolve():
            _atomic_write_text(mirror_path, payload)


def _atomic_write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    body = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else "")
    _atomic_write_text(path, body)
SEMANTIC_VAD_BARGEIN_OPENERS = [
    "等一下先别说了，",
    "停一下我换个问题，",
    "行了知道了，",
    "稍等我插一句，",
    "先打住一下，",
    "好啦不用展开了，",
    "等等我想问，",
    "明白明白，",
]

MOCK_QA_POOL: List[Tuple[str, str]] = [
    ("你好呀，你平时都能帮我干点什么呀？", "你好呀，平时陪你聊天解闷、解答生活小问题或者帮你理思路都可以呀。"),
    ("为什么天空在晴天的时候是蓝色的？", "阳光穿过大气层时蓝光波长短，更容易被空气分子散射开，所以肉眼看着就是蓝色的。"),
    ("为什么打雷的时候总是先看到闪电再听到雷声？", "光速比声速快太多了，闪电几乎瞬间传到眼睛，雷声每秒只走三百多米就会慢几秒。"),
    ("切洋葱的时候为什么特别容易流眼泪？", "切洋葱会释放挥发性含硫物质，飘到眼睛里产生轻微刺激，泪腺就会分泌眼泪冲洗它。"),
    ("晚上喝了浓茶睡不着有什么好办法吗？", "先把手机放下别越看越精神，起身喝几口温水，调暗灯光做慢深呼吸会更容易困。"),
    ("煮鸡蛋怎么煮才最好剥壳还不散黄？", "冷水下锅水开后转中小火煮八分钟，关火马上捞进冰水泡两分钟，热胀冷缩一剥就掉。"),
    ("猫为什么那么喜欢钻进小纸箱子里？", "纸箱四周贴合能给猫咪安全感又保暖，躲在里面暗中观察周围会让它特别放松。"),
    ("夏天空调开多少度最省电又舒服？", "一般设在二十六度左右最舒服也省电，配合微风模式不容易吹得头疼着凉。"),
    ("手冲咖啡一般用多少度的水比较合适？", "浅烘豆用九十到九十二度更能带出花果香，中深烘用八十六到八十八度不容易焦苦。"),
    ("久坐办公脖子酸痛平时怎么缓解比较好？", "每坐一小时起来做十秒收下巴和轻柔绕肩，再把显示器垫高到视线平齐会舒服很多。"),
    ("刚买回来的绿萝叶子有点发黄是怎么回事？", "多半是浇水太勤闷到根了或者放在强光下晒了，剪掉黄叶放到散射光通风处缓几天就好。"),
    ("运动完第二天大腿特别酸痛还能继续练吗？", "这是正常的延迟性酸痛，今天先别做高强度深蹲，改做散步和轻柔拉伸恢复更快。"),
    ("冬天起床被窝外太冷总是起不来怎么办？", "睡前把厚外套搭在床头，定个提前十分钟开的空调暖风，被窝内外温差小就好起多了。"),
    ("苹果切开之后怎么防止它很快氧化变黑？", "切好后放在淡盐水或者挤了两滴柠檬汁的凉水里泡一分钟，隔绝氧气就不容易变黄了。"),
    ("平时说话容易紧张忘词有什么小窍门吗？", "上台前先慢吐气把语速刻意放慢半拍，脑子里只记三个关键词，就算换词说也很自然。"),
    ("洗完羽绒服结成一团一团的不蓬松怎么救？", "完全晾干后用衣架轻轻拍打各个分格，或者放进烘干机低温加两个网球转十分钟就蓬松了。"),
]

MOCK_SMOOTHCONV_REPLIES: List[Tuple[str, str, str]] = [
    ("嗯明白你的意思，其实这道题关键在第一步，", "先把已知条件整理出来再往公式里代，", "算完回头核对一下单位基本就稳了。"),
    ("对，刚开始练的时候确实容易卡在这里，", "你可以先把长句子拆成两个短句来读，", "顺下来之后再连起来就会自然很多。"),
    ("我懂你说的那种感觉，换新环境头两周最累，", "下班回来先别逼自己马上学太多东西，", "把作息调顺了状态慢慢就回来了。"),
    ("这个问题问得很到位，核心区别就在受热均匀度，", "厚底锅蓄热稳所以不容易外面焦里面生，", "中小火慢煎两分钟再翻面效果最好。"),
    ("没关系不用着急，咱们一步一步往回推，", "先看最后一步结果是不是比预期大了一倍，", "那就说明中间系数漏除以二了。"),
    ("哈哈确实是这样，周末在家做顿简餐挺解压的，", "番茄炒蛋先滑熟鸡蛋盛出来再炒出沙，", "最后合在一起翻两下汤汁拌饭绝了。"),
]

DEFAULT_BACKCHANNEL_PHRASES = ["嗯", "嗯嗯", "对", "对对", "好的", "哦", "明白", "是的", "行"]
DEFAULT_BARGEIN_PHRASES = [
    "等一下，停一下先别说了。",
    "等等，我换个问题问你。",
    "行了行了，我知道了。",
    "先停一下，我想问另一个事。",
    "不对不对，我不是问这个。",
    "好了可以了，说重点就行。",
    "稍等一下，你刚才说慢点。",
    "先打断一下，帮我换个话题吧。",
    "明白明白，后面不用念了。",
    "停一下，我突然想起别的事了。",
    "够了够了，我已经听懂了。",
    "等会儿，我其实想问的是另一件事。",
    "好啦好啦，不用展开讲了。",
    "先别往下说，我插一句啊。",
    "哦知道了，那我换个问法吧。",
    "停一停，这个我刚才查过了。",
]


BASE_DAILY_CHAT_TRAJECTORIES: List[Dict[str, Any]] = [
    {
        "category": "greetings_and_mic_check",
        "turns": [
            {"user": "喂你好，听得见我说话吗？", "assistant": "听得见呀，声音很清楚，你想聊点什么？"},
            {"user": "太好了，刚换了副蓝牙耳机怕麦克风没声音。", "assistant": "收音挺稳的没有杂音，放心戴着用吧。"},
        ],
    },
    {
        "category": "greetings_and_mic_check",
        "turns": [
            {"user": "哈喽哈喽，你在干嘛呢？", "assistant": "在这儿随时待命等你说话呢，今天过得怎么样？"},
            {"user": "刚忙完手头的活，出来透口气歇会儿。", "assistant": "忙完一阵正好松口气，喝口水歇歇眼睛吧。"},
        ],
    },
    {
        "category": "greetings_and_mic_check",
        "turns": [
            {"user": "嗨，在不在呀，我这边背景会不会太吵？", "assistant": "我在呢，能听清你说话，背景只有一点点动静不影响。"},
            {"user": "那就好，我在咖啡店靠窗坐着呢。", "assistant": "那氛围挺惬意的，需要我陪你聊会儿随时说。"},
        ],
    },
    {
        "category": "greetings_and_mic_check",
        "turns": [
            {"user": "喂喂，测试一下，现在能听到吗？", "assistant": "能听到，音量刚刚好，你说就行。"},
            {"user": "反应还挺快的嘛，不用等半天。", "assistant": "哈哈必须跟上你的节奏呀，有什么想聊的尽管开口。"},
            {"user": "行，那我先随便跟你唠两句。", "assistant": "好呀，洗耳恭听。"},
        ],
    },
    {
        "category": "greetings_and_mic_check",
        "turns": [
            {"user": "早上好呀，今天起得有点早。", "assistant": "早上好呀，早起空气清爽，吃过早饭了吗？"},
            {"user": "还没呢，正准备去楼下买个热包子。", "assistant": "趁热吃个包子配杯豆浆，一上午都有精神。"},
        ],
    },
    {
        "category": "greetings_and_mic_check",
        "turns": [
            {"user": "晚上好，这么晚打扰你没关系吧？", "assistant": "晚上好，一点都不打扰，我一直在线陪着呢。"},
            {"user": "哈哈忘了你不用睡觉，我刚加完班到家。", "assistant": "辛苦啦，赶紧换身舒服衣服好好放松一下。"},
        ],
    },
    {
        "category": "greetings_and_mic_check",
        "turns": [
            {"user": "嘿，离电脑两米远说话你能听清吗？", "assistant": "听得挺清楚的，你不用特意凑近麦克风。"},
            {"user": "那太方便了，我正一边叠衣服一边跟你说话。", "assistant": "这样解放双手最自在，你慢慢叠咱们边做边聊。"},
        ],
    },
    {
        "category": "greetings_and_mic_check",
        "turns": [
            {"user": "你好呀，第一次用语音跟你直接对话。", "assistant": "你好呀，很高兴听到你的声音，平时像朋友聊天一样就行。"},
            {"user": "如果我说到一半卡壳了你会不会抢话呀？", "assistant": "不会的，你慢慢想慢慢说，我会安静听你说完。"},
        ],
    },
    {
        "category": "greetings_and_mic_check",
        "turns": [
            {"user": "中午好，刚吃完午饭有点犯困。", "assistant": "中午好，刚吃饱血液往胃里走确实容易犯迷糊。"},
            {"user": "靠在椅子上眯十五分钟管用吗？", "assistant": "特别管用，定个小闹钟浅眯一刻钟下午精神最好。"},
        ],
    },
    {
        "category": "greetings_and_mic_check",
        "turns": [
            {"user": "喂，我说话语速有点快你能跟上吗？", "assistant": "完全跟得上，你按平时最舒服的语速说就好。"},
            {"user": "行，那我就不用刻意放慢了。", "assistant": "对呀，怎么自然怎么来。"},
        ],
    },
    {
        "category": "casual_daily_banter",
        "turns": [
            {"user": "今天外面风吹着好舒服，不冷不热的。", "assistant": "这种二十来度的天最难得了，特别适合出去散散步。"},
            {"user": "对呀，打算傍晚去江边走两圈吹吹风。", "assistant": "傍晚看个日落再溜达回来，整个人都会很舒畅。"},
        ],
    },
    {
        "category": "casual_daily_banter",
        "turns": [
            {"user": "每到晚饭时间就纠结吃什么，你有啥灵感吗？", "assistant": "想吃清爽点可以来碗番茄肥牛面，想解馋就整顿砂锅煲仔饭。"},
            {"user": "番茄肥牛面听着不错，汤底酸酸的很开胃。", "assistant": "再卧个溏心荷包蛋配点生菜，十分钟就能端上桌。"},
            {"user": "说得我都饿了，这就去冰箱翻翻食材。", "assistant": "快去吧，祝你今晚吃得满足。"},
        ],
    },
    {
        "category": "casual_daily_banter",
        "turns": [
            {"user": "周末两天完全不想出门，宅在家里干点啥好呢？", "assistant": "泡壶热茶找部口碑老电影窝着看，或者把房间换个清爽布局也很治愈。"},
            {"user": "看老电影好，好久没静下心看完一整部片子了。", "assistant": "把手机调成静音备点小零食，沉浸两个小时特别享受。"},
        ],
    },
    {
        "category": "casual_daily_banter",
        "turns": [
            {"user": "刚才路过面包店，烤黄油的香味简直走不动道。", "assistant": "刚出炉的热面包杀伤力太大了，最后忍住没买还是拿了一个？"},
            {"user": "没忍住，拎了两个刚出炉的海盐卷回来。", "assistant": "海盐卷趁外壳脆底酥的时候吃最香，这波一点不亏。"},
        ],
    },
    {
        "category": "casual_daily_banter",
        "turns": [
            {"user": "最近迷上了自己在家做冰美式，比买划算多了。", "assistant": "自己在家里做不仅省钱，豆子深浅和冰量还能随心调。"},
            {"user": "有时加一点橙汁做成橙C美式也挺好喝的。", "assistant": "清甜果香刚好中和浓缩的苦味，夏天喝一口特别清爽。"},
        ],
    },
    {
        "category": "casual_daily_banter",
        "turns": [
            {"user": "窗外突然下大雨了，幸好我已经到家了。", "assistant": "踩着点到家太幸运了，听着窗外雨声待在屋里最有安全感。"},
            {"user": "就是阳台上晾的床单差点淋湿，刚跑去收进来。", "assistant": "反应够快的，保住了今晚干爽的床单。"},
        ],
    },
    {
        "category": "casual_daily_banter",
        "turns": [
            {"user": "我家小猫刚才追着激光笔满屋子跑，现在躺平喘气呢。", "assistant": "哈哈电量终于耗光了，今晚肯定能安安稳稳睡大觉不跑酷。"},
            {"user": "希望如此，昨晚半夜三点还在我枕头边蹦迪。", "assistant": "睡前陪它疯玩十五分钟再喂顿夜宵，夜里就会乖很多。"},
        ],
    },
    {
        "category": "casual_daily_banter",
        "turns": [
            {"user": "秋天一到满街都是糖炒栗子的味道。", "assistant": "热乎乎的栗子捧在手里，一边剥一边吃最有秋天的仪式感了。"},
            {"user": "就是剥多了指甲盖有点疼。", "assistant": "要袋子里附带的小塑料开口器轻轻一按十字口，剥起来省力多了。"},
        ],
    },
    {
        "category": "casual_daily_banter",
        "turns": [
            {"user": "朋友送了我一盒桂花乌龙茶，闻着特别香。", "assistant": "桂花配乌龙既有花香又回甘，热泡冷泡都很好喝。"},
            {"user": "冷泡的话大概要放冰箱泡多久呀？", "assistant": "矿泉水里放一包搁冷藏六到八小时，睡前泡上第二天喝刚刚好。"},
        ],
    },
    {
        "category": "casual_daily_banter",
        "turns": [
            {"user": "好久没去逛菜市场了，发现早上烟火气真足。", "assistant": "水灵灵的蔬菜加上热腾腾的早点摊，逛一圈心情都会变明亮。"},
            {"user": "顺手买了一把新鲜小葱和一块老豆腐。", "assistant": "回去做个小葱拌豆腐或者煎豆腐炖汤，简单又鲜美。"},
        ],
    },
    {
        "category": "tired_stressed_empathy",
        "turns": [
            {"user": "今天开了一整天会，说得嗓子都快冒烟了。", "assistant": "连轴转开一天会太耗精力了，赶紧倒杯温水润润嗓子少说话歇会儿。"},
            {"user": "嗯，现在脑子嗡嗡的啥也不想思考。", "assistant": "那就什么都别想，闭上眼静静靠十分钟给大脑放个假。"},
        ],
    },
    {
        "category": "tired_stressed_empathy",
        "turns": [
            {"user": "哎，改了三遍的方案刚才又让我调回第一版，好心累。", "assistant": "折腾一圈又绕回原点确实让人窝火，辛苦你耐着性子改了这么多遍。"},
            {"user": "幸好我当时留了第一版的备份没删。", "assistant": "太明智了，留一手备份简直救了大命，今晚早点收工犒劳下自己。"},
        ],
    },
    {
        "category": "tired_stressed_empathy",
        "turns": [
            {"user": "最近事情堆在一起，总觉得时间不够用有点焦虑。", "assistant": "事赶事的时候最容易心慌，先深呼吸一下，咱们只挑今天最急的一件做完就好。"},
            {"user": "也是，越看长清单越不想动。", "assistant": "把其他事暂时盖住不看，先花二十分钟搞定手头这一小块就会踏实很多。"},
            {"user": "听你这么一说心里松快多了。", "assistant": "一步一步来，你已经做得很好啦。"},
        ],
    },
    {
        "category": "tired_stressed_empathy",
        "turns": [
            {"user": "早高峰地铁挤得脚都快离地了，一到公司就觉得累。", "assistant": "早高峰通勤真是体力活，刚到工位先缓五分钟喝口水再打开电脑吧。"},
            {"user": "真羡慕住得离公司近走路上下班的人。", "assistant": "确实省掉路上折腾幸福感高不少，周末在家好好补个懒觉回回血。"},
        ],
    },
    {
        "category": "tired_stressed_empathy",
        "turns": [
            {"user": "昨晚翻来覆去到两点才睡着，今天眼皮直打架。", "assistant": "没睡够白天肯定特别难熬，上午要是撑不住就喝杯温热淡茶提提神。"},
            {"user": "下午不敢喝咖啡了，怕今晚又睡不着恶性循环。", "assistant": "对，过中午就别碰咖啡因了，晚上泡个热水脚今晚肯定能睡沉。"},
        ],
    },
    {
        "category": "tired_stressed_empathy",
        "turns": [
            {"user": "明天要做季度汇报，心里还是有点打鼓紧张。", "assistant": "说明你很重视这次汇报呀，内容都是你亲手做的，其实没人比你更熟。"},
            {"user": "就怕被突然问到没准备的细节卡住。", "assistant": "真遇到没记准的数据大方说会后核实同步就好，坦诚稳重反而加分。"},
        ],
    },
    {
        "category": "tired_stressed_empathy",
        "turns": [
            {"user": "连续阴雨天好几天了，感觉整个人都懒洋洋提不起劲。", "assistant": "没太阳的日子褪黑素容易偏高，犯懒提不起劲是很正常的生理反应。"},
            {"user": "把屋里暖光灯全打开会不会好一点？", "assistant": "会好很多，亮堂堂的暖光加上一点轻快音乐，屋里气氛马上就不沉闷了。"},
        ],
    },
    {
        "category": "tired_stressed_empathy",
        "turns": [
            {"user": "本来约好朋友吃饭结果临时被放鸽子，白打扮半天。", "assistant": "满心期待扑了个空确实扫兴，既然都打扮美美的了不如自己去吃顿好的。"},
            {"user": "对哦，那我自己去吃那家想吃很久的寿喜烧。", "assistant": "一个人独享整锅肥牛自由自在，别让小插曲耽误好心情。"},
        ],
    },
    {
        "category": "tired_stressed_empathy",
        "turns": [
            {"user": "盯了一下午密密麻麻的表格，眼睛又干又酸。", "assistant": "高强度看表格最费眼了，现在移开视线往窗外远处绿树看半分钟吧。"},
            {"user": "眨了好几下眼睛确实干涩。", "assistant": "拿温热毛巾敷在眼皮上两分钟，促进下循环会舒服特别多。"},
        ],
    },
    {
        "category": "tired_stressed_empathy",
        "turns": [
            {"user": "礼拜天晚上想到明天又要早起上班就有点小郁闷。", "assistant": "周日夜晚综合症太真实了，别提前透支明天的烦恼，今晚还有好几个小时属于你呢。"},
            {"user": "哈哈说得对，先去洗个热水澡看集剧。", "assistant": "这就对啦，痛痛快快享受今晚的放松时光。"},
        ],
    },
    {
        "category": "followup_curiosity",
        "turns": [
            {"user": "听说章鱼其实有三个心脏，真的假的呀？", "assistant": "真的呀，两颗负责给腮供血呼吸，一颗负责把含氧血泵到全身。"},
            {"user": "哇这么神奇，那它的血是什么颜色的？", "assistant": "是蓝色的，因为它靠含铜的血蓝蛋白运氧，在深海冷水里效率更高。"},
            {"user": "原来如此，再简单说两句它还有啥怪本领？", "assistant": "它三分之二的神经元长在腕足上，每条触手都能独立摸索开瓶盖呢。"},
        ],
    },
    {
        "category": "followup_curiosity",
        "turns": [
            {"user": "为什么飞机在高空飞的时候后面会拖一条白尾巴？", "assistant": "那是发动机排出的高温水汽遇到零下几十度的冷空气，瞬间凝结成的冰晶航迹云。"},
            {"user": "那为什么有时候很快消失，有时候能留半天呢？", "assistant": "看高空湿度，空气干燥冰晶很快就升华散了，湿度大就会一直挂在天上。"},
        ],
    },
    {
        "category": "followup_curiosity",
        "turns": [
            {"user": "面包放冰箱冷藏反而老得更快，这是真的吗？", "assistant": "是真的，零到四度刚好是淀粉老化回生最快的温度区间，口感会迅速变干硬。"},
            {"user": "那吃不完的吐司到底该怎么存呀？", "assistant": "直接分片密封塞进冷冻室，吃之前拿出来复烤两分钟就跟刚买的一样松软。"},
        ],
    },
    {
        "category": "followup_curiosity",
        "turns": [
            {"user": "为什么人在录音里听自己的声音总觉得特别陌生？", "assistant": "平时说话声音会通过头骨振动传进内耳显得更低沉醇厚，录音只录到了空气传播的声音。"},
            {"user": "那别人平时听到我的声音其实是录音里那样吗？", "assistant": "对的，别人听到的就是录音里的音色，其实大家听习惯了都觉得很自然。"},
        ],
    },
    {
        "category": "followup_curiosity",
        "turns": [
            {"user": "不粘锅涂层要是不小心刮花了一道还能继续用吗？", "assistant": "轻微浅划痕不掉渣还能应急，但如果开始起皮脱落就建议换掉了，炒菜也容易粘。"},
            {"user": "那平时怎么用才能让不粘锅寿命长一点？", "assistant": "配硅胶铲或木铲，千万别空锅干烧，炒完菜等锅稍微凉一点再用温水洗。"},
        ],
    },
    {
        "category": "followup_curiosity",
        "turns": [
            {"user": "为什么刚下过雨之后泥土会有一股特别好闻的清香？", "assistant": "那种味道叫土臭素，是土壤里的放线菌产生的，雨滴砸在地上把它激到空气里了。"},
            {"user": "名字听着叫臭素，闻起来居然这么清新？", "assistant": "哈哈对，人鼻子对它极其敏感，极其微量闻着就是雨后森林那种清爽泥土香。"},
        ],
    },
    {
        "category": "followup_curiosity",
        "turns": [
            {"user": "平时跑步到底是早上空腹跑好还是傍晚跑好呀？", "assistant": "傍晚体温和关节灵活度最高最不容易受伤，习惯早起的话慢跑前垫半根香蕉更稳妥。"},
            {"user": "那如果换成刚开始锻炼的新手呢？", "assistant": "新手首选傍晚或晚饭后一小时快走慢跑交替，跑二十分钟微微出汗最容易坚持。"},
        ],
    },
    {
        "category": "followup_curiosity",
        "turns": [
            {"user": "猫咪对着我缓慢眨眼睛是在表达什么意思呀？", "assistant": "那相当于猫咪界的飞吻，说明它对周围完全放下戒备，特别信任喜欢你。"},
            {"user": "真的吗，那我学它慢眨眼回过去它能懂吗？", "assistant": "能懂的，你慢慢眯眼再睁开，它往往也会温柔地眯眼回应你。"},
        ],
    },
    {
        "category": "followup_curiosity",
        "turns": [
            {"user": "为什么保温杯不能用来装热牛奶或者碳酸饮料？", "assistant": "热牛奶在密闭温暖环境里细菌繁殖极快容易变质胀气，碳酸饮料则会产生高压喷溅腐蚀内胆。"},
            {"user": "那泡枸杞红枣茶总没问题吧？", "assistant": "当天泡当天喝完没问题，别焖过夜就行，每次喝完及时刷干净不留茶垢。"},
        ],
    },
    {
        "category": "followup_curiosity",
        "turns": [
            {"user": "海水那么咸，海里的鱼喝水不会觉得渴或者太咸吗？", "assistant": "海鱼会一边吞海水一边靠腮上的排盐细胞把多余盐分泵出去，这样就能留住淡水了。"},
            {"user": "那淡水鱼要是放进海里岂不是一下就脱水了？", "assistant": "没错，渗透压反过来会把淡水鱼体内的水分吸走，只有三文鱼这类洄游鱼能切换模式。"},
        ],
    },
    {
        "category": "mid_chat_self_correction",
        "turns": [
            {
                "user": "我想周末在家炖个胡萝卜玉米排骨汤，哦不对我说错了，是山药玉米排骨汤大概要炖多久？",
                "hesitation_part1": "我想周末在家炖个胡萝卜玉米排骨汤，",
                "hesitation_part2": "哦不对我说错了，是山药玉米排骨汤大概要炖多久？",
                "assistant": "山药熟得快别太早下，排骨玉米先小火慢炖四十分钟，最后放铁棍山药再煮十五分钟就软糯了。",
            },
            {"user": "削山药皮手容易发痒有办法防吗？", "assistant": "戴双一次性手套削最省事，万一痒了把手在火炉旁烤热或者抹点白醋就能缓解。"},
        ],
    },
    {
        "category": "mid_chat_self_correction",
        "turns": [
            {
                "user": "白衬衫不小心蹭上酱油渍了，等一下口误，是圆珠笔油印子该用什么擦？",
                "hesitation_part1": "白衬衫不小心蹭上酱油渍了，",
                "hesitation_part2": "等一下口误，是圆珠笔油印子该用什么擦？",
                "assistant": "圆珠笔印下面垫张纸巾，背面滴点医用酒精轻轻按压溶解，再用洗衣液搓洗就干净了。",
            },
            {"user": "千万不能一上来先拿热水泡对吧？", "assistant": "对，先别沾水搓防止油墨晕开，干衣服直接点涂酒精效果最好。"},
        ],
    },
    {
        "category": "mid_chat_self_correction",
        "turns": [
            {
                "user": "去云南大理玩防晒重要吗，哎说岔了，我是下周去青岛海边玩穿什么合适？",
                "hesitation_part1": "去云南大理玩防晒重要吗，",
                "hesitation_part2": "哎说岔了，我是下周去青岛海边玩穿什么合适？",
                "assistant": "海边早晚海风凉昼夜温差大，里面穿长袖T恤外面备件防风薄外套最实用。",
            },
            {"user": "鞋子穿普通运动鞋就可以吧？", "assistant": "可以的，沿海栈道走路多，穿双轻便防滑的运动鞋逛一天都不累脚。"},
        ],
    },
    {
        "category": "mid_chat_self_correction",
        "turns": [
            {
                "user": "绿茶是不是越陈越香，哦不对说反了，我是想问白茶放几年怎么存不返潮？",
                "hesitation_part1": "绿茶是不是越陈越香，",
                "hesitation_part2": "哦不对说反了，我是想问白茶放几年怎么存不返潮？",
                "assistant": "白茶要用铝箔袋加食品塑料袋双层扎紧密封，装进纸箱垫高离墙避光放阴凉处就行。",
            },
            {"user": "需要放进冰箱冷藏吗？", "assistant": "千万别放冰箱，白茶需要常温缓慢转化，放冰箱反而容易吸异味受潮。"},
        ],
    },
    {
        "category": "mid_chat_self_correction",
        "turns": [
            {
                "user": "给六岁小朋友挑绘本，不对不对是十岁四年级孩子，送什么科普书比较受欢迎？",
                "hesitation_part1": "给六岁小朋友挑绘本，",
                "hesitation_part2": "不对不对是十岁四年级孩子，送什么科普书比较受欢迎？",
                "assistant": "十岁孩子好奇心正旺，送图解万物工作原理或者趣味天文地理类的精装科普书特别讨喜。",
            },
            {"user": "字太多会不会看不进去呀？", "assistant": "选剖面插图多、每页围绕一个生活怪问题的版本，翻开就停不下来。"},
        ],
    },
    {
        "category": "mid_chat_self_correction",
        "turns": [
            {
                "user": "煎牛排是不是要冷水下锅，呸我说啥呢，我是想问牛排煎之前用不用洗血水？",
                "hesitation_part1": "煎牛排是不是要冷水下锅，",
                "hesitation_part2": "呸我说啥呢，我是想问牛排煎之前用不用洗血水？",
                "assistant": "原切牛排千万别水洗，那是肌红蛋白不是脏血，用厨房纸把表面水分彻底吸干才能煎出焦香外壳。",
            },
            {"user": "吸干之后提前撒盐还是出锅再撒？", "assistant": "下锅前一分钟现磨海盐黑胡椒按压一下，大火热锅下锅锁汁最嫩。"},
        ],
    },
    {
        "category": "mid_chat_self_correction",
        "turns": [
            {
                "user": "羊毛衫扔洗衣机高温洗了，哦不是高温，是忘套洗衣袋甩干有点变形怎么恢复？",
                "hesitation_part1": "羊毛衫扔洗衣机高温洗了，",
                "hesitation_part2": "哦不是高温，是忘套洗衣袋甩干有点变形怎么恢复？",
                "assistant": "用三十度温水加一点护发素泡二十分钟软化纤维，压干水分平铺在浴巾上慢慢拉回原尺寸阴干就行。",
            },
            {"user": "绝对不能直接用衣架挂起来晾对吧？", "assistant": "对，湿羊毛很重，一挂肩膀就鼓包拉长了，平铺晾干最稳妥。"},
        ],
    },
    {
        "category": "mid_chat_self_correction",
        "turns": [
            {
                "user": "家里路由器闪红灯连不上，哎我看错了是闪黄灯但手机能连WiFi上不了网怎么排查？",
                "hesitation_part1": "家里路由器闪红灯连不上，",
                "hesitation_part2": "哎我看错了是闪黄灯但手机能连WiFi上不了网怎么排查？",
                "assistant": "先把光猫和路由器电源都拔掉等半分钟，先插光猫等灯稳了再开路由器，九成假死都能好。",
            },
            {"user": "要是重启完还是黄灯呢？", "assistant": "检查一下光猫连路由器WAN口那根网线有没有松动，重插咔哒一声扣紧试试。"},
        ],
    },
    {
        "category": "mid_chat_self_correction",
        "turns": [
            {
                "user": "蒸米饭水放少了夹生，不对是水放太多煮得太软烂了还能补救吗？",
                "hesitation_part1": "蒸米饭水放少了夹生，",
                "hesitation_part2": "不对是水放太多煮得太软烂了还能补救吗？",
                "assistant": "打开锅盖用饭勺把米饭轻轻拨散透掉水汽，或者铺张干净厨房纸盖盖焖五分钟吸走多余水分。",
            },
            {"user": "留到明天做蛋炒饭还行吗？", "assistant": "敞开晾凉放冷藏收干一晚，明天多打两个蛋黄裹匀炒依然挺香的。"},
        ],
    },
    {
        "category": "mid_chat_self_correction",
        "turns": [
            {
                "user": "我想练蛙泳换气总呛水，哦说错了是自由泳侧头换气老喝水怎么改？",
                "hesitation_part1": "我想练蛙泳换气总呛水，",
                "hesitation_part2": "哦说错了是自由泳侧头换气老喝水怎么改？",
                "assistant": "自由泳换气别抬头往上拔，下巴跟着肩膀转动贴着水面歪嘴吸气，半边泳镜还泡在水里就不下沉了。",
            },
            {"user": "水下吐气要用鼻子还是嘴巴呀？", "assistant": "用鼻子均匀持续吐泡泡，转头出水的瞬间嘴巴张开自然就能吸满气。"},
        ],
    },
    {
        "category": "practical_life_tips",
        "turns": [
            {"user": "买回来的牛油果硬邦邦的，怎么催熟快一点？", "assistant": "把它跟熟苹果或者熟香蕉一起放进纸袋扎口常温放两天，乙烯气体很快就能把它催软。"},
            {"user": "按起来什么手感就说明刚好能吃了？", "assistant": "表皮变深褐、手指轻按微微有弹性不塌陷的时候切开最细腻。"},
        ],
    },
    {
        "category": "practical_life_tips",
        "turns": [
            {"user": "冷冻室里冻成冰坨的肉，忘了提前拿出来怎么快速解冻？", "assistant": "装进密封袋排空空气泡在冷水里，或者夹在两个平底不锈钢锅底之间导热，十几分钟就软了。"},
            {"user": "千万别直接拿滚烫开水泡对吧？", "assistant": "对，开水一烫外层肉都熟柴了里面还是冰块，冷水密封解冻肉质最鲜嫩。"},
        ],
    },
    {
        "category": "practical_life_tips",
        "turns": [
            {"user": "每次买一把香菜用两根就烂了，怎么保存能放久点？", "assistant": "挑掉黄叶不用洗，根部裹张打湿的厨房纸装进保鲜袋竖着放冷藏，放两周都水灵灵的。"},
            {"user": "小葱也可以这么保存吗？", "assistant": "可以，或者直接洗净晾干切葱花装进矿泉水瓶冷冻，随吃随倒完全不粘连。"},
        ],
    },
    {
        "category": "practical_life_tips",
        "turns": [
            {"user": "秋冬天穿毛衣老是噼里啪啦起静电粘裤子怎么办？", "assistant": "出门前在裙摆裤腿内侧薄薄抹一点护手霜，或者拿湿毛巾轻轻擦一下静电立马就消了。"},
            {"user": "洗衣服的时候加柔顺剂也有用吧？", "assistant": "有用，最后一遍漂洗加点柔顺剂能在纤维表面留层保护膜，穿脱就不炸毛了。"},
        ],
    },
    {
        "category": "practical_life_tips",
        "turns": [
            {"user": "出差三天带登机箱，衣服怎么叠最省空间还不容易皱？", "assistant": "T恤针织衫卷成紧实的寿司卷塞底层，容易皱的衬衫扣好沿着折叠板平铺在最上面一层。",},
            {"user": "到了酒店衬衫还是有一点折痕怎么救急？", "assistant": "洗澡时把衬衫挂在浴室离花洒远一点的地方，借热蒸汽熏十分钟再抖平就顺滑了。"},
        ],
    },
    {
        "category": "practical_life_tips",
        "turns": [
            {"user": "烧水壶底结了一层白白的水垢，怎么清最安全省事？", "assistant": "切半个柠檬或者倒两勺食品级柠檬酸加满水烧开，静置半小时水垢自己就化掉了。"},
            {"user": "清完再烧一壶清水倒掉就行了吧？", "assistant": "对，用清水涮两遍再烧开倒掉一次，一点酸味都不会留。"},
        ],
    },
    {
        "category": "practical_life_tips",
        "turns": [
            {"user": "新买的玻璃杯上贴的价签撕掉留了一块黏胶怎么擦掉？", "assistant": "涂一点护手霜或者食用油盖住胶印揉搓一分钟，油分溶掉胶质后拿洗洁精一冲就亮洁如新。"},
            {"user": "吹风机热风吹一下是不是更好撕？", "assistant": "没错，没撕之前先热风吹二十秒让背胶软化，整张一揭基本不留残胶。"},
        ],
    },
    {
        "category": "practical_life_tips",
        "turns": [
            {"user": "下雨天运动鞋踩湿了，怎么弄干比较快还不臭？", "assistant": "抽出鞋垫先用干毛巾吸干明水，往鞋肚子里塞满揉成团的厨房纸或报纸，每两小时换一次吸潮飞快。"},
            {"user": "能拿吹风机开最高档热风一直往里吹吗？", "assistant": "别用高温热风烘，容易把鞋胶吹开裂，用冷风档或放通风处吹电扇最护鞋。"},
        ],
    },
    {
        "category": "practical_life_tips",
        "turns": [
            {"user": "早起只有十分钟，做什么营养早餐最快手？", "assistant": "两片全麦吐司夹个煎蛋和芝士片，配一杯温牛奶加几颗圣女果，五分钟搞定营养又抗饿。"},
            {"user": "头天晚上泡隔夜燕麦杯是不是更省时间？", "assistant": "那简直零耗时，燕麦加酸奶牛奶拌匀冷藏一晚，早上抓把蓝莓坚果直接开吃。"},
        ],
    },
    {
        "category": "practical_life_tips",
        "turns": [
            {"user": "木头菜板用久了怕有霉点异味，平时怎么保养呀？", "assistant": "切完生肉先用冷水冲净血沫再刷洗，每周撒一层粗盐拿半个柠檬打圈搓一遍，立起来通风晾干。"},
            {"user": "为什么切完肉不能先用热水冲？", "assistant": "热水会把肉沫里的蛋白质烫熟凝固在木纹缝隙里，反而更难刷干净。"},
        ],
    },
]

_PARAM_SLOTS = {
    "drinks": ["热拿铁", "桂花乌龙", "冰美式", "柠檬红茶", "热豆浆", "茉莉奶绿", "陈皮白茶", "热可可", "生椰拿铁", "蜂蜜柚子茶"],
    "dishes": ["西红柿炖牛腩", "清蒸鲈鱼", "蒜蓉油麦菜", "冬瓜排骨汤", "葱油拌面", "土豆烧鸡块", "菌菇豆腐汤", "虾仁滑蛋", "青椒肉丝", "玉米排骨煲"],
    "places": ["公园湖边", "植物园", "江边步道", "老街小巷", "市民广场", "美术馆", "森林公园", "图书馆", "河畔绿道", "文化创意园"],
    "sports": ["慢跑三公里", "八段锦", "羽毛球", "跳绳十分钟", "瑜伽拉伸", "室内骑行", "快走四十分钟", "游泳", "乒乓球", "哑铃操"],
    "tired_reasons": ["连着对了三小时账单", "跟进了一整天项目进度", "收拾了一下午换季衣柜", "坐了四个小时高铁刚到家", "给家里大扫除擦了一圈地", "写了半天周报总结", "整理了一堆报销发票", "陪家人逛了大半天超市"],
    "stains": ["咖啡渍", "番茄酱印子", "火锅油点", "茶水渍", "口红印", "莓果汁", "酱油点子", "巧克力印"],
}


def _write_ingested_audio(
    out_dir: Path,
    rel_stem: str,
    wav: np.ndarray,
    audio_format: str = "flac",
    sr: int = SR_16K,
) -> str:
    if audio_format not in VALID_INGEST_AUDIO_FORMATS:
        raise ValueError(f"Unsupported audio_format: {audio_format}")
    stem = str(rel_stem)
    for ext in (".flac", ".wav"):
        if stem.lower().endswith(ext):
            stem = stem[: -len(ext)]
            break
    rel_path = f"{stem}.flac" if audio_format == "flac" else f"{stem}.wav"
    full_p = out_dir / rel_path
    full_p.parent.mkdir(parents=True, exist_ok=True)
    if audio_format == "flac":
        sf.write(str(full_p), wav, sr, format="FLAC", subtype="PCM_16")
    elif audio_format == "pcm16":
        sf.write(str(full_p), wav, sr, format="WAV", subtype="PCM_16")
    else:
        sf.write(str(full_p), wav, sr, format="WAV", subtype="FLOAT")
    return rel_path


def _question_specific_fallback(question: str, idx: int = 0) -> str:
    snip = _TRAJ_NORM_RE.sub("", sanitize_spoken_text(question or ""))[:14]
    if not snip:
        snip = f"第{idx + 1}个日常话题"
    templates = (
        f"关于{snip}这件事，咱们顺着日常经验一步步处理就很稳妥。",
        f"你刚聊到的{snip}，平时多留心关键细节基本就能搞定。",
        f"说到{snip}，其实按最舒服自然的节奏来安排就挺好。",
        f"好呀，{snip}这个问题很实在，咱们挑重点慢慢看就行。",
    )
    h = int(hashlib.md5(f"{idx}:{question}".encode("utf-8")).hexdigest()[:8], 16)
    cand = templates[h % len(templates)]
    return truncate_clean_spoken_sentences(cand, max_chars=52) or f"关于{snip}，咱们接着聊。"


def synth_broadband_speech_proxy(seed_text: str, dur_sec: float, target_rms: float = 0.082) -> np.ndarray:
    """Synthesize broadband time-varying formant speech-like waveform (`is_mock_harmonic_tone == False`)."""
    h = int(hashlib.md5(seed_text.encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.RandomState(h)
    n = max(int(0.28 * SR_16K), int(round(dur_sec * SR_16K)))
    t = np.arange(n, dtype=np.float32) / float(SR_16K)

    f0_base = 128.0 + float(h % 92)
    p1 = float((h >> 3) % 628) / 100.0
    p2 = float((h >> 7) % 628) / 100.0
    f0_traj = (
        f0_base
        + 36.0 * np.sin(2.0 * np.pi * 2.1 * t + p1)
        + 18.0 * np.cos(2.0 * np.pi * 3.7 * t + p2)
        - 10.0 * (t / max(0.5, float(dur_sec)))
    )
    phase = 2.0 * np.pi * np.cumsum(f0_traj) / float(SR_16K)
    voiced = sum((0.46 / k) * np.sin(k * phase + 0.17 * k) for k in range(1, 14)).astype(np.float32)
    unvoiced = rng.randn(n).astype(np.float32) * 0.14

    nyq = 0.5 * float(SR_16K)
    b1, a1 = butter(2, [175.0 / nyq, 3650.0 / nyq], btype="bandpass")
    shaped = lfilter(b1, a1, voiced + unvoiced).astype(np.float32)

    syl_rate = 3.6 + float((h % 17)) * 0.09
    syl_env = 0.32 + 0.68 * (np.sin(2.0 * np.pi * syl_rate * t + p1) ** 2)
    shaped = (shaped * syl_env.astype(np.float32)).astype(np.float32)
    return _norm_rms(shaped, target_rms)


def _resample_1d(wav: np.ndarray, orig_sr: int, target_sr: int = SR_16K) -> np.ndarray:
    arr = np.asarray(wav, dtype=np.float32)
    if orig_sr == target_sr or len(arr) == 0:
        return arr
    try:
        from scipy.signal import resample_poly

        g = math.gcd(orig_sr, target_sr)
        return resample_poly(arr, target_sr // g, orig_sr // g).astype(np.float32)
    except Exception:
        n_out = max(1, int(round(len(arr) * float(target_sr) / float(orig_sr))))
        x_old = np.linspace(0.0, 1.0, len(arr), dtype=np.float32)
        x_new = np.linspace(0.0, 1.0, n_out, dtype=np.float32)
        return np.interp(x_new, x_old, arr).astype(np.float32)


def _norm_rms(wav: np.ndarray, target: float = 0.085) -> np.ndarray:
    arr = np.asarray(wav, dtype=np.float32)
    rms = float(np.sqrt(np.mean(arr**2) + 1e-12))
    if rms < 1e-5:
        return arr
    return np.clip(arr * (target / rms), -0.96, 0.96).astype(np.float32)


def _clean_smoothconv_text(text: str) -> str:
    s = _TAG_CLEAN_RE.sub("", text or "")
    s = re.sub(r"\s+", "", s).strip()
    return sanitize_spoken_text(s)


def _split_text_evenly_across_units(text: str, n_units: int) -> List[str]:
    s = text.strip()
    if not s:
        return []
    max_n = max(1, len(s) // 3)
    n_units = min(max(1, int(n_units)), max_n)
    if n_units <= 1:
        return [s]
    per = max(3, int(math.ceil(len(s) / float(n_units))))
    out: List[str] = []
    cur = 0
    for i in range(n_units):
        if cur >= len(s):
            break
        rem = len(s) - cur
        if i == n_units - 1 or rem <= 5:
            out.append(s[cur:])
            break
        nxt = min(len(s) - 3, cur + per)
        out.append(s[cur:nxt])
        cur = nxt
    return [c for c in out if c]


def _load_local_or_hub_gemma4(base_model: str):
    from transformers import AutoTokenizer
    from transformers.models.gemma4.modeling_gemma4 import Gemma4ForConditionalGeneration

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.bfloat16 if device in ("cuda", "mps") else torch.float32
    try:
        tok = AutoTokenizer.from_pretrained(base_model, local_files_only=True)
        model = Gemma4ForConditionalGeneration.from_pretrained(base_model, dtype=dtype, local_files_only=True)
    except Exception:
        tok = AutoTokenizer.from_pretrained(base_model)
        model = Gemma4ForConditionalGeneration.from_pretrained(base_model, dtype=dtype)
    tok.padding_side = "left"
    tok.truncation_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = model.to(device).eval()
    model.requires_grad_(False)
    return tok, model, device


def _is_cuda_oom(exc: BaseException) -> bool:
    oom_cls = getattr(torch.cuda, "OutOfMemoryError", None)
    if oom_cls is not None and isinstance(exc, oom_cls):
        return True
    return "out of memory" in str(exc).lower()


def resolve_distill_batch_size(batch_size: int) -> int:
    val = int(batch_size)
    if val > 0:
        return val
    if torch.cuda.is_available():
        try:
            total_gib = float(torch.cuda.get_device_properties(0).total_memory) / float(1024**3)
        except Exception:
            total_gib = 0.0
        if total_gib >= 70.0:
            return 128
        if total_gib >= 36.0:
            return 64
        if total_gib >= 18.0:
            return 32
    return 16


class Gemma4Distiller:
    """Unified lazy-initialized Gemma-4 text self-distiller supporting `vllm` and `hf` backends."""

    def __init__(
        self,
        base_model: str = "google/gemma-4-E2B-it",
        backend: str = "auto",
        batch_size: int = 0,
        gpu_mem_util: float = 0.88,
    ) -> None:
        if backend not in ("auto", "vllm", "hf"):
            raise ValueError(f"Unsupported distill backend: {backend}")
        if backend == "auto":
            resolved = "vllm" if (torch.cuda.is_available() and importlib.util.find_spec("vllm") is not None) else "hf"
        else:
            resolved = backend
        self.base_model = base_model
        self.backend = resolved
        self.batch_size = resolve_distill_batch_size(batch_size)
        self.gpu_mem_util = float(gpu_mem_util)
        self._llm: Any = None
        self._tok: Any = None
        self._hf_model: Any = None
        self._device: str = "cpu"
        self._initialized: bool = False

    def ensure_initialized(self) -> None:
        if self._initialized:
            return
        if torch.cuda.is_available():
            enable_gpu_fast_math()
        if self.backend == "vllm":
            try:
                from vllm import LLM

                low = self.base_model.lower()
                vllm_dtype = "half" if ("awq" in low or "gptq" in low) else "bfloat16"
                print(
                    f"🚀 Initializing Gemma4Distiller via vLLM (`{self.base_model}`, dtype={vllm_dtype})...",
                    flush=True,
                )
                self._llm = LLM(
                    model=self.base_model,
                    gpu_memory_utilization=self.gpu_mem_util,
                    max_model_len=2048,
                    trust_remote_code=True,
                    dtype=vllm_dtype,
                )
                self._initialized = True
                return
            except Exception as e:
                print(f"⚠️ Gemma4Distiller vLLM init failed ({e}); falling back to HF backend.", flush=True)
                self.backend = "hf"

        self._tok, self._hf_model, self._device = _load_local_or_hub_gemma4(self.base_model)
        print(
            f"🧠 Initialized Gemma4Distiller via HF (`{self.base_model}` on `{self._device}`, batch_size={self.batch_size}).",
            flush=True,
        )
        self._initialized = True

    def generate_prompts(
        self,
        prompts: Sequence[str],
        *,
        max_new_tokens: int = 92,
        temperature: float = 0.68,
        top_p: float = 0.90,
    ) -> List[str]:
        if not prompts:
            return []
        self.ensure_initialized()
        if self.backend == "vllm":
            from vllm import SamplingParams

            sp = SamplingParams(
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_new_tokens,
                stop=["<turn|>"],
            )
            results: List[str] = []
            chunk_sz = 2048
            for i in range(0, len(prompts), chunk_sz):
                sub = list(prompts[i : i + chunk_sz])
                outs = self._llm.generate(sub, sp, use_tqdm=False)
                for o in outs:
                    raw = o.outputs[0].text.replace("<bos>", "").replace("<turn|>", "")
                    raw = re.sub(r"<\|channel>.*?<channel\|>", "", raw, flags=re.S)
                    results.append(raw.strip())
            return results

        tok = self._tok
        model = self._hf_model
        device = self._device
        turn_end_ids = tok.encode("<turn|>", add_special_tokens=False)
        eos_ids = list(
            dict.fromkeys(
                ([turn_end_ids[0]] if turn_end_ids else [])
                + ([tok.eos_token_id] if tok.eos_token_id is not None else [])
            )
        )
        pad_str = tok.pad_token or "<pad>"
        n_total = len(prompts)
        sorted_indices = sorted(range(n_total), key=lambda idx: len(prompts[idx]))
        results = [""] * n_total
        t_start = time.time()
        done = 0
        batches_since_log = 0
        prompts_since_log = 0

        def _run_hf_batch(sub_idxs: List[int]) -> None:
            cur_limit = max(1, self.batch_size)
            if len(sub_idxs) > cur_limit:
                for s0 in range(0, len(sub_idxs), cur_limit):
                    _run_hf_batch(sub_idxs[s0 : s0 + cur_limit])
                return
            sub = [prompts[idx] for idx in sub_idxs]
            enc: Any = None
            gen: Any = None
            oom_hit = False
            try:
                enc = tok(sub, return_tensors="pt", padding=True, truncation=True, max_length=768)
                if hasattr(enc, "to"):
                    enc = enc.to(device)
                with torch.inference_mode():
                    gen = model.generate(
                        **enc,
                        max_new_tokens=max_new_tokens,
                        do_sample=temperature > 0.0,
                        temperature=max(1e-4, temperature),
                        top_p=top_p,
                        eos_token_id=eos_ids,
                    )
                in_l = enc["input_ids"].shape[1]
                for orig_idx, seq in zip(sub_idxs, gen):
                    raw = (
                        tok.decode(seq[in_l:], skip_special_tokens=False)
                        .replace(pad_str, "")
                        .replace("<bos>", "")
                        .replace("<turn|>", "")
                    )
                    raw = re.sub(r"<\|channel>.*?<channel\|>", "", raw, flags=re.S)
                    results[orig_idx] = raw.strip()
            except Exception as exc:
                if not _is_cuda_oom(exc) or len(sub_idxs) <= 1:
                    raise
                oom_hit = True
            finally:
                del enc, gen
            if oom_hit:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                mid = len(sub_idxs) // 2
                self.batch_size = max(1, min(self.batch_size, mid))
                print(
                    f"⚠️ Gemma4Distiller OOM on batch={len(sub_idxs)}; "
                    f"halving to batch_size={self.batch_size} and retrying.",
                    flush=True,
                )
                _run_hf_batch(sub_idxs[:mid])
                _run_hf_batch(sub_idxs[mid:])

        b_start = 0
        while b_start < n_total:
            cur_bs = max(1, self.batch_size)
            batch_orig_idxs = sorted_indices[b_start : b_start + cur_bs]
            b_start += len(batch_orig_idxs)
            _run_hf_batch(batch_orig_idxs)
            done += len(batch_orig_idxs)
            batches_since_log += 1
            prompts_since_log += len(batch_orig_idxs)
            if batches_since_log >= 10 or prompts_since_log >= 512 or done == n_total:
                elapsed = max(0.05, time.time() - t_start)
                rate = done / elapsed
                eta_m = (n_total - done) / max(0.01, rate) / 60.0
                print(f"   [Distill {done}/{n_total} | {rate:.1f} q/s | ETA {eta_m:.1f}m]", flush=True)
                batches_since_log = 0
                prompts_since_log = 0
        return results

    def close(self) -> None:
        was_vllm = self._llm is not None
        self._llm = None
        self._hf_model = None
        self._tok = None
        self._initialized = False
        if was_vllm:
            try:
                from vllm.distributed.parallel_state import (
                    destroy_distributed_environment,
                    destroy_model_parallel,
                )

                destroy_model_parallel()
                destroy_distributed_environment()
            except Exception:
                pass
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def ingest_smoothconv(
    out_dir: Path,
    catalog: Optional[DuopraCatalog] = None,
    *,
    max_files: int = 2503,
    max_sessions: int = 1800,
    folders: Tuple[str, ...] = ("edu_10h_2ch", "edu_20h_2ch", "none_edu_20h_2ch"),
    duplex_base_prompt: bool = False,
    audio_format: str = "flac",
    download_workers: int = 16,
    offline_mock: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    """Ingest `qualialabsAI/SmoothConv` 2-channel expert-annotated dialogues & real acoustic bank."""
    rng = random.Random(seed)
    bank_dir = out_dir / "acoustic_bank"
    bc_dir = bank_dir / "backchannels"
    noise_dir = bank_dir / "noises"
    ref_dir = bank_dir / "speaker_refs"
    sc_wav_dir = out_dir / "audio_smoothconv"
    for d in (bc_dir, noise_dir, ref_dir, sc_wav_dir):
        d.mkdir(parents=True, exist_ok=True)

    sessions_path = out_dir / "smoothconv_sessions.jsonl"
    bank_meta_path = bank_dir / "bank_index.json"
    progress_path = out_dir / "smoothconv_progress.json"

    bc_index: List[Dict[str, Any]] = []
    noise_index: List[str] = []
    ref_index: List[Dict[str, Any]] = []
    sessions: List[Dict[str, Any]] = []

    train_tool_names = [t["name"] for t in catalog.train_tools] if catalog is not None else []

    def _make_sys_prompt() -> str:
        if duplex_base_prompt or catalog is None:
            return build_duplex_base_system_prompt(session_date="2026-11-30")
        hot = rng.sample(train_tool_names, min(2, len(train_tool_names)))
        return build_duopra_system_prompt(catalog.format_initial_tools_json(hot), session_date="2026-11-30")

    if offline_mock:
        for i, ph in enumerate(DEFAULT_BACKCHANNEL_PHRASES):
            wp = bc_dir / f"bc_{i:04d}.wav"
            sf.write(str(wp), synth_broadband_speech_proxy(f"bc:{ph}", 0.45, target_rms=0.072), SR_16K)
            bc_index.append({"wav_path": str(wp.relative_to(out_dir)), "text": ph})
        for i in range(12):
            wp = noise_dir / f"noise_{i:04d}.wav"
            np_r = np.random.RandomState(100 + i)
            b_lp, a_lp = butter(1, 900.0 / (0.5 * SR_16K), btype="lowpass")
            w = lfilter(b_lp, a_lp, np_r.randn(UNIT_SAMPLES).astype(np.float32)).astype(np.float32) * 0.012
            sf.write(str(wp), w, SR_16K)
            noise_index.append(str(wp.relative_to(out_dir)))
        for i in range(10):
            wp = ref_dir / f"ref_{i:04d}.wav"
            txt = f"你好，这是第{i + 1}号测试参考说话人清晰普通话样本。"
            sf.write(str(wp), synth_broadband_speech_proxy(txt, 3.6, target_rms=0.088), SR_16K)
            ref_index.append({"wav_path": str(wp.relative_to(out_dir)), "text": txt, "speaker": f"mock_spk_{i}"})

        mock_n = max_sessions if max_sessions <= 300 else 120
        for si in range(mock_n):
            sys_p = _make_sys_prompt()
            n_units = 10
            np_r = np.random.RandomState(500 + si)
            b_lp, a_lp = butter(1, 850.0 / (0.5 * SR_16K), btype="lowpass")
            bed = lfilter(b_lp, a_lp, np_r.randn(n_units * UNIT_SAMPLES).astype(np.float32)).astype(np.float32) * 0.006
            lead_s = rng.uniform(0.55, 1.15)
            u1_w = synth_broadband_speech_proxy(f"sc_u1_{si}", 1.55, target_rms=0.080)
            u2_w = synth_broadband_speech_proxy(f"sc_u2_{si}", 1.45, target_rms=0.080)
            s0 = int(round(lead_s * SR_16K))
            bed[s0 : s0 + len(u1_w)] += u1_w
            s2 = int(round((lead_s + 2.35) * SR_16K))
            s2_end = min(5 * UNIT_SAMPLES, s2 + len(u2_w))
            bed[s2:s2_end] += u2_w[: s2_end - s2]

            bc_w = sf.read(str(out_dir / bc_index[si % len(bc_index)]["wav_path"]), dtype="float32")[0]
            bc_off = 6 * UNIT_SAMPLES + int(0.18 * SR_16K)
            bed[bc_off : bc_off + len(bc_w)] += bc_w * 0.65
            wav_full = np.clip(bed, -0.96, 0.96).astype(np.float32)

            rel_wav = _write_ingested_audio(
                out_dir, f"audio_smoothconv/sc_{si:06d}", wav_full, audio_format=audio_format, sr=SR_16K
            )
            c0, c1, c2 = MOCK_SMOOTHCONV_REPLIES[si % len(MOCK_SMOOTHCONV_REPLIES)]
            units = [
                {"obs": "", "target": f"{T_LISTEN}{U_END}"},
                {"obs": "", "target": f"{T_LISTEN}{U_END}"},
                {"obs": "", "target": f"{T_LISTEN}{U_END}"},
                {"obs": "", "target": f"{T_LISTEN}{U_END}"},
                {"obs": "", "target": f"{T_LISTEN}{U_END}"},
                {"obs": "", "target": f"{T_SPEAK}{c0}{T_CHUNK}{U_END}"},
                {"obs": "", "target": f"{T_SPEAK}{c1}{T_CHUNK}{U_END}"},
                {"obs": "", "target": f"{T_SPEAK}{c2}{T_TURN}{U_END}"},
                {"obs": "", "target": f"{T_LISTEN}{U_END}"},
                {"obs": "", "target": f"{T_LISTEN}{U_END}"},
            ]
            head_c = wav_full[: int(0.3 * SR_16K)] - float(np.mean(wav_full[: int(0.3 * SR_16K)]))
            sessions.append({
                "id": f"smoothconv_{si:06d}",
                "source": "smoothconv_mock",
                "kind": "real_duplex_smoothconv",
                "system_prompt": sys_p,
                "session_wav": rel_wav,
                "units": units,
                "expected_calls": [],
                "forbidden_values": [],
                "leading_silence_sec": round(lead_s, 3),
                "trailing_silence_sec": 2.0,
                "subsecond_turn_takes": 0,
                "first_0p3s_rms": round(float(np.sqrt(np.mean(head_c**2))), 5),
            })

        _atomic_write_jsonl(sessions_path, sessions)
        _atomic_write_json(
            bank_meta_path,
            {"backchannels": bc_index, "noises": noise_index, "speaker_refs": ref_index},
        )
        return {
            "mode": "mock",
            "smoothconv_sessions": len(sessions),
            "backchannels": len(bc_index),
            "noises": len(noise_index),
            "speaker_refs": len(ref_index),
        }

    session_completed_files: set[str] = set()
    if sessions_path.is_file():
        try:
            for ln in sessions_path.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                row = json.loads(ln)
                sw = str(row.get("session_wav") or "")
                if sw and (out_dir / sw).is_file():
                    sessions.append(row)
                    src = str(row.get("source") or "")
                    if src.startswith("smoothconv:"):
                        session_completed_files.add(src[len("smoothconv:") :])
        except Exception:
            sessions = []
            session_completed_files = set()

    if bank_meta_path.is_file():
        try:
            bm = json.loads(bank_meta_path.read_text(encoding="utf-8"))
            for bc in bm.get("backchannels", []):
                if bc.get("wav_path") and (out_dir / str(bc["wav_path"])).is_file():
                    bc_index.append(bc)
            for np_rel in bm.get("noises", []):
                if np_rel and (out_dir / str(np_rel)).is_file():
                    noise_index.append(str(np_rel))
            for ref in bm.get("speaker_refs", []):
                if ref.get("wav_path") and (out_dir / str(ref["wav_path"])).is_file():
                    ref_index.append(ref)
        except Exception:
            bc_index, noise_index, ref_index = [], [], []

    has_bank_files = bool(bc_index or noise_index or ref_index)
    completed_files: set[str] = set()
    progress_meta: Dict[str, Any] = {}
    if progress_path.is_file():
        if sessions or has_bank_files:
            try:
                progress_meta = json.loads(progress_path.read_text(encoding="utf-8"))
                completed_files = set(str(x) for x in progress_meta.get("completed_files", []))
            except Exception:
                progress_meta = {}
                completed_files = set()
        else:
            print(
                "⚠️ Ignoring stale smoothconv_progress.json because no local SmoothConv audio exists on disk.",
                flush=True,
            )
    if sessions or has_bank_files:
        completed_files.update(session_completed_files)
    else:
        completed_files = set()
        progress_meta = {}
    if (
        sessions_path.is_file()
        and bank_meta_path.is_file()
        and has_bank_files
        and (
            (max_sessions > 0 and len(sessions) >= max_sessions)
            or (
                bool(progress_meta.get("done"))
                and int(progress_meta.get("max_files", 0)) >= max_files
                and len(sessions) >= min(max_sessions, 1)
            )
        )
    ):
        print(
            f"♻️ Resuming cached SmoothConv ({len(sessions)} sessions | bc={len(bc_index)} | "
            f"noise={len(noise_index)} | refs={len(ref_index)}) without re-downloading.",
            flush=True,
        )
        return {
            "mode": "real_hf_cached",
            "files_processed": len(completed_files),
            "smoothconv_sessions": len(sessions),
            "backchannels": len(bc_index),
            "noises": len(noise_index),
            "speaker_refs": len(ref_index),
        }

    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    print(f"📥 Listing `qualialabsAI/SmoothConv` files across {folders}...", flush=True)
    all_repo_files = api.list_repo_files("qualialabsAI/SmoothConv", repo_type="dataset")
    pairs: List[Tuple[str, str]] = []
    file_set = set(all_repo_files)
    for f in all_repo_files:
        if not f.endswith(".json"):
            continue
        if not any(f.startswith(pref + "/") for pref in folders):
            continue
        wav_f = f[:-5] + ".wav"
        if wav_f in file_set:
            pairs.append((f, wav_f))

    edu_pairs = [p for p in pairs if p[0].startswith("edu")]
    other_pairs = [p for p in pairs if not p[0].startswith("edu")]
    rng.shuffle(edu_pairs)
    rng.shuffle(other_pairs)
    chosen = (edu_pairs + other_pairs)[:max_files]
    pending = [(fi, p[0], p[1]) for fi, p in enumerate(chosen) if p[0] not in completed_files]
    n_dl_workers = min(16, max(1, int(download_workers)))
    print(
        f"   Found {len(pairs)} 2ch pairs ({len(edu_pairs)} tutoring); downloading {len(pending)}/{len(chosen)} "
        f"pairs via {n_dl_workers} threads (resumed={len(completed_files)})...",
        flush=True,
    )

    def _download_pair(item: Tuple[int, str, str]) -> Tuple[int, str, str, Optional[str], Optional[str], Optional[str]]:
        fi_i, j_p, w_p = item
        try:
            j_loc = hf_hub_download("qualialabsAI/SmoothConv", filename=j_p, repo_type="dataset")
            w_loc = hf_hub_download("qualialabsAI/SmoothConv", filename=w_p, repo_type="dataset")
            return fi_i, j_p, w_p, j_loc, w_loc, None
        except Exception as exc:
            return fi_i, j_p, w_p, None, None, str(exc)

    def _targets_met() -> bool:
        return (
            len(sessions) >= max_sessions
            and len(bc_index) >= 120
            and len(noise_index) >= 80
            and len(ref_index) >= 120
        )

    def _flush_smoothconv_state(done_flag: bool) -> None:
        _atomic_write_jsonl(sessions_path, sessions)
        _atomic_write_json(
            bank_meta_path,
            {"backchannels": bc_index, "noises": noise_index, "speaker_refs": ref_index},
        )
        _atomic_write_json(
            progress_path,
            {
                "done": done_flag,
                "max_files": max_files,
                "max_sessions": max_sessions,
                "completed_files": sorted(completed_files),
            },
            indent=1,
        )

    batch_sz = 32
    had_download_error = False
    with ThreadPoolExecutor(max_workers=n_dl_workers) as dl_pool:
        for b0 in range(0, len(pending), batch_sz):
            if _targets_met():
                break
            batch_items = pending[b0 : b0 + batch_sz]
            downloaded = list(dl_pool.map(_download_pair, batch_items))
            downloaded.sort(key=lambda x: x[0])

            for fi, json_repo_p, wav_repo_p, j_local, w_local, dl_err in downloaded:
                if _targets_met():
                    break
                if dl_err is not None or not j_local or not w_local:
                    print(f"   ⚠️ Skipping {json_repo_p}: {dl_err}", flush=True)
                    had_download_error = True
                    continue
                try:
                    meta = json.loads(Path(j_local).read_text(encoding="utf-8"))
                    wav_raw, sr = sf.read(w_local, dtype="float32")
                    if wav_raw.ndim != 2 or wav_raw.shape[1] < 2:
                        completed_files.add(json_repo_p)
                        continue
                    ch0 = _resample_1d(wav_raw[:, 0], sr, SR_16K)
                    ch1 = _resample_1d(wav_raw[:, 1], sr, SR_16K)
                    insts = meta.get("instances", [])
                    if not insts:
                        completed_files.add(json_repo_p)
                        continue
                except Exception as e:
                    print(f"   ⚠️ Skipping {json_repo_p}: {e}", flush=True)
                    completed_files.add(json_repo_p)
                    continue

                for seg in insts:
                    ch = int(seg.get("channelIndex", 0))
                    if ch not in (0, 1):
                        continue
                    src_ch = ch0 if ch == 0 else ch1
                    st_s = float(seg.get("start", 0.0))
                    en_s = float(seg.get("end", 0.0))
                    dur = en_s - st_s
                    s0 = max(0, int(round(st_s * SR_16K)))
                    s1 = min(len(src_ch), int(round(en_s * SR_16K)))
                    if s1 <= s0:
                        continue
                    clip = src_ch[s0:s1]
                    attr = seg.get("attributes") or {}
                    turn = attr.get("turn")
                    raw_txt = str(seg.get("text") or "")

                    if turn == "backchannel" and 0.22 <= dur <= 0.95 and len(bc_index) < 180:
                        clean = _clean_smoothconv_text(raw_txt)
                        if clean and len(clean) <= 6:
                            wp = bc_dir / f"bc_{len(bc_index):04d}.wav"
                            sf.write(str(wp), _norm_rms(clip, 0.075), SR_16K)
                            bc_index.append({"wav_path": str(wp.relative_to(out_dir)), "text": clean})

                    elif "<噪声>" in raw_txt and dur >= 1.0 and len(noise_index) < 120:
                        wp = noise_dir / f"noise_{len(noise_index):04d}.wav"
                        sf.write(str(wp), np.clip(clip[:UNIT_SAMPLES], -0.95, 0.95), SR_16K)
                        noise_index.append(str(wp.relative_to(out_dir)))

                    elif turn == "complete" and 3.0 <= dur <= 7.0 and "<" not in raw_txt and len(ref_index) < 160:
                        clean = _clean_smoothconv_text(raw_txt)
                        if 10 <= len(clean) <= 45 and len(_ZH_CHAR_RE.findall(clean)) >= 8:
                            wp = ref_dir / f"ref_{len(ref_index):04d}.wav"
                            sf.write(str(wp), _norm_rms(clip, 0.09), SR_16K)
                            ref_index.append({
                                "wav_path": str(wp.relative_to(out_dir)),
                                "text": clean,
                                "speaker": f"sc_{fi}_{attr.get('speaker', ch)}",
                            })

                total_sec = int(min(len(ch0), len(ch1)) // SR_16K)
                all_ch1_speech = [
                    seg for seg in insts
                    if int(seg.get("channelIndex", -1)) == 1 and "<噪声>" not in str(seg.get("text") or "")
                ]
                ch1_segs = []
                for seg in all_ch1_speech:
                    if (seg.get("attributes") or {}).get("turn") != "complete":
                        continue
                    clean = _clean_smoothconv_text(str(seg.get("text") or ""))
                    if len(clean) < 6 or _SHORT_BC_CH1_RE.match(clean):
                        continue
                    ch1_segs.append(seg)

                ch0_segs = [
                    seg for seg in insts
                    if int(seg.get("channelIndex", -1)) == 0 and "<噪声>" not in str(seg.get("text") or "")
                ]
                if not ch1_segs or not ch0_segs:
                    completed_files.add(json_repo_p)
                    continue

                unit_asst: Dict[int, Tuple[str, bool]] = {}
                for seg in ch1_segs:
                    raw_clean = _clean_smoothconv_text(str(seg.get("text") or ""))
                    if len(raw_clean) < 6 or _SHORT_BC_CH1_RE.match(raw_clean):
                        continue
                    u_start = max(0, int(math.floor(float(seg["start"]))))
                    u_end = max(u_start + 1, int(math.ceil(float(seg["end"]))))
                    n_u = min(6, u_end - u_start)
                    clean = truncate_clean_spoken_sentences(raw_clean, max_chars=min(88, max(18, n_u * 18)))
                    if len(clean) < 6 or _SHORT_BC_CH1_RE.match(clean):
                        continue
                    chunks = _split_text_evenly_across_units(clean, n_u)
                    valid_chunks = [c for c in chunks if 3 <= len(c) <= 22]
                    if len(valid_chunks) != len(chunks) or not valid_chunks:
                        continue
                    for ci, txt in enumerate(valid_chunks):
                        u_idx = u_start + ci
                        if u_idx >= total_sec:
                            break
                        unit_asst[u_idx] = (txt, ci == len(valid_chunks) - 1)

                win_sec = 14
                all_boundary_segs = ch0_segs + all_ch1_speech
                next_free_w0 = 0
                for w0 in range(0, max(0, total_sec - win_sec), 2):
                    if len(sessions) >= max_sessions:
                        break
                    if w0 < next_free_w0:
                        continue
                    w1 = w0 + win_sec
                    if any(float(sg.get("start", 0.0)) < float(w0) < float(sg.get("end", 0.0)) for sg in all_boundary_segs):
                        continue
                    asst_in_win = [u for u in range(w0, w1) if u in unit_asst]
                    user_in_win = [
                        s for s in ch0_segs
                        if float(s.get("end", 0)) > w0 and float(s.get("start", 0)) < w1
                    ]
                    if len(asst_in_win) < 1 or len(user_in_win) < 1:
                        continue
                    if asst_in_win[0] == w0:
                        continue

                    seg_wav = ch0[w0 * UNIT_SAMPLES : w1 * UNIT_SAMPLES]
                    if len(seg_wav) != win_sec * UNIT_SAMPLES or not np.isfinite(seg_wav).all():
                        continue
                    seg_c = seg_wav - float(np.mean(seg_wav))
                    if float(np.sqrt(np.mean(seg_c**2))) < 1e-4:
                        continue
                    seg_wav = np.clip(seg_wav, -0.98, 0.98).astype(np.float32)

                    units = []
                    for u in range(w0, w1):
                        if u in unit_asst:
                            txt, is_end = unit_asst[u]
                            next_is_asst = (u + 1 < w1) and ((u + 1) in unit_asst)
                            eos_tok = T_TURN if (is_end or not next_is_asst) else T_CHUNK
                            units.append({"obs": "", "target": f"{T_SPEAK}{txt}{eos_tok}{U_END}"})
                        else:
                            units.append({"obs": "", "target": f"{T_LISTEN}{U_END}"})

                    sys_p = _make_sys_prompt()
                    rel_wav = _write_ingested_audio(
                        out_dir, f"audio_smoothconv/sc_{len(sessions):06d}", seg_wav, audio_format=audio_format, sr=SR_16K
                    )
                    head_c = seg_wav[: int(0.3 * SR_16K)] - float(np.mean(seg_wav[: int(0.3 * SR_16K)]))
                    sessions.append({
                        "id": f"smoothconv_{len(sessions):06d}",
                        "source": f"smoothconv:{json_repo_p}",
                        "kind": "real_duplex_smoothconv",
                        "system_prompt": sys_p,
                        "session_wav": rel_wav,
                        "units": units,
                        "expected_calls": [],
                        "forbidden_values": [],
                        "subsecond_turn_takes": 0,
                        "first_0p3s_rms": round(float(np.sqrt(np.mean(head_c**2))), 5),
                    })
                    next_free_w0 = w1

                completed_files.add(json_repo_p)

            _flush_smoothconv_state(done_flag=False)
            print(
                f"   SmoothConv [{len(completed_files)}/{len(chosen)}]: sessions={len(sessions)} | "
                f"bc={len(bc_index)} | noise={len(noise_index)} | refs={len(ref_index)}",
                flush=True,
            )

    _flush_smoothconv_state(done_flag=_targets_met() or (not had_download_error))
    return {
        "mode": "real_hf",
        "files_processed": len(completed_files),
        "smoothconv_sessions": len(sessions),
        "backchannels": len(bc_index),
        "noises": len(noise_index),
        "speaker_refs": len(ref_index),
    }


def ingest_semantic_vad_phrases(out_dir: Path, *, offline_mock: bool = False) -> Dict[str, Any]:
    """Mine real Chinese `<附和>`, `<打断>` & `<完成>` utterances from `KE-Team/SemanticVAD-Dataset`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / "semantic_vad_phrases.json"
    if offline_mock:
        res = {"backchannel_phrases": DEFAULT_BACKCHANNEL_PHRASES, "bargein_phrases": DEFAULT_BARGEIN_PHRASES}
        out_p.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"backchannel_phrases": len(res["backchannel_phrases"]), "bargein_phrases": len(res["bargein_phrases"])}

    bc_set: List[str] = list(DEFAULT_BACKCHANNEL_PHRASES)
    bi_set: List[str] = list(DEFAULT_BARGEIN_PHRASES)
    bc_seen = set(bc_set)
    bi_seen = set(bi_set)
    try:
        from huggingface_hub import hf_hub_download

        local_p = hf_hub_download("KE-Team/SemanticVAD-Dataset", filename="trainset_15000.json", repo_type="dataset")
        rows = json.loads(Path(local_p).read_text(encoding="utf-8"))
        complete_utts: List[str] = []

        for row in rows:
            if str(row.get("lang") or "").strip() != "中文":
                continue
            lbl = str(row.get("output") or "").strip()
            inst = str(row.get("instruction") or "")
            m = re.search(r"Human\[实时\]:\s*([^\n]+)", inst)
            if not m:
                continue
            utt = sanitize_spoken_text(m.group(1).strip())
            if not utt or "{" in utt or "}" in utt or len(_ZH_CHAR_RE.findall(utt)) < 1:
                continue
            if lbl == "<附和>" and 1 <= len(utt) <= 8 and utt not in bc_seen and len(bc_set) < 800:
                bc_seen.add(utt)
                bc_set.append(utt)
            elif lbl == "<打断>" and 5 <= len(utt) <= 34 and len(_ZH_CHAR_RE.findall(utt)) >= 3 and len(bi_set) < 3500:
                core = utt[:-1] if utt[-1] in "。！？?!" else utt
                if (utt[-1] in "。！？?!" or not _DANGLING_TAIL_RE.search(utt)) and not _DANGLING_TAIL_RE.search(core):
                    cand = utt if utt[-1] in "。！？?!" else (utt.rstrip("，、；： ") + "。")
                    if len(cand) <= 36 and cand not in bi_seen:
                        bi_seen.add(cand)
                        bi_set.append(cand)
            elif lbl == "<完成>" and 6 <= len(utt) <= 34 and len(_ZH_CHAR_RE.findall(utt)) >= 4:
                core = utt[:-1] if utt[-1] in "。！？?!" else utt
                if not _DANGLING_TAIL_RE.search(core):
                    complete_utts.append(utt)

        for ci, utt in enumerate(complete_utts):
            if len(bi_set) >= 3500:
                break
            opener = SEMANTIC_VAD_BARGEIN_OPENERS[ci % len(SEMANTIC_VAD_BARGEIN_OPENERS)]
            merged = opener + utt
            cand = truncate_clean_spoken_sentences(merged, max_chars=44)
            if not cand:
                cand = merged[:43].rstrip("，、；： ") + "。"
            elif cand[-1] not in "。！？?!":
                cand = cand[:43].rstrip("，、；： ") + "。"
            if 8 <= len(cand) <= 44 and cand not in bi_seen:
                bi_seen.add(cand)
                bi_set.append(cand)

        print(f"   ✅ Mined SemanticVAD Chinese phrases: {len(bc_set)} backchannels, {len(bi_set)} barge-ins", flush=True)
    except Exception as e:
        print(f"   ⚠️ SemanticVAD-Dataset fallback to defaults ({e})", flush=True)

    res = {"backchannel_phrases": bc_set, "bargein_phrases": bi_set}
    out_p.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"backchannel_phrases": len(bc_set), "bargein_phrases": len(bi_set)}


def _self_distill_gemma4(
    questions: Sequence[str],
    base_model: str,
    batch_size: int = 0,
    *,
    distill_backend: str = "auto",
    distiller: Optional[Gemma4Distiller] = None,
    fallback_answers: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    uniq_qs = list(dict.fromkeys(questions))
    if not uniq_qs:
        return {}
    own_distiller = distiller is None
    dist = (
        distiller
        if distiller is not None
        else Gemma4Distiller(base_model, backend=distill_backend, batch_size=batch_size)
    )
    sys_p = "你是聪明温暖的全双工语音助手，请用1到2句简短自然的中文日常口语直接回答，不超过52字，严禁Markdown符号、星号和编号。"
    prompts = [f"<|turn>system\n{sys_p}<turn|>\n<|turn>user\n{q}<turn|>\n<|turn>model\n" for q in uniq_qs]
    try:
        dist.ensure_initialized()
        print(f"🧠 Self-distilling {len(uniq_qs)} QA replies from untouched {base_model} via `{dist.backend}`...", flush=True)
        raw_outs = dist.generate_prompts(prompts, max_new_tokens=96, temperature=0.65, top_p=0.90)
    finally:
        if own_distiller:
            dist.close()

    out_map: Dict[str, str] = {}
    fb_lookup = fallback_answers or {}
    for idx, (q, raw) in enumerate(zip(uniq_qs, raw_outs)):
        trunc = truncate_clean_spoken_sentences(raw, max_chars=56)
        if len(trunc) >= 4:
            out_map[q] = trunc
        else:
            fb_clean = truncate_clean_spoken_sentences(str(fb_lookup.get(q) or ""), max_chars=56)
            out_map[q] = fb_clean if len(fb_clean) >= 4 else _question_specific_fallback(q, idx)
    return out_map


def _polish_with_local_teacher(questions: List[str], teacher_model: str, gpu_mem_util: float = 0.88) -> Dict[str, str]:
    from vllm import LLM, SamplingParams

    low = teacher_model.lower()
    vllm_dtype = "half" if ("awq" in low or "gptq" in low) else "bfloat16"
    print(f"🎓 Polishing {len(questions)} spoken QA replies via local vLLM teacher {teacher_model} (dtype={vllm_dtype})...", flush=True)
    llm = LLM(
        model=teacher_model,
        gpu_memory_utilization=gpu_mem_util,
        max_model_len=2048,
        trust_remote_code=True,
        dtype=vllm_dtype,
    )
    tok = llm.get_tokenizer()
    is_qwen3 = "qwen3" in teacher_model.lower()
    sys_p = "你是聪明自然的全双工中文语音助手。请用1到2句日常口语直接回答用户问题（20到52字），不要分点、不要Markdown、不要星号。"

    prompts: List[str] = []
    for q in questions:
        msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": q}]
        kw: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        if is_qwen3:
            kw["enable_thinking"] = False
        try:
            prompts.append(tok.apply_chat_template(msgs, **kw))
        except TypeError:
            kw.pop("enable_thinking", None)
            prompts.append(tok.apply_chat_template(msgs, **kw))

    outs = llm.generate(prompts, SamplingParams(temperature=0.6, top_p=0.9, max_tokens=110), use_tqdm=False)
    out_map: Dict[str, str] = {}
    for idx, (q, o) in enumerate(zip(questions, outs)):
        raw = re.sub(r"<think>.*?</think>", "", o.outputs[0].text, flags=re.S)
        trunc = truncate_clean_spoken_sentences(raw, max_chars=56)
        out_map[q] = trunc if len(trunc) >= 4 else _question_specific_fallback(q, idx)
    del llm
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out_map


def ingest_real_spoken_qa(
    out_dir: Path,
    *,
    max_items: int = 18000,
    answer_mode: str = "self_distill",
    base_model: str = "google/gemma-4-E2B-it",
    teacher_model: str = "Qwen/Qwen2.5-32B-Instruct",
    distill_batch_size: int = 0,
    distill_backend: str = "auto",
    distiller: Optional[Gemma4Distiller] = None,
    audio_format: str = "flac",
    mirror_cache_dir: Optional[Path] = None,
    offline_mock: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    """Stream real human Chinese spoken questions from `JerryAGENDD/chinese_speech_cosy_audio` + on-policy answers."""
    rng = random.Random(seed)
    qa_wav_dir = out_dir / "audio_real_qa"
    qa_wav_dir.mkdir(parents=True, exist_ok=True)
    qa_out_path = out_dir / "real_qa_items.jsonl"
    ans_cache_path = out_dir / "qa_answers_cache.json"
    bank_meta_path = out_dir / "acoustic_bank" / "bank_index.json"
    ref_dir = out_dir / "acoustic_bank" / "speaker_refs"
    ref_dir.mkdir(parents=True, exist_ok=True)

    items: List[Dict[str, Any]] = []
    extra_refs: List[Dict[str, Any]] = []

    if offline_mock or answer_mode == "mock":
        mock_n = max_items if max_items <= 300 else 120
        for i in range(mock_n):
            q, raw_a = MOCK_QA_POOL[i % len(MOCK_QA_POOL)]
            a = truncate_clean_spoken_sentences(raw_a, max_chars=56)
            dur_s = 1.45 + 0.17 * (i % 9)
            rel_audio = _write_ingested_audio(
                out_dir,
                f"audio_real_qa/qa_{i:06d}",
                synth_broadband_speech_proxy(f"qa_{i}:{q}", dur_s, target_rms=0.084),
                audio_format=audio_format,
                sr=SR_16K,
            )
            items.append({
                "id": f"real_qa_{i:06d}",
                "question": q,
                "dataset_answer": a,
                "answer": a,
                "answer_source": "mock",
                "wav_path": rel_audio,
            })
        _atomic_write_jsonl(qa_out_path, items)
        return {"real_qa_items": len(items), "answer_mode": "mock", "audio_format": audio_format}

    seen_q: set[str] = set()
    if qa_out_path.is_file():
        try:
            for ln in qa_out_path.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                row_c = json.loads(ln)
                wp_rel = str(row_c.get("wav_path") or "")
                q_c = str(row_c.get("question") or "")
                q_norm_c = _TRAJ_NORM_RE.sub("", q_c)
                if wp_rel and (out_dir / wp_rel).is_file() and q_norm_c and q_norm_c not in seen_q:
                    seen_q.add(q_norm_c)
                    items.append(row_c)
        except Exception:
            items = []
            seen_q = set()

    if len(items) >= max_items:
        items = items[:max_items]
        print(f"♻️ Resuming cached CosyQA ({len(items)} items) without re-streaming.", flush=True)
    else:
        from datasets import Audio, load_dataset

        start_count = len(items)
        print(
            f"📥 Streaming CosyQA up to {max_items} real Chinese spoken QA "
            f"(resuming from {start_count}) from `JerryAGENDD/chinese_speech_cosy_audio`...",
            flush=True,
        )
        ds = load_dataset("JerryAGENDD/chinese_speech_cosy_audio", split="train", streaming=True)
        ds = ds.cast_column("audio", Audio(sampling_rate=SR_16K))

        ext = ".flac" if audio_format == "flac" else ".wav"
        new_since_flush = 0
        next_file_idx = start_count
        pending_futs: List[Any] = []

        def _drain_pending() -> None:
            for fut in pending_futs:
                fut.result()
            pending_futs.clear()

        with ThreadPoolExecutor(max_workers=8) as enc_pool:
            for row in ds:
                if len(items) >= max_items:
                    break
                q = sanitize_spoken_text(str(row.get("transcript") or "").strip())
                ds_ans = truncate_clean_spoken_sentences(str(row.get("answer") or "").strip(), max_chars=56)
                aud = row.get("audio")
                q_norm = _TRAJ_NORM_RE.sub("", q)
                if not aud or not q_norm or q_norm in seen_q:
                    continue
                if len(q) < 4 or len(q) > 65 or len(_ZH_CHAR_RE.findall(q)) < 3:
                    continue
                arr = np.asarray(aud["array"], dtype=np.float32)
                if arr.ndim > 1:
                    arr = arr.mean(axis=-1)
                dur = len(arr) / float(SR_16K)
                if dur < 0.7 or dur > 9.0 or not np.isfinite(arr).all():
                    continue
                seen_q.add(q_norm)
                idx = next_file_idx
                while (out_dir / f"audio_real_qa/qa_{idx:06d}{ext}").is_file():
                    idx += 1
                next_file_idx = idx + 1
                norm_arr = _norm_rms(arr, 0.085)
                rel_audio = f"audio_real_qa/qa_{idx:06d}{ext}"
                pending_futs.append(
                    enc_pool.submit(
                        _write_ingested_audio,
                        out_dir,
                        f"audio_real_qa/qa_{idx:06d}",
                        norm_arr,
                        audio_format,
                        SR_16K,
                    )
                )
                items.append({
                    "id": f"real_qa_{idx:06d}",
                    "question": q,
                    "dataset_answer": ds_ans,
                    "dur_sec": round(dur, 2),
                    "wav_path": rel_audio,
                })
                if 3.0 <= dur <= 6.2 and len(extra_refs) < 100:
                    rp = ref_dir / f"cosy_ref_{len(extra_refs):04d}.wav"
                    pending_futs.append(enc_pool.submit(sf.write, str(rp), norm_arr, SR_16K))
                    extra_refs.append({"wav_path": str(rp.relative_to(out_dir)), "text": q, "speaker": f"cosy_{idx}"})
                new_since_flush += 1
                if len(pending_futs) >= 64:
                    _drain_pending()
                if len(items) % 1000 == 0 or len(items) == max_items:
                    print(f"   Streamed {len(items)}/{max_items} real Chinese spoken questions...", flush=True)
                if new_since_flush >= 2000:
                    _drain_pending()
                    _atomic_write_jsonl(qa_out_path, items)
                    new_since_flush = 0
            _drain_pending()

        _atomic_write_jsonl(qa_out_path, items)

    if extra_refs:
        bm = json.loads(bank_meta_path.read_text(encoding="utf-8")) if bank_meta_path.is_file() else {
            "backchannels": [],
            "noises": [],
            "speaker_refs": [],
        }
        existing_ref_paths = {str(r.get("wav_path") or "") for r in bm.get("speaker_refs", [])}
        for ref in extra_refs:
            if ref["wav_path"] not in existing_ref_paths:
                bm.setdefault("speaker_refs", []).append(ref)
                existing_ref_paths.add(ref["wav_path"])
        _atomic_write_json(bank_meta_path, bm)

    fb_map = {it["question"]: it.get("dataset_answer", "") for it in items if it.get("dataset_answer")}
    cache: Dict[str, Dict[str, str]] = {}
    if ans_cache_path.is_file():
        try:
            cache = json.loads(ans_cache_path.read_text(encoding="utf-8"))
        except Exception:
            cache = {}
    missing = [it["question"] for it in items if it["question"] not in cache]
    if missing:
        if answer_mode == "dataset":
            for idx, it in enumerate(items):
                if it["question"] not in cache:
                    ans_d = it.get("dataset_answer") or _question_specific_fallback(it["question"], idx)
                    cache[it["question"]] = {"answer": ans_d, "source": "dataset"}
            _atomic_write_and_mirror_json(ans_cache_path, cache, mirror_dir=mirror_cache_dir, indent=1)
        elif answer_mode == "self_distill":
            own_dist = distiller is None
            dist_use = (
                distiller
                if distiller is not None
                else Gemma4Distiller(base_model, backend=distill_backend, batch_size=distill_batch_size)
            )
            try:
                ckpt_step = 2048
                for c0 in range(0, len(missing), ckpt_step):
                    sub_qs = missing[c0 : c0 + ckpt_step]
                    sd = _self_distill_gemma4(
                        sub_qs,
                        base_model,
                        batch_size=distill_batch_size,
                        distill_backend=distill_backend,
                        distiller=dist_use,
                        fallback_answers=fb_map,
                    )
                    for q, a in sd.items():
                        cache[q] = {"answer": a, "source": "gemma4_self_distill"}
                    _atomic_write_and_mirror_json(ans_cache_path, cache, mirror_dir=mirror_cache_dir, indent=1)
            finally:
                if own_dist:
                    dist_use.close()
        else:
            rng.shuffle(missing)
            mid = len(missing) // 2
            sd_qs, tc_qs = missing[:mid], missing[mid:]
            if sd_qs:
                sd = _self_distill_gemma4(
                    sd_qs,
                    base_model,
                    batch_size=distill_batch_size,
                    distill_backend=distill_backend,
                    distiller=distiller,
                    fallback_answers=fb_map,
                )
                for q, a in sd.items():
                    cache[q] = {"answer": a, "source": "gemma4_self_distill"}
                _atomic_write_and_mirror_json(ans_cache_path, cache, mirror_dir=mirror_cache_dir, indent=1)
            if tc_qs:
                if distiller is not None:
                    distiller.close()
                tc = _polish_with_local_teacher(tc_qs, teacher_model)
                for q, a in tc.items():
                    cache[q] = {"answer": a, "source": f"teacher:{teacher_model}"}
                _atomic_write_and_mirror_json(ans_cache_path, cache, mirror_dir=mirror_cache_dir, indent=1)

    for idx, it in enumerate(items):
        fb_default = it["dataset_answer"] or _question_specific_fallback(it["question"], idx)
        c = cache.get(it["question"], {"answer": fb_default, "source": "dataset"})
        it["answer"] = truncate_clean_spoken_sentences(c["answer"], max_chars=56) or _question_specific_fallback(it["question"], idx)
        it["answer_source"] = c["source"]

    _atomic_write_jsonl(qa_out_path, items)
    return {
        "real_qa_items": len(items),
        "extra_speaker_refs": len(extra_refs),
        "answer_mode": answer_mode,
        "audio_format": audio_format,
    }


def _expand_daily_chat_trajectories(target_count: int, rng: random.Random) -> List[Dict[str, Any]]:
    pool: List[Dict[str, Any]] = []
    seen_keys: set[str] = set()

    def _add(cat: str, turns: List[Dict[str, Any]]) -> None:
        key = "|".join(t["user"] for t in turns)
        if key in seen_keys:
            return
        seen_keys.add(key)
        cleaned_turns: List[Dict[str, Any]] = []
        for t in turns:
            row = {
                "user": sanitize_spoken_text(t["user"]),
                "assistant": truncate_clean_spoken_sentences(t["assistant"], max_chars=52) or "好呀，咱们接着聊。",
            }
            if t.get("hesitation_part1") and t.get("hesitation_part2"):
                row["hesitation_part1"] = sanitize_spoken_text(t["hesitation_part1"])
                row["hesitation_part2"] = sanitize_spoken_text(t["hesitation_part2"])
            cleaned_turns.append(row)
        pool.append({"category": cat, "turns": cleaned_turns})

    for item in BASE_DAILY_CHAT_TRAJECTORIES:
        _add(item["category"], item["turns"])

    greetings_open = ["喂你好，现在能听见吗？", "哈喽在不在，麦的声音正常吗？", "嗨听得到我说话不？", "喂喂，测试下声音清楚吗？"]
    greetings_fup = [
        ("我在客厅沙发上坐着聊呢。", "客厅收音很清晰，你就舒服靠着说吧。"),
        ("刚连上桌面麦克风试一下。", "桌面麦声音很饱满，一点电流声都没有。"),
        ("边收拾书桌边跟你聊两句。", "好呀，一边整理一边聊时间过得快。"),
        ("在阳台上吹风呢怕有风声。", "风声很小不影响，能清楚听见你的声音。"),
    ]
    for g0 in greetings_open:
        for u1, a1 in greetings_fup:
            _add("greetings_and_mic_check", [
                {"user": g0, "assistant": "听得见呀，声音清清楚楚的，你说就行。"},
                {"user": u1, "assistant": a1},
            ])

    for d in _PARAM_SLOTS["dishes"]:
        for p in _PARAM_SLOTS["places"]:
            _add("casual_daily_banter", [
                {"user": f"今晚打算自己在家做个{d}尝尝。", "assistant": f"哇{d}很下饭呀，家里食材都备齐了吗？"},
                {"user": f"备齐了，吃完晚饭还想去{p}溜达半小时消消食。", "assistant": f"吃饱去{p}慢悠悠走一圈吹吹风，这晚上安排得太舒服了。"},
            ])

    for tr in _PARAM_SLOTS["tired_reasons"]:
        for dr in _PARAM_SLOTS["drinks"]:
            _add("tired_stressed_empathy", [
                {"user": f"今天{tr}，现在肩膀又酸又沉。", "assistant": "忙活这么久肯定累坏了，快坐下来把肩膀沉下去松一松。"},
                {"user": f"准备给自己泡杯{dr}歇一会儿。", "assistant": f"捧杯{dr}慢慢喝两口，今晚剩下的时间就彻底放空休息吧。"},
                {"user": "嗯，跟你说两句感觉紧绷的劲儿缓过来了。", "assistant": "能让你松口气就好，随时都在这儿陪你。"},
            ])

    curiosity_topics = [
        ("为什么切开的土豆泡在水里就不会变黑？", "水把空气隔开了，还洗掉了表面的淀粉和多酚氧化酶，炒出来也更脆爽。"),
        ("为什么猫咪喝水的时候喜欢用爪子先试探一下水面？", "猫看近处静止的水面不太好判断深浅，用爪子点一下激起波纹就能看清位置了。"),
        ("为什么煮饺子水开后点两次凉水就不容易破皮？", "点凉水能稍微压住沸腾翻滚的力度，让热力均匀透进肉馅里，皮就不会先煮烂。"),
        ("为什么冬天脱羽绒服有时候在黑屋子里能看见小火花？", "化纤面料摩擦积攒了上千伏微弱静电，击穿空气瞬间就会闪出小火花，电流极小不伤人。"),
        ("为什么蜜蜂蜇完人之后自己也会死掉？", "工蜂的尾针带倒刺，扎进有弹性的皮肤拔不出来会连带拽出内脏，不过蜇昆虫就不会卡住。"),
        ("为什么新毛巾用几个月之后会变得硬邦邦的？", "自来水里的钙镁水垢加上残留皮脂附着在棉纤维上了，用温白醋水泡二十分钟就能变软。"),
    ]
    curiosity_fups = [
        "真的假的，那后来或者平时要注意啥？",
        "挺有意思的，再简单多说两句呗？",
        "原来是这个道理，那有没有什么实用小窍门？",
        "涨知识了，身边还有类似的例子吗？",
    ]
    for q0, a0 in curiosity_topics:
        for fu in curiosity_fups:
            _add("followup_curiosity", [
                {"user": q0, "assistant": a0},
                {"user": fu, "assistant": "平时留心观察生活里到处都是这种小物理小化学，顺着原理做就特别省心。"},
            ])

    for i, d1 in enumerate(_PARAM_SLOTS["dishes"]):
        d2 = _PARAM_SLOTS["dishes"][(i + 1) % len(_PARAM_SLOTS["dishes"])]
        for sp in _PARAM_SLOTS["sports"][:5]:
            p1 = f"我想问晚上吃{d1}会不会太油，"
            p2 = f"哦不对我说错了，我是想问做{d2}怎么调味更鲜？"
            _add("mid_chat_self_correction", [
                {
                    "user": p1 + p2,
                    "hesitation_part1": p1,
                    "hesitation_part2": p2,
                    "assistant": f"做{d2}少放重口味调料，起锅前加一点点盐和白胡椒提鲜，食材原本的甜味就出来了。",
                },
                {"user": f"好嘞记下了，吃完歇一小时再去{sp}。", "assistant": f"清淡晚饭配{sp}刚刚好，运动完睡得也香。"},
            ])

    for st in _PARAM_SLOTS["stains"]:
        for dr in _PARAM_SLOTS["drinks"][:5]:
            _add("practical_life_tips", [
                {"user": f"刚才喝{dr}分神，浅色卫衣上滴了一点{st}怎么洗呀？", "assistant": f"趁{st}还没干透先用纸巾按压吸掉表面液体，背面垫纸涂点洗洁精干搓再冲水最干净。"},
                {"user": "幸好问得及时，这就去卫生间处理一下。", "assistant": "越早处理越不留印子，去吧两分钟就搞定了。"},
            ])

    by_cat: Dict[str, List[Dict[str, Any]]] = {}
    for item in pool:
        by_cat.setdefault(item["category"], []).append(item)
    cat_names = sorted(by_cat.keys())
    for c_list in by_cat.values():
        rng.shuffle(c_list)

    stratified: List[Dict[str, Any]] = []
    idx = 0
    while len(stratified) < target_count and cat_names:
        for cn in cat_names:
            c_list = by_cat[cn]
            if c_list:
                stratified.append(dict(c_list[idx % len(c_list)]))
                if len(stratified) >= target_count:
                    break
        idx += 1
    rng.shuffle(stratified)
    return stratified[:target_count]


def _attach_hesitation_split(turns: List[Dict[str, Any]]) -> bool:
    for t in turns:
        if t.get("hesitation_part1") and t.get("hesitation_part2"):
            return True
        u = str(t.get("user") or "")
        if len(u) < 14 or "，" not in u:
            continue
        mid = len(u) // 2
        best_pair: Optional[Tuple[int, str, str]] = None
        for pos, ch in enumerate(u):
            if ch != "，":
                continue
            p1 = u[: pos + 1].strip()
            p2 = u[pos + 1 :].strip()
            if len(p1) >= 5 and len(p2) >= 5:
                dist = abs(pos - mid)
                if best_pair is None or dist < best_pair[0]:
                    best_pair = (dist, p1, p2)
        if best_pair is not None:
            t["hesitation_part1"] = best_pair[1]
            t["hesitation_part2"] = best_pair[2]
            return True
    return False


def _is_clean_spoken_zh_user(u: str, min_len: int, max_len: int, zh_ratio: float) -> bool:
    if not (min_len <= len(u) <= max_len):
        return False
    if len(_ZH_CHAR_RE.findall(u)) < max(3, int(len(u) * zh_ratio)):
        return False
    if "{" in u or "}" in u or _ASCII_WORD5_RE.search(u) or _BELLE_REJECT_RE.search(u):
        return False
    if any(tok in u for tok in DUOPRA_TOKENS.values()):
        return False
    return True


def _is_clean_spoken_zh_asst(a: str) -> bool:
    if not (4 <= len(a) <= 56):
        return False
    if len(_ZH_CHAR_RE.findall(a)) < 2:
        return False
    if "{" in a or "}" in a or _ASCII_WORD5_RE.search(a):
        return False
    if any(tok in a for tok in DUOPRA_TOKENS.values()):
        return False
    return True


def stream_real_multi_turn_trajectories(
    target_count: int,
    rng: random.Random,
    *,
    hesitation_turn_prob: float = 0.18,
) -> List[Dict[str, Any]]:
    if target_count <= 0:
        return []

    from datasets import load_dataset
    from huggingface_hub import hf_hub_download

    out: List[Dict[str, Any]] = []
    seen_user_keys: set[str] = set()
    seen_first_user: set[str] = set()
    seen_asst_keys: set[str] = set()

    def _try_accept(cat: str, turns: List[Dict[str, Any]]) -> bool:
        if len(turns) < 2:
            return False
        u_first = _TRAJ_NORM_RE.sub("", turns[0]["user"])
        u_key = "||".join(_TRAJ_NORM_RE.sub("", t["user"]) for t in turns)
        a_key = "||".join(_TRAJ_NORM_RE.sub("", t["assistant"]) for t in turns)
        if not u_first or not u_key or not a_key:
            return False
        if u_first in seen_first_user or u_key in seen_user_keys or a_key in seen_asst_keys:
            return False
        seen_first_user.add(u_first)
        seen_user_keys.add(u_key)
        seen_asst_keys.add(a_key)
        out.append({"category": cat, "turns": turns})
        return True

    n_nat_target = int(round(target_count * 0.55))
    n_belle_target = int(round(target_count * 0.35))
    n_svad_target = min(950, max(0, target_count - n_nat_target - n_belle_target))

    if n_svad_target > 0:
        try:
            svad_local = hf_hub_download(
                "KE-Team/SemanticVAD-Dataset", filename="trainset_15000.json", repo_type="dataset"
            )
            svad_rows = json.loads(Path(svad_local).read_text(encoding="utf-8"))
            svad_idxs = list(range(len(svad_rows)))
            rng.shuffle(svad_idxs)
            svad_added = 0
            for ridx in svad_idxs:
                if svad_added >= n_svad_target:
                    break
                row = svad_rows[ridx]
                if str(row.get("lang") or "").strip() != "中文" or str(row.get("output") or "").strip() != "<完成>":
                    continue
                inst = str(row.get("instruction") or "")
                h_users = re.findall(r"Human\[历史\]:\s*([^\n]+)", inst)
                h_agents = re.findall(r"Agent\[历史\]:\s*([^\n]+)", inst)
                m_rt = re.search(r"Human\[实时\]:\s*([^\n]+)", inst)
                if not h_users or not h_agents or not m_rt:
                    continue
                h_user = sanitize_spoken_text(h_users[-1].strip())
                rt_user = sanitize_spoken_text(m_rt.group(1).strip())
                h_agent = truncate_clean_spoken_sentences(h_agents[-1].strip(), max_chars=52)
                if (
                    _is_clean_spoken_zh_user(h_user, 4, 54, 0.60)
                    and _is_clean_spoken_zh_user(rt_user, 4, 54, 0.60)
                    and _is_clean_spoken_zh_asst(h_agent)
                ):
                    turns_sv = [
                        {"user": h_user, "assistant": h_agent},
                        {"user": rt_user, "assistant": "好呀，这个问题我跟您细说一下。"},
                    ]
                    if _try_accept("semantic_vad_multiturn", turns_sv):
                        svad_added += 1
        except Exception as e:
            print(f"   ⚠️ SemanticVAD multi-turn stream skipped ({e})", flush=True)

    def _iter_naturalconv() -> Iterator[List[Dict[str, Any]]]:
        ds_nat = load_dataset("xywang1/NaturalConv", split="train", streaming=True)
        for row in ds_nat:
            content = row.get("content") or []
            if not isinstance(content, list) or len(content) < 4:
                continue
            c0 = str(content[0] or "").strip()
            c1 = str(content[1] or "").strip()
            idx = 2 if (len(content) >= 6 and len(c0) <= 4 and len(c1) <= 4) else 0
            while idx + 4 <= len(content):
                win_len = 6 if (idx + 6 <= len(content) and rng.random() < 0.38) else 4
                seg = content[idx : idx + win_len]
                idx += win_len
                turns_nc: List[Dict[str, Any]] = []
                valid_win = True
                for k in range(0, win_len, 2):
                    u = sanitize_spoken_text(str(seg[k] or "").strip())
                    a = truncate_clean_spoken_sentences(str(seg[k + 1] or "").strip(), max_chars=52)
                    if not _is_clean_spoken_zh_user(u, 4, 56, 0.60) or not _is_clean_spoken_zh_asst(a):
                        valid_win = False
                        break
                    turns_nc.append({"user": u, "assistant": a})
                if valid_win and 2 <= len(turns_nc) <= 3:
                    yield turns_nc

    def _iter_bellegroup() -> Iterator[List[Dict[str, Any]]]:
        ds_belle = load_dataset("BelleGroup/multiturn_chat_0.8M", split="train", streaming=True)
        role_split_re = re.compile(r"(?:^|\n)\s*(Human|Assistant)\s*:\s*")
        for row in ds_belle:
            inst = str(row.get("instruction") or "")
            out_txt = str(row.get("output") or "")
            if not inst or not out_txt:
                continue
            if _BELLE_REJECT_RE.search(inst) or _BELLE_REJECT_RE.search(out_txt):
                continue
            parts = role_split_re.split(inst.strip())
            if len(parts) < 5:
                continue
            roles = list(parts[1::2])
            texts = list(parts[2::2])
            if roles[-1] == "Assistant" and not texts[-1].strip():
                texts[-1] = out_txt.strip()
            elif roles[-1] == "Human":
                roles.append("Assistant")
                texts.append(out_txt.strip())
            if len(roles) % 2 != 0:
                continue
            pairs: List[Tuple[str, str]] = []
            ok_roles = True
            for ri in range(0, len(roles), 2):
                if roles[ri] != "Human" or roles[ri + 1] != "Assistant":
                    ok_roles = False
                    break
                pairs.append((texts[ri], texts[ri + 1]))
            if not ok_roles or len(pairs) < 2 or len(pairs) > 4:
                continue
            pairs = pairs[:3]
            turns_bg: List[Dict[str, Any]] = []
            valid_bg = True
            for raw_u, raw_a in pairs:
                u = sanitize_spoken_text(raw_u.strip())
                a = truncate_clean_spoken_sentences(raw_a.strip(), max_chars=52)
                if not _is_clean_spoken_zh_user(u, 4, 52, 0.65) or not _is_clean_spoken_zh_asst(a):
                    valid_bg = False
                    break
                turns_bg.append({"user": u, "assistant": a})
            if valid_bg and 2 <= len(turns_bg) <= 3:
                yield turns_bg

    nat_gen = _iter_naturalconv()
    belle_gen = _iter_bellegroup()

    nat_added = 0
    while nat_added < n_nat_target and len(out) < target_count:
        cand = next(nat_gen, None)
        if cand is None:
            break
        if _try_accept("naturalconv_daily", cand):
            nat_added += 1

    belle_added = 0
    while belle_added < n_belle_target and len(out) < target_count:
        cand = next(belle_gen, None)
        if cand is None:
            break
        if _try_accept("bellegroup_spoken_qa", cand):
            belle_added += 1

    nat_exhausted = False
    belle_exhausted = False
    turn_toggle = 0
    while len(out) < target_count and not (nat_exhausted and belle_exhausted):
        if (turn_toggle % 2 == 0 and not nat_exhausted) or belle_exhausted:
            cand = next(nat_gen, None)
            if cand is None:
                nat_exhausted = True
            else:
                _try_accept("naturalconv_daily", cand)
        else:
            cand = next(belle_gen, None)
            if cand is None:
                belle_exhausted = True
            else:
                _try_accept("bellegroup_spoken_qa", cand)
        turn_toggle += 1

    for tr in out:
        if hesitation_turn_prob > 0.0 and rng.random() < hesitation_turn_prob:
            _attach_hesitation_split(tr["turns"])

    rng.shuffle(out)
    cats = Counter(x["category"] for x in out)
    print(f"   ✅ Streamed {len(out)}/{target_count} unique real multi-turn trajectories: {dict(cats)}", flush=True)
    return out[:target_count]


def _distill_multi_turn_gemma4(
    trajectories: List[Dict[str, Any]],
    base_model: str,
    batch_size: int = 0,
    cache_path: Optional[Path] = None,
    *,
    distill_backend: str = "auto",
    distiller: Optional[Gemma4Distiller] = None,
    mirror_cache_dir: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    cache: Dict[str, List[str]] = {}
    if cache_path is not None and cache_path.is_file():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cache = {}

    def _traj_key(tr: Dict[str, Any]) -> str:
        return " || ".join(t["user"] for t in tr["turns"])

    todo_indices = [idx for idx, tr in enumerate(trajectories) if _traj_key(tr) not in cache]
    if todo_indices:
        own_distiller = distiller is None
        dist = (
            distiller
            if distiller is not None
            else Gemma4Distiller(base_model, backend=distill_backend, batch_size=batch_size)
        )
        sys_p = (
            "你是温暖自然的全双工中文语音伙伴。请根据上下文用1到2句简短地道口语回应用户，"
            "每次不超过48字，严禁Markdown符号、星号、分点列表或生硬套话。"
        )
        try:
            dist.ensure_initialized()
            step_chunk = 2048 if dist.backend == "vllm" else max(1024, dist.batch_size * 16)
            print(
                f"🧠 Multi-turn in-context self-distilling {len(todo_indices)} daily chats via `{dist.backend}` ({base_model})...",
                flush=True,
            )
            for bi in range(0, len(todo_indices), step_chunk):
                batch_idxs = todo_indices[bi : bi + step_chunk]
                max_turns = max(len(trajectories[idx]["turns"]) for idx in batch_idxs)
                gen_replies: Dict[int, List[str]] = {idx: [] for idx in batch_idxs}

                for t_step in range(max_turns):
                    active_idxs = [idx for idx in batch_idxs if t_step < len(trajectories[idx]["turns"])]
                    if not active_idxs:
                        continue
                    prompts: List[str] = []
                    for idx in active_idxs:
                        turns = trajectories[idx]["turns"]
                        is_non_final = t_step < len(turns) - 1
                        partner_hint = str(turns[t_step].get("partner_hint") or "").strip() if is_non_final else ""
                        if partner_hint:
                            turn_sys_p = (
                                f"{sys_p}\n"
                                f"本轮回答请自然顺应以下对话走向，保证用户下一句能流畅衔接，不可照抄原话：{partner_hint[:60]}"
                            )
                        else:
                            turn_sys_p = sys_p
                        parts = [f"<|turn>system\n{turn_sys_p}<turn|>\n"]
                        for prev_k in range(t_step):
                            parts.append(f"<|turn>user\n{turns[prev_k]['user']}<turn|>\n")
                            parts.append(f"<|turn>model\n{gen_replies[idx][prev_k]}<turn|>\n")
                        parts.append(f"<|turn>user\n{turns[t_step]['user']}<turn|>\n<|turn>model\n")
                        prompts.append("".join(parts))

                    raw_outs = dist.generate_prompts(prompts, max_new_tokens=88, temperature=0.68, top_p=0.90)
                    for idx, raw in zip(active_idxs, raw_outs):
                        t_obj = trajectories[idx]["turns"][t_step]
                        seed_fb = str(t_obj.get("assistant") or "")
                        trunc = truncate_clean_spoken_sentences(raw, max_chars=52)
                        if len(trunc) >= 4:
                            gen_replies[idx].append(trunc)
                        elif len(seed_fb) >= 4 and seed_fb != "好呀，这个问题我跟您细说一下。":
                            gen_replies[idx].append(seed_fb)
                        else:
                            gen_replies[idx].append(_question_specific_fallback(t_obj["user"], idx))

                for idx in batch_idxs:
                    cache[_traj_key(trajectories[idx])] = gen_replies[idx]
                if cache_path is not None:
                    _atomic_write_and_mirror_json(cache_path, cache, mirror_dir=mirror_cache_dir, indent=1)
        finally:
            if own_distiller:
                dist.close()

    out_items: List[Dict[str, Any]] = []
    for i, tr in enumerate(trajectories):
        replies = cache.get(_traj_key(tr))
        turns_out: List[Dict[str, Any]] = []
        for ti, t in enumerate(tr["turns"]):
            ans = replies[ti] if (replies and ti < len(replies)) else str(t.get("assistant") or "")
            clean_ans = truncate_clean_spoken_sentences(ans, max_chars=52)
            if len(clean_ans) < 4:
                clean_ans = _question_specific_fallback(t["user"], i * 4 + ti)
            row: Dict[str, Any] = {
                "user": t["user"],
                "assistant": clean_ans,
            }
            if t.get("wav_path"):
                row["wav_path"] = t["wav_path"]
            if t.get("hesitation_wav1") and t.get("hesitation_wav2"):
                row["hesitation_wav1"] = t["hesitation_wav1"]
                row["hesitation_wav2"] = t["hesitation_wav2"]
                row["hesitation_pause_sec"] = float(t.get("hesitation_pause_sec", 1.0))
            if t.get("hesitation_part1") and t.get("hesitation_part2"):
                row["hesitation_part1"] = t["hesitation_part1"]
                row["hesitation_part2"] = t["hesitation_part2"]
            turns_out.append(row)
        out_items.append({
            "id": f"daily_chat_{i:06d}",
            "category": tr["category"],
            "turns": turns_out,
            "answer_source": "gemma4_self_distill",
        })
    return out_items


def _parse_ramc_transcript(txt_path: Path) -> Tuple[List[Tuple[float, float, str, str, bool]], List[Tuple[float, float]]]:
    speech_segs: List[Tuple[float, float, str, str, bool]] = []
    noise_spans: List[Tuple[float, float]] = []
    for raw_ln in txt_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        ln = raw_ln.rstrip("\r\n")
        if not ln.strip() or "爱数智慧" in ln:
            continue
        parts = ln.split("\t")
        if len(parts) < 2:
            continue
        m = _RAMC_TS_RE.match(parts[0].strip())
        if not m:
            continue
        st = float(m.group(1))
        en = float(m.group(2))
        if en <= st or st < 0.0:
            continue
        spk = parts[1].strip()
        if spk == _RAMC_NOISE_SPEAKER:
            noise_spans.append((st, en))
            continue
        if len(parts) < 4:
            continue
        raw_txt = parts[3].strip()
        has_bad = any(tok in raw_txt for tok in _RAMC_REJECT_TOKENS) or ("[" in raw_txt and "]" in raw_txt)
        clean = "" if has_bad else sanitize_spoken_text(raw_txt)
        speech_segs.append((st, en, spk, clean, bool(clean)))
    speech_segs.sort(key=lambda x: (x[0], x[1]))
    return speech_segs, noise_spans


def _slice_ramc_conversation_worker(
    args: Tuple[str, str, str, str, str, int, int, int, bool, int],
) -> Dict[str, Any]:
    (
        conv_id,
        txt_path_str,
        wav_path_str,
        out_dir_str,
        audio_format,
        max_bc_file,
        max_noise_file,
        max_barge_file,
        cleanup_raw,
        conv_seed,
    ) = args
    txt_p = Path(txt_path_str)
    wav_p = Path(wav_path_str)
    out_dir = Path(out_dir_str)
    local_rng = random.Random(conv_seed)
    daily_out: List[Dict[str, Any]] = []
    barge_out: List[Dict[str, Any]] = []
    bc_out: List[Dict[str, Any]] = []
    noise_out: List[str] = []

    try:
        speech_segs, noise_spans = _parse_ramc_transcript(txt_p)
        if not speech_segs:
            return {"conv_id": conv_id, "daily": [], "barge": [], "backchannels": [], "noises": []}
        wav_raw, sr = sf.read(str(wav_p), dtype="float32")
        if wav_raw.ndim > 1:
            wav_raw = wav_raw.mean(axis=-1)
        wav = _resample_1d(wav_raw, int(sr), SR_16K) if int(sr) != SR_16K else np.asarray(wav_raw, dtype=np.float32)
        n_samples = len(wav)
        if n_samples < UNIT_SAMPLES:
            return {"conv_id": conv_id, "daily": [], "barge": [], "backchannels": [], "noises": []}

        noise_dir = out_dir / "acoustic_bank" / "noises"
        bc_dir = out_dir / "acoustic_bank" / "backchannels"
        noise_dir.mkdir(parents=True, exist_ok=True)
        bc_dir.mkdir(parents=True, exist_ok=True)

        for st_n, en_n in noise_spans:
            if len(noise_out) >= max_noise_file:
                break
            if en_n - st_n < 1.0:
                continue
            s0 = max(0, int(round(st_n * SR_16K)))
            s1 = s0 + UNIT_SAMPLES
            if s1 > n_samples:
                continue
            clip = wav[s0:s1]
            if not np.isfinite(clip).all():
                continue
            clip_c = clip - float(np.mean(clip))
            rms = float(np.sqrt(np.mean(clip_c**2)))
            if 0.0005 <= rms <= 0.04:
                np_out = noise_dir / f"ramc_noise_{conv_id}_{len(noise_out):02d}.wav"
                sf.write(str(np_out), np.clip(clip, -0.95, 0.95).astype(np.float32), SR_16K)
                noise_out.append(str(np_out.relative_to(out_dir)))

        prefix_max_end: List[float] = []
        cur_max_end = -math.inf
        for _, en_s, _, _, _ in speech_segs:
            if en_s > cur_max_end:
                cur_max_end = en_s
            prefix_max_end.append(cur_max_end)

        non_overlap: List[Tuple[float, float, str, str]] = []
        for idx_s, (st, en, spk, clean, is_clean) in enumerate(speech_segs):
            if not is_clean:
                continue
            overlapped = False
            for j in range(idx_s - 1, -1, -1):
                if prefix_max_end[j] <= st:
                    break
                st2, en2, spk2, _, _ = speech_segs[j]
                if spk2 != spk and st2 < en and en2 > st:
                    overlapped = True
                    break
            if not overlapped:
                for j in range(idx_s + 1, len(speech_segs)):
                    st2, en2, spk2, _, _ = speech_segs[j]
                    if st2 >= en:
                        break
                    if spk2 != spk and st2 < en and en2 > st:
                        overlapped = True
                        break
            if not overlapped:
                non_overlap.append((st, en, spk, clean))

        collapsed: List[Dict[str, Any]] = []
        for st, en, spk, txt in non_overlap:
            if collapsed:
                prev = collapsed[-1]
                gap = st - prev["end"]
                merged_dur = en - prev["start"]
                merged_txt = prev["text"] + ("，" if prev["text"][-1] not in "，。！？?!" else "") + txt
                if prev["spk"] == spk and 0.0 <= gap <= 2.2 and merged_dur <= 9.0 and len(merged_txt) <= 68:
                    prev["end"] = en
                    prev["text"] = merged_txt
                    prev["segs"].append((st, en, txt))
                    continue
            collapsed.append({
                "spk": spk,
                "start": st,
                "end": en,
                "text": txt,
                "segs": [(st, en, txt)],
            })

        def _extract_valid_clip(st_s: float, en_s: float, target_rms: float = 0.085) -> Optional[np.ndarray]:
            s0 = max(0, int(round(st_s * SR_16K)))
            s1 = min(n_samples, int(round(en_s * SR_16K)))
            if s1 - s0 < int(0.20 * SR_16K):
                return None
            seg = wav[s0:s1]
            if not np.isfinite(seg).all():
                return None
            seg_c = seg - float(np.mean(seg))
            if float(np.sqrt(np.mean(seg_c**2))) < 0.002:
                return None
            normed = _norm_rms(seg, target_rms)
            if is_mock_harmonic_tone(normed, sr=SR_16K):
                return None
            return normed

        def _find_hesitation_split(turn_obj: Dict[str, Any]) -> Optional[Tuple[float, float, float, float, float]]:
            segs = turn_obj["segs"]
            if len(segs) < 2:
                return None
            best: Optional[Tuple[float, float, float, float, float, float]] = None
            for k in range(len(segs) - 1):
                gap = segs[k + 1][0] - segs[k][1]
                if not (0.65 <= gap <= 1.65):
                    continue
                p1_s, p1_e = segs[0][0], segs[k][1]
                p2_s, p2_e = segs[k + 1][0], segs[-1][1]
                if (p1_e - p1_s) >= 0.40 and (p2_e - p2_s) >= 0.40:
                    score = abs(gap - 1.1)
                    if best is None or score < best[0]:
                        best = (score, p1_s, p1_e, p2_s, p2_e, gap)
            if best is None:
                return None
            return best[1], best[2], best[3], best[4], best[5]

        used_user_turn_idxs: set[int] = set()
        used_window_turn_idxs: set[int] = set()
        idx = 0
        win_i = 0
        while idx + 4 <= len(collapsed):
            n_u = 3 if (idx + 6 <= len(collapsed) and local_rng.random() < 0.25) else 2
            stride = 2 * n_u
            if idx + stride > len(collapsed):
                n_u = 2
                stride = 4
            block = collapsed[idx : idx + stride]
            spk_u = block[0]["spk"]
            spk_p = block[1]["spk"]
            if spk_u == spk_p:
                idx += 1
                continue
            alt_ok = all(block[2 * k]["spk"] == spk_u and block[2 * k + 1]["spk"] == spk_p for k in range(n_u))
            if not alt_ok:
                idx += 1
                continue

            emitted_any = False
            for view_off in (0, 1):
                prepared_turns: List[Tuple[int, Dict[str, Any], np.ndarray, Optional[Tuple[np.ndarray, np.ndarray, float]], str]] = []
                view_ok = True
                for k in range(n_u):
                    u_pos = 2 * k + view_off
                    ut = block[u_pos]
                    pt = block[u_pos + 1] if (u_pos + 1) < stride else None
                    dur_u = ut["end"] - ut["start"]
                    u_txt = ut["text"]
                    p_txt = pt["text"] if pt is not None else ""
                    if not (0.7 <= dur_u <= 9.0) or not (4 <= len(u_txt) <= 68) or len(_ZH_CHAR_RE.findall(u_txt)) < 3:
                        view_ok = False
                        break
                    if k < n_u - 1 and len(p_txt) < 2:
                        view_ok = False
                        break
                    w_full = _extract_valid_clip(ut["start"], ut["end"], target_rms=0.085)
                    if w_full is None:
                        view_ok = False
                        break
                    hes_pair: Optional[Tuple[np.ndarray, np.ndarray, float]] = None
                    hes_bounds = _find_hesitation_split(ut)
                    if hes_bounds is not None:
                        w1 = _extract_valid_clip(hes_bounds[0], hes_bounds[1], target_rms=0.085)
                        w2 = _extract_valid_clip(hes_bounds[2], hes_bounds[3], target_rms=0.085)
                        if w1 is not None and w2 is not None:
                            hes_pair = (w1, w2, hes_bounds[4])
                    prepared_turns.append((idx + u_pos, ut, w_full, hes_pair, p_txt))

                if not view_ok:
                    continue

                turns_meta: List[Dict[str, Any]] = []
                for k, (abs_i, ut, w_full, hes_pair, p_txt) in enumerate(prepared_turns):
                    rel_w = _write_ingested_audio(
                        out_dir, f"audio_ramc/{conv_id}_d{win_i:03d}_t{k}", w_full, audio_format=audio_format, sr=SR_16K
                    )
                    t_row: Dict[str, Any] = {
                        "user": ut["text"],
                        "assistant": truncate_clean_spoken_sentences(p_txt, max_chars=52) or "",
                        "wav_path": rel_w,
                    }
                    if k < n_u - 1 and p_txt:
                        t_row["partner_hint"] = p_txt[:80]
                    if hes_pair is not None:
                        rel_h1 = _write_ingested_audio(
                            out_dir, f"audio_ramc/{conv_id}_d{win_i:03d}_t{k}_h1", hes_pair[0], audio_format=audio_format, sr=SR_16K
                        )
                        rel_h2 = _write_ingested_audio(
                            out_dir, f"audio_ramc/{conv_id}_d{win_i:03d}_t{k}_h2", hes_pair[1], audio_format=audio_format, sr=SR_16K
                        )
                        t_row["hesitation_wav1"] = rel_h1
                        t_row["hesitation_wav2"] = rel_h2
                        t_row["hesitation_pause_sec"] = round(hes_pair[2], 3)
                    turns_meta.append(t_row)
                    used_user_turn_idxs.add(abs_i)

                daily_out.append({
                    "category": "magicdata_ramc_daily",
                    "conv_id": conv_id,
                    "turns": turns_meta,
                })
                win_i += 1
                emitted_any = True

            if not emitted_any:
                idx += 1
                continue
            for k in range(stride):
                used_window_turn_idxs.add(idx + k)
            idx += stride

        candidate_order = [i for i in range(len(collapsed)) if i not in used_window_turn_idxs] + [
            i for i in range(len(collapsed)) if i in used_window_turn_idxs and i not in used_user_turn_idxs
        ]
        for ti in candidate_order:
            if len(barge_out) >= max_barge_file:
                break
            ut = collapsed[ti]
            dur_u = ut["end"] - ut["start"]
            u_txt = ut["text"]
            if not (0.8 <= dur_u <= 4.5) or not (5 <= len(u_txt) <= 34) or len(_ZH_CHAR_RE.findall(u_txt)) < 4:
                continue
            w_b = _extract_valid_clip(ut["start"], ut["end"], target_rms=0.085)
            if w_b is None:
                continue
            rel_b = _write_ingested_audio(
                out_dir, f"audio_ramc/{conv_id}_b{len(barge_out):03d}", w_b, audio_format=audio_format, sr=SR_16K
            )
            barge_out.append({
                "id": f"ramc_barge_{conv_id}_{len(barge_out):03d}",
                "question": u_txt,
                "dur_sec": round(dur_u, 2),
                "wav_path": rel_b,
            })
            used_user_turn_idxs.add(ti)

        for ti in range(len(collapsed)):
            if len(bc_out) >= max_bc_file:
                break
            if ti in used_user_turn_idxs:
                continue
            ut = collapsed[ti]
            dur_u = ut["end"] - ut["start"]
            u_txt = ut["text"]
            if not (0.22 <= dur_u <= 0.95) or not (1 <= len(u_txt) <= 6) or len(_ZH_CHAR_RE.findall(u_txt)) < 1:
                continue
            w_bc = _extract_valid_clip(ut["start"], ut["end"], target_rms=0.075)
            if w_bc is None:
                continue
            wp_bc = bc_dir / f"ramc_bc_{conv_id}_{len(bc_out):02d}.wav"
            sf.write(str(wp_bc), w_bc, SR_16K)
            bc_out.append({"wav_path": str(wp_bc.relative_to(out_dir)), "text": u_txt})
            used_user_turn_idxs.add(ti)

        return {
            "conv_id": conv_id,
            "daily": daily_out,
            "barge": barge_out,
            "backchannels": bc_out,
            "noises": noise_out,
        }
    except Exception:
        return {"conv_id": conv_id, "daily": [], "barge": [], "backchannels": [], "noises": []}
    finally:
        if cleanup_raw:
            wav_p.unlink(missing_ok=True)
            txt_p.unlink(missing_ok=True)


def _merge_ramc_acoustic_bank(
    out_dir: Path,
    ramc_bcs: Sequence[Dict[str, Any]],
    ramc_noises: Sequence[str],
) -> Tuple[int, int]:
    bank_meta_path = out_dir / "acoustic_bank" / "bank_index.json"
    bm: Dict[str, Any] = {"backchannels": [], "noises": [], "speaker_refs": []}
    if bank_meta_path.is_file():
        try:
            bm = json.loads(bank_meta_path.read_text(encoding="utf-8"))
        except Exception:
            bm = {"backchannels": [], "noises": [], "speaker_refs": []}

    existing_bc_paths = {str(x.get("wav_path") or "") for x in bm.get("backchannels", [])}
    added_bc = 0
    for bc in ramc_bcs:
        wp = str(bc.get("wav_path") or "")
        if wp and wp not in existing_bc_paths and (out_dir / wp).is_file():
            bm.setdefault("backchannels", []).append(bc)
            existing_bc_paths.add(wp)
            added_bc += 1

    existing_noise_paths = {str(x) for x in bm.get("noises", [])}
    added_noise = 0
    for np_rel in ramc_noises:
        if np_rel and np_rel not in existing_noise_paths and (out_dir / np_rel).is_file():
            bm.setdefault("noises", []).append(np_rel)
            existing_noise_paths.add(np_rel)
            added_noise += 1

    _atomic_write_json(bank_meta_path, bm)
    return added_bc, added_noise


def ingest_magicdata_ramc(
    out_dir: Path,
    *,
    max_daily_sessions: int = 21000,
    max_barge_items: int = 6500,
    splits: Tuple[str, ...] = ("train", "dev"),
    audio_format: str = "flac",
    base_model: str = "google/gemma-4-E2B-it",
    distill_batch_size: int = 0,
    distill_backend: str = "auto",
    distiller: Optional[Gemma4Distiller] = None,
    workers: int = 8,
    mirror_cache_dir: Optional[Path] = None,
    offline_mock: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    """Ingest 100% real human Mandarin dialogues, barge-ins & acoustics from `EaseZh/magicdata_ramc`."""
    for sp in splits:
        if sp not in ("train", "dev"):
            raise ValueError(f"Forbidden or unknown RAMC split `{sp}`; only train/dev are permitted.")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "audio_ramc").mkdir(parents=True, exist_ok=True)
    (out_dir / "acoustic_bank" / "backchannels").mkdir(parents=True, exist_ok=True)
    (out_dir / "acoustic_bank" / "noises").mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    daily_out_path = out_dir / "daily_chat_items.jsonl"
    barge_out_path = out_dir / "ramc_barge_items.jsonl"
    manifest_path = out_dir / "ramc_raw_manifest.json"
    daily_cache_path = out_dir / "daily_chat_cache.json"
    barge_cache_path = out_dir / "ramc_barge_cache.json"

    daily_raw: List[Dict[str, Any]] = []
    barge_raw: List[Dict[str, Any]] = []
    ramc_bcs: List[Dict[str, Any]] = []
    ramc_noises: List[str] = []
    resumed_raw = False

    if manifest_path.is_file():
        try:
            mf = json.loads(manifest_path.read_text(encoding="utf-8"))
            cand_daily: List[Dict[str, Any]] = []
            for tr in mf.get("daily_raw", []):
                turns_v: List[Dict[str, Any]] = []
                all_ok = True
                for t in tr.get("turns", []):
                    wp = str(t.get("wav_path") or "")
                    if not wp or not (out_dir / wp).is_file():
                        all_ok = False
                        break
                    t_clean = dict(t)
                    h1 = str(t_clean.get("hesitation_wav1") or "")
                    h2 = str(t_clean.get("hesitation_wav2") or "")
                    if not (h1 and h2 and (out_dir / h1).is_file() and (out_dir / h2).is_file()):
                        t_clean.pop("hesitation_wav1", None)
                        t_clean.pop("hesitation_wav2", None)
                        t_clean.pop("hesitation_pause_sec", None)
                    turns_v.append(t_clean)
                if all_ok and len(turns_v) >= 2:
                    cand_daily.append({**tr, "turns": turns_v})

            cand_barge = [
                it for it in mf.get("barge_raw", [])
                if it.get("wav_path") and (out_dir / str(it["wav_path"])).is_file()
            ]
            req_daily = (max_daily_sessions if max_daily_sessions <= 300 else 120) if offline_mock else max_daily_sessions
            req_barge = (max_barge_items if max_barge_items <= 300 else 60) if offline_mock else max_barge_items
            manifest_splits = set(mf.get("splits") or ())
            if (
                (len(cand_daily) >= req_daily and len(cand_barge) >= req_barge)
                or (bool(mf.get("exhausted")) and set(splits).issubset(manifest_splits) and len(cand_daily) > 0)
            ):
                daily_raw = cand_daily[:max_daily_sessions]
                barge_raw = cand_barge[:max_barge_items]
                resumed_raw = True
                print(
                    f"♻️ Resuming cached RAMC manifest ({len(daily_raw)} daily | {len(barge_raw)} barge) "
                    "without re-downloading tar archives.",
                    flush=True,
                )
        except Exception:
            resumed_raw = False

    if not resumed_raw and offline_mock:
        mock_daily_n = max_daily_sessions if max_daily_sessions <= 300 else 120
        mock_barge_n = max_barge_items if max_barge_items <= 300 else 60
        base_trajs = _expand_daily_chat_trajectories(mock_daily_n, rng)
        for di, tr in enumerate(base_trajs):
            turns_m: List[Dict[str, Any]] = []
            for ti, t in enumerate(tr["turns"]):
                u_txt = str(t["user"])
                dur_u = max(0.85, min(3.8, 0.14 * max(5, len(u_txt))))
                w_full = synth_broadband_speech_proxy(f"ramc_d_{di}_{ti}:{u_txt}", dur_u, target_rms=0.085)
                rel_w = _write_ingested_audio(
                    out_dir, f"audio_ramc/mock_d{di:04d}_t{ti}", w_full, audio_format=audio_format, sr=SR_16K
                )
                row_m: Dict[str, Any] = {
                    "user": u_txt,
                    "assistant": str(t.get("assistant") or ""),
                    "wav_path": rel_w,
                }
                if ti < len(tr["turns"]) - 1:
                    row_m["partner_hint"] = str(t.get("assistant") or "")
                if (t.get("hesitation_part1") and t.get("hesitation_part2")) or (ti == 0 and di % 3 == 0):
                    w_h1 = synth_broadband_speech_proxy(f"ramc_h1_{di}_{ti}:{u_txt}", 0.72, target_rms=0.085)
                    w_h2 = synth_broadband_speech_proxy(f"ramc_h2_{di}_{ti}:{u_txt}", 0.78, target_rms=0.085)
                    row_m["hesitation_wav1"] = _write_ingested_audio(
                        out_dir, f"audio_ramc/mock_d{di:04d}_t{ti}_h1", w_h1, audio_format=audio_format, sr=SR_16K
                    )
                    row_m["hesitation_wav2"] = _write_ingested_audio(
                        out_dir, f"audio_ramc/mock_d{di:04d}_t{ti}_h2", w_h2, audio_format=audio_format, sr=SR_16K
                    )
                    row_m["hesitation_pause_sec"] = round(rng.uniform(0.75, 1.45), 3)
                turns_m.append(row_m)
            daily_raw.append({"category": "magicdata_ramc_daily", "turns": turns_m})

        for bi in range(mock_barge_n):
            q_b, a_b = MOCK_QA_POOL[bi % len(MOCK_QA_POOL)]
            q_short = q_b[:26]
            dur_b = 1.15 + 0.15 * (bi % 7)
            w_b = synth_broadband_speech_proxy(f"ramc_b_{bi}:{q_short}", dur_b, target_rms=0.085)
            rel_b = _write_ingested_audio(
                out_dir, f"audio_ramc/mock_b{bi:04d}", w_b, audio_format=audio_format, sr=SR_16K
            )
            barge_raw.append({
                "id": f"ramc_barge_{bi:06d}",
                "question": q_short,
                "answer": truncate_clean_spoken_sentences(a_b, max_chars=52),
                "dur_sec": round(dur_b, 2),
                "wav_path": rel_b,
            })

        bc_dir = out_dir / "acoustic_bank" / "backchannels"
        noise_dir = out_dir / "acoustic_bank" / "noises"
        for ci, ph in enumerate(DEFAULT_BACKCHANNEL_PHRASES[:6]):
            wp = bc_dir / f"ramc_bc_mock_{ci:02d}.wav"
            sf.write(str(wp), synth_broadband_speech_proxy(f"ramc_bc:{ph}", 0.45, target_rms=0.075), SR_16K)
            ramc_bcs.append({"wav_path": str(wp.relative_to(out_dir)), "text": ph})
        for ni in range(4):
            wp = noise_dir / f"ramc_noise_mock_{ni:02d}.wav"
            np_r = np.random.RandomState(900 + ni)
            b_lp, a_lp = butter(1, 900.0 / (0.5 * SR_16K), btype="lowpass")
            w_n = lfilter(b_lp, a_lp, np_r.randn(UNIT_SAMPLES).astype(np.float32)).astype(np.float32) * 0.01
            sf.write(str(wp), w_n, SR_16K)
            ramc_noises.append(str(wp.relative_to(out_dir)))

        _merge_ramc_acoustic_bank(out_dir, ramc_bcs, ramc_noises)
        _atomic_write_json(
            manifest_path,
            {
                "daily_raw": daily_raw,
                "barge_raw": barge_raw,
                "splits": list(splits),
                "target_daily": int(max_daily_sessions),
                "target_barge": int(max_barge_items),
                "exhausted": False,
                "ramc_backchannels": len(ramc_bcs),
                "ramc_noises": len(ramc_noises),
            },
            indent=1,
        )

    elif not resumed_raw:
        from huggingface_hub import hf_hub_download

        seen_first_user: set[str] = set()
        seen_user_keys: set[str] = set()
        seen_barge_q: set[str] = set()
        eff_workers = max(1, int(workers))
        extract_dir = out_dir / "_ramc_extract"

        def _accept_worker_result(res: Dict[str, Any]) -> None:
            for tr in res.get("daily", []):
                if len(daily_raw) >= max_daily_sessions:
                    break
                turns_c = tr.get("turns") or []
                if len(turns_c) < 2:
                    continue
                u_first = _TRAJ_NORM_RE.sub("", str(turns_c[0].get("user") or ""))
                u_key = "||".join(_TRAJ_NORM_RE.sub("", str(t.get("user") or "")) for t in turns_c)
                if not u_first or not u_key or u_first in seen_first_user or u_key in seen_user_keys:
                    continue
                seen_first_user.add(u_first)
                seen_user_keys.add(u_key)
                daily_raw.append(tr)

            for it in res.get("barge", []):
                if len(barge_raw) >= max_barge_items:
                    break
                q_norm = _TRAJ_NORM_RE.sub("", str(it.get("question") or ""))
                if not q_norm or q_norm in seen_barge_q:
                    continue
                seen_barge_q.add(q_norm)
                barge_raw.append(it)

            for bc in res.get("backchannels", []):
                if len(ramc_bcs) < 240:
                    ramc_bcs.append(bc)
            for np_rel in res.get("noises", []):
                if len(ramc_noises) < 160:
                    ramc_noises.append(np_rel)

        broke_early = False
        for sp_idx, sp in enumerate(splits):
            if len(daily_raw) >= max_daily_sessions and len(barge_raw) >= max_barge_items:
                broke_early = True
                break
            print(f"📥 Downloading `EaseZh/magicdata_ramc` `{sp}.tar.gz`...", flush=True)
            tar_local = hf_hub_download("EaseZh/magicdata_ramc", filename=f"{sp}.tar.gz", repo_type="dataset")
            shutil.rmtree(extract_dir, ignore_errors=True)
            txt_dir = extract_dir / "txt"
            wav_dir = extract_dir / "wav"
            txt_dir.mkdir(parents=True, exist_ok=True)
            wav_dir.mkdir(parents=True, exist_ok=True)

            max_barge_per_file = max(35, int(math.ceil(max_barge_items / 260.0)) + 25)
            txt_ready: Dict[str, Path] = {}
            wav_ready: Dict[str, Path] = {}
            submitted_ids: set[str] = set()
            processed_convs = 0
            in_flight: deque[Any] = deque()

            def _make_job(cid: str) -> Tuple[str, str, str, str, str, int, int, int, bool, int]:
                c_hash = int(hashlib.md5(f"{seed}:{sp}:{cid}".encode("utf-8")).hexdigest()[:8], 16)
                rem_bc = 3 if len(ramc_bcs) < 240 else 0
                rem_ns = 2 if len(ramc_noises) < 160 else 0
                rem_bg = max_barge_per_file if len(barge_raw) < max_barge_items else 0
                return (
                    f"{sp}_{cid}",
                    str(txt_ready[cid]),
                    str(wav_ready[cid]),
                    str(out_dir),
                    audio_format,
                    rem_bc,
                    rem_ns,
                    rem_bg,
                    True,
                    c_hash,
                )

            try:
                pool_ctx = (
                    ProcessPoolExecutor(max_workers=eff_workers, mp_context=multiprocessing.get_context("spawn"))
                    if eff_workers > 1
                    else None
                )
                try:
                    with tarfile.open(tar_local, "r|gz") as tf:
                        for member in tf:
                            if not member.isfile():
                                continue
                            low_name = member.name.lower()
                            is_txt = low_name.endswith(".txt") and "/txt/" in f"/{low_name}"
                            is_wav = low_name.endswith(".wav") and "/wav/" in f"/{low_name}"
                            if not (is_txt or is_wav):
                                continue
                            if len(daily_raw) >= max_daily_sessions and len(barge_raw) >= max_barge_items:
                                broke_early = True
                                break

                            cid = Path(member.name).stem
                            dst = (txt_dir / f"{cid}.txt") if is_txt else (wav_dir / f"{cid}.wav")
                            f_obj = tf.extractfile(member)
                            if f_obj is None:
                                continue
                            with f_obj, open(dst, "wb") as out_f:
                                shutil.copyfileobj(f_obj, out_f, length=1024 * 1024)
                            if is_txt:
                                txt_ready[cid] = dst
                            else:
                                wav_ready[cid] = dst

                            if cid in txt_ready and cid in wav_ready and cid not in submitted_ids:
                                submitted_ids.add(cid)
                                job = _make_job(cid)
                                if pool_ctx is not None:
                                    in_flight.append(pool_ctx.submit(_slice_ramc_conversation_worker, job))
                                    if len(in_flight) >= eff_workers * 3:
                                        for _ in range(eff_workers):
                                            if not in_flight:
                                                break
                                            _accept_worker_result(in_flight.popleft().result())
                                            processed_convs += 1
                                            if processed_convs % 20 == 0:
                                                print(
                                                    f"   RAMC [{sp}] convs={processed_convs} | "
                                                    f"daily={len(daily_raw)}/{max_daily_sessions} | "
                                                    f"barge={len(barge_raw)}/{max_barge_items} | "
                                                    f"bc={len(ramc_bcs)} | noise={len(ramc_noises)}",
                                                    flush=True,
                                                )
                                else:
                                    _accept_worker_result(_slice_ramc_conversation_worker(job))
                                    processed_convs += 1
                                    if processed_convs % 20 == 0:
                                        print(
                                            f"   RAMC [{sp}] convs={processed_convs} | "
                                            f"daily={len(daily_raw)}/{max_daily_sessions} | "
                                            f"barge={len(barge_raw)}/{max_barge_items}",
                                            flush=True,
                                        )

                    while in_flight:
                        _accept_worker_result(in_flight.popleft().result())
                        processed_convs += 1
                finally:
                    if pool_ctx is not None:
                        pool_ctx.shutdown(wait=True)

                print(
                    f"   ✅ RAMC split `{sp}` done (convs={processed_convs} | daily={len(daily_raw)} | "
                    f"barge={len(barge_raw)} | bc={len(ramc_bcs)} | noise={len(ramc_noises)})",
                    flush=True,
                )
            finally:
                shutil.rmtree(extract_dir, ignore_errors=True)

        exhausted_all_splits = not broke_early
        _merge_ramc_acoustic_bank(out_dir, ramc_bcs, ramc_noises)
        _atomic_write_json(
            manifest_path,
            {
                "daily_raw": daily_raw,
                "barge_raw": barge_raw,
                "splits": list(splits),
                "target_daily": int(max_daily_sessions),
                "target_barge": int(max_barge_items),
                "exhausted": bool(exhausted_all_splits),
                "ramc_backchannels": len(ramc_bcs),
                "ramc_noises": len(ramc_noises),
            },
            indent=1,
        )

    if offline_mock:
        daily_items: List[Dict[str, Any]] = []
        for i, tr in enumerate(daily_raw):
            turns_out: List[Dict[str, Any]] = []
            for ti, t in enumerate(tr["turns"]):
                row_d: Dict[str, Any] = {
                    "user": t["user"],
                    "assistant": truncate_clean_spoken_sentences(str(t.get("assistant") or ""), max_chars=52)
                    or _question_specific_fallback(t["user"], i * 4 + ti),
                    "wav_path": t["wav_path"],
                }
                if t.get("hesitation_wav1") and t.get("hesitation_wav2"):
                    row_d["hesitation_wav1"] = t["hesitation_wav1"]
                    row_d["hesitation_wav2"] = t["hesitation_wav2"]
                    row_d["hesitation_pause_sec"] = float(t.get("hesitation_pause_sec", 1.0))
                turns_out.append(row_d)
            daily_items.append({
                "id": f"daily_chat_{i:06d}",
                "category": tr.get("category", "magicdata_ramc_daily"),
                "turns": turns_out,
                "answer_source": "mock",
            })
        barge_items = [
            {
                "id": it.get("id") or f"ramc_barge_{bi:06d}",
                "question": it["question"],
                "answer": truncate_clean_spoken_sentences(str(it.get("answer") or ""), max_chars=52)
                or _question_specific_fallback(it["question"], bi),
                "dur_sec": float(it.get("dur_sec", 1.5)),
                "wav_path": it["wav_path"],
            }
            for bi, it in enumerate(barge_raw)
        ]
    else:
        own_dist = distiller is None
        dist_use = (
            distiller
            if distiller is not None
            else Gemma4Distiller(base_model, backend=distill_backend, batch_size=distill_batch_size)
        )
        try:
            daily_items = _distill_multi_turn_gemma4(
                daily_raw,
                base_model=base_model,
                batch_size=distill_batch_size,
                cache_path=daily_cache_path,
                distill_backend=distill_backend,
                distiller=dist_use,
                mirror_cache_dir=mirror_cache_dir,
            )

            barge_cache: Dict[str, str] = {}
            if barge_cache_path.is_file():
                try:
                    barge_cache = json.loads(barge_cache_path.read_text(encoding="utf-8"))
                except Exception:
                    barge_cache = {}
            missing_barge = [it["question"] for it in barge_raw if it["question"] not in barge_cache]
            if missing_barge:
                ckpt_step = 2048
                for c0 in range(0, len(missing_barge), ckpt_step):
                    sub_qs = missing_barge[c0 : c0 + ckpt_step]
                    sd_b = _self_distill_gemma4(
                        sub_qs,
                        base_model=base_model,
                        batch_size=distill_batch_size,
                        distill_backend=distill_backend,
                        distiller=dist_use,
                    )
                    for q, a in sd_b.items():
                        barge_cache[q] = a
                    _atomic_write_and_mirror_json(barge_cache_path, barge_cache, mirror_dir=mirror_cache_dir, indent=1)

            barge_items = []
            for bi, it in enumerate(barge_raw):
                ans_b = truncate_clean_spoken_sentences(
                    str(barge_cache.get(it["question"]) or ""), max_chars=52
                ) or _question_specific_fallback(it["question"], bi)
                barge_items.append({
                    "id": it.get("id") or f"ramc_barge_{bi:06d}",
                    "question": it["question"],
                    "answer": ans_b,
                    "dur_sec": float(it.get("dur_sec", 1.5)),
                    "wav_path": it["wav_path"],
                })
        finally:
            if own_dist:
                dist_use.close()

    _atomic_write_jsonl(daily_out_path, daily_items)
    _atomic_write_jsonl(barge_out_path, barge_items)
    hes_cnt = sum(
        1 for it in daily_items if any(t.get("hesitation_wav1") and t.get("hesitation_wav2") for t in it["turns"])
    )
    return {
        "daily_chat_sessions": len(daily_items),
        "daily_hesitation_sessions": hes_cnt,
        "ramc_barge_items": len(barge_items),
        "ramc_backchannels": len(ramc_bcs),
        "ramc_noises": len(ramc_noises),
        "resumed_raw": resumed_raw,
        "mode": "mock" if offline_mock else "gemma4_self_distill",
    }


def ingest_multi_turn_daily_chat(
    out_dir: Path,
    *,
    max_sessions: int = 21000,
    base_model: str = "google/gemma-4-E2B-it",
    distill_batch_size: int = 0,
    distill_backend: str = "auto",
    distiller: Optional[Gemma4Distiller] = None,
    source_mode: str = "auto",
    mirror_cache_dir: Optional[Path] = None,
    offline_mock: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    """Build 2-to-3-turn natural Chinese daily spoken conversations (real HF stream or seed mock)."""
    if source_mode not in ("auto", "hf", "seed"):
        raise ValueError(f"Unsupported daily chat source_mode: {source_mode}")
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    out_path = out_dir / "daily_chat_items.jsonl"
    cache_path = out_dir / "daily_chat_cache.json"
    raw_traj_cache = out_dir / "daily_chat_raw_trajectories.jsonl"

    target_n = (max_sessions if max_sessions <= 300 else 120) if offline_mock else max_sessions
    use_hf = (not offline_mock) and (source_mode != "seed")

    if use_hf:
        cached_trajs: List[Dict[str, Any]] = []
        if raw_traj_cache.is_file():
            for ln in raw_traj_cache.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    cached_trajs.append(json.loads(ln))
        if len(cached_trajs) >= target_n:
            trajectories = cached_trajs[:target_n]
        else:
            trajectories = stream_real_multi_turn_trajectories(target_n, rng)
            _atomic_write_jsonl(raw_traj_cache, trajectories)
    else:
        trajectories = _expand_daily_chat_trajectories(target_n, rng)

    if offline_mock:
        items: List[Dict[str, Any]] = []
        for i, tr in enumerate(trajectories):
            turns_out: List[Dict[str, Any]] = []
            for ti, t in enumerate(tr["turns"]):
                row = {
                    "user": t["user"],
                    "assistant": truncate_clean_spoken_sentences(t["assistant"], max_chars=52)
                    or _question_specific_fallback(t["user"], i * 4 + ti),
                }
                if t.get("hesitation_part1") and t.get("hesitation_part2"):
                    row["hesitation_part1"] = t["hesitation_part1"]
                    row["hesitation_part2"] = t["hesitation_part2"]
                turns_out.append(row)
            items.append({
                "id": f"daily_chat_{i:06d}",
                "category": tr["category"],
                "turns": turns_out,
                "answer_source": "mock",
            })
    else:
        items = _distill_multi_turn_gemma4(
            trajectories,
            base_model=base_model,
            batch_size=distill_batch_size,
            cache_path=cache_path,
            distill_backend=distill_backend,
            distiller=distiller,
            mirror_cache_dir=mirror_cache_dir,
        )

    _atomic_write_jsonl(out_path, items)
    cats = Counter(it["category"] for it in items)
    return {
        "daily_chat_sessions": len(items),
        "daily_chat_source": "hf" if use_hf else "seed",
        "categories": dict(cats.most_common()),
        "mode": "mock" if offline_mock else "gemma4_self_distill",
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--duopra-registry", default=None)
    ap.add_argument("--out-dir", default="data/duopra_gemma4/real_0b")
    ap.add_argument("--smoothconv-files", type=int, default=2503, help="2ch wav+json pairs from qualialabsAI/SmoothConv")
    ap.add_argument("--smoothconv-sessions", type=int, default=6000, help="Cap raw 2ch sessions")
    ap.add_argument("--cosy-qa-count", type=int, default=18000, help="Real human Chinese spoken QA items")
    ap.add_argument("--daily-chat-count", type=int, default=21000, help="2-3 turn daily spoken conversations")
    ap.add_argument("--answer-mode", choices=["hybrid", "self_distill", "dataset", "mock"], default="self_distill")
    ap.add_argument("--distill-backend", choices=["auto", "vllm", "hf"], default="auto")
    ap.add_argument("--audio-format", choices=list(VALID_INGEST_AUDIO_FORMATS), default="flac")
    ap.add_argument("--base-model", default="google/gemma-4-E2B-it")
    ap.add_argument("--teacher-model", default="Qwen/Qwen2.5-32B-Instruct")
    ap.add_argument("--distill-batch-size", type=int, default=0)
    ap.add_argument("--offline-mock", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    catalog = DuopraCatalog(args.duopra_registry or default_registry_path())

    sc_report = ingest_smoothconv(
        out_dir,
        catalog,
        max_files=args.smoothconv_files,
        max_sessions=args.smoothconv_sessions,
        audio_format=args.audio_format,
        offline_mock=args.offline_mock,
        seed=args.seed,
    )
    svad_report = ingest_semantic_vad_phrases(out_dir, offline_mock=args.offline_mock)

    shared_distiller: Optional[Gemma4Distiller] = None
    if not args.offline_mock and args.answer_mode == "self_distill":
        shared_distiller = Gemma4Distiller(
            args.base_model,
            backend=args.distill_backend,
            batch_size=args.distill_batch_size,
        )

    try:
        qa_report = ingest_real_spoken_qa(
            out_dir,
            max_items=args.cosy_qa_count,
            answer_mode="mock" if args.offline_mock else args.answer_mode,
            base_model=args.base_model,
            teacher_model=args.teacher_model,
            distill_batch_size=args.distill_batch_size,
            distill_backend=args.distill_backend,
            distiller=shared_distiller,
            audio_format=args.audio_format,
            offline_mock=args.offline_mock,
            seed=args.seed,
        )
        daily_report = ingest_multi_turn_daily_chat(
            out_dir,
            max_sessions=args.daily_chat_count,
            base_model=args.base_model,
            distill_batch_size=args.distill_batch_size,
            distill_backend=args.distill_backend,
            distiller=shared_distiller,
            offline_mock=args.offline_mock,
            seed=args.seed,
        )
    finally:
        if shared_distiller is not None:
            shared_distiller.close()

    report = {
        "smoothconv": sc_report,
        "semantic_vad": svad_report,
        "real_qa": qa_report,
        "daily_chat": daily_report,
    }
    (out_dir / "stage0b_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"✅ Stage 0B complete!\n{json.dumps(report, ensure_ascii=False, indent=2)}", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
