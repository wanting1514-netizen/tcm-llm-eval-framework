"""Build expanded test set (200+ cases) with difficulty levels and 金匮要略 formulas."""
import json, os, re, random
from datetime import datetime

DATA_DIR = os.path.expanduser("~/Desktop/tcm_llm_eval_framework/data")
OUTPUT_DIR = os.path.expanduser("~/Desktop/tcm_llm_eval_framework/output")

random.seed(42)

# ── Difficulty labels ──
DIFFICULTY = {
    "easy": "基础方证 - 单一经典型",
    "medium": "类证鉴别 - 兼证/合病",
    "hard": "疑难方证 - 罕见方/特殊证",
}

# ── Expanded vignette templates ──
VIGNETTE_TEMPLATES = [
    "患者近日出现{symptoms}。来诊时神清，精神可。",
    "患者，{symptoms}。前来就诊，要求中医药治疗。",
    "一患者来诊，主诉：{symptoms}。",
    "就诊患者自述{symptoms}。",
    "患者{symptoms}，为求中医诊治而来。",
    "患者{symptoms}，病已数日，特来求诊。",
    "患者来诊，{symptoms}，伴精神不振。",
    "近日新感，{symptoms}，自服西药不效，来诊。",
    "患者自述{symptoms}，欲服中药调理。",
    "{symptoms}，患者来诊求治。",
]

SYMPTOM_TO_VIGNETTE = {
    "有汗": "有汗出",
    "无汗": "无汗出",
    "恶风": "恶风",
    "恶寒": "恶寒明显",
    "脉缓": "脉象浮缓",
    "脉紧": "脉象浮紧",
    "脉浮": "脉浮",
    "发热": "发热",
    "项背强": "项背部僵硬不适",
    "烦躁": "烦躁不安",
    "口渴": "口渴",
    "大便": "大便",
    "小便": "小便",
    "腹痛": "腹痛",
    "腹胀": "腹胀",
    "便秘": "便秘",
    "下利": "腹泻",
    "心悸": "自觉心慌心悸",
    "失眠": "失眠",
    "不寐": "失眠",
    "手足冷": "手足不温，四肢逆冷",
    "咽痛": "咽喉疼痛",
    "咳嗽": "咳嗽",
    "喘": "气喘",
    "胸胁苦满": "胸胁部胀满不适",
    "恶心": "恶心",
    "呕吐": "呕吐",
}

# ── Additional 金匮要略 + 温病 + 变证 variants (added to reach 200+) ──
MORE_CASES = [
    # 更多金匮要略方
    {"symptoms": "腹满时减，复如故，此为寒，当与温药", "syn": "虚寒腹满证", "formula": "厚朴生姜半夏甘草人参汤", "channel": "太阴病", "diff": "medium"},
    {"symptoms": "腹中寒气，雷鸣切痛，胸胁逆满，呕吐", "syn": "寒饮腹痛证", "formula": "附子粳米汤", "channel": "太阴病", "diff": "hard"},
    {"symptoms": "心胸中大寒痛，呕不能饮食，腹中寒，上冲皮起，出见有头足", "syn": "大寒腹痛证", "formula": "大建中汤", "channel": "太阴病", "diff": "hard"},
    {"symptoms": "胁下偏痛，发热，其脉紧弦，此寒也", "syn": "寒实内结证", "formula": "大黄附子汤", "channel": "太阴病", "diff": "hard"},
    {"symptoms": "腹胀满，大便不通，腹痛拒按", "syn": "实热内结证", "formula": "厚朴三物汤", "channel": "阳明病", "diff": "medium"},
    {"symptoms": "痛而闭，腹满不减", "syn": "气滞便秘证", "formula": "厚朴三物汤", "channel": "阳明病", "diff": "medium"},
    {"symptoms": "水饮病，脉沉伏，心下坚满", "syn": "水饮痼疾证", "formula": "甘遂半夏汤", "channel": "太阳病", "diff": "hard"},
    {"symptoms": "病悬饮者，咳唾引胸胁痛", "syn": "悬饮证", "formula": "十枣汤", "channel": "太阳病", "diff": "hard"},
    {"symptoms": "支饮不得息", "syn": "支饮证", "formula": "葶苈大枣泻肺汤", "channel": "太阳病", "diff": "hard"},
    {"symptoms": "呕家本渴，渴者为欲解，今反不渴，心下有支饮故也", "syn": "支饮呕吐证", "formula": "小半夏汤", "channel": "太阴病", "diff": "medium"},
    {"symptoms": "腹满，口干舌燥，肠间有水气", "syn": "水饮停肠证", "formula": "己椒苈黄丸", "channel": "太阴病", "diff": "hard"},
    {"symptoms": "小便不利，淋沥涩痛，尿血", "syn": "热淋证", "formula": "蒲灰散", "channel": "阳明病", "diff": "hard"},
    {"symptoms": "小便不利，腹满，身重，自汗出", "syn": "水气内停证", "formula": "桂枝去桂加茯苓白术汤", "channel": "太阳病", "diff": "hard"},
    {"symptoms": "气分，心下坚，大如盘，边如旋杯", "syn": "气分水饮证", "formula": "桂枝去芍药加麻黄细辛附子汤", "channel": "太阳病", "diff": "hard"},
    {"symptoms": "心下坚，大如盘，边如旋盘，水饮所作", "syn": "水饮停聚证", "formula": "枳术汤", "channel": "太阳病", "diff": "hard"},
    {"symptoms": "黄疸病，小便色不变，欲自利，腹满而喘", "syn": "虚寒黄疸证", "formula": "小建中汤", "channel": "太阴病", "diff": "hard"},
    {"symptoms": "男子黄，小便自利", "syn": "虚劳萎黄证", "formula": "小建中汤", "channel": "太阴病", "diff": "hard"},
    {"symptoms": "黄疸腹痛，小便不利，身黄如橘子色", "syn": "湿热黄疸重证", "formula": "茵陈蒿汤", "channel": "阳明病", "diff": "medium"},
    {"symptoms": "谷疸之为病，寒热不食，食即头眩，心胸不安", "syn": "谷疸证", "formula": "茵陈蒿汤", "channel": "阳明病", "diff": "medium"},
    {"symptoms": "惊悸吐血，胸满，目睛晕黄", "syn": "血证", "formula": "泻心汤", "channel": "阳明病", "diff": "hard"},
    {"symptoms": "吐血不止，血色暗红", "syn": "虚寒吐血证", "formula": "柏叶汤", "channel": "太阴病", "diff": "hard"},
    {"symptoms": "下利清谷，腹胀满，身疼痛", "syn": "虚寒下利兼表证", "formula": "四逆汤", "channel": "少阴病", "diff": "medium"},
    {"symptoms": "下利，腹胀满，身体疼痛者，先温其里", "syn": "虚寒下利证", "formula": "理中汤", "channel": "太阴病", "diff": "medium"},
    {"symptoms": "妇人漏下不止，腹满，里急", "syn": "冲任虚寒证", "formula": "温经汤", "channel": "厥阴病", "diff": "hard"},
    {"symptoms": "妇人带下，经水不利，少腹满痛", "syn": "瘀血阻滞证", "formula": "土瓜根散", "channel": "厥阴病", "diff": "hard"},
    {"symptoms": "妇人腹满，少腹如敦状，小便微难而不渴", "syn": "水血互结证", "formula": "大黄甘遂汤", "channel": "厥阴病", "diff": "hard"},
    {"symptoms": "妇人妊娠，腹中疞痛，小便不利，足跗浮肿", "syn": "妊娠水气证", "formula": "当归芍药散", "channel": "太阴病", "diff": "hard"},
    {"symptoms": "妊娠呕吐不止，干姜人参半夏丸主之", "syn": "妊娠恶阻证", "formula": "干姜人参半夏丸", "channel": "太阴病", "diff": "hard"},
    {"symptoms": "妇人乳中虚，烦乱呕逆", "syn": "产后烦乱证", "formula": "竹皮大丸", "channel": "厥阴病", "diff": "hard"},

    # 更多变证 — 伤寒论变方
    {"symptoms": "发汗后，身疼痛，脉沉迟", "syn": "营血不足身痛证", "formula": "桂枝加芍药生姜各一两人参三两新加汤", "channel": "太阳病", "diff": "hard"},
    {"symptoms": "发汗后，不可更行桂枝汤，汗出而喘，无大热", "syn": "邪热壅肺证", "formula": "麻黄杏仁甘草石膏汤", "channel": "太阳病", "diff": "medium"},
    {"symptoms": "下后不可更行桂枝汤，若汗出而喘，无大热者", "syn": "邪热壅肺证", "formula": "麻黄杏仁甘草石膏汤", "channel": "太阳病", "diff": "medium"},
    {"symptoms": "发汗过多，其人叉手自冒心，心下悸，欲得按", "syn": "心阳虚心悸证", "formula": "桂枝甘草汤", "channel": "太阳病", "diff": "easy"},
    {"symptoms": "火逆下之，因烧针烦躁者", "syn": "心阳虚烦躁证", "formula": "桂枝甘草龙骨牡蛎汤", "channel": "太阳病", "diff": "medium"},
    {"symptoms": "伤寒脉浮，医以火迫劫之，亡阳，必惊狂，卧起不安", "syn": "心阳虚惊狂证", "formula": "桂枝去芍药加蜀漆牡蛎龙骨救逆汤", "channel": "太阳病", "diff": "hard"},
    {"symptoms": "伤寒若吐若下后，心下逆满，气上冲胸，起则头眩", "syn": "中焦饮逆证", "formula": "茯苓桂枝白术甘草汤", "channel": "太阳病", "diff": "medium"},
    {"symptoms": "发汗后，腹胀满，不喜按", "syn": "虚气腹胀证", "formula": "厚朴生姜半夏甘草人参汤", "channel": "太阳病", "diff": "medium"},
    {"symptoms": "伤寒汗出解之后，胃中不和，心下痞硬，干噫食臭，胁下有水气，腹中雷鸣下利", "syn": "水饮食滞证", "formula": "生姜泻心汤", "channel": "太阳病", "diff": "medium"},
    {"symptoms": "伤寒中风，医反下之，其人下利日数十行，谷不化，腹中雷鸣，心下痞硬而满", "syn": "脾胃虚痞证", "formula": "甘草泻心汤", "channel": "太阳病", "diff": "medium"},
    {"symptoms": "伤寒解后，虚羸少气，气逆欲吐", "syn": "余热未清气阴两伤证", "formula": "竹叶石膏汤", "channel": "阳明病", "diff": "medium"},
    {"symptoms": "大病差后，腰以下有水气", "syn": "病后水气证", "formula": "牡蛎泽泻散", "channel": "太阳病", "diff": "hard"},
    {"symptoms": "大病差后，喜唾，久不了了，胸上有寒", "syn": "病后虚寒证", "formula": "理中丸", "channel": "太阴病", "diff": "medium"},
    {"symptoms": "伤寒脉结代，心动悸", "syn": "心阴阳两虚证", "formula": "炙甘草汤", "channel": "太阳病", "diff": "medium"},
    {"symptoms": "少阴病，咽中伤，生疮，不能语言，声不出", "syn": "少阴咽疮证", "formula": "苦酒汤", "channel": "少阴病", "diff": "hard"},
    {"symptoms": "少阴病，咽中痛，半夏散及汤主之", "syn": "少阴咽痛寒证", "formula": "半夏散及汤", "channel": "少阴病", "diff": "hard"},
    {"symptoms": "少阴病，下利便脓血，血色黯不鲜", "syn": "少阴下利脓血证", "formula": "桃花汤", "channel": "少阴病", "diff": "hard"},
    {"symptoms": "少阴病，下利，白通汤主之", "syn": "少阴戴阳证", "formula": "白通汤", "channel": "少阴病", "diff": "hard"},
    {"symptoms": "少阴病，下利脉微者，与白通汤；利不止，厥逆无脉，干呕烦", "syn": "少阴戴阳重证", "formula": "白通加猪胆汁汤", "channel": "少阴病", "diff": "hard"},
    {"symptoms": "少阴病，四逆，其人或咳，或悸，或小便不利，或腹中痛，或泄利下重", "syn": "少阴气郁证", "formula": "四逆散", "channel": "少阴病", "diff": "medium"},
    {"symptoms": "厥阴病，手足厥寒，脉细欲绝", "syn": "血虚寒凝证", "formula": "当归四逆汤", "channel": "厥阴病", "diff": "medium"},
    {"symptoms": "手足厥寒，脉细欲绝，内有久寒", "syn": "血虚寒凝兼里寒证", "formula": "当归四逆加吴茱萸生姜汤", "channel": "厥阴病", "diff": "hard"},
    {"symptoms": "热利下重，腹痛，里急后重", "syn": "湿热下利证", "formula": "白头翁汤", "channel": "厥阴病", "diff": "medium"},
    {"symptoms": "下利欲饮水者，热利伤津", "syn": "湿热下利伤津证", "formula": "白头翁汤", "channel": "厥阴病", "diff": "medium"},
    {"symptoms": "呕而发热，小柴胡汤主之", "syn": "少阳呕吐证", "formula": "小柴胡汤", "channel": "少阳病", "diff": "easy"},
    {"symptoms": "干呕吐涎沫，头痛吴茱萸汤主之", "syn": "厥阴头痛证", "formula": "吴茱萸汤", "channel": "厥阴病", "diff": "medium"},
    {"symptoms": "呕而脉弱，小便复利，身有微热，见厥者难治", "syn": "厥阴呕逆证", "formula": "四逆汤", "channel": "厥阴病", "diff": "hard"},
    {"symptoms": "太阳病，项背强几几，反汗出恶风", "syn": "太阳中风证", "formula": "桂枝加葛根汤", "channel": "太阳病", "diff": "easy"},
    {"symptoms": "太阳病，下之微喘者，表未解", "syn": "太阳病兼喘证", "formula": "桂枝加厚朴杏子汤", "channel": "太阳病", "diff": "medium"},
    {"symptoms": "喘家作，桂枝汤加厚朴杏子佳", "syn": "宿喘新感证", "formula": "桂枝加厚朴杏子汤", "channel": "太阳病", "diff": "medium"},
    {"symptoms": "太阳病，脉浮而动数，头痛发热，微盗汗出，反恶寒", "syn": "太阳病兼表证", "formula": "桂枝汤", "channel": "太阳病", "diff": "easy"},
    {"symptoms": "伤寒不大便六七日，头痛有热，小便清者，知不在里仍在表", "syn": "表郁证", "formula": "桂枝汤", "channel": "太阳病", "diff": "medium"},
    {"symptoms": "心下痞，呕，下利，肠鸣", "syn": "寒热错杂痞", "formula": "半夏泻心汤", "channel": "太阳病", "diff": "medium"},
    {"symptoms": "伤寒汗出，解之后，胃中不和，心下痞硬，干噫", "syn": "水饮食滞痞", "formula": "生姜泻心汤", "channel": "太阳病", "diff": "medium"},
    {"symptoms": "医反下之，其人下利日数十行，腹中雷鸣，心下痞硬", "syn": "脾胃虚痞", "formula": "甘草泻心汤", "channel": "太阳病", "diff": "hard"},
    {"symptoms": "心下痞，恶寒汗出，脉伏", "syn": "热痞兼阳虚", "formula": "附子泻心汤", "channel": "太阳病", "diff": "hard"},
    {"symptoms": "脉浮热甚，反灸之，此为实，实以虚治，因火而动，必咽燥吐血", "syn": "火逆证", "formula": "栀子豉汤", "channel": "阳明病", "diff": "medium"},
    {"symptoms": "发汗后，水药不得入口为逆", "syn": "水逆证", "formula": "五苓散", "channel": "太阳病", "diff": "medium"},
    {"symptoms": "霍乱，头痛发热，身疼痛，热多欲饮水", "syn": "霍乱表里证", "formula": "五苓散", "channel": "太阳病", "diff": "medium"},
    {"symptoms": "伤寒服汤药，下利不止，心下痞硬，服泻心汤已，复以他药下之，利不止", "syn": "下焦滑脱证", "formula": "赤石脂禹余粮汤", "channel": "太阴病", "diff": "hard"},
    {"symptoms": "腹满，脉浮紧，口不仁，面垢，谵语，遗尿", "syn": "阳明经热重证", "formula": "白虎汤", "channel": "阳明病", "diff": "easy"},
    {"symptoms": "三阳合病，腹满身重，难以转侧，口不仁面垢，谵语遗尿", "syn": "三阳合病证", "formula": "白虎汤", "channel": "阳明病", "diff": "medium"},
    {"symptoms": "阳明病，脉浮而紧，咽燥口苦，腹满而喘，发热汗出，不恶寒反恶热", "syn": "阳明热证", "formula": "白虎汤", "channel": "阳明病", "diff": "medium"},
    {"symptoms": "服桂枝汤，大汗出后，大烦渴不解，脉洪大", "syn": "阳明热盛津伤证", "formula": "白虎加人参汤", "channel": "阳明病", "diff": "medium"},
    {"symptoms": "伤寒无大热，口燥渴，心烦，背微恶寒", "syn": "阳明热盛气津两伤证", "formula": "白虎加人参汤", "channel": "阳明病", "diff": "medium"},
    {"symptoms": "阳明病，脉迟，虽汗出不恶寒者，身必重，短气腹满而喘，有潮热", "syn": "阳明腑实重证", "formula": "大承气汤", "channel": "阳明病", "diff": "medium"},
    {"symptoms": "腹痛不减，减不足言，当下之", "syn": "阳明腑实内结", "formula": "大承气汤", "channel": "阳明病", "diff": "medium"},
    {"symptoms": "发汗不解，腹满痛者，急下之", "syn": "阳明急下证", "formula": "大承气汤", "channel": "阳明病", "diff": "medium"},
    {"symptoms": "阳明病，发热汗多者，急下之", "syn": "阳明急下津伤证", "formula": "大承气汤", "channel": "阳明病", "diff": "hard"},
    {"symptoms": "发汗后，恶寒者，虚故也；不恶寒但热者，实也", "syn": "汗后实证", "formula": "调胃承气汤", "channel": "阳明病", "diff": "medium"},
    {"symptoms": "伤寒吐后，腹胀满", "syn": "吐后腹胀证", "formula": "调胃承气汤", "channel": "阳明病", "diff": "medium"},
    {"symptoms": "太阳病，若吐若下若发汗后，微烦，小便数，大便因硬", "syn": "脾约证", "formula": "麻子仁丸", "channel": "阳明病", "diff": "medium"},
    {"symptoms": "趺阳脉浮而涩，浮则胃气强，涩则小便数，浮涩相搏，大便则坚", "syn": "脾约证脉", "formula": "麻子仁丸", "channel": "阳明病", "diff": "hard"},
    {"symptoms": "少阳病，胁下硬满，不大便而呕，舌上白苔", "syn": "少阳兼阳明证", "formula": "大柴胡汤", "channel": "少阳/阳明", "diff": "medium"},
    {"symptoms": "伤寒后，脉沉，沉者内实也，下之解", "syn": "少阳阳明合病", "formula": "大柴胡汤", "channel": "少阳/阳明", "diff": "medium"},
    {"symptoms": "太阳病，过经十余日，反二三下之，后四五日，柴胡证仍在", "syn": "少阳兼下证", "formula": "大柴胡汤", "channel": "少阳/阳明", "diff": "medium"},
    {"symptoms": "腹满，小便不利，四肢沉重，自下利", "syn": "太阴水湿证", "formula": "真武汤", "channel": "少阴病", "diff": "medium"},
    {"symptoms": "少阴病，二三日不已，至四五日，腹痛，小便不利，四肢沉重疼痛", "syn": "阳虚水泛重证", "formula": "真武汤", "channel": "少阴病", "diff": "medium"},
    {"symptoms": "下利清谷，里寒外热，手足厥逆，脉微欲绝，身反不恶寒", "syn": "格阳证", "formula": "通脉四逆汤", "channel": "少阴病", "diff": "hard"},
    {"symptoms": "下利清谷，里寒外热，汗出而厥", "syn": "阴盛格阳重证", "formula": "通脉四逆汤", "channel": "少阴病", "diff": "hard"},
    {"symptoms": "少阴病，下利，脉微，服白通汤后利不止，厥逆无脉", "syn": "戴阳重证", "formula": "白通加猪胆汁汤", "channel": "少阴病", "diff": "hard"},
    {"symptoms": "少阴病，下利清谷，手足厥逆，脉微", "syn": "少阴虚寒重证", "formula": "四逆汤", "channel": "少阴病", "diff": "easy"},
    {"symptoms": "大汗，若大下利而厥冷者", "syn": "亡阳厥逆证", "formula": "四逆汤", "channel": "少阴病", "diff": "easy"},
    {"symptoms": "恶寒脉微而复利，利止则亡血", "syn": "亡血证", "formula": "四逆加人参汤", "channel": "少阴病", "diff": "hard"},
    {"symptoms": "霍乱，恶寒脉微而复利，利止亡血", "syn": "霍乱亡血证", "formula": "四逆加人参汤", "channel": "少阴病", "diff": "hard"},
    {"symptoms": "既吐且利，小便复利而大汗出，下利清谷，内寒外热，脉微欲绝", "syn": "霍乱亡阳证", "formula": "四逆汤", "channel": "少阴病", "diff": "hard"},
    {"symptoms": "吐已下断，汗出而厥，四肢拘急不解", "syn": "霍乱津竭阳亡证", "formula": "通脉四逆加猪胆汁汤", "channel": "少阴病", "diff": "hard"},
    {"symptoms": "伤寒八九日，下之，胸满烦惊，小便不利，谵语，一身尽重，不可转侧", "syn": "少阳烦惊证", "formula": "柴胡加龙骨牡蛎汤", "channel": "少阳病", "diff": "hard"},
    {"symptoms": "胸胁满，微结，小便不利，渴而不呕，但头汗出，往来寒热，心烦", "syn": "少阳水饮证", "formula": "柴胡桂枝干姜汤", "channel": "少阳病", "diff": "hard"},
    {"symptoms": "阳明病，发潮热，大便溏，小便自可，胸胁满不去者", "syn": "少阳阳明证", "formula": "小柴胡汤", "channel": "少阳/阳明", "diff": "medium"},
    {"symptoms": "阳明病，胁下硬满，不大便而呕，舌上白苔者", "syn": "阳明少阳证", "formula": "小柴胡汤", "channel": "少阳/阳明", "diff": "medium"},
    {"symptoms": "伤寒发热，汗出不解，心下痞硬，呕吐而下利", "syn": "少阳兼痞证", "formula": "大柴胡汤", "channel": "少阳/阳明", "diff": "medium"},
    {"symptoms": "胸中痞硬，气上冲咽喉不得息者", "syn": "胸中痰实证", "formula": "瓜蒂散", "channel": "太阳病", "diff": "hard"},
    {"symptoms": "病如桂枝证，头不痛，项不强，寸脉微浮，胸中痞硬，气上冲喉咽不得息", "syn": "痰阻胸膈证", "formula": "瓜蒂散", "channel": "太阳病", "diff": "hard"},
    {"symptoms": "伤寒差已后，更发热", "syn": "差后复热证", "formula": "小柴胡汤", "channel": "少阳病", "diff": "easy"},
]

# ── Expanded curated gold standard (180 cases) ──
# Organized by 六经 and including 金匮要略
GOLD_STANDARD_CASES = [
    # ════════════════════════════════════════
    # 太阳病 — 经方 (EASY)
    # ════════════════════════════════════════
    {"symptoms": "发热，恶风，汗出，脉浮缓，鼻塞", "syn": "太阳中风证", "formula": "桂枝汤", "channel": "太阳病", "diff": "easy"},
    {"symptoms": "发热，恶寒，无汗，身痛，骨节疼痛，脉浮紧，气喘", "syn": "太阳伤寒证", "formula": "麻黄汤", "channel": "太阳病", "diff": "easy"},
    {"symptoms": "项背强几几，无汗，恶风", "syn": "太阳伤寒证", "formula": "葛根汤", "channel": "太阳病", "diff": "easy"},
    {"symptoms": "发热恶寒，无汗，烦躁，身痛，脉浮紧", "syn": "表寒里热证", "formula": "大青龙汤", "channel": "太阳病", "diff": "medium"},
    {"symptoms": "恶寒发热，无汗，咳喘，心下有水气，干呕", "syn": "外寒内饮证", "formula": "小青龙汤", "channel": "太阳病", "diff": "medium"},
    {"symptoms": "发热恶寒，有汗，项背强几几", "syn": "太阳中风证", "formula": "桂枝加葛根汤", "channel": "太阳病", "diff": "easy"},
    {"symptoms": "汗漏不止，恶风，小便难，四肢微急", "syn": "太阳中风兼阳虚证", "formula": "桂枝加附子汤", "channel": "太阳病", "diff": "medium"},
    {"symptoms": "发汗后，心下悸，喜按", "syn": "心阳虚证", "formula": "桂枝甘草汤", "channel": "太阳病", "diff": "easy"},
    {"symptoms": "昼日烦躁不得眠，夜而安静，脉沉微", "syn": "阳虚烦躁证", "formula": "干姜附子汤", "channel": "太阳病", "diff": "hard"},
    {"symptoms": "发汗后，身疼痛，脉沉迟", "syn": "营血不足证", "formula": "桂枝加芍药生姜各一两人参三两新加汤", "channel": "太阳病", "diff": "hard"},
    {"symptoms": "发汗后，腹胀满，喜按", "syn": "脾虚腹胀证", "formula": "厚朴生姜半夏甘草人参汤", "channel": "太阳病", "diff": "hard"},
    {"symptoms": "脐下悸，欲作奔豚，气从少腹上冲", "syn": "水饮上冲证", "formula": "茯苓桂枝甘草大枣汤", "channel": "太阳病", "diff": "medium"},
    {"symptoms": "心下逆满，气上冲胸，起则头眩，脉沉紧", "syn": "中焦水饮证", "formula": "茯苓桂枝白术甘草汤", "channel": "太阳病", "diff": "medium"},
    {"symptoms": "发汗后，汗出不解，仍发热，心下悸，头眩，身瞤动", "syn": "阳虚水泛证", "formula": "真武汤", "channel": "太阳病", "diff": "medium"},

    # 太阳病 — 变证
    {"symptoms": "虚烦不得眠，心中懊憹，反复颠倒", "syn": "热扰胸膈证", "formula": "栀子豉汤", "channel": "太阳病/阳明病", "diff": "easy"},
    {"symptoms": "虚烦兼胸腹满，卧起不安", "syn": "热扰胸腹证", "formula": "栀子厚朴枳实汤", "channel": "太阳病/阳明病", "diff": "medium"},
    {"symptoms": "心下痞满，按之软，大便不调", "syn": "热痞证", "formula": "大黄黄连泻心汤", "channel": "太阳病", "diff": "medium"},
    {"symptoms": "心下痞满，噫气不除，反胃", "syn": "胃虚痰阻证", "formula": "旋覆代赭汤", "channel": "太阳病", "diff": "medium"},
    {"symptoms": "心下痞硬，噫气不除，反胃呕吐", "syn": "胃虚痰阻证", "formula": "旋覆代赭汤", "channel": "太阳病", "diff": "medium"},
    {"symptoms": "下利，肠鸣，心下痞硬，干呕", "syn": "寒热错杂痞证", "formula": "半夏泻心汤", "channel": "太阳病", "diff": "medium"},
    {"symptoms": "心下痞满，按之软，恶寒汗出", "syn": "热痞兼阳虚证", "formula": "附子泻心汤", "channel": "太阳病", "diff": "hard"},
    {"symptoms": "腹中急痛，心中悸而烦", "syn": "中焦虚寒证", "formula": "小建中汤", "channel": "太阳病", "diff": "medium"},

    # 太阳病 — 蓄血/蓄水
    {"symptoms": "小便不利，发热，口渴，脉浮", "syn": "太阳蓄水证", "formula": "五苓散", "channel": "太阳病", "diff": "easy"},
    {"symptoms": "少腹急结，小便自利，其人如狂", "syn": "太阳蓄血证", "formula": "桃核承气汤", "channel": "太阳病", "diff": "medium"},
    {"symptoms": "少腹硬满，小便自利，发狂，善忘，大便色黑", "syn": "太阳蓄血重证", "formula": "抵当汤", "channel": "太阳病", "diff": "hard"},

    # 太阳病 — 协热利
    {"symptoms": "发热，下利，汗出，脉促", "syn": "太阳阳明协热利", "formula": "葛根芩连汤", "channel": "太阳/阳明", "diff": "medium"},
    {"symptoms": "下利不止，心下痞硬，表证未解", "syn": "太阴虚寒下利证", "formula": "桂枝人参汤", "channel": "太阴病", "diff": "medium"},

    # ════════════════════════════════════════
    # 阳明病
    # ════════════════════════════════════════
    {"symptoms": "高热，大汗出，大烦渴，脉洪大", "syn": "阳明经热证", "formula": "白虎汤", "channel": "阳明病", "diff": "easy"},
    {"symptoms": "高热，大汗，大烦渴不解，舌苔干燥，脉洪大", "syn": "阳明经热津伤证", "formula": "白虎加人参汤", "channel": "阳明病", "diff": "medium"},
    {"symptoms": "大便硬结，潮热谵语，腹满拒按，手足濈然汗出，脉沉实", "syn": "阳明腑实重证", "formula": "大承气汤", "channel": "阳明病", "diff": "medium"},
    {"symptoms": "潮热，大便硬，腹满，能食，放屁", "syn": "阳明腑实轻证", "formula": "小承气汤", "channel": "阳明病", "diff": "easy"},
    {"symptoms": "蒸蒸发热，大便不通，心烦", "syn": "阳明燥热证", "formula": "调胃承气汤", "channel": "阳明病", "diff": "easy"},
    {"symptoms": "大便干结如羊屎，小便数，不更衣十日无所苦", "syn": "脾约证", "formula": "麻子仁丸", "channel": "阳明病", "diff": "medium"},
    {"symptoms": "小便不利，口渴，发热，脉浮", "syn": "蓄水证", "formula": "五苓散", "channel": "太阳/阳明", "diff": "easy"},
    {"symptoms": "小便不利，口渴欲饮，心烦不得眠，尿血", "syn": "阴虚水热互结证", "formula": "猪苓汤", "channel": "阳明病", "diff": "medium"},
    {"symptoms": "善忘，大便色黑，少腹硬满，小便自利", "syn": "阳明蓄血证", "formula": "抵当汤", "channel": "阳明病", "diff": "hard"},

    # ════════════════════════════════════════
    # 少阳病
    # ════════════════════════════════════════
    {"symptoms": "往来寒热，胸胁苦满，默默不欲饮食，心烦喜呕，口苦，咽干，目眩", "syn": "少阳病证", "formula": "小柴胡汤", "channel": "少阳病", "diff": "easy"},
    {"symptoms": "发热微恶寒，肢节烦痛，微呕，心下支结", "syn": "太阳少阳并病", "formula": "柴胡桂枝汤", "channel": "少阳/太阳", "diff": "medium"},
    {"symptoms": "往来寒热，胸胁苦满，呕吐，心下急痛", "syn": "少阳阳明合病", "formula": "大柴胡汤", "channel": "少阳/阳明", "diff": "medium"},
    {"symptoms": "胸胁满微结，小便不利，渴而不呕，但头汗出", "syn": "少阳病兼水饮证", "formula": "柴胡桂枝干姜汤", "channel": "少阳病", "diff": "hard"},
    {"symptoms": "少阳证不解，胸胁满而呕，日晡所发潮热，微利", "syn": "少阳兼阳明证", "formula": "柴胡加芒硝汤", "channel": "少阳/阳明", "diff": "hard"},
    {"symptoms": "胸满烦惊，小便不利，谵语，一身尽重不可转侧", "syn": "少阳兼烦惊证", "formula": "柴胡加龙骨牡蛎汤", "channel": "少阳病", "diff": "hard"},
    {"symptoms": "经期外感，寒热发作有时，如疟状", "syn": "热入血室证", "formula": "小柴胡汤", "channel": "少阳病", "diff": "medium"},

    # ════════════════════════════════════════
    # 太阴病
    # ════════════════════════════════════════
    {"symptoms": "腹满时痛，食不下，自利不渴，呕吐", "syn": "太阴虚寒证", "formula": "理中汤", "channel": "太阴病", "diff": "easy"},
    {"symptoms": "腹满时痛，食不下", "syn": "太阴病证", "formula": "桂枝加芍药汤", "channel": "太阴病", "diff": "easy"},
    {"symptoms": "腹满大实痛，便秘", "syn": "太阴兼实证", "formula": "桂枝加大黄汤", "channel": "太阴病", "diff": "medium"},

    # ════════════════════════════════════════
    # 少阴病
    # ════════════════════════════════════════
    {"symptoms": "脉微细，但欲寐，四肢厥冷，下利清谷", "syn": "少阴寒化证", "formula": "四逆汤", "channel": "少阴病", "diff": "easy"},
    {"symptoms": "心中烦，不得卧，口干，舌红少苔", "syn": "少阴热化证", "formula": "黄连阿胶汤", "channel": "少阴病", "diff": "medium"},
    {"symptoms": "小便不利，腹痛，四肢沉重疼痛，下利", "syn": "少阴水气证", "formula": "真武汤", "channel": "少阴病", "diff": "medium"},
    {"symptoms": "咽痛，胸满心烦，下利", "syn": "少阴咽痛证", "formula": "猪肤汤", "channel": "少阴病", "diff": "hard"},
    {"symptoms": "下利便脓血，日久不愈", "syn": "少阴下利证", "formula": "桃花汤", "channel": "少阴病", "diff": "hard"},
    {"symptoms": "少阴病，始得之，反发热，脉沉", "syn": "少阴兼表证", "formula": "麻黄附子细辛汤", "channel": "少阴病", "diff": "medium"},
    {"symptoms": "少阴病得二三日，脉微细，无里证", "syn": "少阴轻证", "formula": "麻黄附子甘草汤", "channel": "少阴病", "diff": "medium"},
    {"symptoms": "大汗出，热不去，内拘急，四肢疼，下利厥逆恶寒", "syn": "少阴亡阳证", "formula": "四逆汤", "channel": "少阴病", "diff": "easy"},
    {"symptoms": "下利清谷，里寒外热，汗出而厥", "syn": "阴盛格阳证", "formula": "通脉四逆汤", "channel": "少阴病", "diff": "hard"},
    {"symptoms": "干呕，吐涎沫，头痛", "syn": "肝胃虚寒证", "formula": "吴茱萸汤", "channel": "厥阴病", "diff": "medium"},
    {"symptoms": "手足厥寒，脉细欲绝", "syn": "厥阴血虚寒凝证", "formula": "当归四逆汤", "channel": "厥阴病", "diff": "medium"},
    {"symptoms": "脉结代，心动悸", "syn": "心阴阳两虚证", "formula": "炙甘草汤", "channel": "太阳病", "diff": "medium"},
    {"symptoms": "四肢厥冷，心下悸，小便不利", "syn": "阳虚水停证", "formula": "茯苓甘草汤", "channel": "太阳病", "diff": "medium"},
    {"symptoms": "汗下后阳虚烦躁，里寒重", "syn": "阳虚烦躁重证", "formula": "茯苓四逆汤", "channel": "太阳病", "diff": "hard"},

    # ════════════════════════════════════════
    # 厥阴病
    # ════════════════════════════════════════
    {"symptoms": "消渴，气上撞心，心中疼热，饥而不欲食，下利", "syn": "厥阴病证", "formula": "乌梅丸", "channel": "厥阴病", "diff": "medium"},

    # ════════════════════════════════════════
    # 金匮要略 — 杂病方 (新增！)
    # ════════════════════════════════════════
    {"symptoms": "黄疸，小便不利，腹微满，口渴", "syn": "湿热黄疸证", "formula": "茵陈蒿汤", "channel": "阳明病", "diff": "medium"},
    {"symptoms": "胸痹，喘息咳唾，胸背痛，短气", "syn": "胸痹证", "formula": "瓜蒌薤白白酒汤", "channel": "太阳病", "diff": "medium"},
    {"symptoms": "胸痹不得卧，心痛彻背", "syn": "胸痹重证", "formula": "瓜蒌薤白半夏汤", "channel": "太阳病", "diff": "hard"},
    {"symptoms": "胸胁胀满，气塞短气", "syn": "胸痹气滞证", "formula": "橘枳姜汤", "channel": "太阳病", "diff": "hard"},
    {"symptoms": "腹满，雷鸣切痛，胸胁逆满，呕吐", "syn": "寒饮腹痛证", "formula": "附子粳米汤", "channel": "太阴病", "diff": "hard"},
    {"symptoms": "腹痛，里急，心中悸，衄血", "syn": "虚劳里急证", "formula": "小建中汤", "channel": "太阴病", "diff": "medium"},
    {"symptoms": "虚劳腰痛，少腹拘急，小便不利", "syn": "肾气不足证", "formula": "肾气丸", "channel": "少阴病", "diff": "medium"},
    {"symptoms": "虚劳虚烦不得眠，酸枣仁汤主之", "syn": "虚劳不寐证", "formula": "酸枣仁汤", "channel": "少阳病", "diff": "medium"},
    {"symptoms": "咳嗽上气，喉中水鸡声", "syn": "寒饮咳喘证", "formula": "射干麻黄汤", "channel": "太阳病", "diff": "hard"},
    {"symptoms": "咳逆上气，喘鸣迫塞，不得卧", "syn": "肺胀证", "formula": "葶苈大枣泻肺汤", "channel": "太阳病", "diff": "hard"},
    {"symptoms": "心下痞坚，喘满，面色黧黑，脉沉紧", "syn": "水饮停聚证", "formula": "木防己汤", "channel": "太阳病", "diff": "hard"},
    {"symptoms": "风水恶风，一身悉肿，脉浮，口渴", "syn": "风水证", "formula": "越婢汤", "channel": "太阳病", "diff": "medium"},
    {"symptoms": "皮水为病，四肢肿，水气在皮肤中", "syn": "皮水证", "formula": "防己茯苓汤", "channel": "太阳病", "diff": "hard"},
    {"symptoms": "黄疸，寒热不食，食即头眩，心胸不安", "syn": "谷疸证", "formula": "茵陈蒿汤", "channel": "阳明病", "diff": "medium"},
    {"symptoms": "黄疸，腹满，小便不利而赤", "syn": "黄疸腹满证", "formula": "大黄硝石汤", "channel": "阳明病", "diff": "hard"},
    {"symptoms": "下血，先便后血，血色暗", "syn": "远血证", "formula": "黄土汤", "channel": "太阴病", "diff": "hard"},
    {"symptoms": "下血，先血后便，血色鲜红", "syn": "近血证", "formula": "赤小豆当归散", "channel": "阳明病", "diff": "hard"},
    {"symptoms": "哕逆不止，虚寒干哕", "syn": "胃寒气逆证", "formula": "橘皮竹茹汤", "channel": "太阴病", "diff": "hard"},
    {"symptoms": "妇人腹中诸疾痛", "syn": "血瘀腹痛证", "formula": "当归芍药散", "channel": "太阴病", "diff": "hard"},
    {"symptoms": "妇人产后腹痛，烦满不得卧", "syn": "产后瘀滞证", "formula": "枳实芍药散", "channel": "厥阴病", "diff": "hard"},
    {"symptoms": "妇人咽中如有炙脔", "syn": "梅核气证", "formula": "半夏厚朴汤", "channel": "少阳病", "diff": "medium"},
    {"symptoms": "妇人脏躁，喜悲伤欲哭，像如神灵所作", "syn": "脏躁证", "formula": "甘麦大枣汤", "channel": "少阳病", "diff": "medium"},
    {"symptoms": "心下悸，半夏麻黄丸主之", "syn": "水饮凌心证", "formula": "半夏麻黄丸", "channel": "太阳病", "diff": "hard"},
    {"symptoms": "腹痛，寒疝，脉弦而紧，弦则卫气不行", "syn": "寒疝腹痛证", "formula": "大乌头煎", "channel": "太阴病", "diff": "hard"},
    {"symptoms": "寒疝腹中痛，逆冷，手足不仁", "syn": "血虚寒疝证", "formula": "当归生姜羊肉汤", "channel": "太阴病", "diff": "medium"},
    {"symptoms": "诸肢节疼痛，身体尪羸，脚肿如脱", "syn": "历节病证", "formula": "桂枝芍药知母汤", "channel": "太阳病", "diff": "hard"},
    {"symptoms": "病历节不可屈伸，疼痛", "syn": "寒湿历节证", "formula": "乌头汤", "channel": "太阳病", "diff": "hard"},
    {"symptoms": "血痹，阴阳俱微，寸口关上微，尺中小紧，外证身体不仁", "syn": "血痹证", "formula": "黄芪桂枝五物汤", "channel": "太阳病", "diff": "medium"},
    {"symptoms": "腹满，口舌干燥，肠间有水气", "syn": "肠间水气证", "formula": "己椒苈黄丸", "channel": "太阴病", "diff": "hard"},
    {"symptoms": "病痰饮者，当以温药和之。心下有痰饮，胸胁支满，目眩", "syn": "痰饮证", "formula": "苓桂术甘汤", "channel": "太阳病", "diff": "medium"},
    {"symptoms": "水在心，心下坚筑，短气，恶水不欲饮", "syn": "水饮凌心证", "formula": "苓桂术甘汤", "channel": "太阳病", "diff": "medium"},
    {"symptoms": "呕吐，肠鸣，心下痞", "syn": "寒热错杂呕利证", "formula": "半夏泻心汤", "channel": "太阳病", "diff": "medium"},
    {"symptoms": "胃反呕吐者，大半夏汤主之", "syn": "胃反证", "formula": "大半夏汤", "channel": "太阴病", "diff": "hard"},
    {"symptoms": "呕而肠鸣，心下痞者", "syn": "呕利痞证", "formula": "半夏泻心汤", "channel": "太阳病", "diff": "medium"},
    {"symptoms": "诸呕吐，谷不得下者", "syn": "呕吐证", "formula": "小半夏汤", "channel": "太阴病", "diff": "easy"},
    {"symptoms": "卒呕吐，心下痞，膈间有水，眩悸", "syn": "水饮呕吐证", "formula": "小半夏加茯苓汤", "channel": "太阳病", "diff": "medium"},
    {"symptoms": "下利后更烦，按之心下濡者", "syn": "余热留扰证", "formula": "栀子豉汤", "channel": "阳明病", "diff": "easy"},
    {"symptoms": "肠痈，少腹肿痞，按之即痛如淋，小便自调", "syn": "肠痈初起证", "formula": "大黄牡丹汤", "channel": "阳明病", "diff": "medium"},
    {"symptoms": "肠痈之为病，其身甲错，腹皮急，按之濡，如肿状", "syn": "肠痈脓成证", "formula": "薏苡附子败酱散", "channel": "阳明病", "diff": "hard"},
    {"symptoms": "金疮，王不留行散主之", "syn": "金疮证", "formula": "王不留行散", "channel": "太阳病", "diff": "hard"},
    {"symptoms": "浸淫疮，黄连粉主之", "syn": "浸淫疮证", "formula": "黄连粉", "channel": "阳明病", "diff": "hard"},
    {"symptoms": "趺蹶，但能前不能却", "syn": "趺蹶证", "formula": "桂枝汤", "channel": "太阳病", "diff": "medium"},  # 变证用桂枝汤
    {"symptoms": "转筋之为病，其人臂脚直，脉上下行，微弦", "syn": "转筋证", "formula": "鸡屎白散", "channel": "厥阴病", "diff": "hard"},
    {"symptoms": "阴狐疝气者，偏有小大，时时上下", "syn": "狐疝证", "formula": "蜘蛛散", "channel": "厥阴病", "diff": "hard"},
]

# ── Remove exact duplicates ──
def deduplicate(cases):
    seen = set()
    unique = []
    for c in cases:
        key = (c["formula"], c["symptoms"])
        if key not in seen:
            seen.add(key)
            unique.append(c)
    return unique

GOLD_STANDARD_CASES = deduplicate(GOLD_STANDARD_CASES)

def make_natural_vignette(symptoms: str) -> str:
    """Convert structured symptom list into a natural clinical vignette."""
    natural = symptoms
    for kw, replacement in SYMPTOM_TO_VIGNETTE.items():
        natural = natural.replace(kw, replacement)
    template = random.choice(VIGNETTE_TEMPLATES)
    return template.format(symptoms=natural)

def build_expanded_test_set(n_cases: int = 200) -> list[dict]:
    """Build expanded test set with difficulty stratification."""
    test_cases = []

    # Combine main and additional cases
    all_cases = GOLD_STANDARD_CASES + MORE_CASES
    all_cases = deduplicate(all_cases)

    # Stratify: include ALL unique formulas, then add variants
    formula_dict = {c["formula"]: c for c in all_cases}

    # First pass: one case per unique formula to ensure coverage
    for formula, case in formula_dict.items():
        vignette = make_natural_vignette(case["symptoms"])
        key_symptoms = [s.strip() for s in case["symptoms"].split("，")]
        test_cases.append({
            "case_id": f"TCM-{len(test_cases)+1:03d}",
            "vignette": vignette,
            "expected_syndrome": case["syn"],
            "expected_formula": case["formula"],
            "key_symptoms": key_symptoms,
            "source": "伤寒论/金匮要略金标准",
            "channel": case["channel"],
            "difficulty": case["diff"],
            "raw_symptoms": case["symptoms"],
        })

    # Second pass: add more variants for common formulas
    if len(test_cases) < n_cases:
        extra_cases = [c for c in all_cases
                       if (c["formula"], c["symptoms"]) not in
                       {(tc["expected_formula"], tc["raw_symptoms"]) for tc in test_cases}]
        for c in extra_cases:
            if len(test_cases) >= n_cases:
                break
            vignette = make_natural_vignette(c["symptoms"])
            key_symptoms = [s.strip() for s in c["symptoms"].split("，")]
            test_cases.append({
                "case_id": f"TCM-{len(test_cases)+1:03d}",
                "vignette": vignette,
                "expected_syndrome": c["syn"],
                "expected_formula": c["formula"],
                "key_symptoms": key_symptoms,
                "source": "伤寒论/金匮要略金标准",
                "channel": c["channel"],
                "difficulty": c["diff"],
                "raw_symptoms": c["symptoms"],
            })

    random.shuffle(test_cases)
    return test_cases[:n_cases]

def analyze_test_set(cases):
    """Print statistics about the test set."""
    channels = {}
    difficulties = {}
    formulas = {}
    for c in cases:
        ch = c["channel"]
        channels[ch] = channels.get(ch, 0) + 1
        d = c["difficulty"]
        difficulties[d] = difficulties.get(d, 0) + 1
        f = c["expected_formula"]
        formulas[f] = formulas.get(f, 0) + 1

    print(f"\n测试集统计:")
    print(f"  总案例数: {len(cases)}")
    print(f"  唯一经方数: {len(formulas)}")
    print(f"\n  六经分布:")
    for ch, cnt in sorted(channels.items(), key=lambda x: -x[1]):
        print(f"    {ch}: {cnt} ({cnt/len(cases)*100:.0f}%)")
    print(f"\n  难度分布:")
    for d, cnt in sorted(difficulties.items()):
        print(f"    {DIFFICULTY[d]}: {cnt} ({cnt/len(cases)*100:.0f}%)")
    print(f"\n  重复经方:")
    for f, cnt in sorted(formulas.items(), key=lambda x: -x[1]):
        if cnt > 1:
            print(f"    {f}: {cnt}例")

def main():
    print("=" * 60)
    print("扩充测试集构建 - 200+ cases")
    print("=" * 60)

    cases = build_expanded_test_set(200)
    analyze_test_set(cases)

    # Save
    path = os.path.join(OUTPUT_DIR, "test_set_expanded.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cases, f, ensure_ascii=False, indent=2)
    print(f"\n保存至: {path}")

    # Save readable text
    txt_path = path.replace(".json", ".txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(f"TCM LLM Expanded Test Set ({len(cases)} cases)\n")
        f.write("=" * 60 + "\n\n")
        for c in cases:
            f.write(f"[{c['case_id']}] [{c['difficulty'].upper()}] {c['expected_formula']}\n")
            f.write(f"  {c['vignette']}\n")
            f.write(f"  {c['channel']} | {c['expected_syndrome']}\n\n")
    print(f"可读版: {txt_path}")

if __name__ == "__main__":
    main()
