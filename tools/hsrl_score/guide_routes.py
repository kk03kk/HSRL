"""Retrospective 37.2 board attribution. Does not affect policy, masks, rewards or original signatures."""
from collections import Counter
from dataclasses import dataclass
from typing import NamedTuple

from teaching_report import ROUTES, diverse


class Unit(NamedTuple):
    name: str
    dbf: int
    races: int
    shield: bool
    power: int
    golden: bool


@dataclass(frozen=True)
class Route:
    key: str
    name: str
    family: str
    anchor: frozenset
    partners: frozenset
    support: frozenset
    race: int
    autonomous: bool
    public: bool


def route(key, name, family, anchors, partners, support="", race=0, autonomous=False, public=False):
    return Route(key, name, family, *(frozenset(g.split()) for g in (anchors, partners, support)),
                 race, autonomous, public)


# Partners directly supply or receive the named effect. Support needs two different names.
# Only effects which intrinsically scale their tribe can earn a direction on recipients alone.
RULES = (
    route("overflow","亡灵溢出","亡灵","古墓捣蛋鬼 惊悚管理员","雷鸣憎恶 冬拥食尸鬼 古墓捣蛋鬼 惊悚管理员",
          "巡逻石像鬼 巨大的金刚鹦鹉 萨隆邪铁巨怪 提图斯·瑞文戴尔 时空扭曲魔巫",256,public=True),
    route("devour","养店吞食恶魔","恶魔","狂蝠恐惧卫士 魔焰执行者 贪食的乌祖尔","灰烬腐蚀者 梦境审判官 扭曲的愤怒卫士",
          "散漫的睡魔 时空扭曲恐惧卫士 骄傲的私掠者 灵魂回溯者",2,public=True),
    route("murloc","手速法术鱼人","鱼人","原始鱼人画家 时空扭曲鱼人画家 鳄鱼人园丁","原始鱼人画家 鳄鱼人园丁 萨满招潮者 灰雾渗透者 浅鳍秘法师",
          "布莱恩·铜须 气泡枪手 深水酋长",32,public=True),
    route("wolf","戈德林亡语野兽","野兽","巨狼戈德林 时空扭曲戈德林","巨大的金刚鹦鹉 提图斯·瑞文戴尔 香蕉猛猿 下水道老鼠头目",
          "下水道老鼠 魔刃豹 猎头狮鹫 巨狼幼崽",1,True,True),
    route("shaman","大地之歌回合末宝石","野猪人","大地之歌萨满祭司","鲜血精研者 顽强的棘刺女巫 刺头吹笛人 暗膘爵士乐手 神殿守卫 达卡莱附魔师 高效机师 赤牙荆棘培育师 虚触大地祭司",
          "鲜血勇士 护猪牧人 无畏的食客",128,True,True),
    route("nether","虚空幼龙回合末","龙","虚空幼龙","达卡莱附魔师 高效机师 时空扭曲高效机师 暮光截击飞龙",
          "生火专家 时空扭曲暮光截击飞龙",4,True,True),
    route("ooze","软泥生产与弃牌","畸变怪","噩兆软泥怪 蹒跚的暗影魔","噩兆软泥怪 蹒跚的暗影魔 粘稠软泥怪 无面通灵师 污秽拷问者",
          "提图斯·瑞文戴尔 孢林感染者 无情的看守",512,public=True),
    route("tea","茶具多族","多族","守门融合怪","巴琳达·斯通赫尔斯 邪火咒龙",
          "布莱恩·铜须 飞猴 蛙鸣魔法师",public=True),
    route("storm","巨龙风暴","龙","鳞甲龙君","暮光截击飞龙 时空扭曲暮光截击飞龙 邪火咒龙 龙族看护员",
          "达卡莱附魔师 高效机师 生火专家",4,public=True),
    route("bounty","海盗悬赏与施法成长","海盗","空军上将罗杰斯 骄傲的私掠者 老迈的船长","空军上将罗杰斯 骄傲的私掠者 老迈的船长 顶尖大盗",
          "火药运输工 布莱恩·铜须 自由斗士 时空船长钩尾",64,public=True),
    route("fireforged","火铸战斗增益龙","龙","火铸唤魔师","执念诗心龙 时空扭曲诗心龙 时空船长钩尾 骄傲的私掠者 空军上将罗杰斯",
          "琥珀卫士 布莱恩·铜须 邪火咒龙",4,True,True),
    route("musician","多面乐师光牙","多族","多面乐师","达卡莱附魔师 高效机师 时空扭曲高效机师",
          "刀剑收藏家 防御机械体",public=True),
    route("sanctify","明光与圣洁庇护","机械","明光生成机 电涌圣洁庇护机 时空扭曲圣洁庇护机","明光生成机 电涌圣洁庇护机 神圣火花机器人 巴琳达·斯通赫尔斯",
          "偏折机器人 防御机械体 神圣火花机器人 时空扭曲强光护卫",16,public=True),
    route("hammer","硬锤圣盾磁力","机械","硬锤英雄","机器人发射机 原型构筑机 偏折机器人 防御机械体 神圣火花机器人 吵吵模组 废铁枪骑士 时空扭曲泡泡机器人",
          "时空扭曲强光护卫 时空扭曲废铁残械 自动装配机",16),
    route("self_damage","自伤与回溯恶魔","恶魔","梦境审判官 提克迪奥斯 痛苦汇集者","梦境审判官 提克迪奥斯 时空扭曲阿克蒙德 愤怒编织者 舞蹈王子玛克扎尔 灰烬腐蚀者",
          "灵魂回溯者 时空扭曲回溯者 痛苦汇集者",2),
    route("keywords","虚触即时宝石","野猪人","虚触大地祭司","残暴的刺棘野猪人 神殿守卫 鳛芙的学徒",
          "鲜血精研者 鲜血勇士 赤牙荆棘培育师 地卜大师鲁古格",128),
    route("scrap","废铁枪骑磁力","机械","废铁枪骑士","废铁残械 时空扭曲废铁残械 机器人发射机 原型构筑机 机械侏儒解译者 时空扭曲解译者",
          "自动装配机 手风琴机器人 时空扭曲战争机兵",16),
    route("discount","海盗低费购买","海盗","自由斗士","火药运输工 老迈的船长 时空扭曲前台礼宾",
          "恶意砍价者 骄傲的私掠者 无情的追猎者",64,True),
    route("elemental","元素关键词成长","元素","观潮元素 沙漠决斗者","观潮元素 沙漠决斗者 热火舞者 爆裂飓风 时空扭曲喷涌元素",
          "海啸冲浪者 神殿守卫",8),
    route("automaton","自动机召唤","机械","星元自动机 原型构筑机","星元自动机 自动装配机 坎格尔的学徒 原型构筑机",
          "提图斯·瑞文戴尔 时空扭曲不朽者 救援机器人",16),
    route("shield_chain","回盾与战斗攻击机械","机械","偏折机器人 时空扭曲强光护卫 防御机械体","原型构筑机 偏折机器人 时空扭曲强光护卫 防御机械体 机器人发射机 时空扭曲泡泡机器人",
          "神圣火花机器人 救援机器人 星元自动机 吵吵模组",16),
    route("gems","宝石培育与分发","野猪人","地卜大师鲁古格 血吻督军 赤牙荆棘培育师 鲜血精研者","地卜大师鲁古格 血吻督军 赤牙荆棘培育师 鲜血精研者 刺头吹笛人 顽强的棘刺女巫 暗膘爵士乐手",
          "护猪牧人 鲜血勇士 无畏的食客",128),
    route("dragon_bc","战吼龙","龙","奥术守护者卡雷苟斯","布莱恩·铜须 混响幼龙 时空扭曲混响幼龙 龙族看护员",race=4,autonomous=True),
    route("shop_elemental","酒馆成长元素","元素","活化艾泽里特 时空扭曲诺米","商贩元素 沙丘土著 时空扭曲海玻璃 奥术巨怪 时空扭曲巨怪",
          "温和的灯神 时空扭曲商贩元素 火焰投球手",8),
    route("hand_murloc","手牌召唤鱼人","鱼人","凶饿的觅食者 低音提琴鱼人 时空扭曲低音提琴鱼人 合唱鱼人 时空扭曲合唱鱼人","裁脍鱼人 巨饿冬鳍鱼人 潮汐先知摩戈尔 合唱鱼人 凶饿的觅食者 低音提琴鱼人",
          "时空扭曲合唱鱼人 气泡枪手",32),
    route("discard","弃牌成长畸变怪","畸变怪","预言者阿菲拉斯 蛊心魔古厄夏 时空扭曲公爵 污秽拷问者","虚悯者 游荡摧心怪 深渊使者 无面通灵师 蹒跚的暗影魔",
          "强制躺平怪 蚀脑怪",512),
    route("old_god","神祇与触手召唤","畸变怪","复仇的布道者 无面转化者 时空扭曲苟拉斯之眼 迸裂眼柄","飘荡祭品 孢林卵怪 孢林感染者 迸裂眼柄 复仇的布道者",
          "无面转化者 时空扭曲转化者",512),
    route("tribal_eot","多族回合末","多族","时空扭曲娜拉 时空扭曲混编战团 时空扭曲米斯拉克斯","达卡莱附魔师 高效机师 时空扭曲高效机师",autonomous=True),
    route("dragon_eot","回合末龙过渡","龙","暮光截击飞龙 时空扭曲暮光截击飞龙 时空扭曲彩鳞龙","达卡莱附魔师 高效机师 时空扭曲高效机师 时空扭曲彩鳞龙",race=4),
    route("hooktail","钩尾施法叠攻","施法混编","时空船长钩尾","老迈的船长 顶尖大盗 散漫的睡魔 空军上将罗杰斯 骄傲的私掠者 鳄鱼人园丁",
          "火药运输工 深水酋长 无情的追猎者"),
    route("big_demon","购买成长恶魔","恶魔","时空扭曲大恶魔","舞蹈王子玛克扎尔 奇瑰打击乐手",race=2,autonomous=True),
    route("card_play","独行团出牌成长","多族","时空扭曲融合独行团","鳄鱼人园丁 空军上将罗杰斯 舞蹈王子玛克扎尔",autonomous=True),
    route("shield_setup","供法与圣盾机械过渡","机械","神圣火花机器人 机器人发射机","时空扭曲吵吵机器人 时空扭曲泡泡机器人 防御机械体 机器人发射机",
          "神圣火花机器人 吵吵模组 原型构筑机",16),
)
BY_KEY = {r.key:r for r in RULES}
TECH = frozenset(("英勇的逆袭者","螳螂妖女皇","莽神火车王","致命的孢子"))
TRIBES = {1:"野兽",2:"恶魔",4:"龙",8:"元素",16:"机械",32:"鱼人",64:"海盗",128:"野猪人",256:"亡灵",512:"畸变怪"}
OTHER = {"tech":"战斗针对混编","hybrid":"并重混合","unknown":"路线证据不足","mismatch":"终局快照不一致",
         **{f"tribe_{bit}": f"{name}主体·分支待定" for bit,name in TRIBES.items()}}
NAMES = {r.key:r.name for r in RULES} | OTHER


def units(board, catalog):
    return [Unit(c["name_zh"], c["dbf"], races, bool(kw & 2 and shields), atk + hp, golden)
            for i, atk, hp, races, kw, shields in board for c, golden in (catalog[i],)]


def classify_board(board, valid=True):
    if not valid:
        return dict(primary="mismatch", level="snapshot", routes=[], strict=[], tech=False)
    names = {m.name for m in board}
    dbfs = {m.dbf for m in board}
    shields = sum(m.shield for m in board)
    many_races = diverse([{"races":m.races} for m in board])
    counts = Counter(m.name for m in board)
    tech = sum(counts[n] for n in TECH) >= 3
    strict = []
    for key, (_, _, _, groups) in ROUTES.items():
        if groups and all(dbfs.intersection(g) for g in groups):
            if key in ("sanctify","hammer") and shields < 2 or key in ("tea","musician") and not many_races:
                continue
            strict.append(key)
    evidence = {}
    for rule in RULES:
        anchors = names & rule.anchor
        if not anchors:
            continue
        if rule.key == "self_damage" and not names.intersection(("梦境审判官","愤怒编织者","舞蹈王子玛克扎尔")):
            if rule.key not in strict:
                continue
        if rule.key in ("tea","musician","tribal_eot") and not many_races:
            continue
        if rule.key == "shield_setup" and shields < 2:
            continue
        distinct = max((len((names & rule.partners) - {a}) for a in anchors), default=0)
        support = (names & rule.support) - anchors
        receivers = sum(bool(m.races & rule.race) for m in board if m.name not in anchors and m.races.bit_count() <= 2)
        grade = 0
        if rule.key in strict:
            grade = 3
        elif distinct or len(support) >= 2:
            grade = 2
        elif rule.key == "elemental" and "观潮元素" in names and names.intersection(("神殿守卫","鳛芙的学徒","残暴的刺棘野猪人")):
            grade = 2
        elif (rule.autonomous and receivers >= 2) or (rule.key in ("musician","tribal_eot","card_play") and many_races):
            grade = 1
        elif shields >= 2 and (rule.key == "hammer" or rule.key == "sanctify" and anchors.intersection(("明光生成机","时空扭曲圣洁庇护机"))):
            grade = 1
        elif rule.key == "self_damage" and "梦境审判官" in anchors and receivers >= 2:
            grade = 1
        if grade:
            evidence[rule.key] = (grade, distinct + min(len(support), 2), len(anchors))
    # End-of-turn dragon and generic gem boards are parent archetypes of their named payoffs.
    for child, parent in [(("nether","storm"),"dragon_eot"), (("keywords","shaman"),"gems"),
                          (("shield_chain","hammer","sanctify","automaton","scrap"),"shield_setup")]:
        if parent in evidence and any(k in evidence for k in child):
            del evidence[parent]
    # Pirate income sometimes supports a more specific use for the same spells.
    if "bounty" in evidence and any(k in evidence and evidence[k][0] >= 2 for k in ("devour","fireforged")):
        g,x,y=evidence["bounty"]
        evidence["bounty"]=(min(g,1),x,y)
    ordered = sorted(evidence, key=evidence.get, reverse=True)
    if not ordered:
        primary = "tech" if tech else "unknown"
        if not tech and board:
            total = sum(m.power for m in board)
            weights = {}
            for bit in TRIBES:
                members = [m for m in board if m.races & bit and m.races.bit_count() <= 2]
                if len(members) >= 3 and len({m.name for m in members}) >= 2 and len(members) * 2 > len(board):
                    if sum(m.power for m in members) * 2 > total:
                        weights[bit] = sum(m.power for m in members)
            if len(weights) == 1:
                primary = f"tribe_{next(iter(weights))}"
        return dict(primary=primary, level="tribe" if primary.startswith("tribe_") else primary,
                    routes=[], strict=strict, tech=tech)
    best = [k for k in ordered if evidence[k] == evidence[ordered[0]]]
    primary = best[0] if len(best) == 1 else "hybrid"
    grade = evidence[ordered[0]][0]
    return dict(primary=primary, level={3:"signature",2:"partners",1:"context"}[grade],
                routes=ordered, leaders=best, grades={k:v[0] for k,v in evidence.items()}, strict=strict, tech=tech)
