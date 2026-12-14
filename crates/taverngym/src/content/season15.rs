//! Warped Empire card scripts. PRE15 IDs come from the preview catalog.

use super::*;
use crate::engine::SpaceReq;
use crate::script::Hook;

const BLESSING: &str = "PRE15_136104";
const BANANA: &str = "BG28_897";
const COMMAND: &str = "PRE15_135226";
const DRAGONSTORM: &str = "PRE15_136015";
const ROAR: &str = "BG28_814";
const RITUAL: &str = "PRE15_135260";
const OOZE: &str = "PRE15_132156";
const INVOCATIONS: [&str; 4] = [
    "PRE15_135223",
    "PRE15_135224",
    "PRE15_135225",
    "PRE15_135222",
];

fn mission_goal(card: CardId) -> Option<i32> {
    Some(match db().get(db().normal_of(card)).id.as_str() {
        "BG30_103" | "BG35_814" | "PRE15_136159" | "PRE15_136262" => 1,
        "PRE15_135007" => 3,
        "PRE15_134513" | "PRE15_135699" | "PRE15_134527" => 5,
        "PRE15_135872" | "PRE15_134585" => 8,
        "PRE15_135989" => 15,
        "PRE15_134595" => 15,
        "PRE15_135473" => 15,
        "BG36_763" => 30,
        "PRE15_136112" => 40,
        _ => return None,
    })
}

pub(crate) fn mission_progress(m: &Minion) -> f32 {
    mission_goal(m.card).map_or(0.0, |goal| {
        if m.counter < 0 {
            1.0
        } else {
            m.counter.clamp(0, goal) as f32 / goal as f32
        }
    })
}

fn merge_mission(golden: &mut Minion, parts: &[Minion]) {
    if let Some(goal) = mission_goal(golden.card) {
        merge_single_reward(golden, parts, goal);
    }
}

fn mission(c: &mut Ctx, me: Me, progress: i32) -> bool {
    let Some(goal) = mission_goal(me.card) else {
        return false;
    };
    let Some(before) = c.minion(me.eid).map(|m| m.counter) else {
        return false;
    };
    if before < 0 || progress <= 0 {
        return false;
    }
    if before.saturating_add(progress) >= goal {
        c.counter_perm(me.side, me.eid, -1 - before);
        true
    } else {
        c.counter_perm(me.side, me.eid, progress);
        false
    }
}

fn buff_type(c: &mut Ctx, side: Side, race: Races, a: i32, h: i32) {
    for eid in c.friendly_where(side, |m| m.is(race)) {
        c.buff(eid, a, h);
    }
}

fn random_tavern_spell(c: &mut Ctx, side: Side, n: i32, tier: Option<u8>) {
    let max = c.tier(side);
    for _ in 0..n {
        if let Some(card) = c.random_spell(|d| tier.map_or(d.tier <= max, |t| d.tier == t)) {
            c.give_card(side, card);
        }
    }
}

fn cast_invocation(c: &mut Ctx, me: Me, target: EntityId, stats: i32, keyword: Kw) {
    spell_buff(c, me, target, stats, stats);
    if c.find_any(target)
        .is_some_and(|minion| minion.is(Races::ELEMENTAL))
    {
        c.give_kw_temp(target, keyword);
    }
}

fn add_enchantment(c: &mut Ctx, target: EntityId, card: CardId) {
    let bonus = c.spell_bonus;
    if let Some(m) = c.find_any_mut(target) {
        m.attach(card, bonus);
    }
}

fn grow_beasts(c: &mut Ctx, side: Side, atk: i32, hp: i32) {
    c.bump_player_stat(side, |s| {
        s.beast_bonus_atk += atk;
        s.beast_bonus_hp += hp;
    });
}

fn random_temporary_keyword(c: &mut Ctx, target: EntityId, n: i32) {
    for _ in 0..n {
        let Some(m) = c.find_any(target) else { break };
        let candidates: Vec<Kw> = Kw::BONUS.into_iter().filter(|k| !m.has(*k)).collect();
        if let Some(&keyword) = c.g.rng.pick(&candidates) {
            c.give_kw_temp(target, keyword);
        }
    }
}

fn cast_prefer(c: &mut Ctx, side: Side, card: CardId, data: i32, preferred: EntityId, bonus: i32) {
    let Some(sc) = script(card) else { return };
    let target = if sc.spell_target == TargetSpec::None {
        0
    } else {
        let legal = c.legal_targets(side, sc.spell_target, 0);
        if legal.contains(&preferred) {
            preferred
        } else if let Some(&eid) = c.g.rng.pick(&legal) {
            eid
        } else {
            return;
        }
    };
    let choice = if sc.choose_one {
        c.g.rng.below(2) as u8
    } else {
        0
    };
    c.cast_spell_with_bonus(side, card, data, target, choice, bonus);
}

fn random_magnetic(c: &mut Ctx, side: Side, n: i32) {
    let tier = c.tier(side);
    for _ in 0..n {
        if let Some(card) = c.random_minion(|d| {
            d.races.intersects(Races::MECH) && d.kw.has(Kw::MAGNETIC) && d.tier <= tier
        }) {
            c.give_card(side, card);
        }
    }
}

fn discount_shop(c: &mut Ctx, side: Side, n: Option<usize>, discount: i32) {
    let Some(p) = c.owner[side] else { return };
    let count = c.g.players[p].shop.len();
    let indices = match n {
        Some(n) => c.g.rng.sample_indices(count, n.min(count)),
        None => (0..count).collect(),
    };
    #[cfg(feature = "season15")]
    for i in indices {
        let slot = &mut c.g.players[p].shop[i];
        slot.discount = slot.discount.saturating_add(discount);
    }
    #[cfg(not(feature = "season15"))]
    let _ = (indices, discount);
}

macro_rules! get_cards {
    ($id:literal, $card:expr, $n:expr, $($hook:ident),+) => {
        ($id, Script {
            $($hook: Some(|c, me| give_n(c, me.side, $card, ($n * me.g()) as usize)),)+
            ..E
        })
    };
}

macro_rules! battlecry_get {
    ($id:literal, $card:expr, $n:expr) => {
        (
            $id,
            Script {
                battlecry: Some(|c, me, _| give_n(c, me.side, $card, ($n * me.g()) as usize)),
                ..E
            },
        )
    };
}

macro_rules! battlecry_deathrattle_get {
    ($id:literal, $card:expr, $n:expr) => {
        (
            $id,
            Script {
                battlecry: Some(|c, me, _| give_n(c, me.side, $card, ($n * me.g()) as usize)),
                deathrattle: Some(|c, me| give_n(c, me.side, $card, ($n * me.g()) as usize)),
                ..E
            },
        )
    };
}

mod extra;

#[cfg(feature = "season15")]
pub fn transform_scrolls(c: &mut Ctx, side: Side) {
    let Some(p) = c.owner[side] else { return };
    let scroll = cid("BG34_Treasure_610");
    let targets: Vec<_> = c.g.players[p]
        .hand
        .iter()
        .enumerate()
        .filter_map(|(i, h)| {
            (h.locked == 0 && (h.timewarped_scroll || h.item.card() == scroll)).then_some(i)
        })
        .collect();
    for i in targets {
        let Some(&id) = super::timewarp::discover_cards(c, side, false, 2, 1, false).first() else {
            continue;
        };
        let item = if db().get(id).is_minion() {
            Item::Minion(c.new_minion(side, id))
        } else {
            Item::spell(id)
        };
        let hand = &mut c.g.players[p].hand[i];
        hand.timewarped_scroll = true;
        let old = std::mem::replace(&mut hand.item, item);
        if let Item::Minion(old) = old {
            c.g.pool.return_minion(&old);
        }
    }
}

fn spell(f: crate::script::FxT, target: TargetSpec) -> Script {
    Script {
        spell: Some(f),
        spell_target: target,
        ..E
    }
}

pub(super) fn scripts() -> Vec<(&'static str, Script)> {
    let mut cards = vec![
        (
            "PRE15_136237",
            Script {
                flags: flag::PASSIVE,
                start_of_turn: Some(|c, me| {
                    if c.g.turn == 1
                        && c.player_ref(me.side)
                            .is_some_and(|p| p.hero_is("PRE15_136236"))
                    {
                        if let Some(p) = c.player(me.side) {
                            p.skipping = true;
                        }
                        timewarp::open(c, me.side, true);
                    }
                }),
                ..E
            },
        ),
        (
            "PRE15_136100",
            Script {
                hero_power: Some(|c, me, _| {
                    let buys = c
                        .player_ref(me.side)
                        .map_or(0, |p| p.stats.minions_bought_turn);
                    let tier = (1 + buys).min(6) as u8;
                    c.discover_minion(me.side, me.card, 3, |d| d.tier == tier);
                }),
                ..E
            },
        ),
        (
            "TB_BaconShop_HP_038",
            Script {
                flags: flag::PASSIVE,
                start_of_turn: Some(|c, me| {
                    give_n(c, me.side, BANANA, 2);
                    let Some(p) = c.owner[me.side] else { return };
                    for q in 0..c.g.players.len() {
                        if q != p && c.g.players[q].alive {
                            c.g.with_recruit(q, |other| {
                                other.give_card(0, cid(BANANA));
                            });
                        }
                    }
                }),
                ..E
            },
        ),
        ("PRE15_132510", E), // The death and awakening lifecycle is in Ctx.
        ("PRE15_136260", E), // The alternate cost is in Game::shop_minion_price.
        (
            BLESSING,
            spell(
                |c, me, _| {
                    let stats = 1i32.saturating_add(c.spell_bonus);
                    grow_beasts(c, me.side, stats, stats);
                },
                TargetSpec::None,
            ),
        ),
        (
            DRAGONSTORM,
            Script {
                spell: Some(|c, me, _| {
                    for eid in c.friendly_where(me.side, |m| m.is(Races::DRAGON)) {
                        add_enchantment(c, eid, me.card);
                    }
                }),
                end_of_turn: Some(|c, me| {
                    let stats = 2i32.saturating_add(me.data);
                    c.buff(me.eid, stats, stats);
                }),
                ..E
            },
        ),
        (
            ROAR,
            Script {
                spell: Some(|c, me, eid| add_enchantment(c, eid, me.card)),
                spell_target: TargetSpec::Friendly,
                end_of_turn: Some(|c, me| {
                    let stats = 3i32.saturating_add(me.data);
                    c.buff(me.eid, stats, stats);
                }),
                ..E
            },
        ),
        (
            RITUAL,
            Script {
                spell: Some(|c, me, eid| {
                    if let Some(m) = c.find_any_mut(eid) {
                        m.gained_dr.push(me.card);
                    }
                }),
                spell_target: TargetSpec::FriendlyRace(Races::UNDEAD),
                deathrattle: Some(|c, me| summon_n(c, me, SKELETON, 1, false)),
                ..E
            },
        ),
        (
            "BG33_817",
            spell(
                |c, me, _| {
                    for eid in c.friendly_where(me.side, |m| m.has(Kw::DIVINE_SHIELD)) {
                        spell_buff(c, me, eid, 4, 2);
                    }
                },
                TargetSpec::None,
            ),
        ),
        (
            COMMAND,
            spell(
                |c, me, _| {
                    for id in INVOCATIONS {
                        c.give_card(me.side, cid(id));
                    }
                },
                TargetSpec::None,
            ),
        ),
        (
            "PRE15_136070",
            spell(
                |c, me, eid| {
                    let tier = c.tier(me.side);
                    for _ in 0..2 {
                        if let Some(card) = c.random_spell_to_cast(|d| d.tier <= tier) {
                            let bonus = if is_stat_tavern_spell(card) {
                                c.spell_bonus
                            } else {
                                0
                            };
                            cast_prefer(c, me.side, card, 0, eid, bonus);
                        }
                    }
                },
                TargetSpec::FriendlyOrTavern,
            ),
        ),
        (
            INVOCATIONS[0],
            spell(
                |c, me, t| cast_invocation(c, me, t, 3, Kw::TAUNT),
                TargetSpec::FriendlyOrTavern,
            ),
        ),
        (
            INVOCATIONS[1],
            spell(
                |c, me, t| cast_invocation(c, me, t, 4, Kw::REBORN),
                TargetSpec::FriendlyOrTavern,
            ),
        ),
        (
            INVOCATIONS[2],
            spell(
                |c, me, t| cast_invocation(c, me, t, 5, Kw::WINDFURY),
                TargetSpec::FriendlyOrTavern,
            ),
        ),
        (
            INVOCATIONS[3],
            spell(
                |c, me, t| cast_invocation(c, me, t, 6, Kw::DIVINE_SHIELD),
                TargetSpec::FriendlyOrTavern,
            ),
        ),
        (
            "BG25_016",
            Script {
                rally: Some(|c, _, target| {
                    if let Some(m) = c.minion_mut(target) {
                        for keyword in [Kw::TAUNT, Kw::REBORN, Kw::RESILIENT] {
                            m.remove(keyword);
                        }
                    }
                }),
                ..E
            },
        ),
        (
            "BG22_402",
            Script {
                start_of_combat: Some(|c, me| {
                    for _ in 0..distinct_type_count(c, me.side) {
                        c.buff(me.eid, 5 * me.g(), 5 * me.g());
                        give_random_bonus_keyword(c, me.eid);
                    }
                }),
                ..E
            },
        ),
        (
            "BGS_018",
            Script {
                deathrattle: Some(|c, me| grow_beasts(c, me.side, 6 * me.g(), 6 * me.g())),
                ..E
            },
        ),
        (
            "BG32_MagicItem_803",
            Script {
                on_attach: Some(|c, me| {
                    c.give_card(me.side, cid("BGS_078"));
                }),
                ..E
            },
        ),
        (
            "BGS_078",
            Script {
                rally: Some(|c, me, _| {
                    if has_trinket(c, me.side, "BG32_MagicItem_803")
                        && let Some(t) = c
                            .friendly_where(me.side, |m| {
                                crate::script::minion_has(m, Hook::Battlecry)
                            })
                            .first()
                            .copied()
                    {
                        for _ in 0..me.g() {
                            c.trigger_battlecry_ext(me.side, t);
                        }
                    }
                    if let Some(t) = c
                        .friendly_where(me.side, |m| {
                            m.eid != me.eid
                                && (crate::script::minion_has(m, Hook::Deathrattle)
                                    || !m.gained_dr.is_empty())
                        })
                        .first()
                        .copied()
                        && let Some(m) = c.minion(t).cloned()
                    {
                        let pos = c.locate(t).map_or(0, |(_, index)| index);
                        for _ in 0..me.g() {
                            c.run_deathrattles(me.side, &m, pos);
                        }
                    }
                }),
                ..E
            },
        ),
    ];
    cards.extend(minion_scripts());
    cards.extend(timewarp_scripts());
    cards.extend(extra::scripts());
    cards
}

fn minion_scripts() -> Vec<(&'static str, Script)> {
    vec![
        (
            "PRE15_135479",
            Script {
                activate: Some((0, TargetSpec::HandStatSpell, |c, me, target| {
                    if let Some(hand) = c
                        .player(me.side)
                        .and_then(|p| p.hand.iter_mut().find(|h| h.hid == target))
                    {
                        hand.spell_bonus = hand.spell_bonus.saturating_add(3 * me.g());
                    }
                })),
                ..E
            },
        ),
        (
            "PRE15_105523",
            Script {
                end_of_turn: Some(|c, me| c.buff(me.eid, me.g(), me.g())),
                ..E
            },
        ),
        (
            "PRE15_134513",
            Script {
                on_event: Some(|c, me, e| {
                    if matches!(e, Event::Bought { side, .. } if *side == me.side)
                        && mission(c, me, 1)
                    {
                        for _ in 0..me.g() {
                            c.discover_minion(me.side, me.card, 3, |d| d.tier == 4);
                        }
                    }
                }),
                listens: ev::BOUGHT,
                on_merge: Some(merge_mission),
                ..E
            },
        ),
        (
            "PRE15_136159",
            Script {
                on_event: Some(|c, me, e| {
                    if matches!(e, Event::Summoned { side, .. } if *side == me.side)
                        && c.board_full(me.side)
                        && mission(c, me, 1)
                    {
                        for eid in c.friendly(me.side) {
                            c.buff_perm(me.side, eid, 2 * me.g(), me.g());
                        }
                    }
                }),
                listens: ev::SUMMONED,
                on_merge: Some(merge_mission),
                ..E
            },
        ),
        (
            "PRE15_136262",
            Script {
                end_of_turn: Some(|c, me| {
                    if c.minion(me.eid).is_some_and(|m| m.atk >= 6)
                        && mission(c, me, 1)
                        && let Some(p) = c.player(me.side)
                    {
                        p.max_gold_bonus += me.g();
                    }
                }),
                on_merge: Some(merge_mission),
                ..E
            },
        ),
        (
            "PRE15_134595",
            Script {
                on_event: Some(|c, me, e| {
                    if matches!(e, Event::Died { side, .. } if *side == me.side)
                        && mission(c, me, 1)
                    {
                        c.bump_player_stat(me.side, |s| s.undead_atk += 10 * me.g());
                    }
                }),
                listens: ev::DIED,
                on_merge: Some(merge_mission),
                ..E
            },
        ),
        (
            "PRE15_135872",
            Script {
                on_event: Some(|c, me, e| {
                    if matches!(e, Event::BonusKeywordGained { side, .. } if *side == me.side)
                        && mission(c, me, 1)
                    {
                        give_n(c, me.side, "BG26_175", me.g() as usize);
                    }
                }),
                listens: ev::BONUS_KEYWORD_GAINED,
                on_merge: Some(merge_mission),
                ..E
            },
        ),
        (
            "PRE15_135699",
            Script {
                on_event: Some(|c, me, e| {
                    if matches!(e, Event::ShieldLost { side, .. } if *side == me.side)
                        && mission(c, me, 1)
                    {
                        random_magnetic(c, me.side, 2 * me.g());
                    }
                }),
                listens: ev::SHIELD_LOST,
                on_merge: Some(merge_mission),
                ..E
            },
        ),
        (
            "PRE15_134527",
            Script {
                on_event: Some(|c, me, e| {
                    if !matches!(e, Event::Attacks { defender, .. } if *defender == me.eid)
                        || !mission(c, me, 1)
                    {
                        return;
                    }
                    let tier = c.tier(me.side);
                    for _ in 0..me.g() {
                        if let Some(card) = c.random_minion(|d| {
                            d.races.intersects(Races::DEMON) && d.tier <= tier && d.golden.is_some()
                        }) {
                            c.give_card(me.side, db().golden_of(card));
                        }
                    }
                }),
                listens: ev::ATTACKS,
                on_merge: Some(merge_mission),
                ..E
            },
        ),
        (
            "PRE15_135473",
            Script {
                on_event: Some(|c, me, e| {
                    if let Event::Damaged { source, amount, .. } = e
                        && *source == me.eid
                        && mission(c, me, *amount)
                    {
                        give_n(c, me.side, "BGS_Treasures_030", me.g() as usize);
                    }
                }),
                listens: ev::DAMAGED,
                on_merge: Some(merge_mission),
                ..E
            },
        ),
        (
            "PRE15_136112",
            Script {
                on_event: Some(|c, me, e| {
                    if let Event::Damaged { source, amount, .. } = e
                        && *source == me.eid
                        && mission(c, me, *amount)
                    {
                        for _ in 0..me.g() {
                            if let Some(card) = c.random_minion(|d| d.tier == 7) {
                                c.give_card(me.side, card);
                            }
                        }
                    }
                }),
                listens: ev::DAMAGED,
                on_merge: Some(merge_mission),
                ..E
            },
        ),
        (
            "PRE15_134585",
            Script {
                on_event: Some(|c, me, e| {
                    let advances = match e {
                        Event::GemPlayed { side, target } => *side == me.side && *target == me.eid,
                        Event::SpellCast {
                            side, card, target, ..
                        } => *side == me.side && *target == me.eid && !super::is_blood_gem(*card),
                        _ => false,
                    };
                    if advances && mission(c, me, 1) {
                        gem_bonus(c, me.side, 2 * me.g(), 2 * me.g());
                    }
                }),
                listens: ev::SPELL_CAST | ev::GEM_PLAYED,
                on_merge: Some(merge_mission),
                ..E
            },
        ),
        (
            "PRE15_134523",
            Script {
                on_event: Some(|c, me, e| {
                    if matches!(e, Event::Attacks { defender, .. } if *defender == me.eid) {
                        random_tavern_spell(c, me.side, me.g(), None);
                    }
                }),
                listens: ev::ATTACKS,
                ..E
            },
        ),
        (
            "PRE15_135916",
            Script {
                on_event: Some(|c, me, e| {
                    if matches!(e, Event::Attacks { defender, .. } if *defender == me.eid) {
                        for _ in 0..me.g() {
                            if let Some(t) =
                                c.random_friendly_other(me, |m| !m.has(Kw::DIVINE_SHIELD))
                            {
                                c.give_kw(t, Kw::DIVINE_SHIELD);
                            }
                        }
                    }
                }),
                listens: ev::ATTACKS,
                ..E
            },
        ),
        (
            "PRE15_135874",
            Script {
                on_event: Some(|c, me, e| {
                    if matches!(e, Event::BonusKeywordGained { side, .. } if *side == me.side) {
                        c.buff(me.eid, 3 * me.g(), 4 * me.g());
                    }
                }),
                listens: ev::BONUS_KEYWORD_GAINED,
                ..E
            },
        ),
        (
            "PRE15_135876",
            Script {
                on_event: Some(|c, me, e| {
                    if matches!(e, Event::BonusKeywordGained { side, .. } if *side == me.side) {
                        for eid in c.friendly(me.side) {
                            c.buff(eid, 6 * me.g(), 6 * me.g());
                        }
                    }
                }),
                listens: ev::BONUS_KEYWORD_GAINED,
                ..E
            },
        ),
        (
            "PRE15_135215",
            Script {
                end_of_turn: Some(|c, me| {
                    let n = distinct_bonus_keywords(c, me.side);
                    for _ in 0..n {
                        buff_type(c, me.side, Races::ELEMENTAL, 4 * me.g(), 3 * me.g());
                    }
                }),
                ..E
            },
        ),
        (
            "PRE15_134539",
            Script {
                deathrattle: Some(|c, me| {
                    let played = c
                        .player_ref(me.side)
                        .map_or(0, |p| p.stats.elementals_played);
                    buff_type(
                        c,
                        me.side,
                        Races::ELEMENTAL,
                        (3 + played) * me.g(),
                        (2 + played) * me.g(),
                    );
                }),
                ..E
            },
        ),
        (
            "PRE15_136053",
            Script {
                activate: Some((0, TargetSpec::AnyOther, |c, me, t| {
                    random_temporary_keyword(c, t, 2 * me.g())
                })),
                ..E
            },
        ),
        (
            "PRE15_134541",
            Script {
                end_of_turn: Some(|c, me| give_random_of(c, me.side, &INVOCATIONS, me.g())),
                ..E
            },
        ),
        (
            "PRE15_134543",
            Script {
                battlecry: Some(|c, me, _| give_random_of(c, me.side, &INVOCATIONS, me.g())),
                deathrattle: Some(|c, me| give_random_of(c, me.side, &INVOCATIONS, me.g())),
                ..E
            },
        ),
        (
            "PRE15_134535",
            Script {
                end_of_turn: Some(|c, me| give_random_of(c, me.side, &CHROMADRAKES, me.g())),
                ..E
            },
        ),
        (
            "PRE15_134529",
            Script {
                end_of_turn: Some(|c, me| {
                    if let Some(p) = c.player(me.side) {
                        p.stats.battlecry_buy_discount += me.g();
                    }
                }),
                ..E
            },
        ),
        (
            "PRE15_134573",
            Script {
                start_of_turn: Some(|c, me| {
                    discount_shop(c, me.side, Some(2 * me.g() as usize), 1)
                }),
                ..E
            },
        ),
        (
            "PRE15_135703",
            Script {
                activate: Some((1, TargetSpec::None, |c, me, _| {
                    discount_shop(c, me.side, None, me.g())
                })),
                ..E
            },
        ),
        (
            "PRE15_134577",
            Script {
                on_event: Some(|c, me, e| {
                    if matches!(e, Event::Bought { side, price, .. } if *side == me.side && *price <= 2)
                    {
                        buff_type(c, me.side, Races::PIRATE, 5 * me.g(), 5 * me.g());
                    }
                }),
                listens: ev::BOUGHT,
                ..E
            },
        ),
        (
            "PRE15_134555",
            Script {
                on_event: Some(|c, me, e| {
                    if matches!(e, Event::Played { side, eid, .. } if *side == me.side && *eid != me.eid)
                        && let Some(m) = c.minion_mut(me.eid)
                    {
                        m.counter += 1;
                        if m.counter >= 3 {
                            m.counter -= 3;
                            random_tavern_spell(c, me.side, me.g(), Some(3));
                        }
                    }
                }),
                listens: ev::PLAYED,
                ..E
            },
        ),
        (
            "PRE15_134557",
            Script {
                end_of_turn: Some(|c, me| {
                    let found = c.player_ref(me.side).and_then(|p| {
                        p.hand.iter().find_map(|h| match h.item {
                            Item::Spell { card, data }
                                if h.locked == 0 && is_tavern_spell_instance(card, data) =>
                            {
                                Some((card, data, h.spell_bonus))
                            }
                            _ => None,
                        })
                    });
                    if let Some((card, data, bonus)) = found {
                        for _ in 0..me.g() {
                            cast_prefer(c, me.side, card, data, me.eid, bonus);
                        }
                    }
                }),
                ..E
            },
        ),
        (
            "PRE15_135940",
            Script {
                battlecry_target: TargetSpec::HandMinion,
                battlecry: Some(|c, me, target| {
                    if target == 0 {
                        return;
                    }
                    let spells = c
                        .player_ref(me.side)
                        .map_or(0, |p| p.stats.tavern_spells_cast_turn);
                    let size = 6i32.saturating_mul(1 + spells).saturating_mul(me.g());
                    c.buff(target, size, size);
                }),
                ..E
            },
        ),
        (
            "PRE15_135242",
            Script {
                activate: Some((
                    0,
                    TargetSpec::FriendlyRaceOther(Races::UNDEAD),
                    |c, me, t| {
                        c.destroy(t);
                        c.gain_gold(me.side, 2 * me.g());
                    },
                )),
                ..E
            },
        ),
        (
            "PRE15_135238",
            Script {
                activate: Some((
                    1,
                    TargetSpec::FriendlyRaceOther(Races::UNDEAD),
                    |c, me, t| {
                        for _ in 0..me.g() {
                            c.cast_spell(me.side, cid(RITUAL), 0, t, 0);
                        }
                    },
                )),
                ..E
            },
        ),
        (
            "PRE15_135914",
            Script {
                on_event: Some(|c, me, e| {
                    if matches!(e, Event::Died { side, eid, .. } if *side == me.side
                        && c.dead_record(*side, *eid).is_some_and(|d| d.had_deathrattle))
                    {
                        c.bump_player_stat(me.side, |s| {
                            s.undead_atk = s.undead_atk.saturating_add(3 * me.g());
                        });
                    }
                }),
                listens: ev::DIED,
                ..E
            },
        ),
        (
            "PRE15_134547",
            Script {
                start_of_combat: Some(|c, me| {
                    let kw = c.minion(me.eid).map_or(Kw::NONE, |m| m.kw);
                    let normal = cid("BG_TTN_401");
                    let mut token = c.new_minion(
                        me.side,
                        if me.golden {
                            db().golden_of(normal)
                        } else {
                            normal
                        },
                    );
                    for k in Kw::BONUS {
                        if kw.has(k) {
                            token.give(k);
                        }
                    }
                    c.when_space(me.side, SpaceReq::Minion(token));
                }),
                ..E
            },
        ),
        (
            "PRE15_134619",
            Script {
                avenge: Some((3, 3, |c, me| buff_deity(c, me.side, 7 * me.g(), 7 * me.g()))),
                ..E
            },
        ),
        (
            "PRE15_135977",
            Script {
                avenge: Some((4, 4, |c, me| {
                    for _ in 0..me.g() {
                        let hit = c.minion(me.eid).map_or(0, |m| m.atk);
                        let best = c.boards[1 - me.side]
                            .iter()
                            .filter(|m| m.alive())
                            .max_by_key(|m| m.hp)
                            .map(|m| m.eid);
                        if let Some(t) = best {
                            c.damage(me.eid, t, hit);
                        }
                    }
                })),
                ..E
            },
        ),
        (
            "PRE15_134611",
            Script {
                on_event: Some(|c, me, e| {
                    if matches!(e, Event::Summoned { side, eid } if *side == me.side
                    && c.minion(*eid).is_some_and(|m| m.is(Races::ABERRATION)))
                    {
                        c.buff(me.eid, 2 * me.g(), me.g());
                        buff_deity(c, me.side, 2 * me.g(), me.g());
                    }
                }),
                listens: ev::SUMMONED,
                ..E
            },
        ),
        (
            "PRE15_134613",
            Script {
                deathrattle: Some(|c, me| {
                    let atk = c.cs[me.side]
                        .dead
                        .iter()
                        .rev()
                        .find(|d| d.eid == me.eid)
                        .map_or(0, |d| d.atk);
                    let card = if me.golden {
                        db().golden_of(cid(TENTACLE))
                    } else {
                        cid(TENTACLE)
                    };
                    for t in c.summon_card(me.side, me.pos, card, 2) {
                        c.buff(t, atk, 0);
                    }
                }),
                ..E
            },
        ),
        battlecry_get!("PRE15_136108", BLESSING, 1),
        battlecry_get!("PRE15_136123", BANANA, 2),
        battlecry_get!("PRE15_134593", RITUAL, 1),
        battlecry_deathrattle_get!("PRE15_135985", OOZE, 1),
        get_cards!("PRE15_136125", BANANA, 2, deathrattle),
        get_cards!("PRE15_134537", COMMAND, 1, on_sell),
        (
            "PRE15_135611",
            Script {
                deathrattle: Some(|c, me| give_n(c, me.side, ROAR, me.g() as usize)),
                rally: Some(|c, me, _| give_n(c, me.side, ROAR, me.g() as usize)),
                ..E
            },
        ),
        (
            "PRE15_136344",
            Script {
                rally: Some(|c, me, _| give_n(c, me.side, OOZE, me.g() as usize)),
                ..E
            },
        ),
        (
            "PRE15_136127",
            Script {
                rally: Some(|c, me, _| give_n(c, me.side, BLESSING, me.g() as usize)),
                ..E
            },
        ),
    ]
}

fn timewarp_scripts() -> Vec<(&'static str, Script)> {
    let mut powers: Vec<_> = [
        "PRE15_136060",
        "PRE15_136058",
        "PRE15_136061",
        "PRE15_136057",
        "PRE15_136062",
    ]
    .into_iter()
    .map(|id| (id, hero_powers::power_of()))
    .collect();
    powers.extend([
        ("PRE15_136016", Script {
            activate: Some((0, TargetSpec::FriendlyOther, |c, me, target| {
                let Some(card) = c.minion(target).map(|m| db().normal_of(m.card)) else {
                    return;
                };
                if let Some(m) = c.minion_mut(me.eid) {
                    m.grave_summons.push((card, me.g() as u8));
                }
                c.destroy(target);
                c.resolve_deaths();
            })),
            ..E
        }),
        ("PRE15_136063", Script {
            spell: Some(|c, me, _| { c.gain_gold(me.side, 2 + me.data); }),
            start_of_turn: Some(|c, me| {
                if let Some(p) = c.player(me.side)
                    && let Some(h) = p.hand.iter_mut().find(|h| h.hid == me.eid)
                    && let Item::Spell { data, .. } = &mut h.item
                {
                    *data += 1;
                }
            }),
            flags: flag::TURN_IN_HAND,
            ..E
        }),
        get_cards!("PRE15_136232", BLESSING, 1, deathrattle),
        ("PRE15_136230", Script {
            activate: Some((0, TargetSpec::None, |c, me, _| give_n(c, me.side, BANANA, 3 * me.g() as usize))),
            ..E
        }),
        ("PRE15_135960", Script {
            on_event: Some(|c, me, e| {
                if let Event::Played { side, eid, played } = e
                    && *side == me.side && played.races.intersects(Races::ELEMENTAL)
                {
                    for _ in 0..me.g() {
                        let card = INVOCATIONS[c.g.rng.below(INVOCATIONS.len())];
                        c.cast_spell(me.side, cid(card), 0, *eid, 0);
                    }
                }
            }), listens: ev::PLAYED, ..E
        }),
        ("PRE15_135898", Script {
            activate: Some((1, TargetSpec::None, |c, me, _| {
                for target in c.tavern_minions(me.side) {
                    if let Some(m) = c.find_any(target) {
                        let extra = me.g();
                        c.buff(target, m.atk.saturating_mul(extra), m.max_hp.saturating_mul(extra));
                    }
                }
            })), ..E
        }),
        ("PRE15_136141", Script {
            activate: Some((3, TargetSpec::FriendlyOther, |c, me, target| {
                if let Some(m) = c.minion(me.eid) {
                    c.buff(target, m.atk.saturating_mul(me.g()), m.max_hp.saturating_mul(me.g()));
                }
            })), ..E
        }),
        ("PRE15_136433", Script {
            activate: Some((1, TargetSpec::FriendlyRaceOther(Races::DEMON), |c, me, target| {
                c.buff(target, 0, 30 * me.g());
                c.give_kw(target, Kw::RESILIENT);
            })), ..E
        }),
        ("PRE15_135976", spell(|c, _, target| {
            for kw in Kw::BONUS { c.give_kw(target, kw); }
        }, TargetSpec::FriendlyOrTavern)),
        ("PRE15_135750", Script {
            on_event: Some(|c, me, e| {
                if matches!(e, Event::ShieldLost { side, eid } if *side == me.side && *eid != me.eid) {
                    c.give_kw(me.eid, Kw::DIVINE_SHIELD);
                }
            }), listens: ev::SHIELD_LOST, ..E
        }),
        ("PRE15_136296", Script {
            end_of_turn: Some(|c, me| {
                let n = c.friendly_where(me.side, |m| m.has(Kw::DIVINE_SHIELD)).len() as i32;
                for _ in 0..(1 + n) * me.g() { c.cast_spell(me.side, cid("BG33_817"), 0, 0, 0); }
            }), ..E
        }),
        ("PRE15_136067", Script {
            activate: Some((0, TargetSpec::None, |c, me, _| {
                for _ in 0..me.g() {
                    tw_spells::discover_timewarp(c, me, 5, 2, false);
                }
            })), ..E
        }),
        ("PRE15_136238", Script {
            avenge: Some((3, 3, |c, me| {
                for _ in 0..me.g() { c.cast_spell(me.side, cid(BLESSING), 0, 0, 0); }
            })), ..E
        }),
        ("PRE15_136405", Script {
            battlecry: Some(|c, me, _| give_n(c, me.side, DRAGONSTORM, me.g() as usize)),
            deathrattle: Some(|c, me| give_n(c, me.side, DRAGONSTORM, me.g() as usize)),
            rally: Some(|c, me, _| give_n(c, me.side, DRAGONSTORM, me.g() as usize)),
            ..E
        }),
        battlecry_deathrattle_get!("PRE15_135896", COMMAND, 1),
        ("BG34_Giant_362", Script {
            deathrattle: Some(|c, me| {
                for _ in 0..2 * me.g() { c.cast_spell(me.side, cid(BLESSING), 0, 0, 0); }
            }), ..E
        }),
        ("BG34_Giant_583", Script {
            activate: Some((0, TargetSpec::FriendlyOther, |c, me, target| {
                if c.consume_friendly(me.side, me.eid, target, me.g()).is_some() {
                    c.gain_gold(me.side, 3 * me.g());
                }
            })), ..E
        }),
        ("BG34_Giant_604", Script {
            activate: Some((1, TargetSpec::None, |c, me, _| {
                if let Some(p) = c.player(me.side) { p.max_gold_bonus += me.g(); }
            })), ..E
        }),
        ("PRE15_135007", Script {
            on_event: Some(|c, me, e| {
                if matches!(e, Event::Magnetized { side, host, card } if *side == me.side && *host == me.eid
                    && db().get(*card).races.intersects(Races::MECH))
                    && mission(c, me, 1)
                    && let Some(m) = c.minion(me.eid)
                {
                    let mult = me.g();
                    c.buff(me.eid, m.atk.saturating_mul(mult), m.max_hp.saturating_mul(mult));
                }
            }), listens: ev::MAGNETIZED, on_merge: Some(merge_mission), ..E
        }),
        ("PRE15_136228", Script {
            deathrattle: Some(|c, me| {
                let (left, right) = match c.locate(me.eid) {
                    Some((_, pos)) => (pos.checked_sub(1), pos + 1),
                    None => (me.pos.checked_sub(1), me.pos),
                };
                let neighbors: Vec<EntityId> = [left, Some(right)].into_iter()
                    .flatten().filter_map(|i| c.boards[me.side].get(i).map(|m| m.eid)).collect();
                for _ in 0..me.g() { for &eid in &neighbors { c.trigger_battlecry_ext(me.side, eid); } }
            }), ..E
        }),
        ("PRE15_136443", Script {
            activate: Some((0, TargetSpec::Tavern, |c, me, t| {
                if let Some(kw) = c.consume(me.side, me.eid, t, me.g()) {
                    for k in Kw::BONUS { if kw.has(k) { c.give_kw(me.eid, k); } }
                }
            })), ..E
        }),
        ("PRE15_136445", Script {
            activate: Some((0, TargetSpec::FriendlyOther, |c, me, t| {
                for _ in 0..me.g() {
                    for eid in [me.eid, t] { c.cast_spell(me.side, cid(ROAR), 0, eid, 0); }
                }
            })), ..E
        }),
        ("PRE15_136298", Script {
            start_of_combat: Some(|c, me| {
                for t in c.neighbors(me.eid) {
                    if let Some(m) = c.minion_mut(t) {
                        if m.has(Kw::DIVINE_SHIELD) {
                            m.shield_hits = m.shield_hits.saturating_add(2 * me.g() as u8);
                            m.shield_max = m.shield_max.max(m.shield_hits);
                        } else { c.give_kw(t, Kw::DIVINE_SHIELD); }
                    }
                }
            }), ..E
        }),
        ("PRE15_136135", Script {
            battlecry: Some(|c, me, _| smuggler(c, me)),
            activate: Some((0, TargetSpec::None, |c, me, _| smuggler(c, me))),
            ..E
        }),
        ("PRE15_136139", Script {
            deathrattle: Some(|c, me| summon_n(c, me, "UNG_999t2t1", 2, false)),
            ..E
        }),
        ("PRE15_136143", Script {
            on_event: Some(|c, me, e| {
                if let Event::CardPlayed { side, card, .. } = e && *side == me.side {
                    let min = db().get(*card).tier;
                    if min == 0 {
                        return;
                    }
                    for target in c.friendly_where(me.side, |m| m.tier >= min) {
                        c.buff(target, 2 * me.g(), 2 * me.g());
                    }
                }
            }), listens: ev::CARD_PLAYED, ..E
        }),
    ]);
    powers
}

fn smuggler(c: &mut Ctx, me: Me) {
    for t in c.friendly_where(me.side, |m| m.eid != me.eid) {
        gems_on(c, me.side, t, 2 * me.g());
    }
}

pub(super) fn discard_ooze(c: &mut Ctx, side: Side) {
    let card = cid(OOZE);
    let progress = c.card_data(side, card);
    c.set_card_data(side, card, progress + 1);
    for target in c.friendly(side) {
        c.buff_perm(side, target, 2 + progress, 1 + progress);
    }
    buff_deity(c, side, 2 + progress, 1 + progress);
}

pub(crate) fn stat_gain(c: &mut Ctx, eid: EntityId, atk: i32, hp: i32) {
    let Some((side, _)) = c.locate(eid) else {
        return;
    };
    let Some(minion) = c.minion(eid) else { return };
    let golden = if minion.golden { 2 } else { 1 };
    match db().get(db().normal_of(minion.card)).id.as_str() {
        "PRE15_136266" if !c.combat => buff_deity(
            c,
            side,
            atk.saturating_mul(golden),
            hp.saturating_mul(golden),
        ),
        "PRE15_135906" if atk > 0 => {
            c.counter_perm(side, eid, golden);
        }
        _ => {}
    }
}
