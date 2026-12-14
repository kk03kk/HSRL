use super::*;
use crate::content::neutral::spell_stats;
use crate::recruit::{discard_card, discardable};
use crate::state::ShopSlot;

fn discard_abyss(c: &mut Ctx, me: Me, target: EntityId, temporary: bool) {
    if discard_card(c, me.side, target).is_none() {
        return;
    }
    let eid = c
        .friendly_where(me.side, |m| m.is(Races::ABERRATION))
        .first()
        .copied();
    if let Some(eid) = eid {
        if temporary {
            c.give_kw_temp(eid, Kw::REBORN);
        } else {
            c.give_kw(eid, Kw::REBORN);
        }
    }
}

fn spell_on_this(me: Me, e: &Event) -> bool {
    matches!(e, Event::SpellCast { side, target, .. } if *side == me.side && *target == me.eid)
}

fn discard_options(c: &Ctx, side: Side) -> Vec<EntityId> {
    c.player_ref(side)
        .into_iter()
        .flat_map(|p| p.hand.iter())
        .filter(|h| discardable(h))
        .map(|h| h.hid)
        .collect()
}

fn menagerie_buff(c: &mut Ctx, me: Me, atk: i32, hp: i32, permanent: bool) {
    for (t, _) in one_minion_per_type(c, me.side, |_| true) {
        if permanent {
            c.buff_perm(me.side, t, atk, hp);
        } else {
            c.buff(t, atk, hp);
        }
    }
}

pub(super) fn scripts() -> Vec<(&'static str, Script)> {
    let mut content = ordinary();
    content.extend(timewarped());
    content.extend(returning());
    content.extend(historical());
    content.extend(special());
    content.extend(interactions());
    content
}

fn ordinary() -> Vec<(&'static str, Script)> {
    vec![
        (OOZE, E),           // on_discard handles the ability after the card leaves hand.
        ("PRE15_134525", E), // PlayerStats drives its stat aura in all zones.
        (
            "PRE15_135981",
            Script {
                activate: Some((0, TargetSpec::Hand, |c, me, t| {
                    discard_abyss(c, me, t, true)
                })),
                ..E
            },
        ),
        (
            "PRE15_134615",
            Script {
                activate: Some((0, TargetSpec::Hand, |c, me, t| {
                    let targets: Vec<_> = c
                        .player_ref(me.side)
                        .and_then(|p| {
                            let i = p.hand.iter().position(|h| h.hid == t)?;
                            Some(
                                p.hand[i.saturating_sub(1)..(i + 2).min(p.hand.len())]
                                    .iter()
                                    .map(|h| h.hid)
                                    .collect(),
                            )
                        })
                        .unwrap_or_default();
                    let n = targets
                        .into_iter()
                        .filter(|&hid| discard_card(c, me.side, hid).is_some())
                        .count() as i32;
                    c.gain_gold(me.side, n * me.g());
                })),
                ..E
            },
        ),
        (
            "PRE15_134609",
            Script {
                on_event: Some(|c, me, e| {
                    if let Event::Summoned { side, eid } = e
                        && *side == me.side
                        && c.minion(*eid).is_some_and(|m| m.is(Races::ABERRATION))
                    {
                        let discards = c.player_ref(me.side).map_or(0, |p| p.stats.cards_discarded);
                        c.buff(*eid, (3 + discards) * me.g(), 0);
                    }
                }),
                listens: ev::SUMMONED,
                ..E
            },
        ),
        (
            "PRE15_136214",
            Script {
                deathrattle: Some(|c, me| {
                    let count = c
                        .player_ref(me.side)
                        .map_or(0, |p| p.stats.tavern_spells_cast);
                    let mut token = c.new_minion(me.side, cid("S15_MONKEY"));
                    let size = (2 + count) * me.g();
                    token.set_stats(size, size);
                    c.summon(me.side, me.pos, token);
                }),
                ..E
            },
        ),
        (
            "PRE15_136110",
            Script {
                avenge: Some((3, 3, |c, me| spell_stats(c, me.side, 2 * me.g(), me.g()))),
                ..E
            },
        ),
        (
            "PRE15_136129",
            Script {
                on_event: Some(|c, me, e| {
                    if spell_on_this(me, e) {
                        grow_beasts(c, me.side, 3 * me.g(), 3 * me.g());
                    }
                }),
                listens: ev::SPELL_CAST,
                ..E
            },
        ),
        (
            "PRE15_134533",
            Script {
                activate: Some((2, TargetSpec::None, |c, me, _| {
                    for _ in 0..me.g() {
                        c.cast_spell(me.side, cid(DRAGONSTORM), 0, 0, 0);
                    }
                })),
                on_event: Some(|c, me, e| {
                    if matches!(e, Event::Played { side, played, .. } if *side == me.side && played.races.intersects(Races::DRAGON))
                        && let Some(m) = c.minion_mut(me.eid)
                    {
                        m.activations = 0;
                    }
                }),
                listens: ev::PLAYED,
                ..E
            },
        ),
        (
            "PRE15_134549",
            Script {
                on_event: Some(|c, me, e| match e {
                    Event::Magnetized { side, .. } if *side == me.side => {
                        c.add_event_effect_counter(me.side, me.eid, me.g());
                    }
                    Event::ShieldLost { side, .. } if *side == me.side => {
                        let n = me.g().saturating_add(c.event_effect_counter(me.eid));
                        for t in c.friendly(me.side) {
                            c.buff(t, n, n);
                        }
                    }
                    _ => {}
                }),
                listens: ev::MAGNETIZED | ev::SHIELD_LOST,
                flags: flag::IMPROVES,
                ..E
            },
        ),
        (
            "PRE15_135023",
            Script {
                on_event: Some(|c, me, e| {
                    if matches!(e, Event::ShieldLost { side,.. } if *side == me.side) {
                        spell_stats(c, me.side, 2 * me.g(), 0);
                    }
                }),
                listens: ev::SHIELD_LOST,
                ..E
            },
        ),
        (
            "PRE15_135013",
            Script {
                on_event: Some(|c, me, e| {
                    if spell_on_this(me, e) {
                        for _ in 0..me.g() {
                            c.cast_spell(me.side, cid("BG33_817"), 0, 0, 0);
                        }
                    }
                }),
                listens: ev::SPELL_CAST,
                ..E
            },
        ),
        (
            "PRE15_134587",
            Script {
                on_event: Some(|c, me, e| {
                    gold_counter(c, me, e, 5, |c, me| {
                        random_temporary_keyword(c, me.eid, me.g())
                    })
                }),
                listens: ev::GOLD_SPENT,
                ..E
            },
        ),
        (
            "PRE15_134581",
            Script {
                activate: Some((1, TargetSpec::FriendlyOther, |c, me, t| {
                    let n = 2 + distinct_bonus_keywords(c, me.side);
                    gems_on(c, me.side, t, n * me.g());
                })),
                ..E
            },
        ),
        (
            "PRE15_134579",
            Script {
                on_event: Some(|c, me, e| {
                    if matches!(e, Event::BonusKeywordGained { side, .. } if *side == me.side) {
                        for t in c.friendly_where(me.side, |m| m.eid != me.eid) {
                            gems_on(c, me.side, t, 2 * me.g());
                        }
                    }
                }),
                listens: ev::BONUS_KEYWORD_GAINED,
                ..E
            },
        ),
        (
            "PRE15_135705",
            Script {
                on_sell: Some(|c, me| {
                    c.refresh_shop(me.side);
                    let Some(p) = c.owner[me.side] else { return };
                    for _ in 0..2 * me.g() {
                        if !c.shop_make_room(me.side) {
                            break;
                        }
                        let id = BOUNTIES[c.g.rng.below(BOUNTIES.len())];
                        let sid = c.g.alloc_eid();
                        let mut slot = ShopSlot::new(sid, Item::spell(cid(id)));
                        slot.price = Some(1);
                        c.g.players[p].shop.push(slot);
                    }
                }),
                ..E
            },
        ),
        (
            "PRE15_136591",
            Script {
                start_of_turn: Some(|c, me| {
                    if let Some(m) = c.minion_mut(me.eid) {
                        m.counter = 0;
                    }
                }),
                on_event: Some(|c, me, e| {
                    if spell_on_this(me, e) && c.minion(me.eid).is_some_and(|m| m.counter < 3) {
                        c.counter_perm(me.side, me.eid, 1);
                        summon_n(c, me, SKELETON, me.g() as usize, false);
                    }
                }),
                listens: ev::SPELL_CAST,
                ..E
            },
        ),
        (
            "PRE15_134589",
            Script {
                on_event: Some(|c, me, e| {
                    if matches!(e, Event::ExcessSummon { side, .. } if *side == me.side) {
                        let target = c.boards[me.side]
                            .iter()
                            .filter(|m| m.alive())
                            .max_by_key(|m| m.hp)
                            .map(|m| m.eid);
                        if let Some(t) = target {
                            c.buff(t, 12 * me.g(), 12 * me.g());
                        }
                    }
                }),
                listens: ev::EXCESS_SUMMON,
                ..E
            },
        ),
        (
            "PRE15_136346",
            Script {
                end_of_turn: Some(|c, me| {
                    let n = me
                        .g()
                        .saturating_add(c.minion(me.eid).map_or(0, |m| m.counter));
                    menagerie_buff(c, me, n.saturating_mul(4), n.saturating_mul(3), false);
                    c.counter_perm(me.side, me.eid, me.g());
                }),
                shown: Some(|_, sh| {
                    let n = sh.g().saturating_add(sh.counter());
                    vec![n.saturating_mul(4), n.saturating_mul(3)]
                }),
                flags: flag::IMPROVES,
                ..E
            },
        ),
        (
            "PRE15_136106",
            Script {
                activate: Some((2, TargetSpec::None, |c, me, _| {
                    let tier = c.tier(me.side);
                    offer_targeted_transform(c, me.side, me.card, me.eid, 3, |d| {
                        d.tier <= tier && d.mech.has(Mech::DEATHRATTLE)
                    });
                })),
                discover_pick: Some(|c, side, source, item| {
                    let host = take_transform_target(c, side, source)?;
                    if let Some(m) = c.minion_mut(host) {
                        let dr = item.card();
                        m.gained_dr.push(dr);
                        m.temporary_deathrattles.push(dr);
                    }
                    None
                }),
                ..E
            },
        ),
    ]
}

fn timewarped() -> Vec<(&'static str, Script)> {
    vec![
        ("PRE15_136270", E), // PlayerStats drives the discard-count aura.
        (
            "PRE15_136264",
            Script {
                activate: Some((0, TargetSpec::Hand, |c, me, t| {
                    discard_abyss(c, me, t, false)
                })),
                ..E
            },
        ),
        (
            "PRE15_136272",
            Script {
                start_of_turn: Some(reset_counter),
                on_event: Some(|c, me, e| {
                    if spell_on_this(me, e) && c.minion(me.eid).is_some_and(|m| m.counter < 2) {
                        c.counter_perm(me.side, me.eid, 1);
                        give_n(c, me.side, OOZE, me.g() as usize);
                    }
                }),
                listens: ev::SPELL_CAST,
                ..E
            },
        ),
        (
            "PRE15_136268",
            Script {
                activate: Some((1, TargetSpec::None, |c, me, _| {
                    let tier = c.tier(me.side);
                    let cards: Vec<_> = (0..3 * me.g())
                        .filter_map(|_| c.random_spell(|d| d.tier <= tier))
                        .collect();
                    crate::recruit::give_linked_group(c, me.side, &cards, 1);
                })),
                ..E
            },
        ),
        (
            "PRE15_136388",
            Script {
                battlecry: Some(|c, me, _| c.add_fodder(me.side, me.g() as u8, 3)),
                rally: Some(|c, me, _| c.add_fodder(me.side, me.g() as u8, 3)),
                ..E
            },
        ),
        (
            "PRE15_136447",
            Script {
                end_of_turn: Some(|c, me| {
                    for _ in 0..me.g() {
                        let card = cid(CHROMADRAKES[c.g.rng.below(CHROMADRAKES.len())]);
                        if c.give_card(me.side, card).is_none() {
                            continue;
                        }
                        if let Some(fx) = script(card).and_then(|s| s.battlecry) {
                            let prev = c.src.replace(card);
                            let recipient = Me {
                                card,
                                eid: 0,
                                golden: false,
                                ..me
                            };
                            for _ in 0..c.battlecry_mult(me.side) {
                                fx(c, recipient, 0);
                            }
                            c.src = prev;
                        }
                    }
                }),
                ..E
            },
        ),
        (
            "PRE15_135962",
            Script {
                activate: Some((0, TargetSpec::FriendlyOther, |c, me, t| {
                    if let Some((_, pos)) = c.locate(t)
                        && let Some(m) = c.minion(t)
                    {
                        let (a, h, kw) = (m.atk, m.max_hp, m.kw);
                        c.sell_minion(me.side, pos);
                        c.buff(me.eid, a * me.g(), h * me.g());
                        for k in Kw::BONUS {
                            if kw.has(k) {
                                c.give_kw(me.eid, k);
                            }
                        }
                    }
                })),
                ..E
            },
        ),
        (
            "PRE15_135912",
            Script {
                rally: Some(|c, me, _| spell_stats(c, me.side, me.g(), me.g())),
                ..E
            },
        ),
        (
            "PRE15_136278",
            Script {
                battlecry: Some(|c, me, _| lockbox_or_hasten(c, me.side, me.g())),
                deathrattle: Some(|c, me| lockbox_or_hasten(c, me.side, me.g())),
                rally: Some(|c, me, _| lockbox_or_hasten(c, me.side, me.g())),
                ..E
            },
        ),
        (
            "PRE15_135989",
            Script {
                on_event: Some(|c, me, e| {
                    if matches!(e,Event::CardAdded { side,.. } if *side==me.side)
                        && mission(c, me, 1)
                    {
                        spell_stats(c, me.side, 5 * me.g(), 5 * me.g());
                    }
                }),
                listens: ev::CARD_ADDED,
                on_merge: Some(merge_mission),
                ..E
            },
        ),
        (
            "PRE15_135964",
            Script {
                on_event: Some(|c, me, e| {
                    if matches!(e,Event::Played { side, played,.. } if *side==me.side && played.races.intersects(Races::QUILBOAR))
                    {
                        give_n(c, me.side, BLOOD_GEM, me.g() as usize);
                        gems_on(c, me.side, me.eid, me.g());
                    }
                }),
                listens: ev::PLAYED,
                ..E
            },
        ),
        (
            "PRE15_136151",
            Script {
                activate: Some((1, TargetSpec::FriendlyOther, |c, me, t| {
                    if let Some(m) = c.minion(t) {
                        let races = target_type(c, m.races);
                        let tier = c.tier(me.side);
                        for _ in 0..me.g() {
                            c.discover_minion(me.side, me.card, 3, |d| {
                                d.tier <= tier && d.races.intersects(races)
                            });
                        }
                    }
                })),
                ..E
            },
        ),
        (
            "PRE15_135908",
            Script {
                activate: Some((3, TargetSpec::None, |c, me, _| {
                    let mut candidates: Vec<_> = c.boards[me.side]
                        .iter()
                        .filter(|m| m.alive())
                        .map(|m| (m.atk, m.eid, m.max_hp))
                        .collect();
                    candidates.sort_unstable();
                    // The buff adds to the current stats. Golden triples the total.
                    let weight = if me.golden { 2 } else { 1 };
                    for (a, t, h) in candidates.into_iter().take(2) {
                        c.buff(t, a.saturating_mul(weight), h.saturating_mul(weight));
                    }
                })),
                ..E
            },
        ),
        (
            "PRE15_136064",
            Script {
                activate: Some((2, TargetSpec::None, |c, me, _| {
                    for _ in 0..me.g() {
                        tw_spells::discover_timewarp(c, me, 3, 2, true);
                    }
                })),
                ..E
            },
        ),
        (
            "PRE15_135970",
            Script {
                on_event: Some(|c, me, e| {
                    if let Event::SpellCast {
                        side,
                        card,
                        target,
                        tavern,
                        data,
                        opt,
                    } = e
                        && *side == me.side
                        && *tavern
                        && c.locate(*target).is_some_and(|(s, _)| s == me.side)
                        && let Some(left) = c
                            .locate(me.eid)
                            .and_then(|(s, i)| i.checked_sub(1).map(|i| c.boards[s][i].eid))
                        && script(*card).is_some_and(|s| {
                            c.legal_targets(me.side, s.spell_target, 0).contains(&left)
                        })
                    {
                        for _ in 0..me.g() {
                            c.cast_spell(me.side, *card, *data, left, *opt);
                        }
                    }
                }),
                listens: ev::SPELL_CAST,
                ..E
            },
        ),
        (
            "PRE15_136284",
            Script {
                deathrattle: Some(|c, me| {
                    let n = c.player_ref(me.side).map_or(0, |p| p.stats.cards_discarded);
                    let s = (3 + n) * me.g();
                    buff_deity(c, me.side, s, s);
                }),
                ..E
            },
        ),
        (
            "PRE15_136308",
            Script {
                start_of_combat: Some(|c, me| {
                    if let Some((atk, hp)) = c
                        .player_ref(me.side)
                        .and_then(|p| p.deity.as_ref())
                        .map(|d| (d.atk, d.hp))
                    {
                        c.buff(me.eid, atk * me.g(), hp * me.g());
                    }
                }),
                ..E
            },
        ),
        (
            "PRE15_136280",
            Script {
                activate: Some((0, TargetSpec::None, |c, me, _| {
                    let n = discard_options(c, me.side)
                        .into_iter()
                        .rev()
                        .filter(|&hid| discard_card(c, me.side, hid).is_some())
                        .count() as i32;
                    for t in c.friendly(me.side) {
                        c.buff(t, n * 3 * me.g(), n * 3 * me.g());
                    }
                })),
                ..E
            },
        ),
        (
            "PRE15_135987",
            Script {
                deathrattle: Some(|c, me| {
                    let n = 2;
                    let cards: Vec<_> = c
                        .player_ref(me.side)
                        .into_iter()
                        .flat_map(|p| p.hand.iter().rev())
                        .take(n)
                        .map(|h| (h.hid, discardable(h)))
                        .collect();
                    if cards.len() == n && cards.iter().all(|(_, ok)| *ok) {
                        for (card, _) in cards {
                            discard_card(c, me.side, card);
                        }
                        summon_n(c, me, "PRE15_135987", me.g() as usize, me.golden);
                    }
                }),
                ..E
            },
        ),
        (
            "PRE15_136290",
            Script {
                deathrattle: Some(|c, me| {
                    if let Some((atk, _hp)) = c.cs[me.side]
                        .dead
                        .iter()
                        .rev()
                        .find(|d| d.eid == me.eid)
                        .map(|d| (d.peak_atk, d.peak_hp))
                    {
                        buff_deity(c, me.side, atk * me.g(), 0);
                    }
                }),
                ..E
            },
        ),
        battlecry_deathrattle_get!("PRE15_136310", "BG36_303", 1),
        (
            "PRE15_136024",
            Script {
                on_event: Some(|c, me, e| {
                    if matches!(e,Event::Died { side,eid,.. } if *side==me.side && *eid!=me.eid
                    && c.cs[me.side].dead.last().is_some_and(|d|d.eid==*eid && d.had_deathrattle))
                    {
                        spell_stats(c, me.side, 2 * me.g(), 0);
                    }
                }),
                listens: ev::DIED,
                ..E
            },
        ),
        (
            "PRE15_136435",
            Script {
                on_event: Some(|c, me, e| {
                    if matches!(e,Event::SpellCast { side,tavern:true,.. } if *side==me.side) {
                        c.add_fodder(me.side, 2 * me.g() as u8, 1);
                    }
                }),
                listens: ev::SPELL_CAST,
                ..E
            },
        ),
        (
            "PRE15_135972",
            Script {
                activate: Some((3, TargetSpec::None, |c, me, _| {
                    for _ in 0..me.g() {
                        darkmoon::discover_prize(c, me.side, me.card, 3);
                    }
                })),
                ..E
            },
        ),
        (
            "PRE15_136407",
            Script {
                activate: Some((3, TargetSpec::None, |c, me, _| {
                    let mult = c.end_of_turn_mult(me.side) * me.g() as u32;
                    c.run_board_hook(me.side, |s| s.end_of_turn, mult, "End of Turn");
                })),
                ..E
            },
        ),
        ("PRE15_136409", E), // Dynamic shop discount is in slot_price.
        (
            "PRE15_136294",
            Script {
                activate: Some((2, TargetSpec::None, |c, me, _| {
                    let tier = c.tier(me.side);
                    for _ in 0..3 * me.g() {
                        c.discover_minion(me.side, me.card, 3, |d| {
                            d.tier <= tier
                                && d.races.intersects(Races::MECH)
                                && d.kw.has(Kw::MAGNETIC)
                        });
                    }
                })),
                ..E
            },
        ),
        (
            "PRE15_135902",
            Script {
                battlecry: Some(|c, me, target| {
                    let spec = TargetSpec::AnyGildableRaceOther(Races::MURLOC);
                    let mut targets = c.legal_targets(me.side, spec, me.eid);
                    let mut remaining = me.g() as usize;
                    if let Some(i) = targets.iter().position(|eid| *eid == target) {
                        targets.swap_remove(i);
                        if let Some(m) = c.find_any_mut(target) {
                            make_golden(m);
                            remaining -= 1;
                        }
                    }
                    if remaining != 0 {
                        c.g.rng.shuffle(&mut targets);
                    }
                    for eid in targets.into_iter().take(remaining) {
                        if let Some(m) = c.find_any_mut(eid) {
                            make_golden(m);
                        }
                    }
                }),
                battlecry_target: TargetSpec::AnyGildableRaceOther(Races::MURLOC),
                ..E
            },
        ),
        (
            "PRE15_136302",
            Script {
                activate: Some((2, TargetSpec::None, |c, me, _| {
                    for _ in 0..me.g() {
                        tw_spells::discover_made(
                            c,
                            me,
                            |d| d.tier == 4 && d.golden.is_some(),
                            |c, id| c.new_minion(me.side, db().golden_of(id)),
                        );
                    }
                })),
                ..E
            },
        ),
        (
            "PRE15_136133",
            Script {
                start_of_turn: Some(reset_counter),
                on_event: Some(|c, me, e| {
                    if let Event::SpellCast {
                        side, card, target, ..
                    } = e
                        && *side == me.side
                        && c.cast_from_hand
                        && !c.cast_hand_repeat
                        && c.cast_on_friendly
                        && is_blood_gem(*card)
                        && c.minion(me.eid).is_some_and(|m| m.counter < 3 * me.g())
                    {
                        c.counter_perm(me.side, me.eid, 1);
                        c.give_kw_temp(*target, Kw::RESILIENT);
                    }
                }),
                listens: ev::SPELL_CAST,
                ..E
            },
        ),
        (
            "PRE15_135904",
            Script {
                on_event: Some(|c, me, e| {
                    gold_counter(c, me, e, 5, |c, me| {
                        for t in c.friendly_where(me.side, |m| m.is(Races::QUILBOAR)) {
                            gems_on(c, me.side, t, me.g());
                        }
                    })
                }),
                listens: ev::GOLD_SPENT,
                ..E
            },
        ),
        (
            "PRE15_136137",
            Script {
                on_event: Some(|c, me, e| {
                    if matches!(e,Event::Played { side,played,.. } if *side==me.side && played.races.is_none())
                    {
                        c.counter_perm(me.side, me.eid, me.g());
                    }
                }),
                listens: ev::PLAYED,
                deathrattle: Some(|c, me| {
                    let progress = c.minion(me.eid).map_or_else(
                        || c.dead_record(me.side, me.eid).map_or(0, |d| d.counter),
                        |m| m.counter,
                    );
                    let n = me.g().saturating_add(progress).saturating_mul(2);
                    menagerie_buff(c, me, n, n, true);
                }),
                shown: Some(|_, sh| {
                    let n = sh.g().saturating_add(sh.counter()).saturating_mul(2);
                    vec![n, n]
                }),
                flags: flag::IMPROVES,
                ..E
            },
        ),
        (
            "PRE15_136018",
            Script {
                activate: Some((0, TargetSpec::None, |c, me, _| {
                    let cards: Vec<_> = c.boards[me.side]
                        .iter()
                        .filter(|m| m.eid != me.eid && !db().get(m.card).pools.timewarp)
                        .map(|m| m.card)
                        .collect();
                    for _ in 0..me.g() {
                        if let Some(&id) = c.g.rng.pick(&cards) {
                            c.give_card(me.side, id);
                        }
                    }
                })),
                ..E
            },
        ),
        (
            "PRE15_135959",
            spell(
                |c, me, _| {
                    let race = c.most_common_race(me.side);
                    let tier = c.tier(me.side);
                    gifted(c, me, |d| {
                        d.tier <= tier && race.is_none_or(|r| d.races.intersects(r))
                    });
                },
                TargetSpec::None,
            ),
        ),
        (
            "PRE15_135910",
            Script {
                activate: Some((3, TargetSpec::None, |c, me, _| {
                    let race = c.most_common_race(me.side);
                    for _ in 0..me.g() {
                        gifted(c, me, |d| {
                            d.tier >= 4 && d.tier <= 6 && race.is_none_or(|r| d.races.intersects(r))
                        });
                    }
                })),
                ..E
            },
        ),
        (
            "PRE15_135974",
            spell(
                |c, me, _| {
                    for _ in 0..2 {
                        gifted(c, me, |d| d.tier == 6);
                    }
                },
                TargetSpec::None,
            ),
        ),
    ]
}

fn gifted(c: &mut Ctx, me: Me, accept: impl Fn(&crate::cards::CardDef) -> bool) {
    let candidates: Vec<CardId> =
        c.g.universe
            .iter()
            .copied()
            .filter(|id| c.g.pool.get(*id) > 0 && accept(db().get(*id)))
            .collect();
    let gifts: Vec<CardId> = c.g.gift_universe.clone();
    let choices = gifted_options(c, me.side, &candidates, 3, &gifts, Races::NONE, false);
    c.offer_discover(me.side, me.card, choices);
}

fn reset_counter(c: &mut Ctx, me: Me) {
    if let Some(m) = c.minion_mut(me.eid) {
        m.counter = 0;
    }
}

fn returning() -> Vec<(&'static str, Script)> {
    vec![
        (
            "BG32_237",
            Script {
                choose_one: true,
                battlecry: Some(|c, me, _| {
                    spell_stats(
                        c,
                        me.side,
                        if me.opt_a() { 2 * me.g() } else { 0 },
                        if me.opt_b() { 2 * me.g() } else { 0 },
                    )
                }),
                ..E
            },
        ),
        (
            "BG24_003",
            Script {
                end_of_turn: Some(|c, me| {
                    let n = me
                        .g()
                        .saturating_add(c.minion(me.eid).map_or(0, |m| m.counter));
                    buff_type(c, me.side, Races::DRAGON, n.saturating_mul(2), n);
                    c.counter_perm(me.side, me.eid, me.g());
                }),
                shown: Some(|_, sh| {
                    let n = sh.g().saturating_add(sh.counter());
                    vec![n.saturating_mul(2), n]
                }),
                flags: flag::IMPROVES,
                ..E
            },
        ),
        (
            "BG25_032",
            Script {
                on_event: Some(|c, me, e| {
                    if matches!(e,Event::CardAdded{side,..} if *side==me.side)
                        && let Some(t) = c.random_friendly_other(me, |m| m.is(Races::PIRATE))
                    {
                        c.buff(t, 2 * me.g(), 2 * me.g());
                    }
                }),
                listens: ev::CARD_ADDED,
                ..E
            },
        ),
        (
            "BG33_826",
            Script {
                on_event: Some(|c, me, e| {
                    if matches!(e,Event::SpellCast{side,tavern:true,..} if *side==me.side) {
                        buff_type(c, me.side, Races::PIRATE, 3 * me.g(), 2 * me.g());
                    }
                }),
                listens: ev::SPELL_CAST,
                ..E
            },
        ),
        (
            "BG33_893",
            Script {
                on_event: Some(|c, me, e| {
                    if matches!(e,Event::CardPlayed{side,card,..} if *side==me.side && db().get(*card).tier<=3)
                    {
                        buff_type(c, me.side, Races::MURLOC, 4 * me.g(), 4 * me.g());
                    }
                }),
                listens: ev::CARD_PLAYED,
                ..E
            },
        ),
        (
            "BG30_129",
            Script {
                on_event: Some(|c, me, e| {
                    if matches!(e,Event::ExcessSummon{side,..} if *side==me.side) {
                        for t in c.friendly(me.side) {
                            c.buff_perm(me.side, t, 3 * me.g(), 2 * me.g());
                        }
                    }
                }),
                listens: ev::EXCESS_SUMMON,
                ..E
            },
        ),
        (
            "BG34_Giant_205",
            Script {
                end_of_turn: Some(|c, me| {
                    let n = c
                        .player_ref(me.side)
                        .map_or(0, |p| p.stats.tavern_spells_cast_turn);
                    let m_val = (3 + n) * me.g();
                    menagerie_buff(c, me, m_val, m_val, false);
                }),
                ..E
            },
        ),
        (
            "BG34_Giant_680",
            Script {
                innate: Kw::CLEAVE,
                rally: Some(|c, me, _| {
                    if !c
                        .friendly_where(me.side, |m| m.eid != me.eid && m.golden)
                        .is_empty()
                    {
                        c.give_kw(me.eid, Kw::DIVINE_SHIELD);
                    }
                }),
                ..E
            },
        ),
        (
            "BG34_PreMadeChamp_076",
            Script {
                activate: Some((0, TargetSpec::None, |c, me, _| {
                    for _ in 0..5 * me.g() {
                        c.add_to_hand(
                            me.side,
                            Item::Spell {
                                card: cid(BLOOD_GEM),
                                data: 4,
                            },
                        );
                    }
                })),
                ..E
            },
        ),
        (
            "BG34_PreMadeChamp_078",
            Script {
                activate: Some((0, TargetSpec::Hand, |c, me, t| {
                    if discard_card(c, me.side, t).is_some() {
                        for eid in c.friendly(me.side) {
                            gems_on(c, me.side, eid, 3 * me.g());
                        }
                    }
                })),
                ..E
            },
        ),
    ]
}

pub(super) fn historical() -> Vec<(&'static str, Script)> {
    vec![
        (
            "BG23_016",
            Script {
                battlecry: Some(|c, me, _| {
                    let held = c.boards[me.side]
                        .iter()
                        .filter(|m| m.eid != me.eid)
                        .fold(Races::NONE, |a, m| a.union(m.races));
                    let tier = c.tier(me.side);
                    for _ in 0..me.g() {
                        c.discover_minion(me.side, me.card, 3, |d| {
                            d.tier <= tier
                                && !d.races.is_none()
                                && Races(d.races.0 & !held.0) != Races::NONE
                        });
                    }
                }),
                ..E
            },
        ),
        (
            "BG26_148",
            Script {
                deathrattle: Some(|c, me| random_magnetic(c, me.side, me.g())),
                ..E
            },
        ),
        (
            "BG26_159",
            Script {
                battlecry: Some(|c, me, _| gem_bonus(c, me.side, 0, me.g())),
                ..E
            },
        ),
        (
            "BG26_160",
            Script {
                deathrattle: Some(|c, me| gem_bonus(c, me.side, me.g(), 0)),
                ..E
            },
        ),
        (
            "BG26_800",
            Script {
                deathrattle: Some(|c, me| summon_n(c, me, "BG26_800t", 2 * me.g() as usize, false)),
                ..E
            },
        ),
        (
            "BG26_867",
            Script {
                deathrattle: Some(|c, me| {
                    for t in c.friendly_where(me.side, |m| m.is(Races::QUILBOAR)) {
                        gems_on(c, me.side, t, 3 * me.g());
                    }
                }),
                ..E
            },
        ),
        (
            "BG28_595",
            Script {
                end_of_turn: Some(|c, me| random_tavern_spell(c, me.side, 2 * me.g(), None)),
                ..E
            },
        ),
        (
            "BG30_103",
            Script {
                on_event: Some(|c, me, e| {
                    if matches!(e,Event::CombatSurvived{side,eid} if *side==me.side && *eid==me.eid)
                        && mission(c, me, 1)
                    {
                        for _ in 0..me.g() {
                            give_triple_reward(c, me.side);
                        }
                    }
                }),
                listens: ev::COMBAT_SURVIVED,
                on_merge: Some(merge_mission),
                ..E
            },
        ),
        (
            "BG30_124",
            Script {
                on_event: Some(|c, me, e| {
                    let stats = match e {
                        Event::Summoned { side, eid }
                            if *side == me.side
                                && *eid != me.eid
                                && c.minion(*eid).is_some_and(|m| m.is(Races::UNDEAD)) =>
                        {
                            3
                        }
                        Event::ExcessSummon { side, races }
                            if *side == me.side && races.intersects(Races::UNDEAD) =>
                        {
                            9
                        }
                        _ => 0,
                    };
                    if stats > 0 {
                        c.buff_perm(me.side, me.eid, stats * me.g(), stats * me.g());
                    }
                }),
                listens: ev::SUMMONED | ev::EXCESS_SUMMON,
                ..E
            },
        ),
        (
            "BG31_300",
            Script {
                battlecry: Some(|c, me, t| {
                    for _ in 0..me.g() {
                        c.cast_spell(me.side, cid(ROAR), 0, t, 0);
                    }
                }),
                battlecry_target: TargetSpec::Friendly,
                ..E
            },
        ),
        (
            "BG31_301",
            Script {
                activate: Some((1, TargetSpec::FriendlyOther, |c, me, t| {
                    c.run_minion_hook(me.side, t, |s| s.end_of_turn, me.g() as u32, "End of Turn");
                })),
                ..E
            },
        ),
        (
            "BG32_172",
            Script {
                deathrattle: Some(|c, me| summon_n(c, me, "BG_TTN_401", 1, me.golden)),
                ..E
            },
        ),
        (
            "BG32_332",
            Script {
                end_of_turn: Some(|c, me| {
                    c.buff(me.eid, 2 * me.g(), 2 * me.g());
                    for _ in 0..me.g() {
                        give_random_bonus_keyword(c, me.eid);
                    }
                }),
                ..E
            },
        ),
        (
            "BG32_822",
            Script {
                on_event: Some(|c, me, e| {
                    if matches!(e,Event::SpellCast{side,tavern:true,..} if *side==me.side) {
                        c.counter_perm(me.side, me.eid, me.g());
                    }
                }),
                listens: ev::SPELL_CAST,
                start_of_combat: Some(|c, me| {
                    let n = me
                        .g()
                        .saturating_add(c.minion(me.eid).map_or(0, |m| m.counter));
                    let amount = n.saturating_mul(2);
                    buff_type(c, me.side, Races::DRAGON, amount, amount);
                }),
                shown: Some(|_, sh| {
                    let amount = sh.g().saturating_add(sh.counter()).saturating_mul(2);
                    vec![amount, amount]
                }),
                flags: flag::IMPROVES,
                ..E
            },
        ),
        get_cards!("BG32_891", "BG28_886", 1, deathrattle),
        (
            "BG32_892",
            Script {
                on_event: Some(|c, me, e| {
                    if matches!(e,Event::SpellCast{side,tavern:true,..} if *side==me.side) {
                        for _ in 0..me.g() {
                            c.hero_damage(me.side, 1);
                            buff_type(c, me.side, Races::DEMON, 1, 1);
                        }
                    }
                }),
                listens: ev::SPELL_CAST,
                ..E
            },
        ),
        get_cards!("BG33_809", "BG33_817", 1, deathrattle),
        (
            "BG33_884",
            Script {
                on_event: Some(|c, me, e| {
                    if matches!(e,Event::Attacks{side,attacker,..} if *side==me.side
                    && c.minion(*attacker).is_some_and(|m|crate::script::minion_has(m, Hook::Rally)))
                    {
                        for t in c.friendly(me.side) {
                            gems_on(c, me.side, t, 3 * me.g());
                        }
                    }
                }),
                listens: ev::ATTACKS,
                ..E
            },
        ),
        battlecry_get!("BG33_888", "BG20_GEM_DivineShield", 1),
        (
            "BG34_175",
            Script {
                on_event: Some(|c, me, e| {
                    if matches!(e,Event::Magnetized{side,..} if *side==me.side) {
                        for t in c.friendly(me.side) {
                            c.buff(t, 5 * me.g(), 5 * me.g());
                        }
                    }
                }),
                listens: ev::MAGNETIZED,
                ..E
            },
        ),
        get_cards!("BG34_694", "BG34_888", 1, deathrattle),
        battlecry_deathrattle_get!("BG35_143", "BG35_149", 1),
        (
            "BG35_149",
            spell(
                |c, me, t| {
                    spell_buff(c, me, t, 2, 2);
                    for t in c.friendly_where(me.side, |m| m.is(Races::MURLOC)) {
                        spell_buff(c, me, t, 2, 2);
                    }
                },
                TargetSpec::FriendlyOrTavern,
            ),
        ),
        (
            "BG35_152",
            Script {
                battlecry: Some(|c, me, _| {
                    c.bump_player_stat(me.side, |s| s.low_tier_shop_growth += 5 * me.g());
                }),
                ..E
            },
        ),
        (
            "BG35_431",
            Script {
                end_of_turn: Some(|c, me| {
                    let n = 1 + c.minion(me.eid).map_or(0, |m| m.kw.count_bonus()) as i32;
                    for t in c.friendly_where(me.side, |m| m.eid != me.eid) {
                        gems_on(c, me.side, t, n * me.g());
                    }
                }),
                ..E
            },
        ),
        get_cards!("BG35_432", "BG20_GEM_Taunt", 1, deathrattle),
        get_cards!("BG35_433", "BG20_GEM_Reborn", 1, end_of_turn),
        (
            "BGS_012",
            Script {
                deathrattle: Some(|c, me| {
                    let apprentice = cid("BGS_012");
                    let resurrect: Vec<_> = c.cs[me.side]
                        .dead
                        .iter()
                        // An Amalgamation gift can make an Apprentice a Mech.
                        // Its plain copy would repeatedly resummon that same graveyard entry.
                        .filter(|d| {
                            d.races.intersects(Races::MECH) && db().normal_of(d.card) != apprentice
                        })
                        .take(2 * me.g() as usize)
                        .map(|d| d.card)
                        .collect();
                    for (i, card) in resurrect.into_iter().enumerate() {
                        c.summon_card(me.side, me.pos + i, card, 1);
                    }
                }),
                ..E
            },
        ),
        (
            "BGS_071",
            Script {
                on_event: Some(|c, me, e| {
                    if c.combat
                        && matches!(e,Event::Summoned{side,eid} if *side==me.side && *eid!=me.eid
                    && c.minion(*eid).is_some_and(|m|m.is(Races::MECH)))
                    {
                        c.buff(me.eid, 2 * me.g(), 0);
                        c.give_kw(me.eid, Kw::DIVINE_SHIELD);
                    }
                }),
                listens: ev::SUMMONED,
                ..E
            },
        ),
        (
            "BGS_121",
            Script {
                deathrattle: Some(|c, me| {
                    let tier = c.tier(me.side);
                    for _ in 0..me.g() {
                        if let Some(card) = c.random_minion(|d| {
                            d.tier <= tier && d.races.intersects(Races::ELEMENTAL)
                        }) {
                            c.give_card(me.side, card);
                        }
                    }
                }),
                ..E
            },
        ),
        (
            "BG_CFM_315",
            Script {
                battlecry: Some(|c, me, _| summon_n(c, me, "BG_CFM_315t", 1, me.golden)),
                ..E
            },
        ),
        (
            "BG_TTN_401",
            Script {
                on_event: Some(|c, me, e| {
                    if matches!(e,Event::Summoned{side,eid} if *side==me.side && *eid==me.eid) {
                        if let Some(m) = c.minion_mut(me.eid) {
                            m.counter = 1;
                        }
                        c.bump_player_stat(me.side, |s| s.automaton_summons += 1);
                    }
                }),
                listens: ev::SUMMONED,
                ..E
            },
        ),
        (
            "BG34_Giant_585",
            Script {
                rally: Some(|c, me, _| {
                    let tier = c.tier(me.side);
                    for _ in 0..me.g() {
                        if let Some(card) =
                            c.random_minion(|d| d.tier <= tier && d.races.intersects(Races::DRAGON))
                        {
                            c.give_card(me.side, card);
                        }
                    }
                }),
                ..E
            },
        ),
    ]
}

fn special() -> Vec<(&'static str, Script)> {
    vec![
        (
            "PRE15_136276",
            Script {
                on_sell: Some(|c, me| {
                    let Some(sold) = c.sold_minion.as_ref() else {
                        return;
                    };
                    let (attack, health, keywords) = (sold.atk, sold.max_hp, sold.kw);
                    let sat_id = if me.golden {
                        db().golden_of(cid("BG31_171t"))
                    } else {
                        cid("BG31_171t")
                    };
                    for _ in 0..2 {
                        let mut satellite = c.new_minion(me.side, sat_id);
                        satellite.set_stats(attack, health);
                        satellite.give(Kw::MAGNETIC);
                        for keyword in Kw::BONUS {
                            if keywords.has(keyword) {
                                satellite.give(keyword);
                            }
                        }
                        c.add_to_hand(me.side, Item::Minion(satellite));
                    }
                }),
                ..E
            },
        ),
        (
            "PRE15_136149",
            Script {
                activate: Some((0, TargetSpec::None, |c, me, _| {
                    let Some(p) = c.player_ref(me.side) else {
                        return;
                    };
                    let opponent = p.next_opponent.or_else(|| {
                        p.next_is_ghost
                            .then(|| c.g.eliminated.last().copied())
                            .flatten()
                    });
                    let Some(opponent) = opponent else { return };
                    let board = c.g.fought_board(opponent);
                    let theirs: Vec<_> = board.iter().map(|m| m.card).collect();
                    let Some(&right) = c.g.rng.pick(&theirs) else {
                        return;
                    };
                    let plain: Vec<_> = theirs.iter().map(|id| db().normal_of(*id)).collect();
                    let tier = c.g.players[opponent].tier;
                    let Some(mut wrong) =
                        c.random_minion(|d| d.tier <= tier && !plain.contains(&d.cid))
                    else {
                        return;
                    };
                    if db().get(right).is_golden() {
                        wrong = db().golden_of(wrong);
                    }
                    let mut ids = [right, wrong];
                    c.g.rng.shuffle(&mut ids);
                    c.set_card_data(me.side, me.card, right.0 as i32 + 1);
                    let options = ids
                        .into_iter()
                        .map(|id| Item::Minion(c.new_minion(me.side, id)))
                        .collect();
                    c.offer_discover(me.side, me.card, options);
                })),
                discover_pick: Some(|c, side, source, item| {
                    let correct = c.card_data(side, source) == item.card().0 as i32 + 1;
                    c.set_card_data(side, source, 0);
                    correct.then_some(item)
                }),
                ..E
            },
        ),
        (
            "PRE15_136342",
            Script {
                activate: Some((2, TargetSpec::None, |c, me, _| {
                    let tier = c.tier(me.side);
                    for _ in 0..me.g() {
                        c.discover_spell(me.side, me.card, 3, |d| d.tier <= tier);
                    }
                })),
                discover_pick: Some(|c, side, _, item| {
                    let mut apprentice = c.new_minion(side, cid("BG33_890t"));
                    apprentice.counter = item.card().0 as i32 + 1;
                    c.add_to_hand(side, Item::Minion(apprentice));
                    Some(item)
                }),
                ..E
            },
        ),
        (
            "PRE15_136022",
            Script {
                deathrattle: Some(|c, me| {
                    let targets =
                        c.friendly_where(me.side, |m| m.eid != me.eid && m.is(Races::UNDEAD));
                    let card = if me.golden {
                        "S15_NIGHTMARE_MEMORY_G"
                    } else {
                        "S15_NIGHTMARE_MEMORY"
                    };
                    if let Some(&eid) = c.g.rng.pick(&targets)
                        && let Some(m) = c.minion_mut(eid)
                    {
                        m.gained_dr.push(cid(card));
                    }
                }),
                ..E
            },
        ),
        (
            "S15_NIGHTMARE_MEMORY",
            Script {
                deathrattle: Some(|c, me| summon_n(c, me, "PRE15_136022", 1, false)),
                ..E
            },
        ),
        (
            "S15_NIGHTMARE_MEMORY_G",
            Script {
                deathrattle: Some(|c, me| summon_n(c, me, "PRE15_136022_G", 1, false)),
                ..E
            },
        ),
        ("PRE15_136300", E),      // The price calculation applies the aura.
        ("PRE15_136304", E),      // Replaces low-tier minions in the Tavern.
        ("BG34_Treasure_610", E), // The hand card transforms at turn start.
        ("BG34_Giant_324", E),    // Card data grants Timewarped Summoning.
        (
            "BG34_Giant_324t",
            spell(
                |c, me, t| {
                    let Some(races) = c.find_any(t).map(|m| m.races) else {
                        return;
                    };
                    let types: Vec<_> = races
                        .iter()
                        .filter(|r| r.intersects(c.g.lobby_races))
                        .collect();
                    let Some(&race) = c.g.rng.pick(&types) else {
                        return;
                    };
                    let Some(p) = c.owner[me.side] else { return };
                    let targets: Vec<_> = c.g.players[p]
                        .shop
                        .iter()
                        .enumerate()
                        .filter_map(|(i, slot)| slot.item.as_minion().map(|m| (i, m.tier)))
                        .collect();
                    for (i, tier) in targets {
                        let Some(mut new) = c.draw_pool_minion(me.side, tier, tier, race) else {
                            continue;
                        };
                        let slot = &mut c.g.players[p].shop[i];
                        new.eid = slot.sid;
                        slot.frozen = false;
                        slot.kept = false;
                        let old = std::mem::replace(&mut slot.item, Item::Minion(new));
                        if let Item::Minion(old) = old {
                            c.g.pool.return_minion(&old);
                        }
                    }
                },
                TargetSpec::AnyTyped,
            ),
        ),
        (
            "PRE15_135019",
            Script {
                on_event: Some(|c, me, e| {
                    if let Event::DamagePrevented { side, amount, .. } = e
                        && *side == me.side
                    {
                        c.buff(me.eid, *amount * me.g(), 0);
                    }
                }),
                listens: ev::DAMAGE_PREVENTED,
                ..E
            },
        ),
        (
            "PRE15_135966",
            Script {
                battlecry: Some(|c, me, _| scrapsmith(c, me)),
                deathrattle: Some(scrapsmith),
                ..E
            },
        ),
        (
            "PRE15_135968",
            Script {
                flags: flag::TURN_IN_HAND,
                start_of_turn: Some(|c, me| {
                    let cap = if c.player_ref(me.side).is_some_and(|p| p.tier7) {
                        5
                    } else {
                        4
                    };
                    if let Some(m) = c.find_any_mut(me.eid) {
                        m.counter = (m.counter + 1).min(cap);
                    }
                }),
                on_sell: Some(|c, me| {
                    let cap = if c.player_ref(me.side).is_some_and(|p| p.tier7) {
                        7
                    } else {
                        6
                    };
                    let tier = (2 + me.data).clamp(2, cap) as u8;
                    for _ in 0..me.g() {
                        gifted(c, me, |d| d.tier == tier);
                    }
                }),
                on_merge: Some(|g, parts| {
                    g.counter = parts.iter().map(|m| m.counter).max().unwrap_or(0);
                }),
                ..E
            },
        ),
        (
            "BG29_503",
            Script {
                battlecry: Some(|c, me, target| {
                    let tier = c.tier(me.side);
                    for _ in 0..me.g() {
                        offer_targeted_transform(c, me.side, me.card, target, 3, |d| {
                            d.tier <= tier && d.races.intersects(Races::MECH)
                        });
                    }
                }),
                battlecry_target: TargetSpec::FriendlyRace(Races::MECH),
                discover_pick: Some(|c, s, source, item| {
                    let target = take_transform_target(c, s, source)?;
                    if let Item::Minion(minion) = item {
                        crate::recruit::magnetize_onto(c, s, target, minion);
                    }
                    None
                }),
                ..E
            },
        ),
        (
            "BG34_Giant_209",
            Script {
                end_of_turn: Some(|c, me| {
                    for t in c.neighbors(me.eid) {
                        if c.minion(t).is_some_and(|m| m.is(Races::MECH)) {
                            for _ in 0..me.g() {
                                c.cast_spell(me.side, cid("BG36_624"), 0, t, 0);
                            }
                        }
                    }
                }),
                ..E
            },
        ),
        (
            "BG34_Giant_319",
            Script {
                shown: Some(|_, sh| {
                    let bonus = sh.g().saturating_add(sh.counter());
                    vec![bonus, bonus, 3]
                }),
                end_of_turn: Some(|c, me| {
                    let n = me.g() + c.minion(me.eid).map_or(0, |m| m.counter);
                    for t in c.friendly(me.side) {
                        c.buff(t, n, n);
                    }
                }),
                on_event: Some(|c, me, e| {
                    if matches!(e,Event::CardPlayed{side,card,eid} if *side==me.side && *eid!=me.eid
                    && (1..=3).contains(&db().get(*card).tier))
                    {
                        c.counter_perm(me.side, me.eid, me.g());
                    }
                }),
                listens: ev::CARD_PLAYED,
                flags: flag::IMPROVES,
                ..E
            },
        ),
        (
            "BG34_PreMadeChamp_022",
            Script {
                end_of_turn: Some(|c, me| {
                    for _ in 0..2 * me.g() {
                        c.you_cast(me.side, cid("BG28_169"), 0, 0, 0);
                    }
                }),
                ..E
            },
        ),
    ]
}

fn scrapsmith(c: &mut Ctx, me: Me) {
    give_random_of(
        c,
        me.side,
        &["BG20_GEM_Taunt", "BG20_GEM_Reborn", "BG20_GEM_DivineShield"],
        me.g(),
    );
}

fn interactions() -> Vec<(&'static str, Script)> {
    vec![
        ("PRE15_136266", E), // The stats-gain path resolves this.
        (
            "PRE15_135906",
            Script {
                deathrattle: Some(|c, me| {
                    let progress = c.minion(me.eid).map_or_else(
                        || c.dead_record(me.side, me.eid).map_or(0, |d| d.counter),
                        |m| m.counter,
                    );
                    let n = me.g().saturating_add(progress).saturating_mul(3);
                    for t in c.friendly_where(me.side, |m| m.eid != me.eid) {
                        c.buff(t, 0, n);
                    }
                }),
                shown: Some(|_, sh| vec![sh.g().saturating_add(sh.counter()).saturating_mul(3)]),
                flags: flag::IMPROVES,
                ..E
            },
        ),
        (
            "PRE15_136274",
            Script {
                on_event: Some(|c, me, e| {
                    if matches!(e,Event::Discarded{side,..} if *side==me.side)
                        && let Some(Item::Minion(m)) = &c.discarded_item
                    {
                        let (a, h, kw) = (m.atk, m.max_hp, m.kw);
                        c.buff(me.eid, a * me.g(), h * me.g());
                        for k in Kw::BONUS {
                            if kw.has(k) {
                                c.give_kw(me.eid, k);
                            }
                        }
                    }
                }),
                listens: ev::DISCARDED,
                ..E
            },
        ),
        (
            "PRE15_136286",
            Script {
                start_of_turn: Some(reset_counter),
                on_event: Some(|c, me, e| {
                    if matches!(e,Event::Discarded{side,..} if *side==me.side)
                        && c.minion(me.eid).is_some_and(|m| m.counter < 3)
                        && let Some(item) = c.discarded_item.clone()
                    {
                        c.counter_perm(me.side, me.eid, 1);
                        for _ in 0..me.g() {
                            let mut copy = item.clone();
                            if let Item::Minion(m) = &mut copy {
                                m.eid = c.g.alloc_eid();
                                m.pool_copies = 0;
                                m.pool_parts.clear();
                            }
                            c.add_to_hand(me.side, copy);
                        }
                    }
                }),
                listens: ev::DISCARDED,
                ..E
            },
        ),
        (
            "PRE15_136429",
            Script {
                on_event: Some(|c, me, e| {
                    if let Event::Played { side, eid, .. } = e
                        && *side == me.side
                        && *eid != me.eid
                    {
                        let Some(m) = c.minion(*eid) else { return };
                        let death = crate::script::minion_has(m, Hook::Deathrattle)
                            || !m.gained_dr.is_empty();
                        let rally = crate::script::minion_has(m, Hook::Rally);
                        for _ in 0..me.g() {
                            if death {
                                c.trigger_deathrattles(me.side, *eid);
                            }
                            if rally {
                                let candidates = c.tavern_minions(me.side);
                                let target = c.g.rng.pick(&candidates).copied().unwrap_or(0);
                                c.trigger_rally(me.side, *eid, target);
                            }
                        }
                    }
                }),
                listens: ev::PLAYED,
                ..E
            },
        ),
        (
            "PRE15_135975",
            Script {
                spell: Some(|c, me, t| {
                    let Some(card) = c.find_any(t).map(|m| m.card) else {
                        return;
                    };
                    let Some(hid) = c.give_card(me.side, card) else {
                        return;
                    };
                    let mut gifts: Vec<_> =
                        c.g.gift_universe
                            .iter()
                            .copied()
                            .filter(|gift| {
                                gift_fits(c, me.side, *gift, db().get(card), db().get(card).tier)
                            })
                            .collect();
                    if gifts.is_empty() {
                        return;
                    }
                    c.g.rng.shuffle(&mut gifts);
                    let Some(player) = c.player(me.side) else {
                        return;
                    };
                    player.discover_targets.push((me.card, hid));
                    c.offer_discover(
                        me.side,
                        me.card,
                        gifts.into_iter().take(3).map(Item::spell).collect(),
                    );
                }),
                spell_target: TargetSpec::FriendlyOrTavern,
                discover_pick: Some(|c, side, source, item| {
                    if let Some(hid) = take_transform_target(c, side, source) {
                        c.attach_gifts(side, hid, &[item.card()]);
                    }
                    None
                }),
                ..E
            },
        ),
        (
            "PRE15_136340",
            spell(
                |c, me, _| {
                    c.add_turn_data(me.side, me.card, 1);
                },
                TargetSpec::None,
            ),
        ),
    ]
}
