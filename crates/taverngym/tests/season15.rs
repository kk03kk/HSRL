#![cfg(feature = "season15")]

mod common;
use common::*;
use taverngym::engine::SpaceReq;
use taverngym::event::Event;
use taverngym::state::DeityState;

fn drafted(seed: u64, hero: &str) -> Game {
    let mut g = Game::new(
        seed,
        RulesConfig {
            num_players: 2,
            hero_pool: vec![hero.into()],
            ..RulesConfig::hsrl()
        },
    );
    g.apply(0, Action::Choose(0)).unwrap();
    g.apply(1, Action::Choose(0)).unwrap();
    g
}

#[test]
fn launch_catalog_binds_client_ids_and_december_first_offers() {
    let table = taverngym::cards::db();
    assert_eq!(table.client_version, "37.2.2");
    assert_eq!(table.id("BG37_Giant_233"), table.id("PRE15_136304"));
    assert_eq!(table.id("BG20_HERO_100_SKIN_A4"), table.id("BG20_HERO_100"));
    let rules = RulesConfig::hsrl();
    for id in [
        "BG36_MagicItem_412",
        "BG36_MagicItem_412t2",
        "BG34_HeroPowerSpell_017",
        "PRE15_136304",
    ] {
        assert!(rules.excluded_cards.iter().any(|card| card == id));
    }
    assert!(table.get(table.id("BG34_320")).pools.tier7);
    assert!(table.get(table.id("BGS_121")).pools.minion);
    for id in ["BG34_HeroPowerSpell_017", "PRE15_136304"] {
        assert!(!table.get(table.id(id)).pools.timewarp);
    }
    for id in ["BG34_171", "BG34_682"] {
        assert!(!table.get(table.id(id)).pools.minion);
    }
}

#[test]
fn release_tentacles_use_new_base_stats_without_taunt() {
    let mut game = game(372741);
    let normal = minion(&mut game, 0, "BGFYM_002t");
    let golden = minion(&mut game, 0, "BGFYM_002t_G");
    assert_eq!((normal.atk, normal.hp), (1, 1));
    assert_eq!((golden.atk, golden.hp), (2, 2));
    assert!(golden.golden);
    assert!(!normal.has(Kw::TAUNT));
    assert!(!golden.has(Kw::TAUNT));

    for (zoatroid, spawn, count) in [("BG36_098", "BG36_116", 1), ("BG36_098_G", "BG36_116_G", 2)] {
        set_board(&mut game, 0, &[zoatroid]);
        game.players[0].hand.clear();
        game.apply(0, Action::Sell(0)).unwrap();
        let tentacles = &game.players[0].hand;
        assert_eq!(tentacles.len(), count);
        for entry in tentacles {
            let Item::Minion(token) = &entry.item else {
                panic!("expected a Tentacle minion")
            };
            assert_eq!(token.card, normal.card);
            assert_eq!((token.atk, token.hp), (1, 1));
            assert!(!token.has(Kw::TAUNT));
        }

        set_board(&mut game, 0, &[spawn]);
        let source = game.players[0].board[0].eid;
        let mut combat = combat_ctx(&mut game);
        combat.destroy(source);
        combat.resolve_deaths();
        assert_eq!(combat.boards[0].len(), count);
        for token in &combat.boards[0] {
            assert_eq!(token.card, normal.card);
            assert_eq!((token.atk, token.hp), (1 + count as i32, 1));
            assert!(!token.has(Kw::TAUNT));
        }
    }
}

#[test]
fn muscle_o_tron_and_attached_hammer_heroes_keep_independent_counters() {
    let mut g = game(372001);
    set_board(&mut g, 0, &["PRE15_135007", "BG_TTN_401"]);
    for (index, card) in ["PRE15_134549", "PRE15_134549_G", "BG26_146", "BG26_146"]
        .into_iter()
        .enumerate()
    {
        give(&mut g, 0, card);
        let hand = g.players[0].hand.len() - 1;
        let Item::Minion(magnet) = &mut g.players[0].hand[hand].item else {
            panic!()
        };
        magnet.give(Kw::MAGNETIC);
        if index < 2 {
            magnet.counter = 4;
        }
        let (mag_atk, mag_hp) = (magnet.atk, magnet.max_hp);
        let host = &g.players[0].board[0];
        let scale = if index == 2 { 2 } else { 1 };
        let expected = ((host.atk + mag_atk) * scale, (host.max_hp + mag_hp) * scale);
        g.apply(0, Action::Magnetize { hand, board: 0 }).unwrap();
        let host = &g.players[0].board[0];
        assert_eq!((host.atk, host.max_hp), expected);
        assert_eq!(host.counter, [1, 2, -1, -1][index]);
    }
    let host = &g.players[0].board[0];
    assert_eq!(host.attachment_data_at(0), 8);
    assert_eq!(host.attachment_data_at(1), 10);
    let saved: Minion = serde_json::from_str(&serde_json::to_string(host).unwrap()).unwrap();
    assert_eq!(saved.counter, -1);
    assert_eq!(saved.attachment_data, host.attachment_data);
    let ally = g.players[0].board[1].eid;
    let before = stats(&g, 0)[1];
    {
        let mut c = combat_ctx(&mut g);
        c.emit(Event::ShieldLost { side: 0, eid: ally });
    }
    assert_eq!(stats(&g, 0)[1], before, "Hammer buffs are combat-only");
    let mut c = combat_ctx(&mut g);
    c.emit(Event::ShieldLost { side: 0, eid: ally });
    let receiver = c.minion(ally).unwrap();
    assert_eq!(
        (receiver.atk, receiver.max_hp),
        (before.0 + 21, before.1 + 21)
    );
}

#[test]
fn golden_muscle_o_tron_preserves_partial_progress_and_triples_stats_once() {
    for (progress, carried) in [(-1, 0), (2, 2)] {
        let mut g = game(372002);
        g.cfg.triple_copies = 3;
        set_board(&mut g, 0, &["PRE15_135007", "PRE15_135007"]);
        g.players[0].board[0].counter = progress;
        give(&mut g, 0, "PRE15_135007");
        play_last(&mut g, 0);
        let host = &g.players[0].board[0];
        assert!(host.golden);
        assert_eq!(host.counter, carried);
        let eid = host.eid;
        let expected = (host.atk * 3, host.max_hp * 3);
        g.with_recruit(0, |c| {
            for _ in 0..4 - carried {
                c.emit(Event::Magnetized {
                    side: 0,
                    host: eid,
                    card: cid("BG26_146"),
                });
            }
        });
        let host = &g.players[0].board[0];
        assert_eq!(
            (host.atk, host.max_hp, host.counter),
            (expected.0, expected.1, -1)
        );
    }
}

#[test]
fn ritual_balinda_golden_macaw_and_titus_scale_each_excess_summon() {
    let mut g = game(372003);
    set_board(
        &mut g,
        0,
        &[
            "TB_BaconUps_135",
            "BG25_008",
            "BG25_354_G",
            "BG30_124_G",
            "BG30_129_G",
            "BG35_883",
            "PRE15_135238",
        ],
    );
    give(&mut g, 0, "PRE15_135260");
    cast_on(&mut g, 0, 1);
    assert_eq!(
        g.players[0].board[1].gained_dr,
        vec![cid("PRE15_135260"); 2]
    );
    let base = stats(&g, 0);
    let macaw = g.players[0].board[0].eid;
    combat_ctx(&mut g).trigger_rally(0, macaw, 0);
    // Two Rally repeats × two Rituals × three Titus resolutions × one Skeleton (37.2.2) = 12.
    for (index, (a, h)) in base.into_iter().enumerate() {
        let atk_gain = 12 * (6 + if index == 3 { 18 } else { 0 });
        let hp_gain = 12 * (4 + if index == 3 { 18 } else { 0 });
        assert_eq!(stats(&g, 0)[index], (a + atk_gain, h + hp_gain));
    }
}

#[test]
fn excess_summons_use_the_actual_minions_types() {
    let mut g = game(372004);
    set_board(
        &mut g,
        0,
        &[
            "BG30_124",
            "BG30_129",
            "BG25_008",
            "BG25_354",
            "BG35_883",
            "BG_TTN_401",
            "BGS_078",
        ],
    );
    let base = stats(&g, 0);
    g.with_recruit(0, |c| {
        let mut token = c.new_minion(0, cid("BG_TTN_401"));
        token.races = Races::ALL;
        assert!(c.summon(0, 7, token).is_none());
    });
    assert_eq!(stats(&g, 0)[0], (base[0].0 + 12, base[0].1 + 11));
    assert_eq!(stats(&g, 0)[1], (base[1].0 + 3, base[1].1 + 2));
}

#[test]
fn macaw_triggers_both_neighbors_of_a_living_timewarped_rylak() {
    let mut g = game(372005);
    set_board(
        &mut g,
        0,
        &["BGS_078", "PRE15_134593", "PRE15_136228", "PRE15_134593"],
    );
    // The earlier Gargoyle has Battlecry only, so both triggered Rituals come from Rylak.
    let macaw = g.players[0].board[0].eid;
    combat_ctx(&mut g).trigger_rally(0, macaw, 0);
    assert_eq!(
        g.players[0]
            .hand
            .iter()
            .filter(|h| h.item.card() == cid("PRE15_135260"))
            .count(),
        2
    );
}

#[test]
fn shackled_shade_distinguishes_the_macaw_tag_from_an_actual_deathrattle() {
    let mut g = game(372006);
    set_board(&mut g, 0, &["PRE15_135914", "BGS_078", "BG25_008"]);
    let macaw = g.players[0].board[1].eid;
    let carrier = g.players[0].board[2].eid;
    g.players[0].board[2].gained_dr.push(cid("PRE15_135260"));
    g.with_recruit(0, |c| {
        c.destroy(macaw);
        c.resolve_deaths();
        assert_eq!(c.player_ref(0).unwrap().stats.undead_atk, 0);
        c.destroy(carrier);
        c.resolve_deaths();
        assert_eq!(c.player_ref(0).unwrap().stats.undead_atk, 3);
    });
}

#[test]
fn ritual_carrier_is_visible_without_changing_the_observation_shape() {
    let mut g = game(372007);
    set_board(&mut g, 0, &["BG25_008", "BG25_008"]);
    let before = taverngym::obs::observe(&g, 0);
    g.players[0].board[1]
        .gained_dr
        .extend([cid("PRE15_135260"); 2]);
    let after = taverngym::obs::observe(&g, 0);
    assert_eq!(before.cards, after.cards);
    assert_eq!(before.floats.len(), after.floats.len());
    let changes: Vec<f32> = after
        .floats
        .iter()
        .zip(before.floats)
        .filter_map(|(a, b)| (*a != b).then_some(*a - b))
        .collect();
    assert_eq!(changes, vec![2.0 / 3.0]);
}

#[test]
fn season_profile_and_card_rotation() {
    assert_eq!(taverngym::server_rules_version(), "37.2.2-hsrl");
    assert!(RulesConfig::hsrl().timewarp_enabled);
    assert_eq!(RulesConfig::hsrl().dark_gift_uses, 0);
    assert!(Kw::BONUS.contains(&Kw::RESILIENT));
    assert!(!Kw::BONUS.contains(&Kw::STEALTH));
    let game = drafted(370200, "TB_BaconShop_HERO_34");
    assert!(!db().get(cid("BG36_360")).pools.minion);
    assert!(!db().get(cid("BG36_MagicItem_423")).pools.trinket);
    assert!(db().get(cid("BG32_MagicItem_803")).pools.trinket);
    assert!(
        game.trinket_universe
            .iter()
            .all(|&id| id != cid("BG36_MagicItem_423"))
    );
}

#[test]
fn kangor_revives_mechs_without_recursing_through_an_amalgamation_apprentice() {
    for apprentice in ["BGS_012", "TB_BaconUps_087"] {
        let mut g = drafted(370218, "TB_BaconShop_HERO_34");
        set_board(&mut g, 0, &["BG_TTN_401", apprentice]);
        set_board(&mut g, 1, &["BGS_018"]);
        g.players[0].board[0].kw.set(Kw::TAUNT);
        g.players[0].board[1].races = Races::ALL;
        g.players[1].board[0].set_stats(100, 1_000);

        let combat = g.simulate_combat_after_start(0, Some(1), None, 1);
        assert!(!combat.truncated);
        assert_eq!(combat.winner, 1);
        assert_eq!(combat.stats[0].summons, 1, "only the actual Mech returns");
    }
}

#[test]
fn mixed_teacher_seed_9205922_reaches_natural_terminal() {
    let mut episode = taverngym::bc::Episode::new(9205922, true).unwrap();
    while !episode.game.is_over() {
        let action = episode.teacher_action().unwrap();
        let multiple = episode
            .game
            .legal_mask(episode.seat)
            .iter()
            .filter(|&&legal| legal)
            .take(2)
            .count()
            > 1;
        episode.step(action, multiple).unwrap();
    }
    episode.result().unwrap();
}

#[test]
fn ordinary_turns_six_and_nine_open_only_timewarp() {
    let mut g = drafted(370201, "TB_BaconShop_HERO_34");
    for turn in 1..=9 {
        assert_eq!(g.turn, turn);
        for p in 0..2 {
            if matches!(turn, 6 | 9) {
                let Some(Pending::Timewarp {
                    options,
                    chronum,
                    major,
                }) = g.players[p].pending.last()
                else {
                    panic!("expected a Timewarp at turn {turn}")
                };
                assert_eq!(*chronum, 2);
                assert_eq!(*major, turn == 9);
                assert_eq!(options.len(), 5);
                assert_eq!(
                    options
                        .iter()
                        .filter(|(item, _)| item.as_minion().is_some())
                        .count(),
                    3
                );
                assert_eq!(options.iter().filter(|(_, price)| *price == 1).count(), 3);
                buy_timewarp_offers(&mut g, p);
            }
            assert!(g.players[p].pending.is_empty());
            g.apply(p, Action::EndTurn).unwrap();
        }
    }
    assert_eq!(g.turn, 10);
    assert_eq!(g.truncated_combats, 0);
}

#[test]
fn eternus_locks_major_purchase_and_unlocks_at_gold_threshold() {
    let mut g = drafted(370202, "PRE15_136236");
    let Some(Pending::Timewarp { options, major, .. }) = g.players[0].pending.last() else {
        panic!("expected Eternus's opening Timewarp")
    };
    assert!(*major);
    let pick = options
        .iter()
        .position(|(item, price)| item.as_minion().is_some() && *price <= 2)
        .unwrap();
    g.apply(0, Action::Choose(pick)).unwrap();
    buy_timewarp_offers(&mut g, 0);
    assert!(g.players[0].skipping);
    assert!(g.players[0].hand[0].held);
    assert_eq!(g.players[0].hand[0].held_gold, 45);
    assert!(!g.legal_mask(0)[Action::Play { hand: 0, pos: 0 }.encode()]);
    g.players[0].gold = 45;
    g.with_recruit(0, |c| c.spend_gold(0, 44));
    assert_eq!(g.players[0].hand[0].held_gold, 1);
    g.with_recruit(0, |c| c.spend_gold(0, 1));
    assert!(!g.players[0].hand[0].held);
    assert_eq!(g.players[0].hand[0].locked, 0);
}

#[test]
fn vanessa_discover_tier_uses_minion_purchases_this_turn() {
    let mut g = drafted(370203, "PRE15_136099");
    g.players[0].gold = 10;
    let buy = g.players[0]
        .shop
        .iter()
        .position(|s| s.item.as_minion().is_some())
        .unwrap();
    g.apply(0, Action::Buy(buy)).unwrap();
    assert_eq!(g.players[0].stats.minions_bought_turn, 1);
    g.apply(0, Action::HeroPower(0)).unwrap();
    let Some(Pending::Discover { options, .. }) = g.players[0].pending.last() else {
        panic!("no Discover")
    };
    assert!(options.iter().all(|m| db().get(m.card()).tier == 2));
    g.apply(0, Action::Choose(0)).unwrap();
    g.apply(0, Action::EndTurn).unwrap();
    g.apply(1, Action::EndTurn).unwrap();
    assert_eq!(g.players[0].stats.minions_bought_turn, 0);
}

#[test]
fn resilient_rounds_up_and_does_not_reduce_retaliation() {
    let mut g = game(370204);
    set_board(&mut g, 0, &["AV_113t3t2"]);
    set_board(&mut g, 1, &["AV_113t3t2"]);
    for p in 0..2 {
        g.players[p].board[0].set_stats(9, 30);
        g.players[p].board[0].give(Kw::RESILIENT);
    }
    let a = g.players[0].board[0].eid;
    let b = g.players[1].board[0].eid;
    let mut c = combat_ctx(&mut g);
    taverngym::combat::do_attack(&mut c, 0, a, b);
    assert_eq!(c.minion(b).unwrap().hp, 25);
    assert_eq!(c.minion(a).unwrap().hp, 21);
}

#[test]
fn cleave_spends_venomous_only_on_an_unshielded_primary_hit() {
    for (seed, shield_center, shield_sides) in [
        (370205, false, false),
        (370246, true, false),
        (370247, true, true),
    ] {
        let mut g = game(seed);
        set_board(&mut g, 0, &["AV_113t3t2"]);
        set_board(&mut g, 1, &["AV_113t3t2"; 3]);
        g.players[0].board[0].set_stats(1, 30);
        g.players[0].board[0].give(Kw::CLEAVE.union(Kw::VENOMOUS));
        for (i, m) in g.players[1].board.iter_mut().enumerate() {
            m.set_stats(0, 30);
            if (i == 1 && shield_center) || (i != 1 && shield_sides) {
                m.give(Kw::DIVINE_SHIELD);
            }
        }
        let a = g.players[0].board[0].eid;
        let b = g.players[1].board[1].eid;
        let mut c = combat_ctx(&mut g);
        taverngym::combat::do_attack(&mut c, 0, a, b);
        c.resolve_deaths();
        let survivors: Vec<_> = c.boards[1].iter().map(|m| m.eid).collect();
        assert_eq!(c.minion(a).unwrap().has(Kw::VENOMOUS), shield_center);
        assert_eq!(survivors.len(), if shield_center { 3 } else { 2 });
        if shield_center {
            assert!(!c.minion(b).unwrap().has(Kw::DIVINE_SHIELD));
        } else {
            assert!(!survivors.contains(&b));
        }
        for m in c.boards[1].iter().filter(|m| m.eid != b) {
            assert_eq!(m.hp, if shield_sides { 30 } else { 29 });
            assert!(!m.has(Kw::DIVINE_SHIELD));
        }
    }
}

#[test]
fn opening_space_waits_for_the_whole_opening_stage() {
    let mut g = game(370206);
    let mut c = combat_ctx(&mut g);
    c.opening_combat = true;
    let m = c.new_minion(0, cid("AV_113t3t2"));
    c.when_space(0, SpaceReq::Minion(m));
    c.resolve_deaths();
    assert!(c.boards[0].is_empty());
    c.opening_combat = false;
    c.flush_waiting();
    assert_eq!(c.boards[0].len(), 1);
}

#[test]
fn nzoth_awakens_into_the_death_slot_and_can_return() {
    let mut g = game(370207);
    g.players[0].deity = Some(DeityState {
        card: cid("PRE15_132510"),
        atk: 7,
        hp: 7,
        golden: false,
        reborn: false,
    });
    set_board(
        &mut g,
        0,
        &[
            "AV_113t3t2",
            "PRE15_136344",
            "PRE15_136344",
            "PRE15_136344",
            "AV_113t3t2",
        ],
    );
    let aberrations: Vec<_> = g.players[0].board[1..4].iter().map(|m| m.eid).collect();
    let mut c = combat_ctx(&mut g);
    for e in aberrations {
        c.destroy(e);
    }
    c.resolve_deaths();
    assert_eq!(c.boards[0][1].card, cid("PRE15_132510"));
    assert_eq!(c.boards[0][1].atk, 7);
    let deity = c.boards[0][1].eid;
    c.destroy(deity);
    c.resolve_deaths();
    assert_eq!(c.cs[0].aberration_deaths, 0);
    for _ in 0..3 {
        let t = c.new_minion(0, cid("PRE15_136344"));
        let eid = t.eid;
        assert!(c.summon(0, 1, t).is_some());
        c.destroy(eid);
        c.resolve_deaths();
    }
    assert_eq!(c.boards[0][1].card, cid("PRE15_132510"));
    assert_eq!(c.cstats[0].deity_wakes, 2);
}

#[test]
fn invocation_grants_stats_and_only_elementals_keep_the_temporary_keyword() {
    let mut g = game(370208);
    set_board(&mut g, 0, &["PRE15_134541", "AV_113t3t2", "PRE15_135874"]);
    let before = stats(&g, 0);
    give(&mut g, 0, "PRE15_135223");
    cast_on(&mut g, 0, 0);
    give(&mut g, 0, "PRE15_135223");
    cast_on(&mut g, 0, 1);
    assert!(g.players[0].board[0].has(Kw::TAUNT));
    assert!(!g.players[0].board[1].has(Kw::TAUNT));
    assert_eq!(stats(&g, 0)[2], (before[2].0 + 3, before[2].1 + 4));
    end_turn_all(&mut g);
    assert!(!g.players[0].board[0].has(Kw::TAUNT));
    assert_eq!(stats(&g, 0)[0], (before[0].0 + 3, before[0].1 + 3));
}

#[test]
fn mission_fires_once_and_golden_inherits_unfinished_progress() {
    let mut g = game(370209);
    set_board(&mut g, 0, &["PRE15_134513"]);
    g.with_recruit(0, |c| {
        for _ in 0..5 {
            c.emit(Event::Bought {
                side: 0,
                card: cid("AV_113t3t2"),
                eid: 0,
                sid: 0,
                price: 1,
            });
        }
    });
    assert_eq!(g.players[0].board[0].counter, -1);
    assert_eq!(g.players[0].pending.len(), 1);
    g.apply(0, Action::Choose(0)).unwrap();
    g.with_recruit(0, |c| {
        c.emit(Event::Bought {
            side: 0,
            card: cid("AV_113t3t2"),
            eid: 0,
            sid: 0,
            price: 1,
        })
    });
    assert!(g.players[0].pending.is_empty());
    let mut second = minion(&mut g, 0, "PRE15_134513");
    second.counter = 3;
    g.players[0].board.push(second);
    g.cfg.triple_copies = 3;
    give(&mut g, 0, "PRE15_134513");
    let golden = g.players[0]
        .hand
        .iter()
        .filter_map(|h| h.item.as_minion())
        .find(|m| m.golden)
        .unwrap();
    assert_eq!(golden.counter, 3);
}

#[test]
fn saves_preserve_seeded_bot_actions_and_observation_contract() {
    let first = Game::new(370210, RulesConfig::hsrl());
    let serialized = serde_json::to_string(&first).unwrap();
    let second: Game = serde_json::from_str(&serialized).unwrap();
    second.check_loaded().unwrap();
    assert_eq!(first.card_table, second.card_table);
    assert_eq!(first.legal_mask(0), second.legal_mask(0));
    let approach = taverngym::strategy::season15::Approach::Balanced;
    assert_eq!(
        taverngym::strategy::season15::choose(&first, 0, approach),
        taverngym::strategy::season15::choose(&second, 0, approach)
    );
    let obs = taverngym::obs::observe(&first, 0);
    assert_eq!(obs.floats.len(), taverngym::obs::OBS_FLOATS);
    assert_eq!(obs.cards.len(), taverngym::obs::OBS_CARDS);
    assert_eq!(first.legal_mask(0).len(), taverngym::N_ACTIONS);
}

#[test]
fn wrong_card_table_is_rejected() {
    let mut g = Game::new(370211, RulesConfig::hsrl());
    g.card_table ^= 1;
    assert!(g.check_loaded().is_err());
}

#[test]
fn large_card_index_aliases_and_hand_overflow_survive_encoding() {
    let card = cid("PRE15_136276");
    assert!(card.idx() > 4096);
    assert_eq!(card.instance(4).base(), card);
    assert_eq!(cid("BG37_001"), cid("PRE15_134513"));
    let mut g = drafted(370212, "TB_BaconShop_HERO_34");
    for _ in 0..10 {
        give(&mut g, 0, "BG28_810");
    }
    g.with_recruit(0, |c| {
        assert!(c.add_timewarp_purchase(0, Item::spell(card)).is_some());
        assert!(
            c.add_timewarp_purchase(0, Item::spell(cid("BG28_810")))
                .is_some()
        );
    });
    let obs = taverngym::obs::observe(&g, 0);
    assert!(obs.cards.contains(&(card.idx() as i32 + 1)));
    let play = Action::Play { hand: 11, pos: 0 };
    assert!(g.legal_mask(0)[play.encode()]);
    assert_eq!(Action::decode(play.encode()), Some(play));
    g.apply(0, play).unwrap();
    assert_eq!(g.players[0].hand.len(), 11);
}

#[test]
fn previous_warband_cards_are_excluded_even_with_all_content() {
    let mut g = drafted(370213, "TB_BaconShop_HERO_34");
    g.cfg.content = taverngym::config::ContentMode::AllVanilla;
    for id in ["BG34_Treasure_902", "BG34_Treasure_966"] {
        let card = cid(id);
        assert!(!db().get(card).pools.timewarp);
        assert!(!db().get(card).reachable);
        assert!(!taverngym::script::implemented(card));
        give(&mut g, 0, id);
        let action = Action::Play {
            hand: g.players[0].hand.len() - 1,
            pos: 0,
        };
        assert!(!g.legal_mask(0)[action.encode()]);
        assert!(g.apply(0, action).is_err());
    }
}

#[test]
fn battlecry_auras_and_slot_discounts_apply_once() {
    use taverngym::state::ShopSlot;
    let mut g = drafted(370214, "TB_BaconShop_HERO_34");
    set_board(&mut g, 0, &["PRE15_136409", "PRE15_136300"]);
    let candidate = minion(&mut g, 0, "BG29_503");
    g.with_recruit(0, |c| c.clear_shop(0));
    let sid = candidate.eid;
    g.players[0]
        .shop
        .push(ShopSlot::new(sid, Item::Minion(candidate)));
    let repair = cid("BG36_624");
    let sid = g.alloc_eid();
    g.players[0]
        .shop
        .push(ShopSlot::new(sid, Item::spell(repair)));
    assert_eq!(g.slot_price(0, 0).unwrap().0, 2);
    assert_eq!(
        g.slot_price(0, 1).unwrap().0,
        (db().get(repair).cost - 1).max(0)
    );
    g.players[0].shop[0].discount = 1;
    assert_eq!(g.slot_price(0, 0).unwrap().0, 1);
    g.players[0].board.clear();
    assert_eq!(g.slot_price(0, 0).unwrap().0, 2);
}

#[test]
fn looter_replaces_each_low_tier_offer_and_returns_its_pool_copy() {
    let mut g = drafted(370215, "TB_BaconShop_HERO_34");
    set_board(&mut g, 0, &["PRE15_136304"]);
    g.with_recruit(0, |c| c.player_refresh_shop(0));
    let shop = &g.players[0].shop;
    assert_eq!(shop.len(), 4);
    assert_eq!(
        shop.iter()
            .filter(|s| taverngym::content::is_bounty(s.item.card()))
            .count(),
        3
    );
    assert!(taverngym::invariants::pool_species_violations(&g).is_empty());
}

#[test]
fn recycler_carries_sell_time_stats_and_keywords_to_satellite() {
    let mut g = drafted(370216, "TB_BaconShop_HERO_34");
    set_board(&mut g, 0, &["PRE15_136276"]);
    let m = &mut g.players[0].board[0];
    m.set_stats(30, 23);
    m.give(Kw::RESILIENT.union(Kw::WINDFURY));
    g.apply(0, Action::Sell(0)).unwrap();
    let m = g.players[0].hand[0].item.as_minion().unwrap();
    assert!(m.is_card("BG31_171t"));
    assert_eq!((m.atk, m.max_hp), (30, 23));
    assert!(m.has(Kw::MAGNETIC) && m.has(Kw::RESILIENT) && m.has(Kw::WINDFURY));
}

#[test]
fn new_bot_replays_a_complete_seed_after_reload() {
    fn run(mut g: Game) -> (Vec<u8>, u32, usize) {
        use taverngym::strategy::season15::{Approach, choose};
        let mut steps = 0;
        while !g.is_over() {
            let before = steps;
            for p in 0..8 {
                if !g.needs_action(p) {
                    continue;
                }
                let action = if p == 0 {
                    choose(&g, p, Approach::default()).unwrap()
                } else {
                    taverngym::bot::choose_action(&mut g, p)
                };
                assert!(g.legal_mask(p)[action.encode()]);
                g.apply(p, action).unwrap();
                steps += 1;
            }
            assert!(steps > before && steps < 40_000);
        }
        assert_eq!(g.truncated_combats, 0);
        assert_eq!(g.truncated_recruit_contexts, 0);
        assert!(taverngym::invariants::check(&g).is_empty());
        assert!(taverngym::invariants::pool_species_violations(&g).is_empty());
        (
            g.players.iter().map(|p| p.placement).collect(),
            g.turn,
            steps,
        )
    }
    for seed in [370217, 3720903, 3721004] {
        let g = Game::new(seed, RulesConfig::hsrl());
        let restored: Game = serde_json::from_slice(&serde_json::to_vec(&g).unwrap()).unwrap();
        restored.check_loaded().unwrap();
        assert_eq!(run(g), run(restored), "seed {seed}");
    }
}

#[test]
fn evolution_of_a_temporarily_golden_minion_survives_turn_start() {
    let mut g = drafted(370218, "TB_BaconShop_HERO_34");
    let normal = cid("BG22_403");
    let mut initial = minion(&mut g, 0, "BG22_403");
    let eid = initial.eid;
    initial.card = db().golden_of(normal);
    initial.golden = true;
    g.players[0].board.push(initial);
    g.players[0].revert_golden.push((eid, normal, 1, 1));
    give(&mut g, 0, "BG30_804");
    cast_on(&mut g, 0, 0);
    let evolved = g.players[0].board[0].card;
    assert_ne!(evolved, db().golden_of(normal));
    assert!(!g.players[0].board[0].golden);
    g.start_turn();
    assert_eq!(g.players[0].board[0].card, evolved);
    assert!(taverngym::invariants::pool_species_violations(&g).is_empty());
}

#[test]
fn evolution_in_combat_does_not_move_recruit_pool_copies() {
    let mut g = drafted(370219, "TB_BaconShop_HERO_34");
    let slot = g.players[0]
        .shop
        .iter()
        .position(|s| s.item.as_minion().is_some())
        .unwrap();
    g.apply(0, Action::Buy(slot)).unwrap();
    g.apply(0, Action::Play { hand: 0, pos: 0 }).unwrap();
    let original = g.players[0].board[0].card;
    let eid = g.players[0].board[0].eid;
    let before = g.pool.counts.clone();
    let mut c = combat_ctx(&mut g);
    c.cast_spell(0, cid("BG30_804"), 0, eid, 0);
    assert_ne!(c.minion(eid).unwrap().card, original);
    assert_eq!(c.g.pool.counts, before);
}

#[test]
fn squirky_only_marks_the_selected_tavern_spell_and_buff_survives_save() {
    let mut g = game(370220);
    set_board(&mut g, 0, &["PRE15_135479", "AV_113t3t2"]);
    give(&mut g, 0, "BG28_810");
    give(&mut g, 0, "BG20_GEM");
    assert!(!g.legal_mask(0)[Action::Activate(0).encode()]);
    let boosted = give(&mut g, 0, "BG28_168");
    let plain = give(&mut g, 0, "BG28_168");
    let indirect = give(&mut g, 0, "BG34_444");
    let locked = give(&mut g, 0, "BG28_897");
    g.players[0]
        .hand
        .iter_mut()
        .find(|h| h.hid == locked)
        .unwrap()
        .locked = 1;
    let observation = taverngym::obs::observe(&g, 0);
    g.apply(0, Action::Activate(0)).unwrap();
    let Some(Pending::Target { options, .. }) = g.players[0].pending.last() else {
        panic!("Squirky did not open a spell target choice");
    };
    assert_eq!(options, &[boosted, plain, indirect]);
    g.apply(0, Action::Choose(0)).unwrap();
    let after = taverngym::obs::observe(&g, 0);
    assert_eq!(after.cards, observation.cards);
    assert_eq!(
        after
            .floats
            .iter()
            .zip(observation.floats)
            .filter(|(a, b)| **a - *b == 0.5)
            .count(),
        1
    );

    let mut g: Game = serde_json::from_str(&serde_json::to_string(&g).unwrap()).unwrap();
    let before = stats(&g, 0);
    g.apply(0, Action::Play { hand: 2, pos: 0 }).unwrap();
    assert_eq!(
        stats(&g, 0),
        before
            .iter()
            .map(|(a, h)| (a + 4, h + 4))
            .collect::<Vec<_>>()
    );
    g.apply(0, Action::Play { hand: 2, pos: 0 }).unwrap();
    assert_eq!(
        stats(&g, 0),
        before
            .iter()
            .map(|(a, h)| (a + 5, h + 5))
            .collect::<Vec<_>>()
    );
}

#[test]
fn clan_trainer_multiplies_only_the_two_lowest_attack_minions() {
    for (trainer, factor) in [("PRE15_135908", 2), ("PRE15_135908_G", 3)] {
        let mut g = game(372214);
        set_board(&mut g, 0, &[trainer, "BG25_010", "BG25_010"]);
        for (m, (atk, hp)) in g.players[0]
            .board
            .iter_mut()
            .zip([(15, 16), (4, 7), (2, 9)])
        {
            m.atk = atk;
            m.hp = hp;
            m.max_hp = hp;
        }
        g.players[0].gold = 3;
        g.apply(0, Action::Activate(0)).unwrap();
        assert_eq!(g.players[0].gold, 0);
        assert_eq!(
            stats(&g, 0),
            [(15, 16), (4 * factor, 7 * factor), (2 * factor, 9 * factor)]
        );
    }
}

#[test]
fn golden_squirky_applies_its_full_bonus_to_a_delayed_effect() {
    let mut g = game(370221);
    set_board(&mut g, 0, &["PRE15_135479_G", "AV_113t3t2"]);
    give(&mut g, 0, "BG31_881");
    g.apply(0, Action::Activate(0)).unwrap();
    g.apply(0, Action::Choose(0)).unwrap();
    g.apply(0, Action::Play { hand: 0, pos: 0 }).unwrap();
    g.apply(0, Action::Choose(1)).unwrap();
    let before = stats(&g, 0);
    end_turn_all(&mut g);
    assert_eq!(
        stats(&g, 0),
        before
            .iter()
            .map(|(a, h)| (a + 16, h + 16))
            .collect::<Vec<_>>()
    );
}

#[test]
fn squirky_remembers_the_enhanced_persistent_spell_stack() {
    let mut g = game(370222);
    set_board(&mut g, 0, &["PRE15_135479"]);
    give(&mut g, 0, "BG34_444");
    give(&mut g, 0, "BG34_444");
    g.apply(0, Action::Activate(0)).unwrap();
    g.apply(0, Action::Choose(1)).unwrap();
    for _ in 0..2 {
        g.apply(0, Action::Play { hand: 0, pos: 0 }).unwrap();
    }
    g.players[0].gold = 5;
    g.apply(0, Action::Refresh).unwrap();
    let gains: Vec<_> = g.players[0]
        .shop
        .iter()
        .filter_map(|slot| slot.item.as_minion())
        .map(|m| m.atk - db().get(m.card).atk)
        .collect();
    assert_eq!(gains.iter().filter(|&&atk| atk == 23).count(), 1);
    assert_eq!(gains.iter().sum::<i32>(), 23);
}

#[test]
fn golden_graverobber_resolves_recruit_death_and_remembers_two_plain_copies() {
    let mut g = game(370223);
    let target = db().golden_of(cid("BG25_001"));
    let id = db().get(target).id.clone();
    set_board(&mut g, 0, &["PRE15_136016_G", &id]);
    let target = &mut g.players[0].board[1];
    target.set_stats(90, 90);
    target.give(Kw::REBORN.union(Kw::TAUNT));
    target.gained_dr.push(cid("PRE15_135260"));
    let grave = g.players[0].board[0].eid;
    g.apply(0, Action::Activate(0)).unwrap();
    g.apply(0, Action::Choose(0)).unwrap();
    assert_eq!(
        g.players[0]
            .board
            .iter()
            .filter(|m| m.card == cid("BG_ICC_026t"))
            .count(),
        1
    );
    let reborn = g.players[0]
        .board
        .iter()
        .find(|m| m.card == db().golden_of(cid("BG25_001")))
        .unwrap();
    assert_eq!(reborn.hp, 1);
    assert!(!reborn.has(Kw::REBORN));
    {
        let mut c = combat_ctx(&mut g);
        c.destroy(grave);
        c.resolve_deaths();
        let plain: Vec<_> = c.boards[0]
            .iter()
            .filter(|m| m.card == cid("BG25_001"))
            .collect();
        assert_eq!(plain.len(), 2);
        for m in plain {
            let base = db().get(m.card);
            assert_eq!((m.atk, m.hp), (base.atk, base.hp));
            assert!(m.attached.is_empty());
            assert!(m.gained_dr.is_empty());
            assert_eq!(m.kw, base.kw);
        }
    }
    end_turn_all(&mut g);
    assert!(g.players[0].board[0].grave_summons.is_empty());
}

#[test]
fn timewarp_beast_candidates_require_a_summon_in_the_previous_combat() {
    let mut g = Game::new(
        370203,
        RulesConfig {
            num_players: 2,
            hero_pool: vec!["BG22_HERO_305".into()],
            lobby_types: vec!["BEAST".into()],
            ..RulesConfig::hsrl()
        },
    );
    for p in 0..2 {
        g.apply(p, Action::Choose(0)).unwrap();
    }
    while g.turn < 9 {
        for p in 0..2 {
            buy_timewarp_offers(&mut g, p);
            g.apply(p, Action::EndTurn).unwrap();
        }
    }
    for p in 0..2 {
        assert!(!g.players[p].stats.summoned_last_combat);
        let Some(Pending::Timewarp { options, .. }) = g.players[p].pending.last() else {
            panic!()
        };
        assert!(options.iter().all(|(it, _)| !matches!(
            db().get(it.card()).id.as_str(),
            "BG34_PreMadeChamp_004" | "BG34_Giant_595"
        )));
    }
}

#[test]
fn duplicate_sous_chef_stickers_each_add_a_hero_power_use() {
    let mut g = game(370224);
    g.players[0].set_hero_power(0, cid("PRE15_136100"));
    g.players[0].gold = 10;
    let sticker = cid("BG35_MagicItem_801");
    g.players[0].trinkets.extend([sticker, sticker]);
    for _ in 0..3 {
        g.apply(0, Action::HeroPower(0)).unwrap();
        if !g.players[0].pending.is_empty() {
            g.apply(0, Action::Choose(0)).unwrap();
        }
    }
    assert!(!g.legal_mask(0)[Action::HeroPower(0).encode()]);
}

fn sea_dragon_game(seed: u64) -> Game {
    let mut game = Game::new(
        seed,
        RulesConfig {
            num_players: 2,
            hero_pool: vec!["TB_BaconShop_HERO_34".into()],
            lobby_types: vec!["PIRATE".into(), "DRAGON".into()],
            ..RulesConfig::hsrl()
        },
    );
    for seat in 0..2 {
        game.apply(seat, Action::Choose(0)).unwrap();
    }
    game.turn = 10;
    game.players[0].tier = 5;
    game.players[0].gold = 0;
    game
}

fn sea_dragon_action(game: &Game) -> Action {
    use taverngym::strategy::season15::{Approach, choose};
    let action = choose(game, 0, Approach::SeaDragon).unwrap();
    assert!(game.legal_mask(0)[action.encode()]);
    action
}

#[test]
fn sea_dragon_deploys_evoker_before_cash_and_retains_the_combat_growth() {
    use taverngym::strategy::season15::sea_dragon_formed;
    let mut game = sea_dragon_game(372410);
    set_board(
        &mut game,
        0,
        &["BG33_823", "BG33_825", "BG29_813", "BG21_015"],
    );
    set_board(&mut game, 1, &["AV_113t3t2"]);
    give(&mut game, 0, "BG33_815");
    give(&mut game, 0, "BG32_822");

    let deploy = sea_dragon_action(&game);
    assert!(matches!(deploy, Action::Play { hand: 1, .. }));
    game.apply(0, deploy).unwrap();
    assert!(sea_dragon_formed(&game.players[0]));
    assert_eq!(sea_dragon_action(&game), Action::Play { hand: 0, pos: 0 });
    game.apply(0, Action::Play { hand: 0, pos: 0 }).unwrap();
    assert_eq!(game.players[0].gold, 4);
    let ix = game.players[0]
        .board
        .iter()
        .position(|m| m.card == cid("BG32_822"))
        .unwrap();
    assert_eq!(game.players[0].board[ix].counter, 2);
    let before = game.players[0].board[ix].atk;
    fight(&mut game);
    assert_eq!(game.players[0].board[ix].atk, before + 6);
}

#[test]
fn sea_dragon_holds_wealth_bounty_until_privateer_is_on_the_board() {
    let mut game = sea_dragon_game(372411);
    set_board(&mut game, 0, &["BG33_823", "BG32_822", "BG29_813"]);
    give(&mut game, 0, "BG33_815");
    give(&mut game, 0, "BG33_825_G");
    let first = sea_dragon_action(&game);
    assert!(matches!(first, Action::Play { hand: 1, .. }));
    game.apply(0, first).unwrap();
    game.apply(0, sea_dragon_action(&game)).unwrap();
    assert_eq!(game.players[0].gold, 6);
    let evoker = game.players[0]
        .board
        .iter()
        .find(|m| m.card == cid("BG32_822"))
        .unwrap();
    assert_eq!(evoker.counter, 3);
}

#[test]
fn sea_dragon_prefers_the_global_poet_in_timewarp() {
    let mut game = sea_dragon_game(372412);
    set_board(
        &mut game,
        0,
        &["BG33_823", "BG33_825", "BG32_822", "BG21_015", "BG29_813"],
    );
    let poet = minion(&mut game, 0, "BG34_Giant_314");
    let economy = minion(&mut game, 0, "BG34_Giant_604");
    game.players[0].pending.push(Pending::Timewarp {
        major: true,
        chronum: 1,
        options: vec![(Item::Minion(economy), 1), (Item::Minion(poet), 1)],
    });
    assert_eq!(sea_dragon_action(&game), Action::Choose(1));
}

#[test]
fn sea_dragon_rotates_a_disposable_piece_and_keeps_the_four_core_cards() {
    let mut game = sea_dragon_game(372413);
    set_board(
        &mut game,
        0,
        &[
            "BG33_823", "BG33_825", "BG32_822", "BG29_813", "BG21_015", "BG33_826", "BG36_098",
        ],
    );
    give(&mut game, 0, "BG33_821");
    assert_eq!(sea_dragon_action(&game), Action::Sell(6));
    game.apply(0, Action::Sell(6)).unwrap();
    assert!(matches!(sea_dragon_action(&game), Action::Play { .. }));
}

#[test]
fn sea_dragon_has_normal_tempo_outside_the_both_tribes_lobby() {
    use taverngym::strategy::season15::{Approach, choose};
    let mut game = sea_dragon_game(372414);
    game.lobby_races = Races(game.lobby_races.0 & !Races::DRAGON.0);
    game.players[0].gold = 8;
    give(&mut game, 0, "BG33_823");
    for _ in 0..50 {
        if !game.needs_action(0) {
            break;
        }
        let actual = sea_dragon_action(&game);
        assert_eq!(Some(actual), choose(&game, 0, Approach::Tempo));
        game.apply(0, actual).unwrap();
    }
}

#[test]
fn sea_dragon_gardener_converts_minion_rotation_into_tavern_spells() {
    use taverngym::content::is_tavern_spell_instance;
    let mut game = sea_dragon_game(372415);
    game.lobby_races = game.lobby_races.union(Races::MURLOC);
    set_board(&mut game, 0, &["BG33_823", "BG33_825", "BG32_822"]);
    give(&mut game, 0, "BG21_015");
    give(&mut game, 0, "PRE15_134555");
    give(&mut game, 0, "BG33_826");
    let first = sea_dragon_action(&game);
    assert!(matches!(first, Action::Play { hand: 1, .. }));
    game.apply(0, first).unwrap();
    for _ in 0..2 {
        let action = sea_dragon_action(&game);
        assert!(matches!(action, Action::Play { .. }));
        game.apply(0, action).unwrap();
    }
    // Gardeners only count subsequent plays. Leave room for the third one.
    assert!(!game.players[0].hand.iter().any(|h| {
        matches!(h.item, Item::Spell { card, data } if is_tavern_spell_instance(card, data))
    }));
    give(&mut game, 0, "BG25_010");
    let third = sea_dragon_action(&game);
    assert!(matches!(third, Action::Play { .. }));
    game.apply(0, third).unwrap();
    assert!(game.players[0].hand.iter().any(|h| {
        matches!(h.item, Item::Spell { card, data } if is_tavern_spell_instance(card, data))
    }));
}

#[test]
fn sea_dragon_spends_a_short_action_budget_on_existing_cards() {
    let mut game = sea_dragon_game(372416);
    set_board(
        &mut game,
        0,
        &["BG33_823", "BG33_825", "BG32_822", "BG29_813"],
    );
    game.players[0].tier = 6;
    game.players[0].gold = 10;
    game.players[0].actions_this_turn = game.action_cap_of(0) - 4;
    game.players[0].shop.clear();
    give(&mut game, 0, "BG33_815");
    assert!(game.legal_mask(0)[Action::Refresh.encode()]);
    let action = sea_dragon_action(&game);
    assert_eq!(action, Action::Play { hand: 0, pos: 0 });
    game.apply(0, action).unwrap();
    assert_eq!(sea_dragon_action(&game), Action::EndTurn);
}

#[test]
fn sea_dragon_deploys_brann_before_bounty_battlecries() {
    use taverngym::content::is_bounty;
    let mut game = sea_dragon_game(372417);
    set_board(&mut game, 0, &["BG33_823", "BG33_825", "BG29_813"]);
    give(&mut game, 0, "BG33_821");
    give(&mut game, 0, "BG_LOE_077");
    let action = sea_dragon_action(&game);
    assert!(matches!(action, Action::Play { hand: 1, .. }));
    game.apply(0, action).unwrap();
    let action = sea_dragon_action(&game);
    assert!(matches!(action, Action::Play { hand: 0, .. }));
    game.apply(0, action).unwrap();
    assert_eq!(
        game.players[0]
            .hand
            .iter()
            .filter(|h| is_bounty(h.item.card()))
            .count(),
        2
    );
}

#[test]
fn sea_dragon_restarts_with_a_real_sale_return_after_a_loss() {
    let mut game = sea_dragon_game(372418);
    set_board(
        &mut game,
        0,
        &[
            "BG33_823",
            "BG33_825",
            "BG32_822",
            "BG29_813",
            "BG21_015",
            "BG_LOE_077",
            "BG24_018",
        ],
    );
    game.players[0].stats.lost_last = true;
    assert_eq!(sea_dragon_action(&game), Action::Sell(6));
    game.apply(0, Action::Sell(6)).unwrap();
    assert_eq!(game.players[0].gold, 5);
}

#[test]
fn sea_dragon_spends_last_gold_if_it_completes_a_rogers_payout() {
    use taverngym::content::is_bounty;
    let mut game = sea_dragon_game(372419);
    set_board(
        &mut game,
        0,
        &["BG33_823", "BG33_825", "BG32_822", "BG29_813"],
    );
    game.players[0].tier = 6;
    game.players[0].board[0].counter = 9;
    game.players[0].gold = 1;
    game.players[0].shop.clear();
    assert_eq!(game.refresh_price(0), 1);
    assert_eq!(sea_dragon_action(&game), Action::Refresh);
    game.apply(0, Action::Refresh).unwrap();
    assert_eq!(game.players[0].stats.gold_spent_turn, 1);
    assert!(
        game.players[0]
            .hand
            .iter()
            .any(|h| is_bounty(h.item.card()))
    );
}

#[test]
fn sea_dragon_sells_a_pursuer_for_cheap_bounties_even_with_board_space() {
    use taverngym::content::is_bounty;
    let mut game = sea_dragon_game(372420);
    set_board(
        &mut game,
        0,
        &[
            "BG33_823",
            "BG33_825",
            "BG32_822",
            "BG29_813",
            "PRE15_135705",
        ],
    );
    game.players[0].gold = 1;
    game.players[0].shop.clear();
    assert_eq!(sea_dragon_action(&game), Action::Sell(4));
    game.apply(0, Action::Sell(4)).unwrap();
    assert_eq!(game.players[0].gold, 2);
    assert_eq!(game.players[0].stats.gold_spent_turn, 0);
    let bargains: Vec<_> = game.players[0]
        .shop
        .iter()
        .enumerate()
        .filter(|(_, s)| s.price == Some(1) && is_bounty(s.item.card()))
        .map(|(i, _)| i)
        .collect();
    assert_eq!(bargains.len(), 2);
    let action = sea_dragon_action(&game);
    assert!(matches!(action, Action::Buy(i) if bargains.contains(&i)));
}

#[test]
fn sea_dragon_buys_a_visible_core_before_rerolling_with_a_pursuer() {
    use taverngym::state::ShopSlot;
    let mut game = sea_dragon_game(372421);
    set_board(
        &mut game,
        0,
        &[
            "BG33_823",
            "BG33_825",
            "BG32_822",
            "BG21_015",
            "PRE15_135705",
        ],
    );
    game.players[0].gold = 5;
    let poet = minion(&mut game, 0, "BG29_813");
    game.players[0].shop = vec![ShopSlot::new(poet.eid, Item::Minion(poet))];
    assert_eq!(sea_dragon_action(&game), Action::Buy(0));
}

#[test]
fn sea_dragon_two_evokers_and_two_poets_cover_all_four_dragons() {
    use taverngym::strategy::season15::{sea_dragon_formed, sea_dragon_growth};
    let mut game = sea_dragon_game(372510);
    set_board(
        &mut game,
        0,
        &[
            "BG32_822",
            "BG29_813_G",
            "BG29_813",
            "BG32_822",
            "BG33_823",
            "BG33_825",
        ],
    );
    set_board(&mut game, 1, &["AV_113t3t2"]);
    game.players[0].board[0].counter = 9;
    game.players[0].board[3].counter = 12;
    assert!(sea_dragon_formed(&game.players[0]));
    assert_eq!(sea_dragon_growth(&game.players[0]), (4, 276));
    let original = stats(&game, 0);
    fight(&mut game);
    for (i, gain) in [92, 46, 92, 46, 0, 0].into_iter().enumerate() {
        assert_eq!(
            stats(&game, 0)[i],
            (original[i].0 + gain, original[i].1 + gain)
        );
    }
}

#[test]
fn sea_dragon_more_poets_extend_coverage_and_overlaps_use_the_highest_multiplier() {
    use taverngym::strategy::season15::sea_dragon_growth;
    let mut game = sea_dragon_game(372511);
    set_board(
        &mut game,
        0,
        &[
            "BG29_813_G",
            "BG32_822",
            "BG29_813_G",
            "BG34_Giant_314",
            "BG28_595",
            "BG33_823",
        ],
    );
    set_board(&mut game, 1, &["AV_113t3t2"]);
    game.players[0].board[1].counter = 18;
    assert_eq!(sea_dragon_growth(&game.players[0]), (5, 266));
    let before = stats(&game, 0)[1];
    fight(&mut game);
    assert_eq!(stats(&game, 0)[1], (before.0 + 76, before.1 + 76));
}

#[test]
fn sea_dragon_goldenizes_the_poet_with_the_live_dragon_neighbors() {
    let mut game = sea_dragon_game(372512);
    set_board(
        &mut game,
        0,
        &[
            "BG32_822", "BG29_813", "BG32_822", "BG33_823", "BG29_813", "BG33_825",
        ],
    );
    game.players[0].board[0].counter = 28;
    give(&mut game, 0, "EBG_Spell_017");
    assert_eq!(sea_dragon_action(&game), Action::Play { hand: 0, pos: 0 });
    game.apply(0, Action::Play { hand: 0, pos: 0 }).unwrap();
    let action = sea_dragon_action(&game);
    game.apply(0, action).unwrap();
    assert!(game.players[0].board[1].golden);
    assert!(!game.players[0].board[4].golden);
}

#[test]
fn sea_dragon_rush_prioritizes_a_legal_turn_six_upgrade() {
    use taverngym::strategy::season15::{Approach, choose};
    let mut game = sea_dragon_game(372513);
    game.turn = 6;
    game.players[0].tier = 3;
    game.players[0].upgrade_cost = 6;
    game.players[0].gold = 6;
    set_board(&mut game, 0, &["BG33_822", "BG21_015", "BG29_813"]);
    assert!(game.legal_mask(0)[Action::Upgrade.encode()]);
    assert_eq!(
        choose(&game, 0, Approach::SeaDragonRush),
        Some(Action::Upgrade)
    );
    assert_eq!(
        choose(&game, 0, Approach::WarpedEmpire),
        Some(Action::Upgrade)
    );
    assert_ne!(choose(&game, 0, Approach::SeaDragon), Some(Action::Upgrade));
}

#[test]
fn sea_dragon_places_a_second_evoker_to_complete_the_two_poet_chain() {
    use taverngym::strategy::season15::sea_dragon_growth;
    let mut game = sea_dragon_game(372514);
    set_board(
        &mut game,
        0,
        &["BG33_823", "BG32_822", "BG29_813", "BG29_813_G", "BG33_825"],
    );
    give(&mut game, 0, "BG32_822");
    let action = sea_dragon_action(&game);
    assert_eq!(action, Action::Play { hand: 0, pos: 4 });
    game.apply(0, action).unwrap();
    assert_eq!(sea_dragon_growth(&game.players[0]), (4, 24));
}

#[test]
fn tichondrius_improves_by_its_base_once_per_end_of_turn_trigger() {
    for (tich, aura, progress, amount) in [
        ("BG26_523", None, 1, 4),
        ("BG26_523", Some("BG26_ICC_901"), 2, 6),
        ("BG26_523", Some("BG26_ICC_901_G"), 3, 8),
        ("BG26_523_G", None, 2, 8),
        ("BG26_523_G", Some("BG26_ICC_901_G"), 6, 16),
    ] {
        let mut game = sea_dragon_game(372610);
        let mut board = vec![tich, "BG32_873"];
        board.extend(aura);
        set_board(&mut game, 0, &board);
        let before = stats(&game, 0);
        game.apply(0, Action::EndTurn).unwrap();
        assert_eq!(
            stats(&game, 0),
            before,
            "improving raises the next damage bonus"
        );
        assert_eq!(game.players[0].board[0].counter, progress);
        let initial_hp = game.players[0].health + game.players[0].armor;
        game.with_recruit(0, |c| c.hero_damage(0, 3));
        assert_eq!(game.players[0].health + game.players[0].armor, initial_hp);
        assert_eq!(
            stats(&game, 0)[1],
            (before[1].0 + amount, before[1].1 + amount)
        );
    }
}

#[test]
fn tichondrius_keeps_earned_growth_when_tripled_or_goldenized() {
    let mut game = sea_dragon_game(372611);
    set_board(&mut game, 0, &["BG26_523", "BG26_523", "BG32_873"]);
    game.players[0].board[0].counter = 2;
    game.players[0].board[1].counter = 3;
    give(&mut game, 0, "BG26_523");
    let golden = game.players[0].hand[0].item.as_minion().unwrap();
    assert_eq!(golden.card, cid("BG26_523_G"));
    assert_eq!(golden.counter, 5);
    play_last(&mut game, 0);
    let before = stats(&game, 0)[0];
    game.with_recruit(0, |c| c.hero_damage(0, 1));
    assert_eq!(stats(&game, 0)[0], (before.0 + 14, before.1 + 14));

    let mut game = sea_dragon_game(372612);
    set_board(&mut game, 0, &["BG26_523", "BG32_873"]);
    game.players[0].board[0].counter = 3;
    give(&mut game, 0, "BG34_Treasure_955");
    cast_on(&mut game, 0, 0);
    assert!(game.players[0].board[0].golden);
    assert_eq!(game.players[0].board[0].counter, 3);
    let text = taverngym::debug::view(&game, 0).to_string();
    assert!(text.contains("Demons +10/+10"));
}

#[test]
fn dream_inquisitor_repeats_damage_and_buff_as_separate_events_before_consumption() {
    use taverngym::state::ShopSlot;

    for (judge, events_per_cast) in [("BG32_892", 1), ("BG32_892_G", 2)] {
        let mut game = sea_dragon_game(372613);
        game.cfg.record_log = true;
        set_board(
            &mut game,
            0,
            &["BG31_871", judge, "BG32_873", "BG26_523", "BG33_825"],
        );
        let mut first = minion(&mut game, 0, "BGS_004");
        first.set_stats(10, 10);
        let mut second = minion(&mut game, 0, "BGS_004");
        second.set_stats(10, 10);
        game.players[0].shop = vec![
            ShopSlot::new(first.eid, Item::Minion(first)),
            ShopSlot::new(second.eid, Item::Minion(second)),
        ];
        let expected_damage = 2 * events_per_cast;
        let initial_hp = game.players[0].health + game.players[0].armor;
        give(&mut game, 0, "BG33_815");
        play_last(&mut game, 0);
        let p = &game.players[0];
        assert_eq!(p.gold, 4);
        assert_eq!(p.stats.tavern_spells_cast_turn, 2);
        assert_eq!(p.stats.damage_taken_outside_combat, expected_damage);
        assert_eq!(p.health + p.armor, initial_hp);
        assert_eq!(p.tavern_turn_health, expected_damage);
        assert!(p.shop.is_empty());
        let meals: Vec<_> = game
            .log
            .iter()
            .filter(|line| line.contains("consumes"))
            .collect();
        assert_eq!(meals.len(), 2);
        assert!(meals[0].ends_with(&format!(
            "({}/{})",
            10 + events_per_cast,
            10 + events_per_cast
        )));
        assert!(meals[1].ends_with(&format!(
            "({}/{})",
            10 + expected_damage,
            10 + expected_damage
        )));
    }
}

#[test]
fn timewarped_nether_construct_doubles_or_triples_the_visible_tavern() {
    use taverngym::state::ShopSlot;

    for (construct, factor) in [("PRE15_135898", 2), ("PRE15_135898_G", 3)] {
        let mut game = sea_dragon_game(372614);
        set_board(&mut game, 0, &[construct]);
        game.players[0].gold = 1;
        let mut minion = minion(&mut game, 0, "BGS_004");
        minion.set_stats(10, 13);
        game.players[0].shop = vec![ShopSlot::new(minion.eid, Item::Minion(minion))];
        game.apply(0, Action::Activate(0)).unwrap();
        let minion = game.players[0].shop[0].item.as_minion().unwrap();
        assert_eq!((minion.atk, minion.max_hp), (10 * factor, 13 * factor));
    }
}

#[test]
fn permanent_growth_adds_up_but_scouts_keep_the_highest_tier_progress() {
    for (id, progress) in [
        ("BG24_003", 5),
        ("BG32_822", 5),
        ("PRE15_136346", 5),
        ("PRE15_134549", 5),
        ("PRE15_136137", 5),
        ("PRE15_135906", 5),
        ("BG34_Giant_319", 5),
        ("PRE15_135968", 3),
    ] {
        let mut game = sea_dragon_game(372615);
        set_board(&mut game, 0, &[id, id]);
        game.players[0].board[0].counter = 2;
        game.players[0].board[1].counter = 3;
        give(&mut game, 0, id);
        let minion = game.players[0].hand[0].item.as_minion().unwrap();
        assert!(minion.golden, "{id}");
        assert_eq!(minion.counter, progress, "{id}");
    }
}

#[test]
fn other_end_of_turn_improvements_also_use_their_own_base_amount() {
    for (id, target, atk, hp) in [
        ("BG24_003", "BG28_595", 6, 3),
        ("BG24_003_G", "BG28_595", 8, 4),
        ("PRE15_136346", "BG32_873", 12, 9),
        ("PRE15_136346_G", "BG32_873", 16, 12),
    ] {
        let mut game = sea_dragon_game(372616);
        set_board(&mut game, 0, &[id, target]);
        game.players[0].board[0].counter = 2;
        let initial = stats(&game, 0)[1];
        game.apply(0, Action::EndTurn).unwrap();
        assert_eq!(
            stats(&game, 0)[1],
            (initial.0 + atk, initial.1 + hp),
            "{id}"
        );
    }
}

#[test]
fn timewarped_sergeant_uses_permanent_progress_when_its_deathrattle_is_triggered_alive() {
    let mut game = sea_dragon_game(372617);
    set_board(&mut game, 0, &["PRE15_135906", "BG32_873"]);
    game.players[0].board[0].counter = 2;
    let eid = game.players[0].board[0].eid;
    let before = stats(&game, 0);
    game.with_recruit(0, |c| c.trigger_deathrattles(0, eid));
    assert_eq!(stats(&game, 0), [before[0], (before[1].0, before[1].1 + 9)]);
    game.with_recruit(0, |c| {
        c.destroy(eid);
        c.resolve_deaths();
    });
    assert_eq!(stats(&game, 0), [(before[1].0, before[1].1 + 18)]);
}

#[test]
fn fodder_queue_does_not_wrap_during_a_bounty_chain() {
    let mut g = game(372430);
    set_board(&mut g, 0, &["PRE15_136435_G", "BG33_825_G", "BG26_174"]);
    g.players[0].fodder_queue = vec![252];
    give(&mut g, 0, "BG33_815");
    play_last(&mut g, 0);
    assert_eq!(g.players[0].stats.tavern_spells_cast_turn, 3);
    assert_eq!(g.players[0].fodder_queue, vec![255]);

    g.players[0].gold = 8;
    let before: i32 = g.players[0].board.iter().map(|m| m.atk).sum();
    g.apply(0, Action::Refresh).unwrap();
    assert!(g.players[0].fodder_queue.is_empty());
    assert!(g.players[0].board.iter().map(|m| m.atk).sum::<i32>() > before);
}

#[test]
fn excess_attack_damage_uses_the_resilient_defenders_reduced_hit() {
    let mut g = game(372431);
    set_board(&mut g, 0, &["BGS_126"]);
    set_board(&mut g, 1, &["BG26_174", "BG26_174"]);
    let attacker = g.players[0].board[0].eid;
    let defender = g.players[1].board[0].eid;
    let neighbor = g.players[1].board[1].eid;
    g.players[0].board[0].atk = 9;
    g.players[1].board[0].give(Kw::RESILIENT);
    g.players[1].board[0].hp = 3;
    let before = g.players[1].board[1].hp;
    let mut c = combat_ctx(&mut g);
    taverngym::combat::do_attack(&mut c, 0, attacker, defender);
    assert_eq!(c.minion(neighbor).unwrap().hp, before - 2);
}

#[test]
fn timewarped_devourer_can_eat_a_friendly_non_demon() {
    let mut g = game(372432);
    set_board(&mut g, 0, &["BG34_Giant_583", "BGS_004"]);
    g.players[0].gold = 0;
    let before = stats(&g, 0);
    g.apply(0, Action::Activate(0)).unwrap();
    g.apply(0, Action::Choose(0)).unwrap();
    assert_eq!(
        stats(&g, 0),
        vec![(before[0].0 + before[1].0, before[0].1 + before[1].1)]
    );
    assert_eq!(g.players[0].gold, 3);
}

fn pirate_demon_game(seed: u64) -> Game {
    let mut game = sea_dragon_game(seed);
    game.lobby_races = Races::PIRATE.union(Races::DEMON);
    game.players[0].shop.clear();
    game
}

fn pirate_demon_action(game: &Game) -> Action {
    use taverngym::strategy::season15::{Approach, choose};
    let action = choose(game, 0, Approach::PirateDemon).unwrap();
    assert!(game.legal_mask(0)[action.encode()]);
    action
}

#[test]
fn pirate_demon_rewind_and_privateer_enter_before_the_first_bounty() {
    use taverngym::strategy::season15::pirate_demon_formation;
    let mut g = pirate_demon_game(372433);
    set_board(&mut g, 0, &["BG33_823", "BG32_892", "BG26_523"]);
    g.players[0].health = 8;
    g.players[0].armor = 0;
    give(&mut g, 0, "BG33_815");
    give(&mut g, 0, "BG32_873");
    give(&mut g, 0, "BG33_825_G");
    for expected_hand in [1, 1, 0] {
        let a = pirate_demon_action(&g);
        assert!(matches!(a, Action::Play { hand, .. } if hand == expected_hand));
        g.apply(0, a).unwrap();
    }
    assert_eq!(g.players[0].health, 8);
    assert_eq!(g.players[0].gold, 6);
    assert_eq!(g.players[0].stats.damage_taken_outside_combat, 3);
    assert_eq!(
        pirate_demon_formation(&g.players[0]),
        Some("pirate_demon_self_damage")
    );
}

#[test]
fn pirate_demon_uses_a_rewound_refresh_to_feed_at_zero_gold() {
    let mut g = pirate_demon_game(372434);
    set_board(&mut g, 0, &["BG32_873", "BG26_524", "BG26_523"]);
    g.players[0].board[1].counter = 2;
    g.players[0].health = 7;
    g.players[0].armor = 0;
    g.players[0].fodder_queue = vec![5];
    assert_eq!(pirate_demon_action(&g), Action::Refresh);
    g.apply(0, Action::Refresh).unwrap();
    assert!(g.players[0].fodder_queue.is_empty());
    assert_eq!(g.players[0].health, 7);
    assert_eq!(g.players[0].stats.damage_taken_outside_combat, 1);
}

#[test]
fn pirate_demon_avoids_unrewound_damage_and_keeps_the_last_rewinder() {
    let mut g = pirate_demon_game(372435);
    set_board(&mut g, 0, &["BGS_004"]);
    g.players[0].health = 1;
    g.players[0].armor = 0;
    give(&mut g, 0, "BG26_525");
    assert_eq!(pirate_demon_action(&g), Action::EndTurn);

    g.players[0].hand.clear();
    set_board(&mut g, 0, &["BG32_892", "BG33_825_G"]);
    give(&mut g, 0, "BG33_815");
    let a = pirate_demon_action(&g);
    assert_eq!(a, Action::Sell(0));
    g.apply(0, a).unwrap();
    g.apply(0, pirate_demon_action(&g)).unwrap();
    assert_eq!(g.players[0].gold, 7);

    set_board(
        &mut g,
        0,
        &["BG26_174", "BG32_892", "BG34_Giant_583", "BG33_823"],
    );
    let devourer = g.players[0].board[2].eid;
    let rewind = g.players[0].board[0].eid;
    assert_ne!(pirate_demon_action(&g), Action::Activate(2));
    assert!(g.players[0].board.iter().any(|m| m.eid == rewind));
    assert!(g.players[0].board.iter().any(|m| m.eid == devourer));
}

#[test]
fn pirate_demon_makes_room_for_rogers_before_spending_the_bounty() {
    use taverngym::state::ShopSlot;
    let mut g = pirate_demon_game(372436);
    set_board(
        &mut g,
        0,
        &[
            "BG32_873", "BG33_825", "BG31_871", "BG32_892", "BG26_523", "BG29_140", "BG26_174",
        ],
    );
    g.players[0].tier = 6;
    g.players[0].gold = 3;
    let rogers = minion(&mut g, 0, "BG33_823");
    g.players[0].shop = vec![ShopSlot::new(rogers.eid, Item::Minion(rogers))];
    give(&mut g, 0, "BG33_811");
    assert_eq!(pirate_demon_action(&g), Action::Buy(0));
    g.apply(0, Action::Buy(0)).unwrap();
    let a = pirate_demon_action(&g);
    assert!(matches!(a, Action::Sell(5 | 6)));
    g.apply(0, a).unwrap();
    let a = pirate_demon_action(&g);
    assert!(matches!(a, Action::Play { hand: 1, .. }));
    g.apply(0, a).unwrap();
    assert!(taverngym::strategy::season15::pirate_demon_formation(&g.players[0]).is_some());
}

#[test]
fn pirate_demon_keeps_early_drakkari_with_a_growing_tichondrius() {
    let mut g = pirate_demon_game(372437);
    set_board(&mut g, 0, &["BG26_523", "BG32_873", "BG32_892"]);
    let candidates = [
        minion(&mut g, 0, "BG26_ICC_901"),
        minion(&mut g, 0, "BG29_140"),
    ];
    g.players[0].pending.push(Pending::Discover {
        source: cid("BG28_882"),
        options: candidates.into_iter().map(Item::Minion).collect(),
    });
    assert_eq!(pirate_demon_action(&g), Action::Choose(0));
}

fn buy_timewarp_offers(game: &mut Game, player: usize) {
    while matches!(
        game.players[player].pending.last(),
        Some(Pending::Timewarp { .. })
    ) {
        let purchase = Action::decode(game.legal_actions(player)[0]).unwrap();
        game.apply(player, purchase).unwrap();
    }
}
