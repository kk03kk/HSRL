mod common;

use common::*;

const SKELETON: &str = "BG_ICC_026t";

#[test]
fn season15_venomous_cleave_only_destroys_its_primary_target() {
    let mut g = game(8);
    set_board(&mut g, 0, &[SKELETON]);
    set_board(&mut g, 1, &[SKELETON; 3]);
    let attacker = &mut g.players[0].board[0];
    attacker.set_stats(7, 50);
    attacker.give(Kw::CLEAVE.union(Kw::VENOMOUS));
    for minion in &mut g.players[1].board {
        minion.set_stats(1, 50);
    }
    g.players[1].board[2].give(Kw::RESILIENT);

    let mut c = combat_ctx(&mut g);
    let (a, d) = (c.boards[0][0].eid, c.boards[1][1].eid);
    taverngym::combat::do_attack(&mut c, 0, a, d);
    assert_eq!(c.boards[0][0].hp, 49);
    assert_eq!(c.boards[1][0].hp, 43);
    if taverngym::config::SEASON15 {
        assert_eq!(c.boards[1][2].hp, 46);
        assert!(!c.boards[1][0].destroyed && !c.boards[1][2].destroyed);
    } else {
        assert_eq!(c.boards[1][2].hp, 43);
        assert!(c.boards[1][0].destroyed && c.boards[1][2].destroyed);
    }
    assert!(c.boards[1][1].destroyed);
    assert!(!c.boards[0][0].has(Kw::VENOMOUS));
}

#[cfg(feature = "season15")]
#[test]
fn shielded_primary_and_immune_collateral_preserve_venomous_for_the_next_hit() {
    let mut g = game(9);
    set_board(&mut g, 0, &[SKELETON]);
    set_board(&mut g, 1, &[SKELETON; 3]);
    let attacker = &mut g.players[0].board[0];
    attacker.set_stats(9, 50);
    attacker.give(Kw::CLEAVE.union(Kw::VENOMOUS));
    for minion in &mut g.players[1].board {
        minion.set_stats(5, 50);
    }
    g.players[1].board[0].give(Kw::RESILIENT);
    g.players[1].board[1].give(Kw::DIVINE_SHIELD);
    g.players[1].board[2].give(Kw::IMMUNE);

    let mut c = combat_ctx(&mut g);
    let (a, d) = (c.boards[0][0].eid, c.boards[1][1].eid);
    taverngym::combat::do_attack(&mut c, 0, a, d);
    assert_eq!(c.boards[1][0].hp, 45);
    assert_eq!(c.boards[1][1].hp, 50);
    assert_eq!(c.boards[1][2].hp, 50);
    assert!(c.boards[1].iter().all(|m| !m.destroyed));
    assert!(!c.boards[1][1].has(Kw::DIVINE_SHIELD));
    assert!(c.boards[0][0].has(Kw::VENOMOUS));
    taverngym::combat::do_attack(&mut c, 0, a, d);
    assert!(c.boards[1][1].destroyed);
    assert!(!c.boards[0][0].has(Kw::VENOMOUS));
}

#[cfg(feature = "season15")]
#[test]
fn talent_scout_can_be_played_without_a_buddy_to_target() {
    let mut g = game(14);
    set_board(&mut g, 0, &[]);
    g.players[0].shop.clear();
    give(&mut g, 0, "BG25_HERO_105_Buddy");
    let action = Action::Play { hand: 0, pos: 0 };
    assert!(g.legal_mask(0)[action.encode()]);
    g.apply(0, action).unwrap();
    assert!(g.players[0].pending.is_empty());
    assert_eq!(g.players[0].board[0].card, cid("BG25_HERO_105_Buddy"));
}

#[cfg(feature = "season15")]
#[test]
fn timewarp_costs_follow_the_published_patch() {
    for (name, cost) in [
        ("BG34_Giant_209", 2),
        ("BG34_Giant_362", 2),
        ("BG34_Giant_608", 1),
        ("BG34_Giant_618", 1),
    ] {
        let card = cid(name);
        assert_eq!(db().get(card).cost, cost, "{name}");
        assert_eq!(db().get(db().golden_of(card)).cost, cost, "{name}");
    }
}

#[cfg(feature = "season15")]
#[test]
fn timewarped_tour_group_requires_a_tier_on_the_played_card() {
    let mut g = game(19);
    set_board(&mut g, 0, &["PRE15_136143", "BGS_039"]);
    let before = g.players[0].board[0].atk;
    give(&mut g, 0, "BG20_GEM");
    cast_on(&mut g, 0, 1);
    assert_eq!(g.players[0].board[0].atk, before);
    give(&mut g, 0, "BGS_039");
    play_last(&mut g, 0);
    assert_eq!(g.players[0].board[0].atk, before + 2);
}

#[cfg(feature = "season15")]
#[test]
fn bloodfin_scholar_copies_the_leftmost_spells_instance_bonus() {
    let mut g = game(110);
    set_board(&mut g, 0, &["PRE15_135479", "PRE15_134557_G"]);
    let enhanced = give(&mut g, 0, "BG28_168");
    let plain = give(&mut g, 0, "BG28_168");
    g.apply(0, Action::Activate(0)).unwrap();
    g.apply(0, Action::Choose(0)).unwrap();
    let before = stats(&g, 0);
    g.apply(0, Action::EndTurn).unwrap();
    assert_eq!(
        stats(&g, 0),
        before
            .iter()
            .map(|(a, h)| (a + 8, h + 8))
            .collect::<Vec<_>>()
    );
    assert_eq!(
        g.players[0]
            .hand
            .iter()
            .map(|h| (h.hid, h.spell_bonus))
            .collect::<Vec<_>>(),
        [(enhanced, 3), (plain, 0)]
    );
}

#[cfg(feature = "season15")]
#[test]
fn timewarped_endurer_counts_the_physical_blood_gem_without_counting_nested_gems() {
    let mut g = game(111);
    set_board(&mut g, 0, &["PRE15_136133", "PRE15_134579", SKELETON]);
    give(&mut g, 0, "BG20_GEM");
    cast_on(&mut g, 0, 2);
    let b = &g.players[0].board;
    assert_eq!(b[0].counter, 1);
    assert!(!b[0].has(Kw::RESILIENT));
    assert!(!b[1].has(Kw::RESILIENT));
    assert!(b[2].has(Kw::RESILIENT));
    assert_eq!(b.iter().map(|m| m.gems).collect::<Vec<_>>(), [2, 0, 3]);
    g.with_recruit(0, |c| {
        let target = c.boards[0][1].eid;
        c.cast_spell(0, cid("BG20_GEM"), 0, target, 0);
    });
    assert_eq!(g.players[0].board[0].counter, 1);
}

#[cfg(feature = "season15")]
#[test]
fn timewarped_scout_improves_during_drakkari_end_of_turn() {
    let mut g = game(112);
    set_board(&mut g, 0, &["BG34_Giant_333", "BG26_ICC_901"]);
    give(&mut g, 0, "BG34_Giant_333");
    g.apply(0, Action::EndTurn).unwrap();
    assert_eq!(g.players[0].board[0].counter, 2);
    assert_eq!(g.players[0].hand[0].item.as_minion().unwrap().counter, 0);
    end_turn_all(&mut g);
    assert_eq!(g.players[0].board[0].counter, 2);
}

#[cfg(feature = "season15")]
#[test]
fn board_only_triple_waits_for_a_hand_slot_across_save_and_restore() {
    let mut g = game(121);
    set_board(&mut g, 0, &["BG26_800"; 3]);
    for _ in 0..g.cfg.hand_size {
        give(&mut g, 0, "BG28_810"); // Tavern Coin
    }
    g.cfg.triple_copies = 3;
    g.with_recruit(0, |c| c.check_triples(0));
    assert_eq!(g.players[0].board.len(), 3);
    let saved = serde_json::to_string(&g).unwrap();
    let mut restored: Game = serde_json::from_str(&saved).unwrap();
    play_last(&mut g, 0);
    play_last(&mut restored, 0);
    assert_eq!(
        serde_json::to_string(&g).unwrap(),
        serde_json::to_string(&restored).unwrap()
    );
    assert!(g.players[0].board.is_empty());
    assert_eq!(g.players[0].hand.len(), g.cfg.hand_size);
    assert_eq!(
        g.players[0].hand.last().unwrap().item.card(),
        db().golden_of(cid("BG26_800"))
    );
}

#[cfg(feature = "season15")]
#[test]
fn golden_slinger_targets_an_ungilded_murloc_and_makes_two_distinct_cards_golden() {
    let mut g = game(122);
    set_board(&mut g, 0, &["BG23_016_G", "BG27_556"]);
    let existing = g.players[0].board[0].eid;
    let second = g.players[0].board[1].eid;
    g.players[0].shop.clear();
    let tavern = g.with_recruit(0, |c| {
        let m = c.new_minion(0, cid("BGS_020"));
        let id = m.eid;
        c.g.players[0]
            .shop
            .push(taverngym::state::ShopSlot::new(id, Item::Minion(m)));
        id
    });
    give(&mut g, 0, "PRE15_135902_G");
    play_last(&mut g, 0);
    let Some(Pending::Target { options, .. }) = g.players[0].pending.last() else {
        panic!("expected a Murloc target");
    };
    assert!(!options.contains(&existing));
    assert!(options.contains(&second) && options.contains(&tavern));
    let choice = options.iter().position(|eid| *eid == tavern).unwrap();
    g.apply(0, Action::Choose(choice)).unwrap();
    assert!(g.players[0].shop[0].item.as_minion().unwrap().golden);
    assert!(g.players[0].board[1].golden);
}

#[cfg(feature = "season15")]
#[test]
fn stone_age_slab_only_affects_the_next_minion_after_activation() {
    for (card, multiplier) in [("BG34_950", 2), ("BG34_950_G", 3)] {
        let mut g = game(123);
        set_board(&mut g, 0, &[card]);
        g.players[0].gold = 20;
        for i in 0..3 {
            if i == 1 {
                assert!(g.legal_mask(0)[Action::Activate(0).encode()]);
                g.apply(0, Action::Activate(0)).unwrap();
                assert!(!g.legal_mask(0)[Action::Activate(0).encode()]);
            }
            let unit = minion(&mut g, 0, "BG26_800");
            let base = (unit.atk, unit.hp);
            let slot = taverngym::state::ShopSlot::new(unit.eid, Item::Minion(unit));
            g.players[0].shop = vec![slot];
            g.apply(0, Action::Buy(0)).unwrap();
            let m = g.players[0].hand.last().unwrap().item.as_minion().unwrap();
            let expected = if i == 1 {
                ((base.0 + 30) * multiplier, (base.1 + 30) * multiplier)
            } else {
                base
            };
            assert_eq!((m.atk, m.hp), expected);
        }
    }
}
