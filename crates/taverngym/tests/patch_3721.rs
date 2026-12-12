#![cfg(feature = "season15")]

mod common;
use common::*;

#[test]
fn cthun_buffs_without_spending_gold_or_using_a_power() {
    let mut g = game(372101);
    let power = cid("TB_BaconShop_HP_104");
    assert_eq!(db().get(cid("TB_BaconShop_HERO_29")).armor, 12);
    assert_eq!(db().get(power).cost, 0);
    g.players[0].set_hero_power(0, power);
    set_board(&mut g, 0, &["BG32_822"]);
    g.players[0].gold = 0;
    for turn in [1, 2] {
        g.turn = turn;
        assert!(!g.can_hero_power(0, 0));
        let (a, h) = stats(&g, 0)[0];
        g.apply(0, Action::EndTurn).unwrap();
        assert_eq!(stats(&g, 0)[0], (a + turn as i32, h + turn as i32));
        g.players[0].ended_turn = false;
    }
}

#[test]
fn prismscale_casts_count_for_both_the_player_and_evoker() {
    for (id, count) in [("BG34_PreMadeChamp_022", 2), ("BG34_PreMadeChamp_022_G", 4)] {
        let mut g = game(372102);
        set_board(&mut g, 0, &[id, "BG32_822"]);
        g.apply(0, Action::EndTurn).unwrap();
        assert_eq!(g.players[0].stats.tavern_spells_cast, count);
        assert_eq!(g.players[0].board[1].counter, count);
    }
}

#[test]
fn thorn_witch_counts_each_gem_once_and_awards_the_mission_once() {
    let mut g = game(372103);
    set_board(&mut g, 0, &["PRE15_134585"]);
    let target = g.players[0].board[0].eid;
    g.with_recruit(0, |c| taverngym::content::gems_on(c, 0, target, 3));
    assert_eq!(g.players[0].board[0].counter, 3);
    give(&mut g, 0, "BG20_GEM");
    cast_on(&mut g, 0, 0);
    assert_eq!(g.players[0].board[0].counter, 4);
    give(&mut g, 0, "BG28_897");
    cast_on(&mut g, 0, 0);
    assert_eq!(g.players[0].board[0].counter, 5);
    let before = (g.players[0].stats.gem_atk, g.players[0].stats.gem_hp);
    g.with_recruit(0, |c| taverngym::content::gems_on(c, 0, target, 12));
    assert_eq!(g.players[0].board[0].counter, -1);
    assert_eq!(
        (g.players[0].stats.gem_atk, g.players[0].stats.gem_hp),
        if cfg!(feature = "season15") {
            (before.0 + 2, before.1 + 2)
        } else {
            (before.0 + 2, before.1 + 3)
        }
    );
}

#[test]
fn timewarped_scout_tier_seven_requires_unlock_and_gives_dark_gifts() {
    for (unlocked, tier) in [(false, 6), (true, 7)] {
        let mut g = game(372104);
        g.players[0].tier7 = unlocked;
        set_board(&mut g, 0, &["PRE15_135968"]);
        g.players[0].board[0].counter = 4;
        end_turn_all(&mut g);
        assert_eq!(g.players[0].board[0].counter, tier as i32 - 2);
        g.apply(0, Action::Sell(0)).unwrap();
        let Some(Pending::Discover { options, .. }) = g.players[0].pending.last() else {
            panic!("no Scout choices")
        };
        assert!(!options.is_empty());
        for option in options {
            let m = option.as_minion().unwrap();
            assert_eq!(m.tier, tier);
            assert!(m.attached.iter().any(|id| g.gift_universe.contains(id)));
        }
    }
}

#[test]
fn tumultuous_growth_can_be_generated_but_cannot_be_randomly_cast() {
    let mut g = game(372105);
    g.with_recruit(0, |c| {
        let only_growth = |d: &taverngym::cards::CardDef| d.id == "PRE15_136070";
        assert_eq!(c.random_spell(only_growth), Some(cid("PRE15_136070")));
        assert_eq!(c.random_spell_to_cast(only_growth), None);
    });
}

#[test]
fn putricide_reborn_creation_receives_undead_bonus_once() {
    let mut g = game(372106);
    let build = |g: &mut Game| {
        g.with_recruit(0, |c| {
            let mut template = c.new_minion(0, cid("BG25_HERO_100pt"));
            template.attached = vec![cid("BG25_005"), cid("BG_ICC_094")];
            taverngym::content::fresh_copy(c, 0, &template).unwrap()
        })
    };
    let base = build(&mut g);
    g.players[0].stats.undead_atk = 10;
    g.players[0].stats.undead_hp = 3;
    let buffed = build(&mut g);
    assert_eq!(
        (buffed.atk, buffed.max_hp),
        (base.atk + 10, base.max_hp + 3)
    );
}

#[test]
fn bounced_engineer_reactivates_only_after_turn_start() {
    for next_turn in [false, true] {
        let mut g = game(372107);
        set_board(&mut g, 0, &["PRE15_136407"]);
        g.players[0].gold = 10;
        g.apply(0, Action::Activate(0)).unwrap();
        give(&mut g, 0, "BGS_Treasures_034");
        cast_on(&mut g, 0, 0);
        if next_turn {
            end_turn_all(&mut g);
        }
        g.players[0].gold = 10;
        let hand = g.players[0]
            .hand
            .iter()
            .position(|s| s.item.card() == cid("PRE15_136407"))
            .unwrap();
        g.apply(0, Action::Play { hand, pos: 0 }).unwrap();
        assert_eq!(g.can_activate(0, 0), next_turn);
    }
}

#[test]
fn murcules_is_a_revelation_discover_with_the_normal_lobby_and_cost_filters() {
    use taverngym::content::timewarp::{discover_cards_from, offer};
    let mut g = game(372108);
    set_board(&mut g, 0, &["BG34_Giant_207", "BG34_Giant_207"]);
    let murcules = cid("BG34_Giant_207");
    for (races, expected) in [(Races::MURLOC, true), (Races::DRAGON, false)] {
        g.lobby_races = races;
        let found = g.with_recruit(0, |c| {
            let mut found = false;
            for _ in 0..120 {
                let source = Some(cid("BG34_Treasure_953"));
                found |= discover_cards_from(c, 0, false, 1, 3, true, source).contains(&murcules);
                assert!(!discover_cards_from(c, 0, false, 2, 3, true, source).contains(&murcules));
                assert!(!discover_cards_from(c, 0, false, 1, 3, true, None).contains(&murcules));
                assert!(offer(c, 0, false).iter().all(|(m, _)| m.card() != murcules));
            }
            found
        });
        assert_eq!(found, expected);
    }
}

#[test]
fn looter_replaces_only_new_minions_in_its_tier_range_and_returns_the_copy() {
    use taverngym::state::ShopSlot;
    for (id, cap) in [("PRE15_136304", 2), ("PRE15_136304_G", 3)] {
        let mut g = game(372109);
        set_board(&mut g, 0, &[id]);
        let card = cid("BG32_822");
        g.players[0].shop.clear();
        let before = g.pool.get(card);
        for (index, tier) in [1, 2, 3, 4, 1].into_iter().enumerate() {
            let mut m = minion(&mut g, 0, "BG32_822");
            m.tier = tier;
            m.pool_copies = 1;
            let mut slot = ShopSlot::new(m.eid, Item::Minion(m));
            slot.kept = index == 4;
            g.players[0].shop.push(slot);
        }
        g.with_recruit(0, |c| c.finish_refresh(0, false));
        for (index, slot) in g.players[0].shop.iter().enumerate() {
            let bounty =
                taverngym::content::BOUNTIES.contains(&db().get(slot.item.card()).id.as_str());
            assert_eq!(bounty, index < cap);
        }
        assert_eq!(g.pool.get(card), before + cap as u16);
    }
}
