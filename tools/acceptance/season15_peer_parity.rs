// Copy to crates/taverngym/tests/season15_peer_parity.rs in each pinned checkout.
mod common;
use common::*;
use taverngym::content::timewarp;
use taverngym::event::Event;

const UNIT: &str = "BG_ICC_026t";

fn named(name: &str, golden: bool) -> String {
    let card = db()
        .iter()
        .find(|c| c.name == name && c.normal.is_none() && c.is_minion())
        .unwrap();
    db().get(if golden {
        db().golden_of(card.cid)
    } else {
        card.cid
    })
    .id
    .clone()
}

fn attack(
    g: &mut Game,
    attack: i32,
    flags: Kw,
    defenders: &[(i32, i32, Kw)],
) -> (i32, Vec<(i32, bool)>) {
    set_board(g, 0, &[UNIT]);
    set_board(g, 1, &vec![UNIT; defenders.len()]);
    g.players[0].board[0].set_stats(attack, 50);
    g.players[0].board[0].give(flags);
    for (m, &(atk, hp, kw)) in g.players[1].board.iter_mut().zip(defenders) {
        m.set_stats(atk, hp);
        m.give(kw);
    }
    let mut c = combat_ctx(g);
    let (a, d) = (c.boards[0][0].eid, c.boards[1][defenders.len() / 2].eid);
    taverngym::combat::do_attack(&mut c, 0, a, d);
    (
        c.boards[0][0].hp,
        c.boards[1].iter().map(|m| (m.hp, m.destroyed)).collect(),
    )
}

#[test]
fn shared_board_cases() {
    let blank = Kw(0);
    for (seed, name, atk, flags, defenders) in [
        (1, "roundup", 7, Kw::RESILIENT, vec![(5, 50, Kw::RESILIENT)]),
        (
            8,
            "venom_cleave",
            7,
            Kw::CLEAVE.union(Kw::VENOMOUS),
            vec![(1, 50, blank), (1, 50, blank), (1, 50, Kw::RESILIENT)],
        ),
        (
            9,
            "shielded_target",
            9,
            Kw::CLEAVE.union(Kw::VENOMOUS),
            vec![
                (1, 50, Kw::RESILIENT),
                (5, 50, Kw::DIVINE_SHIELD),
                (1, 50, blank),
            ],
        ),
    ] {
        println!(
            "HSRL_PAIR {name} {:?}",
            attack(&mut game(seed), atk, flags, &defenders)
        );
    }
}

#[test]
fn identical_recruit_actions() {
    let mut g = game(15);
    let slot = give(&mut g, 0, "BG34_689");
    let before = g.players[0].hand.len();
    play_last(&mut g, 0);
    println!(
        "HSRL_PAIR blood_gem_barrage used={} before={} after={}",
        slot > 0,
        before,
        g.players[0].hand.len()
    );

    let mut g = game(110);
    set_board(
        &mut g,
        0,
        &[&named("Squirky", false), &named("Bloodfin Scholar", true)],
    );
    give(&mut g, 0, "BG28_168");
    give(&mut g, 0, "BG28_168");
    g.apply(0, Action::Activate(0)).unwrap();
    g.apply(0, Action::Choose(0)).unwrap();
    let before = stats(&g, 0);
    g.apply(0, Action::EndTurn).unwrap();
    let delta: Vec<_> = stats(&g, 0)
        .iter()
        .zip(before)
        .map(|((a, h), (x, y))| (a - x, h - y))
        .collect();
    println!(
        "HSRL_PAIR spell_copy {delta:?} hand={}",
        g.players[0].hand.len()
    );

    let mut g = game(111);
    set_board(
        &mut g,
        0,
        &[
            &named("Timewarped Endurer", false),
            &named("Voidtouched Geopriestess", false),
            UNIT,
        ],
    );
    give(&mut g, 0, "BG20_GEM");
    cast_on(&mut g, 0, 2);
    let resilient: Vec<_> = g.players[0]
        .board
        .iter()
        .map(|m| m.has(Kw::RESILIENT))
        .collect();
    let gems: Vec<_> = g.players[0].board.iter().map(|m| m.gems).collect();
    println!("HSRL_PAIR gem_chain {resilient:?} {gems:?}");

    let mut g = game(112);
    set_board(&mut g, 0, &["BG34_Giant_333", "BG26_ICC_901"]);
    give(&mut g, 0, "BG34_Giant_333");
    g.apply(0, Action::EndTurn).unwrap();
    println!(
        "HSRL_PAIR scout_end_of_turn {} {}",
        g.players[0].board[0].counter,
        g.players[0].hand[0].item.as_minion().unwrap().counter
    );

    let mut g = game(113);
    set_board(&mut g, 0, &["BG35_602"]);
    let mut gains = Vec::new();
    for _ in 0..2 {
        give(&mut g, 0, "BG26_800");
        play_last(&mut g, 0);
        gains.push(g.players[0].board.last().unwrap().atk - db().get(cid("BG26_800")).atk);
    }
    println!("HSRL_PAIR leviathan {gains:?}");

    let mut g = game(114);
    set_board(&mut g, 0, &["BG36_344", "BGS_066"]);
    let before = stats(&g, 0);
    g.players[0].stats.golden_played = 2;
    g.with_recruit(0, |c| {
        c.emit(Event::Discovered {
            side: 0,
            card: cid("BG28_168"),
            hid: 0,
        })
    });
    let delta: Vec<_> = stats(&g, 0)
        .iter()
        .zip(before)
        .map(|((a, h), (x, y))| (a - x, h - y))
        .collect();
    println!("HSRL_PAIR hooktusk {delta:?}");

    let mut g = game(115);
    let mission = named("Obsessive Artisan", false);
    set_board(&mut g, 0, &[&mission, &mission]);
    g.players[0].board[0].counter = -1;
    g.players[0].board[1].counter = 3;
    g.cfg.triple_copies = 3;
    give(&mut g, 0, &mission);
    let golden = g.players[0]
        .hand
        .iter()
        .find_map(|h| h.item.as_minion().filter(|m| m.golden))
        .unwrap();
    println!("HSRL_PAIR mission_triple {}", golden.counter);
}

#[test]
fn common_timewarp_constraints() {
    let mut bad = [0, 0];
    for seed in 0..256 {
        let mut g = game(seed);
        for major in [false, true] {
            let offer = g.with_recruit(0, |c| timewarp::offer(c, 0, major));
            let is_power = |id| {
                let card = db().get(id);
                card.id.starts_with("BG34_HeroPowerSpell_") || card.name.starts_with("Power of ")
            };
            if offer.len() != 5
                || offer.iter().filter(|(_, cost)| *cost == 1).count() != 3
                || offer
                    .iter()
                    .filter(|(item, _)| item.as_minion().is_some())
                    .count()
                    != 3
                || offer
                    .iter()
                    .filter(|(item, _)| is_power(item.card()))
                    .count()
                    != usize::from(!major)
            {
                bad[usize::from(major)] += 1;
                println!(
                    "HSRL_WARP_BAD {seed} {major} {:?}",
                    offer
                        .iter()
                        .map(|(it, c)| (&db().get(it.card()).name, c))
                        .collect::<Vec<_>>()
                );
            }
        }
    }
    println!("HSRL_PAIR timewarp_shape {bad:?} of 256 per tier");
}

#[test]
fn triple_stays_on_board_until_the_hand_has_room() {
    let mut g = game(121);
    set_board(&mut g, 0, &["BG26_800"; 3]);
    for _ in 0..g.cfg.hand_size {
        give(&mut g, 0, "BG28_810");
    }
    g.cfg.triple_copies = 3;
    g.with_recruit(0, |c| c.check_triples(0));
    let while_full = g.players[0].board.len();
    play_last(&mut g, 0);
    let golden = g.players[0].hand.last().unwrap().item.card() == db().golden_of(cid("BG26_800"));
    println!(
        "HSRL_PAIR full_hand_triple {while_full} {} {golden}",
        g.players[0].board.len()
    );
}

#[test]
fn gold_slinger_with_two_distinct_targets() {
    let mut g = game(122);
    set_board(&mut g, 0, &["BG23_016_G", "BG27_556"]);
    g.players[0].shop.clear();
    let tavern = g.with_recruit(0, |c| {
        let m = c.new_minion(0, cid("BGS_020"));
        let id = m.eid;
        c.g.players[0]
            .shop
            .push(taverngym::state::ShopSlot::new(id, Item::Minion(m)));
        id
    });
    let gold_slinger = named("Timewarped Slinger", true);
    give(&mut g, 0, &gold_slinger);
    play_last(&mut g, 0);
    let Some(Pending::Target { options, .. }) = g.players[0].pending.last() else {
        panic!("expected a Murloc target");
    };
    let choice = options.iter().position(|eid| *eid == tavern).unwrap();
    g.apply(0, Action::Choose(choice)).unwrap();
    println!(
        "HSRL_PAIR gold_slinger {} {}",
        g.players[0].shop[0].item.as_minion().unwrap().golden,
        g.players[0].board[1].golden
    );
}
