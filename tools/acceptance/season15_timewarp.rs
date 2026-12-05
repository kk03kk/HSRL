use std::collections::{BTreeSet, HashMap};
use taverngym::cards::{cid, db};
use taverngym::content::timewarp;
use taverngym::types::Races;
use taverngym::{Game, RulesConfig};

fn main() {
    let mut lobbies = BTreeSet::new();
    let mut frequency = [HashMap::new(), HashMap::new()];
    let mut totals = [[0; 2]; 4];
    let mut rare = [[0; 2]; 2];
    let mut issues = 0;
    for seed in 0..2048 {
        let mut g = Game::new(3_720_000 + seed, RulesConfig::hsrl());
        lobbies.insert(g.lobby_races.0);
        g.players[0].hero = Some(cid("TB_BaconShop_HERO_34"));
        g.players[0].pending.clear();
        g.players[0].set_hero_power(0, cid("TB_BaconShop_HP_035"));
        for profile in 0..4 {
            let two_powers = profile == 3;
            g.players[0].powers.truncate(1);
            if two_powers {
                g.players[0].set_hero_power(1, cid("TB_BaconShop_HP_038"));
            }
            let lobby = g.lobby_races;
            let available: Vec<_> = Races::ALL
                .iter()
                .filter(|t| lobby.intersects(*t))
                .filter_map(|t| {
                    g.universe
                        .iter()
                        .copied()
                        .find(|id| db().get(*id).races == t)
                })
                .collect();
            let cards = match profile {
                1 => vec![available[seed as usize % available.len()]; 4],
                2 => available.into_iter().take(4).collect(),
                _ => Vec::new(),
            };
            g.players[0].board = g.with_recruit(0, |c| {
                cards.into_iter().map(|id| c.new_minion(0, id)).collect()
            });
            let saved = seed % 2 != 0;
            g.players[0].chronum_saved = i32::from(saved);
            g.players[0].stats.summoned_last_combat = seed % 4 < 2;
            for major in [false, true] {
                let tier = usize::from(major);
                let offer = g.with_recruit(0, |c| timewarp::offer(c, 0, major));
                totals[profile][tier] += 1;
                let mut seen = BTreeSet::new();
                let mut powers = 0;
                let mut starcraft = 0;
                let mut valid = offer.len() == 5;
                valid &= offer.iter().filter(|(_, c)| *c == 1).count() == 3;
                valid &= offer
                    .iter()
                    .filter(|(it, _)| it.as_minion().is_some())
                    .count()
                    == 3;
                for (it, cost) in &offer {
                    let d = db().get(it.card());
                    *frequency[tier].entry(d.id.as_str()).or_insert(0) += 1;
                    valid &= seen.insert(d.cid.0)
                        && d.cost == *cost
                        && d.tier == if major { 5 } else { 3 };
                    valid &= d.tw_types.is_none() || d.tw_types.intersects(lobby);
                    powers += usize::from(
                        d.id.starts_with("BG34_HeroPowerSpell_") || d.name.starts_with("Power of "),
                    );
                    starcraft += usize::from(matches!(
                        d.id.as_str(),
                        "BG34_Giant_597" | "BG34_Giant_598" | "BG34_Treasure_994"
                    ));
                    if d.id == "PRE15_136067" {
                        rare[tier][usize::from(saved)] += 1;
                    }
                    if matches!(d.id.as_str(), "BG34_PreMadeChamp_004" | "BG34_Giant_595") {
                        valid &= g.players[0].stats.summoned_last_combat;
                    }
                    if matches!(d.id.as_str(), "BG34_Treasure_902" | "BG34_Treasure_966") {
                        valid = false;
                    }
                }
                valid &= powers == usize::from(!major && !two_powers) && starcraft <= 1;
                if !valid {
                    issues += 1;
                    if issues <= 15 {
                        eprintln!(
                            "seed={seed} profile={profile} major={major} powers={powers} offer={seen:?}"
                        );
                    }
                }
            }
        }
    }
    println!(
        "distinct_lobbies={} offers_by_profile_and_tier={totals:?} failures={issues}",
        lobbies.len()
    );
    println!(
        "distinct_card_ids={:?} rare_card_by_tier_and_saved_chronum={rare:?}",
        frequency.map(|m| m.len())
    );
    assert_eq!(issues, 0);
}
