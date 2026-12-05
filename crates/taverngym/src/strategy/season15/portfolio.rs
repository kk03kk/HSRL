//! Cross-tribe recruit policy. A driver turns recurring inputs into growth; a
//! board that already produces those inputs gets priority over a speculative pivot.

use crate::Game;
use crate::cards::db;
use crate::script::{Hook, minion_has, script};
use crate::state::{Item, Minion, Pending, Player};
use crate::types::{Kw, Mech, Races};

use super::{
    attack_order, combat_power, deathrattle, economy, normal_id, pirate_demon_formation,
    sea_dragon_formed,
};

const DRAKKARI: &str = "BG26_ICC_901";
const ROAR: &str = "BG28_814";
const STORM: &str = "PRE15_136015";
const GEM: &str = "BG20_GEM";
const BRANN: &str = "BG_LOE_077";
const STRAIGHT_SHOT: &str = "BG25_016";
const LEEROY: &str = "BG23_318";
const TREASURE_GOLD: &str = "BG34_Treasure_955";
const PIRATES: Races = Races::PIRATE;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Family {
    Roar,
    Battlecry,
    Automaton,
    Shields,
    Magnet,
    Invocations,
    ShopElemental,
    Gems,
    FishCast,
    FishHand,
    Discard,
    Deity,
    Menagerie,
    Pirate,
    Demon,
    Sea,
    Wolf,
    Overflow,
}

#[derive(Clone, Copy)]
struct Recipe {
    family: Family,
    name: &'static str,
    lobby: Races,
    drivers: &'static [&'static str],
    feeds: &'static [&'static str],
}

use Family::*;
const RECIPES: &[Recipe] = &[
    Recipe {
        family: Roar,
        name: "dragon_end_turn",
        lobby: Races::DRAGON,
        drivers: &["BG24_003", "PRE15_134533", "PRE15_136405"],
        feeds: &[
            DRAKKARI,
            "PRE15_135611",
            "PRE15_134535",
            "PRE15_136447",
            "PRE15_136445",
            "BG31_300",
            "BG31_301",
            "PRE15_136407",
        ],
    },
    Recipe {
        family: Battlecry,
        name: "dragon_battlecries",
        lobby: Races::DRAGON,
        drivers: &["BGS_041"],
        feeds: &[
            BRANN,
            "BG34_633",
            "BG26_963",
            "BG31_300",
            "BG34_Giant_318",
            "PRE15_136409",
            "BG26_175",
        ],
    },
    Recipe {
        family: Automaton,
        name: "mech_automatons",
        lobby: Races::MECH,
        drivers: &["BG_TTN_401", "BG32_172", "PRE15_134547"],
        feeds: &[
            "BGS_012",
            "BG_BOT_911",
            "BG_DEEP_015",
            "BG25_354",
            "BGS_071",
            "BG29_503",
        ],
    },
    Recipe {
        family: Shields,
        name: "mech_shield_chain",
        lobby: Races::MECH,
        drivers: &[
            "PRE15_134549",
            "PRE15_136296",
            "PRE15_135023",
            "PRE15_135013",
        ],
        feeds: &[
            "PRE15_135916",
            "PRE15_135750",
            "PRE15_135699",
            "BGS_071",
            "BG_BOT_911",
            "BG36_854",
            "PRE15_136298",
            "BG33_809",
        ],
    },
    Recipe {
        family: Magnet,
        name: "mech_magnetic",
        lobby: Races::MECH,
        drivers: &[
            "BG34_175",
            "BG34_Giant_120",
            "PRE15_135007",
            "BG34_Giant_677",
        ],
        feeds: &[
            "BG29_503",
            "BG26_148",
            "BG34_171",
            "PRE15_136294",
            "PRE15_136276",
            "BG26_147",
            "PRE15_134549",
        ],
    },
    Recipe {
        family: Invocations,
        name: "elemental_invocations",
        lobby: Races::ELEMENTAL,
        drivers: &["PRE15_135215", "PRE15_135876", "PRE15_135960"],
        feeds: &[
            "PRE15_134541",
            "PRE15_134543",
            "PRE15_134537",
            "PRE15_135896",
            "PRE15_136053",
            "PRE15_135874",
            "BGS_119",
            DRAKKARI,
        ],
    },
    Recipe {
        family: ShopElemental,
        name: "elemental_shop",
        lobby: Races::ELEMENTAL,
        drivers: &["BG28_707", "BG34_Giant_032", "BG34_Giant_777", "BG34_865"],
        feeds: &[
            "BG34_Giant_586",
            "BG34_Giant_067",
            "BG34_Giant_324",
            "BGS_115",
            "BGS_123",
            "BG36_352",
            "BG34_500",
            "BG34_Giant_110",
            "BG26_175",
        ],
    },
    Recipe {
        family: Gems,
        name: "quilboar_gems",
        lobby: Races::QUILBOAR,
        drivers: &[
            "PRE15_134579",
            "BG33_884",
            "BG35_431",
            "BG34_Giant_102",
            "BG28_583",
        ],
        feeds: &[
            "PRE15_134585",
            "BG30_123",
            "BG26_159",
            "BG26_160",
            "BG33_885",
            "BG23_017",
            "BG34_Giant_305",
            "BG35_433",
            "PRE15_135966",
            "PRE15_136053",
            "PRE15_136133",
            "PRE15_136135",
            "PRE15_135904",
        ],
    },
    Recipe {
        family: FishCast,
        name: "murloc_spells",
        lobby: Races::MURLOC,
        drivers: &["BG36_704", "PRE15_134557", "BG33_893", "BG34_Giant_319"],
        feeds: &[
            "PRE15_134555",
            "PRE15_135479",
            "BG32_860",
            "BG35_143",
            "BG32_336",
            "BG31_148",
            "BG34_Giant_318",
            "BG34_Giant_072",
            "BG22_202",
            BRANN,
        ],
    },
    Recipe {
        family: FishHand,
        name: "murloc_hand",
        lobby: Races::MURLOC,
        drivers: &[
            "BG27_556",
            "BG26_354",
            "BG34_142",
            "BG34_Giant_071",
            "BG34_Giant_321",
        ],
        feeds: &[
            "BG26_137",
            "BG34_Giant_801",
            "PRE15_135940",
            "BG34_Giant_017",
            "BG36_704",
            "BG34_PreMadeChamp_049",
            "BG29_300",
            "BG32_330",
        ],
    },
    Recipe {
        family: Discard,
        name: "aberration_discard",
        lobby: Races::ABERRATION,
        drivers: &[
            "BG36_097",
            "BGFYM_005",
            "PRE15_136270",
            "PRE15_136274",
            "PRE15_134609",
            "BG36_106",
        ],
        feeds: &[
            "BG36_100",
            "BG36_308",
            "BG36_311",
            "BG36_312",
            "PRE15_136286",
            "PRE15_134615",
            "PRE15_136268",
            "PRE15_136280",
            "PRE15_135981",
        ],
    },
    Recipe {
        family: Deity,
        name: "aberration_summons",
        lobby: Races::ABERRATION,
        drivers: &["PRE15_134619", "PRE15_134611", "BG36_109", "PRE15_136284"],
        feeds: &[
            "BG36_113",
            "BG36_116",
            "PRE15_134613",
            "PRE15_135985",
            "PRE15_136344",
            "PRE15_136308",
            "PRE15_136266",
            "BG25_354",
        ],
    },
    Recipe {
        family: Menagerie,
        name: "mixed_end_turn",
        lobby: Races::NONE,
        drivers: &["PRE15_136346", "BG34_Giant_205", "PRE15_136137"],
        feeds: &[
            DRAKKARI,
            "BG22_402",
            "PRE15_136053",
            "BG31_148",
            "BG34_Giant_597",
            "PRE15_136407",
            "PRE15_136139",
        ],
    },
    Recipe {
        family: Pirate,
        name: "pirate_bounty_cycle",
        lobby: PIRATES,
        drivers: &["BG33_823", "PRE15_134577", "BG33_826", "BG36_344"],
        feeds: &[
            "BG33_825",
            "BG33_821",
            "BG33_822",
            "PRE15_135705",
            "PRE15_135703",
            "PRE15_136304",
            "BG34_Giant_327",
            "BG26_810",
            "BG26_817",
            "BG25_032",
            BRANN,
        ],
    },
    Recipe {
        family: Demon,
        name: "demon_rewind_consume",
        lobby: Races::DEMON,
        drivers: &[
            "BG26_523",
            "BG31_871",
            "BG34_Giant_311",
            "BG34_PreMadeChamp_011",
        ],
        feeds: &[
            "BG32_873",
            "BG32_892",
            "BG34_Giant_300",
            "BG34_Giant_596",
            "BG26_174",
            "BG26_524",
            "PRE15_134525",
            "PRE15_136435",
            "BG26_525",
        ],
    },
    Recipe {
        family: Sea,
        name: "sea_dragon",
        lobby: Races(Races::DRAGON.0 | Races::PIRATE.0),
        drivers: &["BG32_822"],
        feeds: &[
            "BG29_813",
            "BG34_Giant_314",
            "BG33_823",
            "BG33_825",
            "BG21_015",
            "PRE15_134555",
        ],
    },
    Recipe {
        family: Wolf,
        name: "beast_wolf",
        lobby: Races::BEAST,
        drivers: &[
            "BGS_018",
            "BG34_Giant_362",
            "PRE15_136238",
            "BG34_Giant_609",
        ],
        feeds: &[
            "BGS_078",
            "BG25_354",
            "BG26_802",
            "BG35_604",
            "BG35_602",
            "PRE15_136214",
            "BG34_Giant_370",
            "BG19_010",
        ],
    },
    Recipe {
        family: Overflow,
        name: "undead_overflow",
        lobby: Races::UNDEAD,
        drivers: &["BG30_129", "BG30_124", "PRE15_134589"],
        feeds: &[
            "BGS_078",
            "BG25_354",
            "PRE15_135238",
            "PRE15_136591",
            "BG34_Giant_331",
            "BG34_Giant_618",
            "BG28_300",
            "PRE15_135914",
            "BG25_010",
        ],
    },
];

fn enabled(r: &Recipe, lobby: Races) -> bool {
    r.lobby.is_none() || lobby.contains(r.lobby)
}

fn on(p: &Player, id: &str) -> bool {
    p.board.iter().any(|m| normal_id(m.card) == id)
}

fn in_group(m: &Minion, group: &[&str]) -> bool {
    group.contains(&normal_id(m.card))
}

fn evidence(r: &Recipe, p: &Player, board_only: bool) -> (usize, usize) {
    let mut drivers = 0u64;
    let mut feeds = 0u64;
    let mut add = |m: &Minion| {
        let id = normal_id(m.card);
        if let Some(i) = r.drivers.iter().position(|&s| s == id) {
            drivers |= 1 << i;
        }
        if let Some(i) = r.feeds.iter().position(|&s| s == id) {
            feeds |= 1 << i;
        }
    };
    for m in &p.board {
        add(m);
    }
    if !board_only {
        for m in p
            .hand
            .iter()
            .filter(|h| h.locked == 0)
            .filter_map(|h| h.item.as_minion())
        {
            add(m);
        }
    }
    (drivers.count_ones() as usize, feeds.count_ones() as usize)
}

fn end_hook(m: &Minion) -> bool {
    normal_id(m.card) != DRAKKARI
        && std::iter::once(m.card)
            .chain(m.attached.iter().copied())
            .any(|c| script(c).is_some_and(|s| s.end_of_turn.is_some()))
}

fn roars(m: &Minion) -> usize {
    let roar = crate::cardid!(ROAR);
    let storm = crate::cardid!(STORM);
    m.attached
        .iter()
        .filter(|&&c| c == roar || c == storm)
        .count()
}

fn types(p: &Player) -> usize {
    super::mixed_types(&p.board)
}

fn has_rewind(p: &Player) -> bool {
    p.board.iter().any(|m| {
        in_group(
            m,
            &["BG26_174", "BG32_873", "BG34_Giant_300", "BG34_Giant_596"],
        )
    })
}

fn pair_is_ready(r: &Recipe, p: &Player, drivers: usize, feeds: usize) -> bool {
    if drivers == 0 {
        return false;
    }
    let race = |t: Races| p.board.iter().filter(|m| m.is(t)).count();
    let gems = p.stats.gem_atk + p.stats.gem_hp;
    match r.family {
        Sea => sea_dragon_formed(p),
        Wolf => deathrattle::formed(p, deathrattle::Route::Wolf),
        Overflow => deathrattle::formed(p, deathrattle::Route::Overflow),
        Roar => {
            race(Races::DRAGON) >= 3
                && (p.board.iter().map(roars).sum::<usize>() >= 4
                    || on(p, "BG24_003") && (on(p, DRAKKARI) || (drivers >= 2 && feeds >= 1)))
        }
        Battlecry => race(Races::DRAGON) >= 3 && feeds >= 2,
        Automaton => p.stats.automaton_summons >= 5 && (drivers >= 2 || feeds >= 2),
        Shields => feeds >= 1 && p.board.iter().filter(|m| m.has(Kw::DIVINE_SHIELD)).count() >= 3,
        Magnet => race(Races::MECH) >= 3 && p.stats.magnetized >= 5,
        Invocations => race(Races::ELEMENTAL) >= 3 && (feeds >= 2 || bonus_variety(p) >= 4),
        ShopElemental => {
            race(Races::ELEMENTAL) >= 2
                && (p.stats.tavern_elemental_atk >= 12 || p.stats.tavern_atk >= 10)
                && feeds >= 1
        }
        Gems => gems >= 6 && feeds >= 2 && (race(Races::QUILBOAR) >= 3 || on(p, "PRE15_134579")),
        FishCast => race(Races::MURLOC) >= 3 && feeds >= 2 && p.stats.tavern_spells_cast >= 6,
        FishHand => {
            feeds >= 1
                && p.hand
                    .iter()
                    .filter_map(|h| h.item.as_minion())
                    .any(|m| m.is(Races::MURLOC) && m.atk >= 28)
        }
        Discard => p.deity.is_some() && feeds >= 1 && p.stats.cards_discarded >= 6,
        Deity => p.deity.as_ref().is_some_and(|d| d.atk >= 35 && d.hp >= 20) && feeds >= 1,
        Menagerie => types(p) >= 4 && (drivers >= 2 || feeds >= 1),
        Pirate => {
            (on(p, "BG33_823") && on(p, "BG33_825") && (drivers >= 2 || feeds >= 2))
                || drivers >= 2 && race(PIRATES) >= 4 && feeds >= 2
        }
        Demon => {
            pirate_demon_formation(p).is_some()
                || (has_rewind(p) && on(p, "BG32_892") && feeds >= 2)
                || (on(p, "BG31_871") && on(p, "BG34_Giant_311") && feeds >= 2)
        }
    }
}

fn bonus_variety(p: &Player) -> usize {
    Kw::BONUS
        .iter()
        .filter(|&&k| p.board.iter().any(|m| m.has(k)))
        .count()
}

pub(super) fn operational(p: &Player, lobby: Races) -> Vec<&'static str> {
    RECIPES
        .iter()
        .filter(|r| enabled(r, lobby))
        .filter_map(|r| {
            let (drivers, feeds) = evidence(r, p, true);
            pair_is_ready(r, p, drivers, feeds).then_some(r.name)
        })
        .collect()
}

#[derive(Clone, Copy)]
struct Pick {
    recipe: &'static Recipe,
    score: f32,
    ready: bool,
}

pub(super) struct Plan<'a> {
    game: &'a Game,
    p: &'a Player,
    seat: usize,
    pick: Option<Pick>,
    pace: bool,
    urgent: bool,
    enemy_big: bool,
    enemy_taunts: u8,
    enemy_shields: u8,
    enemy_cleave: bool,
    stage: f32,
}

impl<'a> Plan<'a> {
    pub(super) fn new(game: &'a Game, seat: usize, urgent: bool, pace: bool) -> Self {
        let p = &game.players[seat];
        let board_strength = p.board.iter().map(combat_power).sum::<f32>();
        let stage = game.turn.saturating_sub(4).min(7) as f32;
        let reserve = p.health + p.armor;
        let best = RECIPES
            .iter()
            .filter(|r| enabled(r, game.lobby_races))
            .filter_map(|r| {
                let (d, f) = evidence(r, p, false);
                let (on_d, on_f) = evidence(r, p, true);
                let ready = pair_is_ready(r, p, on_d, on_f);
                let fit = if r.lobby.is_none() {
                    types(p)
                } else {
                    p.board.iter().filter(|m| m.is(r.lobby)).count()
                };
                let visible = p
                    .shop
                    .iter()
                    .filter_map(|s| s.item.as_minion())
                    .any(|m| in_group(m, r.drivers));
                let in_timewarp = if let Some(Pending::Timewarp {
                    options, chronum, ..
                }) = p.pending.last()
                {
                    options.iter().any(|(item, price)| {
                        *price <= *chronum
                            && item.as_minion().is_some_and(|m| in_group(m, r.drivers))
                    })
                } else {
                    false
                };
                let early = if r.family == Automaton || r.family == ShopElemental {
                    2.0
                } else {
                    0.0
                };
                let trait_support = match r.family {
                    Wolf => {
                        9.0 * f32::from(d > 0 || (f >= 2 && fit >= 2))
                            + 3.0 * f32::from(f >= 2 && (on(p, "BGS_078") || on(p, "BG25_354")))
                    }
                    Roar => p.board.iter().map(roars).sum::<usize>().min(8) as f32 * 1.6,
                    Gems => (p.stats.gem_atk + p.stats.gem_hp).clamp(0, 12) as f32 * 0.65,
                    Automaton => p.stats.automaton_summons.clamp(0, 12) as f32 * 0.62,
                    Discard => p.stats.cards_discarded.clamp(0, 12) as f32 * 0.60,
                    FishHand => {
                        let hand = p
                            .hand
                            .iter()
                            .filter(|h| h.locked == 0)
                            .filter_map(|h| h.item.as_minion())
                            .filter(|m| m.is(Races::MURLOC))
                            .map(|m| m.atk)
                            .max()
                            .unwrap_or(0);
                        hand.clamp(0, 38) as f32 * 0.20 + 5.0 * f32::from(d > 0 && f > 0)
                    }
                    Overflow => {
                        p.board
                            .iter()
                            .map(deathrattle::rituals)
                            .max()
                            .unwrap_or(0)
                            .min(9) as f32
                            * 2.3
                            + 8.0 * f32::from(on(p, "PRE15_135238") && fit >= 2)
                    }
                    Sea => {
                        let poet = on(p, "BG29_813") || on(p, "BG34_Giant_314");
                        13.0 * f32::from(poet)
                            + 7.0 * f32::from(poet && fit >= 3)
                            + 12.0 * f32::from(d >= 1 && (on(p, "BG33_823") || poet))
                    }
                    Demon => {
                        7.0 * f32::from(has_rewind(p) && fit >= 2)
                            + 11.0 * f32::from(on(p, "BG32_892") && has_rewind(p))
                            + 10.0 * f32::from(pirate_demon_formation(p).is_some())
                    }
                    Pirate => {
                        p.stats.gold_spent_turn.saturating_sub(10).min(12).max(0) as f32
                            + 12.0 * f32::from(on(p, "BG33_823") && on(p, "BG33_825"))
                    }
                    _ => 0.0,
                };
                let floor = if urgent {
                    24.0
                } else if pace {
                    17.0
                } else {
                    20.0
                };
                let score = (d.min(3) as f32 * 10.0 + f.min(4) as f32 * 3.5)
                    + on_d.min(2) as f32 * 2.0
                    + fit.min(4) as f32 * 1.15
                    + on_f.min(3) as f32
                    + 26.0 * f32::from(ready)
                    + f32::from(visible && reserve > 16) * 3.0
                    + f32::from(in_timewarp && (f >= 1 || fit >= 2)) * 8.0
                    + early
                    + trait_support
                    - if d == 0 && !visible && !in_timewarp {
                        9.0
                    } else {
                        0.0
                    }
                    - if r.family == FishHand && reserve <= 15 && !ready {
                        10.0
                    } else {
                        0.0
                    };
                (score >= floor && (game.turn >= 4 || d >= 1 || f >= 2)).then_some(Pick {
                    recipe: r,
                    score,
                    ready,
                })
            })
            .max_by(|a, b| a.score.total_cmp(&b.score));

        let (enemy_big, enemy_taunts, enemy_shields, enemy_cleave) =
            p.next_opponent.map_or((false, 0, 0, false), |enemy| {
                let (bd, seen) = game.known_board(seat, enemy);
                if game.turn.saturating_sub(seen) > 4 {
                    return (false, 0, 0, false);
                }
                (
                    bd.iter().map(combat_power).fold(0.0, f32::max)
                        > (board_strength * 0.42).max(80.0),
                    bd.iter().filter(|m| m.has(Kw::TAUNT)).count() as u8,
                    bd.iter().filter(|m| m.has(Kw::DIVINE_SHIELD)).count() as u8,
                    bd.iter().any(|m| m.has(Kw::CLEAVE)),
                )
            });
        Self {
            game,
            p,
            seat,
            pick: best,
            pace,
            urgent,
            enemy_big,
            enemy_taunts,
            enemy_shields,
            enemy_cleave,
            stage,
        }
    }

    pub(super) fn hero_score(&self, id: &str) -> f32 {
        let lobby = self.game.lobby_races;
        match id {
            "TB_BaconShop_HP_008" => 8.0,
            "TB_BaconShop_HP_054" => 7.0,
            "BG26_HERO_104p" => 6.0,
            "BG20_HERO_202p" => 5.0,
            "TB_BaconShop_HP_088" if lobby.contains(Races::ELEMENTAL) => 8.0,
            "TB_BaconShop_HP_056" if lobby.contains(Races::MURLOC) => 6.0,
            "BG22_HERO_200p" if lobby.contains(Races::MECH) => 6.0,
            "TB_BaconShop_HP_024" | "BG25_HERO_103p" | "TB_BaconShop_HP_105"
                if lobby.intersects(Races::BEAST.union(Races::UNDEAD)) =>
            {
                6.0
            }
            "TB_BaconShop_HP_064" if lobby.contains(Races::DRAGON) => 5.0,
            _ => 0.0,
        }
    }

    pub(super) fn family(&self) -> Option<Family> {
        self.pick.map(|p| p.recipe.family)
    }

    pub(super) fn name(&self) -> Option<&'static str> {
        self.pick.map(|p| p.recipe.name)
    }

    fn hand_ids(&self, id: &str) -> usize {
        self.p
            .hand
            .iter()
            .filter(|h| h.locked == 0 && normal_id(h.item.card()) == id)
            .count()
    }

    fn count(&self, id: &str) -> usize {
        self.p
            .board
            .iter()
            .filter(|m| normal_id(m.card) == id)
            .count()
    }

    fn specialized(&self) -> bool {
        matches!(self.family(), Some(Wolf | Overflow | Sea | Demon))
    }

    fn raw_role(&self, m: &Minion) -> f32 {
        let id = normal_id(m.card);
        let enders = || self.p.board.iter().filter(|m| end_hook(m)).count() as f32;
        let ds = self.p.board.iter().filter(|m| m.is(Races::DRAGON)).count() as f32;
        let shield = self
            .p
            .board
            .iter()
            .filter(|m| m.has(Kw::DIVINE_SHIELD))
            .count() as f32;
        let battlecry = self
            .p
            .board
            .iter()
            .filter(|m| minion_has(m, Hook::Battlecry))
            .count() as f32;
        match id {
            DRAKKARI => (enders() * 3.2
                + (self.p.board.iter().map(roars).sum::<usize>() as f32).min(8.0)
                + 4.0 * f32::from(on(self.p, "BG24_003")))
            .min(27.0),
            "BG31_301" | "PRE15_136407" => (enders() * 3.1
                + self
                    .p
                    .board
                    .iter()
                    .map(|b| roars(b) as f32 + 4.0 * f32::from(normal_id(b.card) == "BG24_003"))
                    .fold(0.0, f32::max))
            .min(22.0),
            "BG24_003" => 3.0 + ds * (1.4 + self.stage * 0.35),
            "BGS_041" => 1.0 + ds * 1.8 + battlecry * 1.3,
            "PRE15_136346" | "BG34_Giant_205" => types(self.p) as f32 * 3.7,
            "PRE15_136296" => shield * 3.0,
            "PRE15_134549" => shield * 2.2,
            "BG_TTN_401" => 4.0 + self.p.stats.automaton_summons.clamp(0, 10) as f32 * 1.8,
            "PRE15_135215" => bonus_variety(self.p) as f32 * 3.2,
            "PRE15_136053" if matches!(self.family(), Some(Invocations | Gems | FishCast)) => 16.0,
            "BG33_884" => {
                self.p
                    .board
                    .iter()
                    .filter(|m| db().get(m.card).mech.has(Mech::RALLY))
                    .count() as f32
                    * 4.0
            }
            "BG35_431" => bonus_variety(self.p) as f32 * 3.4,
            "BG36_704" | "PRE15_134557" => {
                3.5 + self.p.stats.tavern_spells_cast.clamp(0, 16) as f32 * 0.45
            }
            "BG27_556" | "BG26_354" | "BG34_Giant_321" | "BG34_Giant_071" => {
                self.hand_payload().min(80.0).sqrt() * 1.8
            }
            "BG26_137" | "BG34_Giant_801" if matches!(self.family(), Some(FishHand)) => 9.0,
            "BGS_018" | "BG34_Giant_362" | "PRE15_136238"
                if self.p.board.iter().filter(|m| m.is(Races::BEAST)).count() >= 2 =>
            {
                17.0
            }
            "BGS_078"
                if self
                    .p
                    .board
                    .iter()
                    .any(|m| minion_has(m, Hook::Deathrattle))
                    && self.game.lobby_races.contains(Races::BEAST) =>
            {
                7.0
            }
            "PRE15_135238" | "BG30_124"
                if self.p.board.iter().filter(|m| m.is(Races::UNDEAD)).count() >= 2 =>
            {
                9.0
            }
            "BG29_813" | "BG34_Giant_314" if ds >= 2.0 => 3.8 * ds,
            "BG34_Giant_609"
                if self
                    .p
                    .board
                    .iter()
                    .filter(|m| minion_has(m, Hook::Deathrattle))
                    .count()
                    >= 2 =>
            {
                16.0
            }
            "BG33_823" => 17.0 + 7.0 * f32::from(on(self.p, "BG33_825")),
            "BG33_825" => 7.0 + 13.0 * f32::from(on(self.p, "BG33_823")),
            economy::PURSUER if on(self.p, "BG33_823") || on(self.p, "BG33_825") => 12.0,
            "BG36_097" | "BGFYM_005" => self.p.stats.cards_discarded.clamp(0, 12) as f32,
            LEEROY | "BG22_402" if self.enemy_big => 18.0,
            STRAIGHT_SHOT if self.enemy_taunts > 0 || self.enemy_shields > 0 => {
                9.0 + f32::from(self.enemy_taunts.min(3)) * 3.0
            }
            "BG26_817" | "BG34_Giant_680" | "BG34_Giant_597" if self.enemy_big => 10.0,
            _ => 0.0,
        }
    }

    fn role(&self, m: &Minion) -> f32 {
        let mut score = self.raw_role(m);
        if let Some(pick) = self.pick {
            let id = normal_id(m.card);
            if pick.recipe.drivers.contains(&id) {
                score += if self.specialized() {
                    2.0
                } else {
                    10.0 + self.stage * 0.8
                };
            } else if pick.recipe.feeds.contains(&id) {
                score += if self.specialized() {
                    1.0
                } else {
                    5.0 + 3.0 * f32::from(pick.ready)
                };
            }
        }
        if self.specialized() && !matches!(normal_id(m.card), LEEROY | STRAIGHT_SHOT | "BG22_402") {
            score *= 0.42;
        }
        score
    }

    fn hand_payload(&self) -> f32 {
        self.p
            .hand
            .iter()
            .filter_map(|h| h.item.as_minion())
            .filter(|m| m.is(Races::MURLOC))
            .map(combat_power)
            .fold(0.0, f32::max)
    }

    pub(super) fn hold_hand(&self, m: &Minion) -> bool {
        let id = normal_id(m.card);
        (m.doomed_turn != 0
            && m.doomed_turn == self.game.turn
            && matches!(id, "BG30_129" | "BG30_124" | "PRE15_135238"))
            || (matches!(id, "BG26_137" | "BG34_Giant_801")
                && self.family() == Some(FishHand)
                && self.p.board.len() >= 5
                && (on(self.p, "BG27_556")
                    || on(self.p, "BG26_354")
                    || on(self.p, "BG34_Giant_071")
                    || on(self.p, "BG34_Giant_321"))
                && self
                    .p
                    .hand
                    .iter()
                    .filter(|h| h.item.as_minion().is_some_and(|b| normal_id(b.card) == id))
                    .count()
                    == 1)
    }

    pub(super) fn keep(&self, m: &Minion) -> f32 {
        let id = normal_id(m.card);
        self.role(m)
            * match id {
                "BG31_300"
                | "BG26_963"
                | "BG26_159"
                | "BG20_100"
                | "BG26_525"
                | economy::PURSUER => 0.22,
                _ if self.count(id) > 1 && matches!(id, DRAKKARI | BRANN) => 0.25,
                _ => 1.0,
            }
            + roars(m).min(9) as f32 * 1.8
    }

    pub(super) fn acquire(&self, item: &Item) -> f32 {
        if let Some(m) = item.as_minion() {
            let id = normal_id(m.card);
            let copies = self.count(id) + self.hand_ids(id);
            return self.role(m)
                * if copies == 0 {
                    1.0
                } else if matches!(id, DRAKKARI | BRANN) {
                    0.24
                } else if copies == 1 {
                    0.72
                } else {
                    0.85
                };
        }
        let id = normal_id(item.card());
        match id {
            STORM => self.p.board.iter().filter(|m| m.is(Races::DRAGON)).count() as f32 * 3.2,
            ROAR if !self.p.board.is_empty() => 4.0 + 6.0 * f32::from(on(self.p, DRAKKARI)),
            "PRE15_135226" if matches!(self.family(), Some(Invocations | Gems | FishCast)) => 12.0,
            "PRE15_135222" | "PRE15_135223" | "PRE15_135224" | "PRE15_135225"
                if self.family() == Some(Invocations) =>
            {
                6.0
            }
            GEM if self.family() == Some(Gems) => 7.0,
            "PRE15_135974" if self.p.tier >= 4 => 17.0,
            "BG34_Treasure_940" if self.pick.is_some() => 14.0,
            TREASURE_GOLD if self.pick.is_some() => 12.5,
            "BG34_330" if self.p.tier >= 5 => 7.0,
            _ if self.family() == Some(Pirate) => economy::spell_yield(id, self.p.tier) * 2.6,
            _ => 0.0,
        }
    }

    pub(super) fn buy(&self, item: &Item, cost: i32, health: bool) -> f32 {
        if health && !has_rewind(self.p) && self.p.health + self.p.armor <= 11 + cost {
            return -1000.0;
        }
        if let Some(m) = item.as_minion() {
            let id = normal_id(m.card);
            let cycle = self.cycling();
            if cycle && !health {
                let y = economy::battlecry_yield(m) * f32::from(economy::battlecry_times(self.p))
                    + economy::sell_yield(self.p, m)
                    + 1.0;
                return ((y - cost as f32) * 3.0).clamp(0.0, 10.0);
            }
            if self.urgent
                && self.p.board.len() < 6
                && self.role(m) > 14.0
                && combat_power(m) < 10.0
            {
                return -5.0;
            }
            return 0.0 + 1.5 * f32::from(id == "BG26_147" && self.game.turn < 8);
        }
        let id = normal_id(item.card());
        if self.cycling() && crate::content::is_bounty(item.card()) {
            return if id == economy::WEALTH {
                16.0
            } else {
                (7.0 - 3.0 * cost as f32).max(0.0)
            };
        }
        if !self.urgent && cost > 0 && self.p.board.len() < 4 && self.game.turn >= 4 {
            -3.0
        } else {
            0.0
        }
    }

    fn cycling(&self) -> bool {
        self.family() == Some(Pirate)
            && (on(self.p, "BG33_823") || on(self.p, "PRE15_134577"))
            && self.remaining() > 8
    }

    fn remaining(&self) -> u32 {
        self.game
            .action_cap_of(self.seat)
            .saturating_sub(self.p.actions_this_turn)
    }

    pub(super) fn protect(&self, m: &Minion) -> bool {
        self.pick.is_some_and(|pick| {
            pick.ready
                && pick.recipe.drivers.contains(&normal_id(m.card))
                && self
                    .p
                    .board
                    .iter()
                    .filter(|b| in_group(b, pick.recipe.drivers))
                    .count()
                    == 1
                && (!self.urgent || self.game.turn >= 10)
        })
    }

    pub(super) fn cycle_sell(&self, m: &Minion) -> f32 {
        let id = normal_id(m.card);
        if self.p.board.len() < 5
            || (!self.cycling() && self.family() != Some(ShopElemental))
            || self.remaining() < 8
        {
            return -1.0;
        }
        let y = economy::sell_yield(self.p, m);
        if id == economy::PURSUER && self.visible_driver() {
            return -1000.0;
        }
        if self.keep(m) < 10.0
            && ((y > 0.5 && (self.cycling() || m.is(Races::ELEMENTAL)))
                || (self.p.board.len() == self.game.cfg.board_size
                    && self
                        .p
                        .hand
                        .iter()
                        .filter_map(|h| h.item.as_minion())
                        .any(|b| self.role(b) > 18.0 || economy::battlecry_yield(b) > 0.0)
                    && combat_power(m) < if self.urgent { 14.0 } else { 35.0 }))
        {
            return 17.0 + y * 2.5 - combat_power(m).sqrt();
        }
        -1.0
    }

    fn visible_driver(&self) -> bool {
        self.pick.is_some_and(|p| {
            self.p
                .shop
                .iter()
                .filter_map(|s| s.item.as_minion())
                .any(|m| {
                    in_group(m, p.recipe.drivers)
                        && self.count(normal_id(m.card)) + self.hand_ids(normal_id(m.card)) == 0
                })
        })
    }

    pub(super) fn refresh(&self, base: f32, price: i32) -> f32 {
        if self.remaining() <= 7 || self.visible_driver() {
            return -1.0;
        }
        if self.cycling()
            && price > 0
            && self.p.gold >= price
            && self.p.hand.len() < self.game.cfg.hand_size
            && self
                .p
                .board
                .iter()
                .any(|m| normal_id(m.card) == "BG33_823" && m.counter + price >= 9)
        {
            return base.max(7.0);
        }
        if self.p.gold < price + 2 || self.urgent || self.p.board.len() < 5 {
            return base;
        }
        if self.cycling() {
            return base.max(5.0);
        }
        if self.p.tier >= 5
            && self
                .pick
                .is_some_and(|p| !p.ready || self.role_improves_shop())
        {
            return base.max(if self.pace { 6.0 } else { 4.0 });
        }
        base
    }

    fn role_improves_shop(&self) -> bool {
        self.family() == Some(ShopElemental) && self.p.stats.tavern_elemental_atk >= 12
    }

    pub(super) fn level(&self) -> f32 {
        let stage = self.p.tier;
        if stage < 2 {
            return 0.0;
        }
        if self.urgent {
            return if self.pace { -6.0 } else { -14.0 };
        }
        let alive = self.p.health + self.p.armor;
        let filled = self.p.board.len() >= 4;
        let known = self.pick.map(|p| p.recipe.family);
        let access = match (stage, known) {
            (
                4,
                Some(
                    Roar | Invocations | Shields | Gems | Battlecry | Discard | Menagerie
                    | FishCast,
                ),
            ) => 12.0,
            (5, Some(Pirate | Sea | Wolf | Overflow | Demon)) => 13.0,
            (5, Some(Automaton | Magnet | Battlecry)) => -4.0,
            _ => 5.0,
        };
        access + 4.0 * f32::from(filled) + 4.0 * f32::from(alive > 30)
            - 7.0 * f32::from(self.p.board.len() < 3)
    }

    pub(super) fn activate(&self, m: &Minion) -> Option<f32> {
        let id = normal_id(m.card);
        match id {
            "PRE15_134533" => {
                Some(5.0 + 4.7 * self.p.board.iter().filter(|m| m.is(Races::DRAGON)).count() as f32)
            }
            "PRE15_136407" | "BG31_301" => Some(5.0 + self.raw_role(m) * 1.22),
            "PRE15_136053" => Some(
                if matches!(self.family(), Some(Gems | Invocations | FishCast)) {
                    36.0
                } else {
                    21.0
                },
            ),
            "PRE15_134615" | "PRE15_136280" => Some(
                if self.family() == Some(Discard) && self.discardable() >= 2 {
                    24.0
                } else {
                    -1.0
                },
            ),
            "BG36_311" | "BG36_312" | "PRE15_135981" | "BG28_582" => {
                Some(if self.discardable() > 0 {
                    if matches!(self.family(), Some(Discard | Gems)) {
                        21.0
                    } else {
                        12.0
                    }
                } else {
                    -1.0
                })
            }
            _ => None,
        }
    }

    fn discardable(&self) -> usize {
        self.p
            .hand
            .iter()
            .filter(|h| h.locked == 0 && self.acquire(&h.item) < 9.0)
            .count()
    }

    fn end_output(&self, m: &Minion) -> f32 {
        let n = roars(m) as f32 * 6.0;
        match normal_id(m.card) {
            "BG24_003" => {
                n + (2 + m.counter.clamp(0, 40) * 2) as f32
                    * self.p.board.iter().filter(|m| m.is(Races::DRAGON)).count() as f32
                    * 2.0
            }
            "PRE15_135215" => {
                n + bonus_variety(self.p) as f32
                    * 6.0
                    * self
                        .p
                        .board
                        .iter()
                        .filter(|m| m.is(Races::ELEMENTAL))
                        .count() as f32
            }
            "PRE15_136346" | "BG34_Giant_205" => {
                n + types(self.p) as f32 * (6.0 + m.counter.clamp(0, 18) as f32 * 3.0)
            }
            "PRE15_136447" | "PRE15_134535" | "BG28_595" => n + 13.0,
            _ if end_hook(m) => n + 6.0,
            _ => n,
        }
    }

    pub(super) fn can_risk_health(&self, item: &Item) -> bool {
        if has_rewind(self.p) {
            return true;
        }
        let reserve = self.p.health + self.p.armor;
        if reserve > 18 {
            return true;
        }
        let damage = if let Some(m) = item.as_minion() {
            if in_group(
                m,
                &["BG26_174", "BG32_873", "BG34_Giant_300", "BG34_Giant_596"],
            ) {
                return true;
            }
            let weavers: i32 = self
                .p
                .board
                .iter()
                .filter(|b| normal_id(b.card) == "BGS_004")
                .map(|b| 1 + i32::from(b.golden))
                .sum();
            i32::from(m.is(Races::DEMON)) * weavers
                + i32::from(self.p.tier)
                    * i32::from(normal_id(m.card) == "BG26_525")
                    * (1 + i32::from(m.golden))
                    * i32::from(economy::battlecry_times(self.p))
        } else if matches!(item, Item::Spell { card, data } if crate::content::is_tavern_spell_instance(*card, *data))
        {
            let judges: i32 = self
                .p
                .board
                .iter()
                .filter(|b| normal_id(b.card) == "BG32_892")
                .map(|b| 1 + i32::from(b.golden))
                .sum();
            judges
                * if crate::content::is_bounty(item.card()) {
                    3
                } else {
                    1
                }
        } else {
            0
        };
        damage == 0 || reserve >= 9 + damage
    }

    pub(super) fn play(&self, item: &Item) -> f32 {
        if let Some(m) = item.as_minion() {
            if self.hold_hand(m) {
                return -1000.0;
            }
            return match normal_id(m.card) {
                DRAKKARI if self.raw_role(m) > 11.0 => 8.0,
                "BG33_825" if on(self.p, "BG33_823") => 12.0,
                "PRE15_134579" | "PRE15_135876" | "BG36_704" => 7.0,
                "BG34_634t" | "BG34_634t2" | "BG34_634t3" | "BG34_634t4" | "BG34_634t5" => 4.0,
                _ => 0.0,
            };
        }
        let id = normal_id(item.card());
        if id == GEM && self.family() == Some(Gems) {
            return 7.0;
        }
        if id == economy::WEALTH && self.cycling() {
            return 11.0;
        }
        if id == STORM || id == ROAR {
            return self.acquire(item).min(16.0) * 0.44;
        }
        0.0
    }

    pub(super) fn target(&self, id: &str, m: &Minion) -> Option<f32> {
        let normal = normal_id(m.card);
        match id {
            "BG31_301" => Some(self.end_output(m)),
            ROAR | "BG31_300" | "PRE15_136445" => Some(
                7.0 + self.keep(m) * 0.7
                    + f32::from(m.is(Races::DRAGON)) * 5.0
                    + f32::from(m.has(Kw::DIVINE_SHIELD)) * 3.5,
            ),
            "PRE15_136053" if !self.specialized() => {
                Some(3.0 * (6 - m.kw.count_bonus()) as f32 + 0.15 * self.keep(m))
            }
            GEM if self.family() == Some(Gems) => Some(
                4.5 + self.keep(m) * 0.45
                    + 20.0 * f32::from(normal == "BG28_583")
                    + if normal == "PRE15_134585" && m.counter >= 0 {
                        22.0 + 3.0 * m.counter.min(7) as f32
                    } else {
                        0.0
                    }
                    + 8.0 * f32::from(normal == "BG35_431")
                    + 4.0 * f32::from(m.has(Kw::DIVINE_SHIELD)),
            ),
            "BG32_337" if self.family() == Some(FishCast) => {
                Some(self.keep(m) * 0.3 + 12.0 * f32::from(m.is(Races::MURLOC)))
            }
            TREASURE_GOLD | "BG26_813t" if !self.specialized() => Some(if m.golden {
                -99.0
            } else {
                self.keep(m) * 0.75
                    + self.end_output(m).min(80.0) * 0.17
                    + 12.0
                        * f32::from(matches!(
                            normal,
                            DRAKKARI | "BG33_825" | "BG33_823" | "BG_TTN_401" | "PRE15_134579"
                        ))
            }),
            "BG34_Treasure_940" if !self.specialized() => {
                Some(12.0 * f32::from(self.pick.is_some_and(|p| m.is(p.recipe.lobby))))
            }
            "BG36_624" if matches!(self.family(), Some(Magnet | Shields | Automaton)) => {
                Some(self.keep(m) * 0.33 + 7.0 * f32::from(m.has(Kw::DIVINE_SHIELD)))
            }
            _ => None,
        }
    }

    pub(super) fn hand_target(&self, source: &str, item: &Item) -> Option<f32> {
        let id = normal_id(item.card());
        if matches!(
            source,
            "BG36_311" | "BG36_312" | "PRE15_134615" | "PRE15_135981" | "BG28_582"
        ) {
            Some(-self.acquire(item) + 5.0 * f32::from(id == "PRE15_136272"))
        } else {
            None
        }
    }

    pub(super) fn magnet(&self, incoming: &Minion, host: &Minion) -> f32 {
        let id = normal_id(host.card);
        let keep = self.keep(host);
        6.0 * f32::from(id == "PRE15_135007" && host.counter >= 0)
            + 3.5 * f32::from(id == "BG_TTN_401")
            + 3.5 * f32::from(incoming.has(Kw::DIVINE_SHIELD) && !host.has(Kw::DIVINE_SHIELD))
            + 6.0
                * f32::from(
                    incoming.has(Kw::REBORN)
                        && !host.has(Kw::REBORN)
                        && (id == "BG_TTN_401" || deathrattle::rituals(host) > 1),
                )
            + keep * 0.11
    }

    fn position_value(&self, b: &[&Minion]) -> f32 {
        b.iter()
            .enumerate()
            .map(|(i, m)| {
                let id = normal_id(m.card);
                let neigh = [i.checked_sub(1), Some(i + 1)]
                    .into_iter()
                    .flatten()
                    .filter_map(|j| b.get(j));
                match id {
                    "BG22_403" => {
                        4.7 * neigh.filter(|m| minion_has(m, Hook::Battlecry)).count() as f32
                    }
                    "BG34_Giant_597" => neigh.map(|m| combat_power(m).sqrt()).sum::<f32>() * 1.2,
                    "PRE15_136298" => neigh
                        .map(|m| {
                            if m.has(Kw::DIVINE_SHIELD) {
                                5.0
                            } else {
                                combat_power(m).sqrt() * 0.45
                            }
                        })
                        .sum(),
                    "BG34_Giant_321" => neigh.filter(|m| m.is(Races::MURLOC)).count() as f32 * 6.0,
                    STRAIGHT_SHOT if self.enemy_taunts > 0 || self.enemy_shields > 0 => {
                        -(i as f32) * 2.8
                    }
                    "BG26_817" | "BG34_Giant_680" if self.enemy_taunts > 0 => -(i as f32) * 1.4,
                    "BG25_354" | "BG33_884" | "BG26_802" | "PRE15_135876" if self.enemy_cleave => {
                        -6.0 * f32::from(neigh.filter(|m| m.has(Kw::TAUNT)).count() > 0)
                    }
                    _ => 0.0,
                }
            })
            .sum()
    }

    pub(super) fn position(&self, m: &Minion, pos: usize) -> f32 {
        let mut board: Vec<_> = self.p.board.iter().collect();
        let before = self.position_value(&board);
        board.insert(pos, m);
        let delta = self.position_value(&board) - before;
        if self.specialized() {
            delta.clamp(-4.0, 4.0)
        } else {
            delta.clamp(-12.0, 12.0) + 0.10 * attack_order(m)
        }
    }
}
