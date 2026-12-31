pub fn rank_name(r: u64) -> &'static str {
    match r { 1 => "A", 2 => "2", 3 => "3", 4 => "4", 5 => "5", 6 => "6", 7 => "7", 8 => "8", 9 => "9", 10 => "10", 11 => "J", 12 => "Q", 13 => "K", _ => "?" }
}
pub fn suit_name(s: u64) -> &'static str {
    match s { 1 => "Moon", 2 => "Rose", 3 => "Snow", 4 => "Feather", _ => "?" }
}
pub fn buff_name(b: u64) -> &'static str {
    match b { 1 => "Bellow", 2 => "Seize", 3 => "Morph", 4 => "Sacrifice", 5 => "Lurk", 6 => "Bind", 7 => "Chance", 8 => "Chaos", _ => "" }
}
pub fn ed_name(e: u64) -> &'static str {
    match e { 2 => "Fear", 3 => "Cunning", 4 => "Delight", 5 => "Fervour", _ => "" }
}
pub fn planet_name(id: u8) -> &'static str {
    match id {
        1 => "Golden Lager (Pair)", 2 => "Triple Brew Lager (3oaK)", 3 => "Smokey Lager (FH)",
        4 => "Quadra Lager (4oaK)", 5 => "Unity Lager (Flush)", 6 => "Five Moons Lager (Str)",
        7 => "Double Strength Lager (2Pair)", 8 => "Ambrosia Lager (SF)", 9 => "Solo Lager (High)",
        _ => "Lager",
    }
}
pub fn tarot_name(id: u8) -> &'static str {
    match id {
        1 => "Empowerment", 2 => "Ascension", 3 => "Alchemy", 4 => "Data Leak",
        5 => "Frost Over", 6 => "Spout Wings", 7 => "Verdant Growth", 8 => "Moonlight Fervour",
        9 => "Transformation", 10 => "Disappearance", 11 => "Offering", 12 => "Chains",
        13 => "Deterrence", 14 => "Affectation", 15 => "Ingratiation", 16 => "Fission",
        17 => "Opportunity", 18 => "Decay", _ => "Wax Seal",
    }
}
pub fn joker_name(id: u8) -> &'static str {
    match id {
        1 => "Frost Crown", 2 => "Bloodrose Crown", 3 => "Crescent Crown", 4 => "Windswept Crown",
        5 => "Pair Crown", 6 => "Trio Crown", 7 => "Mirror Crown", 8 => "Flow Crown", 9 => "Family Crown",
        10 => "Gemini Crown", 11 => "Triple Crown", 12 => "Synergy Crown", 13 => "Consecutive Crown", 14 => "Lineage Crown",
        15 => "Radiatio", 16 => "Wax Collector", 17 => "Silverium Insight", 18 => "Clemency", 19 => "Family Ties",
        20 => "Alliance", 21 => "The Deal", 22 => "Betrayal", 23 => "Austerity", 24 => "Frugality",
        25 => "Commoner's Chronicle", 26 => "Odd Supremacy", 27 => "Even Supremacy", 28 => "Rhythm Crown",
        29 => "Leap of Faith", 30 => "Straight and Narrow", 31 => "Ensemble", 32 => "Elite Privilege",
        33 => "Grand Debut", 34 => "Encore", 35 => "Coronation", 36 => "Cornered Crown",
        37 => "Chaos Crown", 38 => "The Benevolent", 39 => "Chaos Summoner", 40 => "Acquaintances",
        41 => "Fortune Crown", 42 => "Final Throes", 43 => "Professional Quaffer", 44 => "The Lurker",
        45 => "Convergence Crown", 46 => "Wonder Crown", 47 => "Devouring Crown", 48 => "The Privileged",
        49 => "The Fastidious", 50 => "Ouroboros Crown", 51 => "Goodwill Crown", 52 => "Favoured Crown",
        53 => "Streak Crown", 54 => "Twin Crown", 55 => "Double Dealer", 56 => "Solitary Crown",
        57 => "Horned Crown", 58 => "Refreshing Approach", 59 => "Higher Education", 60 => "Diversity Set",
        61 => "Cajoling", 62 => "Complete Set", 63 => "Duality Crown", 64 => "Sacrificial Crown",
        65 => "Thief", 66 => "Spy", 67 => "Assassin", 68 => "Speculator", 69 => "Collector",
        70 => "Miser", 71 => "High Stability", 72 => "Heir Crown", _ => "Informant",
    }
}