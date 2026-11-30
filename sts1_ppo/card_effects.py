"""Static card mechanics missing from, or conflated in, native CARD_FACTS.

Columns are keyed by the game's stable CARD_IDS and may be flags, signed
amounts or multipliers. They describe effects the card can cause without
assuming its conditions are currently met.
"""

import numpy as np


# A vertical bar separates IDs containing spaces. Names follow game IDs
# (e.g. "Gash" is Claw, "Lockon" is Bullseye).
CARD_EFFECTS = {
    # Damage, defense and encounter-specific prerequisites.
    'variable_damage': (
        'Blizzard|Body Slam|Brilliance|Mind Blast|Perfected Strike|RitualDagger|Searing Blow|'
        'WindmillStrike|Glass Knife|Gash|Rampage'
    ),
    'variable_hit_count': (
        'Barrage|Bane|BowlingBash|Expunger|Fiend Fire|Finisher|Flechettes|Skewer|Thunder Strike|Whirlwind'
    ),
    'conditional_play': 'Clash|Grand Finale|SignatureMove',
    'conditional_block': 'Auto Shields|Escape Plan|Halt|LikeWater',
    'variable_block': 'Entrench|Perseverance|Reinforced Body|Second Wind|SpiritShield|Stack|Genetic Algorithm',
    'conditional_draw': 'Compile Driver|Dropkick|FTL|Heel Hook|Impatience|InnerPeace|Sanctity',
    'conditional_energy': 'Dropkick|FollowUp|Heel Hook|Sentinel|Sunder|Tactician|Underhanded Strike',
    'energy_from_draw_pile_size': 'Aggregate',
    'energy_from_exhausted_card_cost': 'Recycle',
    'enemy_attack_intent': 'FearNoEvil|Go for the Eyes|Spot Weakness',
    'on_kill': 'Corpse Explosion|Feed|HandOfGreed|LessonLearned|RitualDagger|Sunder',
    'hp_threshold_kill': 'Judgement',
    'permanent_growth': 'Feed|Genetic Algorithm|LessonLearned|RitualDagger',
    'enemy_block_removal': 'Melter',
    'retain_block': 'Barricade|Blur',
    'retaliation': 'Caltrops|Flame Barrier',
    'damage_mitigation': 'Buffer|Ghostly|Wraith Form v2',
    'temporary_enemy_strength_loss': 'Dark Shackles|PiercingWail',
    'poison_applied': 'Bouncing Flask|Corpse Explosion|Crippling Poison|Deadly Poison|Envenom|Noxious Fumes|Poisoned Stab',
    'poison_payoff': 'Bane|Catalyst',
    'existing_vulnerable_payoff': 'Dropkick',
    'existing_weak_payoff': 'Heel Hook',
    # Delayed effects and effects that recur across turns.
    'turn_start_effect': (
        'BattleHymn|Berserk|Biased Cognition|Brutality|Creative AI|DevaForm|Devotion|Fasting2|Infinite Blades|'
        'Hello World|Loop|Machine Learning|Magnetism|Mayhem|Noxious Fumes|Tools of the Trade|Wireheading'
    ),
    'turn_end_effect': 'Burn|Combust|Decay|Doubt|LikeWater|Metallicize|Pride|Regret|Shame|Study|Well Laid Plans|Wraith Form v2|The Bomb|Omega',
    'next_turn_energy': 'Conserve Battery|Doppelganger|Flying Knee|Outmaneuver',
    'next_turn_draw': 'Doppelganger|Predator|Vengeance',
    'next_turn_block': 'Dodge and Roll',
    'next_turn_attack_bonus': 'Phantasmal Killer',
    'echo_first_card_each_turn': 'Echo Form',
    'combat_end_heal': 'Self Repair',
    'ends_turn': 'Conclude|Meditate|Vault',
    'extra_turn': 'Vault',
    # Card economy and archetype enablers/payoffs.
    'cost_reduction': (
        'Blood for Blood|Bullet Time|Chrysalis|Corruption|Distraction|Enlightenment|Establishment|Eviscerate|'
        'Force Field|Forethought|Infernal Blade|Madness|Metamorphosis|SandsOfTime|Setup|Streamline|Swivel|Transmutation|White Noise'
    ),
    'replay_card': 'Amplify|Burst|Double Tap|Echo Form|Omniscience',
    'retrieve_discard': 'All For One|FlurryOfBlows|Headbutt|Hologram|Meditate|Weave',
    'put_discard_card_on_draw_top': 'Headbutt',
    'retrieve_exhaust': 'Exhume',
    'select_from_draw': 'Omniscience|Secret Technique|Secret Weapon|Seek',
    'draw_to_hand_limit': 'Expertise|Scrawl',
    'upgrade_in_combat': 'Apotheosis|Armaments|MasterReality',
    'retain_other_cards': 'Meditate|Undo|Well Laid Plans',
    'adds_status': 'Immolate|Power Through|Reckless Charge|Steam Power|Turbo|Wild Strike',
    'status_curse_payoff': 'Evolve|Fire Breathing',
    'exhaust_payoff': 'Dark Embrace|Feel No Pain|Sentinel',
    'discard_payoff': 'Eviscerate|Reflex|Tactician|Underhanded Strike',
    'gives_shiv': 'Blade Dance|Cloak And Dagger|Infinite Blades|Storm of Steel',
    'shiv_payoff': 'Accuracy',
    'on_power_play': 'Force Field|Heatsinks|Storm',
    'strength_scaling': 'Heavy Blade',
    'stance_change_payoff': 'Adaptation|FlurryOfBlows|MentalFortress',
    'scry_payoff': 'Nirvana|Weave',
    'self_damage_payoff': 'Blood for Blood|Rupture',
    # Defect orb mechanics that were previously represented by "special".
    'orb_count_payoff': 'Barrage|Fission',
    'orb_variety_payoff': 'Compile Driver',
    'frost_history_payoff': 'Blizzard',
    'lightning_history_payoff': 'Thunder Strike',
    'channel_random_orb': 'Chaos',
    'channel_lightning_per_energy': 'Tempest',
    'channel_frost_per_enemy': 'Chill',
    'orb_passive_trigger': 'Loop',
    'dark_passive_trigger': '',
    'lightning_hits_all': 'Electrodynamics',
    'evoke_orb': 'Dualcast|Multi-Cast|Redo',
    'remove_orbs_without_evoking': 'Fission',
    'rechannel_evoked_orb': 'Redo',
    'energy_and_draw_per_orb': 'Fission',
    'lock_on': 'Lockon',
    'unplayable': (
        'AscendersBane|Burn|Clumsy|CurseOfTheBell|Dazed|Decay|Doubt|Injury|Necronomicurse|Normality|'
        'Pain|Parasite|Reflex|Regret|Shame|Tactician|Void|Wound|Writhe'
    ),
}

# Effects whose presence (as opposed to magnitude) changes on upgrade.
UPGRADE_EFFECTS = {
    'Darkness': {'dark_passive_trigger': True},
    'Fission': {'remove_orbs_without_evoking': False, 'evoke_orb': True},
    'ForeignInfluence': {'cost_reduction': True},
}

# Explicit base and upgraded values for effects hidden in "magic" or "special".
NUMERIC_EFFECTS = {
    'poison_multiplier': {'Catalyst': (2, 3)},
    'next_turn_hand_copies': {'Night Terror': (3, 3)},
    'focus_change_per_turn': {'Biased Cognition': (-1, -1)},
    'orb_passive_triggers_at_turn_start': {'Loop': (1, 2)},
    'lightning_on_power_play': {'Storm': (1, 1)},
    'lightning_on_unblocked_attack_received': {'Static Discharge': (1, 2)},
    'energy_per_turn_bonus': {'Berserk': (1, 1)},
    'self_vulnerable': {'Berserk': (2, 1)},
    'energy_change_when_drawn': {'Void': (-1, -1)},
    'dexterity_change_per_turn': {'Wraith Form v2': (-1, -1)},
}

CARD_EFFECT_NAMES = (*CARD_EFFECTS, *NUMERIC_EFFECTS)

# Native CARD_FACTS describes these effects with a generic flag in some rows.
# Use the actual signed change or amount in the existing columns.
FACT_CORRECTIONS = {
    'self_Focus': {'Hyperbeam': (-3, -3), 'Reprogram': (-1, -2)},
    'orb_slots': {'Capacitor': (2, 3)},
}


def card_effect_matrix(card_ids):
    """Return [upgraded, raw card ID, effect] in the native vocabulary order."""
    index = {card_id: i for i, card_id in enumerate(card_ids)}
    columns = {effect: i for i, effect in enumerate(CARD_EFFECT_NAMES)}
    effects = np.zeros((2, len(card_ids), len(columns)), dtype=np.float32)
    for effect, ids in CARD_EFFECTS.items():
        if ids:
            effects[:, [index[card_id] for card_id in ids.split('|')], columns[effect]] = 1
    for card_id, changes in UPGRADE_EFFECTS.items():
        for effect, enabled in changes.items():
            effects[1, index[card_id], columns[effect]] = enabled
    for effect, values in NUMERIC_EFFECTS.items():
        for card_id, amount in values.items():
            effects[:, index[card_id], columns[effect]] = amount
    return effects


def card_features(card_ids, fact_names, facts):
    """Combine corrected native facts with explicit card effects."""
    features = np.concatenate((facts, card_effect_matrix(card_ids)), axis=-1)
    for name, values in FACT_CORRECTIONS.items():
        column = fact_names.index(name)
        for card_id, amount in values.items():
            features[:, card_ids.index(card_id), column] = amount
    return features
