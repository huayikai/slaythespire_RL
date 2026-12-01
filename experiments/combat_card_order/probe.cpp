#include <array>
#include <cstdint>
#include <iostream>

#include "combat/Actions.h"
#include "env/Env.h"

using sts::CardId;
using sts::CardInstance;
using sts::env::Env;

bool checkKnownTop() {
    Env first;
    first.reset(42, 0);
    auto battle = first.gc;
    battle.screenState = sts::ScreenState::BATTLE;
    battle.info.encounter = sts::MonsterEncounter::JAW_WORM;
    if (!first.resetPractice(battle, 42)) return false;

    auto &cards = first.bc.cards;
    cards.moveToDiscardPile(CardInstance(CardId::STRIKE_RED));
    cards.moveToDiscardPile(CardInstance(CardId::DEFEND_RED));
    auto second = first;

    // Resolve the same two Headbutt selections in opposite orders.
    first.bc.chooseHeadbuttCard(0);
    first.bc.chooseHeadbuttCard(0);
    second.bc.chooseHeadbuttCard(1);
    second.bc.chooseHeadbuttCard(0);

    std::array<float, sts::env::OBS_SIZE> firstObs{}, secondObs{};
    std::array<std::uint8_t, sts::env::N_ACTIONS> firstMask{}, secondMask{};
    first.observe(firstObs.data());
    second.observe(secondObs.data());
    first.mask(firstMask.data());
    second.mask(secondMask.data());

    return firstObs == secondObs && firstMask == secondMask
        && first.bc.cards.popFromDrawPile().id == CardId::DEFEND_RED
        && second.bc.cards.popFromDrawPile().id == CardId::STRIKE_RED;
}

CardId firstDrawAfterShuffle(sts::BattleContext &battle, std::uint64_t seed, CardId first, CardId second) {
    battle.cards.moveToDiscardPile(CardInstance(first));
    battle.cards.moveToDiscardPile(CardInstance(second));
    battle.shuffleRng = sts::Random(seed);
    sts::Actions::EmptyDeckShuffle().actFunc(battle);
    return battle.cards.popFromDrawPile().id;
}

bool checkShuffle() {
    constexpr int seeds = 4096;
    constexpr auto strike = CardId::STRIKE_RED;
    constexpr auto defend = CardId::DEFEND_RED;
    int different = 0;
    int strikeFirst = 0;
    int strikeSecond = 0;
    sts::BattleContext firstBattle, secondBattle;
    for (int seed = 0; seed < seeds; ++seed) {
        firstBattle.cards.drawPile.clear();
        secondBattle.cards.drawPile.clear();
        const auto first = firstDrawAfterShuffle(firstBattle, seed, strike, defend);
        const auto second = firstDrawAfterShuffle(secondBattle, seed, defend, strike);
        different += first != second;
        strikeFirst += first == strike;
        strikeSecond += second == strike;
    }
    std::cout << "Different next card with paired shuffle seeds: " << different << '/' << seeds << '\n';
    std::cout << "Strike first across seeds: " << strikeFirst << " vs " << strikeSecond
              << " out of " << seeds << '\n';
    return different == seeds;
}

int main() {
    const bool knownTop = checkKnownTop();
    std::cout << "Equal public observation and mask, different known top card: "
              << (knownTop ? "yes" : "no") << '\n';
    const bool shuffle = checkShuffle();
    return knownTop && shuffle ? 0 : 1;
}
