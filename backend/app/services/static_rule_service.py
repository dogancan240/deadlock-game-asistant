from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from backend.app.schemas.retrieval_schema import RouteInfo


GREETING_ANSWER = (
    "Hello! I can help with Deadlock heroes, items, builds, matchups, patch changes, "
    "objectives, and gameplay decisions. What would you like to ask?"
)
CLARIFICATION_ANSWER = "Which hero are you playing, who are you against, and what stage of the game are you in?"


@dataclass(frozen=True)
class StaticRuleResult:
    answer: str
    route: RouteInfo
    rule_name: str


FAQ_ANSWERS = {
    "deadlock": "Deadlock is a team-based hero shooter/MOBA-style game. I can help explain its heroes, items, builds, matchups, objectives, and gameplay decisions.",
    "lanes": "Lanes are the main paths where teams push with troopers, farm souls, pressure guardians, and create rotations.",
    "souls": "Souls are Deadlock's main in-match economy resource. You earn them through farming, fighting, and objectives, then spend them on items and progression.",
    "heroes": "Heroes are the playable Deadlock characters, each with their own abilities, strengths, weaknesses, and item needs.",
    "items": "Items are purchasable upgrades that change damage, defense, mobility, sustain, utility, and build direction.",
    "laning": "Laning is the early phase where you contest waves, secure and deny souls, trade safely, and prepare rotations.",
    "mid boss": "Mid Boss is a major central objective. Teams usually contest it when they have position, numbers, cooldowns, or lane control.",
    "urn": "The Soul Urn is a map objective that rewards coordinated movement and timing. Contest it only when the route and team position are safe enough.",
    "jungle camps": "Jungle camps are neutral farm sources away from lane. Take nearby camps when wave timing and map safety allow it.",
    "build": "A build is the item and upgrade path you choose for a hero based on role, matchup, phase, and enemy threats.",
    "counter pick": "A counter pick is a hero choice that has tools or matchup advantages against another hero or team style.",
    "scaling": "Scaling describes how a hero, item, or strategy becomes stronger as the match progresses and more souls/items are gained.",
    "teamfight positioning": "Teamfight positioning means standing where your hero can contribute while avoiding unnecessary burst, crowd control, or isolation.",
    "split pushing": "Split pushing means pressuring a side lane away from the main group to force responses or trade objectives.",
    "map control": "Map control means having safer access to waves, camps, objectives, and rotations because your team controls space and information.",
    "objective control": "Objective control means preparing waves, vision, positioning, and cooldowns so your team can take or contest major map objectives.",
    "farm": "Farm means collecting souls and nearby value efficiently while avoiding unsafe fights or rotations.",
    "ganking": "Ganking means rotating to pressure or kill an enemy, usually by using timing, numbers, or surprise.",
    "power spike": "A power spike is a moment when a hero becomes notably stronger, often from an item, ability upgrade, or soul threshold.",
    "sustain": "Sustain is healing, regeneration, lifesteal, or durability that helps a hero stay active longer.",
    "crowd control": "Crowd control means effects that limit enemy actions or movement, such as stuns, slows, silences, roots, or displacement.",
    "burst damage": "Burst damage is high damage delivered quickly, often used to punish exposed or low-health targets.",
    "spirit damage": "Spirit damage is ability-oriented damage and usually interacts with spirit-focused items and defenses.",
    "weapon damage": "Weapon damage is gun or weapon-focused damage and usually interacts with weapon items and bullet defenses.",
    "cooldown reduction": "Cooldown reduction lowers how often abilities or actives can be used, increasing uptime on important tools.",
    "mobility": "Mobility is a hero's ability to move, reposition, chase, escape, or rotate around the map.",
}

GREETING_PATTERNS = {
    "hello",
    "hi",
    "hey",
    "good morning",
    "good evening",
    "can you help me",
    "what can you do",
    "who are you",
    "i need help",
    "start",
    "test",
    "are you working",
    "tell me what you can help with",
    "help",
    "can i ask about deadlock",
    "what is this chatbot",
    "how should i use this bot",
    "give me examples of questions",
    "can you guide me",
    "i am new here",
}

AMBIGUOUS_PATTERNS = {
    "what should i build",
    "is this good",
    "how do i win",
    "what is the best hero",
    "what item should i buy now",
    "should i fight",
    "what should i do next",
    "is my build bad",
    "counter",
    "patch",
    "who is strong",
    "which item is better",
    "help me with lane",
    "i keep dying",
    "i need a build",
    "what changed",
    "what should i max first",
    "what should i buy against them",
    "how to play this matchup",
    "what is meta",
}


class StaticRuleService:
    def check(self, message: str) -> StaticRuleResult | None:
        normalized = normalize_for_rules(message)
        if not normalized:
            return None

        if normalized in GREETING_PATTERNS:
            return StaticRuleResult(
                answer=GREETING_ANSWER,
                route=RouteInfo(query_type="static_rule", rule_name="greeting", answerability="answerable"),
                rule_name="greeting",
            )

        faq_answer = self._faq_answer(normalized)
        if faq_answer is not None:
            return StaticRuleResult(
                answer=faq_answer,
                route=RouteInfo(query_type="static_faq", rule_name="static_faq", answerability="answerable"),
                rule_name="static_faq",
            )

        if normalized in AMBIGUOUS_PATTERNS:
            return StaticRuleResult(
                answer=CLARIFICATION_ANSWER,
                route=RouteInfo(query_type="clarification", rule_name="ambiguous_static", answerability="needs_clarification"),
                rule_name="ambiguous_static",
            )

        return None

    def _faq_answer(self, normalized: str) -> str | None:
        if normalized in {"what is deadlock", "explain deadlock in simple terms", "what kind of game is deadlock"}:
            return FAQ_ANSWERS["deadlock"]
        if normalized == "is deadlock a moba":
            return "Deadlock mixes hero-shooter combat with MOBA-style lanes, farming, items, teamfights, and objectives."
        if normalized == "is deadlock a shooter":
            return "Yes. Deadlock has shooter combat, but it also uses MOBA-style heroes, lanes, souls, items, and objectives."
        if normalized == "how do lanes work in deadlock":
            return FAQ_ANSWERS["lanes"]

        for key, answer in FAQ_ANSWERS.items():
            escaped = re.escape(key)
            if re.fullmatch(rf"what (is|are) (the |a |an )?{escaped}( in deadlock)?", normalized):
                return answer
            if re.fullmatch(rf"what does {escaped} mean( in deadlock)?", normalized):
                return answer
        return None


def normalize_for_rules(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text or "")
    normalized = "".join(char for char in normalized if not unicodedata.combining(char))
    normalized = normalized.casefold()
    normalized = normalized.replace("&", " and ")
    normalized = re.sub(r"[^a-z0-9]+", " ", normalized)
    return re.sub(r"\s+", " ", normalized).strip()
