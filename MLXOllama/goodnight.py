import datetime
import logging
import random
import re
import time

from functools import lru_cache

from mlx_vlm import sample_utils


alaskan_content = {
    "Alaskan Animals": [
        ("Grizzly Bear", "a massive brown bear often found fishing for salmon"),
        ("Grey Wolf", "a social apex predator that hunts in the vast wilderness"),
        ("Moose", "the largest member of the deer family with massive palmate antlers"),
        ("Bald Eagle", "a white-headed bird of prey common along the coast"),
        ("Orca", "the black-and-white 'killer whale' found in Alaskan fjords"),
        ("Caribou", "the arctic deer known for long-distance migrations"),
        ("Lynx", "a silent feline with tufted ears and large paws for snow"),
        ("Humpback Whale", "a massive marine mammal known for breaching and singing"),
        ("Dall Sheep", "a white, thin-horned sheep found on high mountain ridges"),
        ("Wolverine", "a small but incredibly fierce and solitary forest predator"),
        ("Musk Ox", "a prehistoric-looking herbivore with long, shaggy hair"),
        ("Sea Otter", "a furry marine mammal that floats on its back in kelp forests"),
        ("Puffin", "a colorful sea bird with a bright orange beak"),
        ("Walrus", "a heavy marine mammal with long ivory tusks"),
        ("Arctic Fox", "a small fox whose coat turns white in the winter"),
        ("Steller Sea Lion", "a massive, roaring pinniped found on rocky haul-outs"),
        ("Snowshoe Hare", "a rabbit whose fur changes color with the seasons"),
        ("Ptarmigan", "the state bird of Alaska, known for its feathered feet"),
        ("Beluga Whale", "a small, white whale found in the Cook Inlet"),
        ("Porpoise", "a fast-swimming black and white marine mammal"),
        ("Marmot", "a large ground squirrel found in rocky alpine areas"),
        ("Sitka Black-tailed Deer", "a small deer native to the rainforests of Southeast"),
        ("Mountain Goat", "a sure-footed white climber of the steep coastal peaks"),
        ("Harbor Seal", "a common, spotted seal often seen resting on ice floes"),
        ("Porcupine", "a slow-moving rodent covered in sharp defensive quills")
    ],
    "Alaskan Lifestyle Object": [
        ("Ulu", "a curved knife with a caribou antler handle used for subsistence"),
        ("Totem Pole", "a tall cedar monument carved with ancestral figures"),
        ("Birchbark Canoe", "a lightweight traditional Athabascan river vessel"),
        ("Lever-action Rifle", "a rugged firearm used for hunting and protection in the bush"),
        ("Atkuk", "a heavy sea-otter fur parka built for extreme arctic cold"),
        ("Mukluks", "traditional boots made of sealskin and decorated with beadwork"),
        ("Walrus Harpoon", "a historical hunting tool with a hand-carved ivory tip"),
        ("Baleen Basket", "a rare vessel woven from whale baleen with an ivory finial"),
        ("Bentwood Visor", "a wooden hunting hat carved to shield the eyes from sea glare"),
        ("Qiviut Scarf", "a garment made from the incredibly soft underwool of the musk ox"),
        ("Kuspuk", "a hooded Alaskan overshirt, often with a bright floral pattern"),
        ("Berry Basket", "a sturdy container made of woven birch bark for harvesting"),
        ("Gutskin Parka", "a traditional waterproof raincoat made from seal or bear intestines"),
        ("Moose-hide Mittens", "heavy winter gloves tanned from moose skin and beaded"),
        ("Dog Sled", "a wooden transport frame with ash runners for winter travel"),
        ("Soapstone Carving", "a heavy stone sculpture of a breaching whale or arctic animal"),
        ("Tlingit Bracelet", "a silver cuff carved with raven, eagle, or wolf crests"),
        ("Halibut Hook", "a large V-shaped hook carved from cedar and yew wood"),
        ("Dentalium Necklace", "jewelry made from white tusk-shaped sea shells"),
        ("Cradleboard", "a traditional wooden frame for carrying an infant on the back"),
        ("Snow Goggles", "walrus ivory with narrow slits to prevent snow blindness"),
        ("Spruce-root Hat", "a finely woven conical hat used in the rainy coastal regions"),
        ("Tináa", "a Tlingit ceremonial copper shield representing high status"),
        ("Taliq", "strips of dried, smoked salmon used as a staple food"),
        ("Qayaq", "a traditional driftwood-frame skin boat for maritime hunting"),
        ("Snowshoes", "large wooden frames with rawhide webbing for walking on deep drifts"),
        ("Devil's Club Salve", "a medicinal ointment made from the bark of a thorny tundra plant"),
        ("Spirit Mask", "a ceremonial whalebone mask adorned with raven feathers"),
        ("Oosik", "a polished and often carved walrus baculum bone"),
        ("Xtratuf Boots", "neoprene boots known as the unofficial footwear of coastal Alaska"),
        ("Labret", "a traditional lip ornament made of polished stone or bone"),
        ("Birch Syrup", "a sweet, earthy syrup tapped from local birch trees"),
        ("Salmon-skin Sewing Kit", "a pouch made of dried fish leather used for needlework"),
        ("Quillwork Vest", "a garment decorated with dyed porcupine quills"),
        ("Caribou Sleeping Mat", "a warm, thick hide used for bedding in winter camps"),
        ("Button Blanket", "a ceremonial wool robe decorated with mother-of-pearl buttons"),
        ("Cribbage Board", "a folk-art game board carved from a walrus ivory tusk"),
        ("Gold Nugget Pendant", "jewelry featuring raw gold found in Alaskan rivers"),
        ("Hudson Bay Tea", "dried leaves of the Labrador Tea plant used for brewing"),
        ("Baleen Tool", "a specialized scraper used for working with whale baleen"),
        ("Moose-antler Rack", "a functional wall hanger made from shed moose antlers"),
        ("Inupiaq Yo-yo", "two sealskin balls on a string used for traditional games"),
        ("Qulliq", "a traditional semi-circular stone oil lamp for heat and light"),
        ("Dance Fan", "a feathered or fur-trimmed fan used in traditional dancing"),
        ("Sinew Thread", "strong, traditional cordage made from animal tendons"),
        ("Fireweed Clip", "a modern hair accessory modeled after the purple tundra flower"),
        ("Fox Tail Hat", "a warm winter hat featuring a long arctic fox tail"),
        ("Lichen-dyed Blanket", "a wool blanket colored with dyes made from tundra moss"),
        ("Copper Earrings", "hand-hammered jewelry reflecting ancient metalworking"),
        ("Float Plane Model", "a miniature de Havilland Beaver or bush plane")
    ]
}

WEEKLY_STYLES = {
    "Monday": (
        "A gentle goodnight litany inspired by classic repetitive bedtime picture books such as Goodnight Moon. "
        "Build the ENTIRE poem around a series of simple, affectionate goodnights to familiar Alaskan things. "
        "Sustain the same repetitive structure from the first line to the last. "
        "Use short, plainspoken lines, repeated sentence patterns, playful noun pairings, "
        "and occasional internal rhyme or alliteration. Make the repetition feel "
        "comfortingly ritualistic, as though the whole world is being tucked into bed."
    ),

    "Tuesday": (
        "A tiny woodland bedtime story with a beginning, a small event, and a peaceful "
        "ending. Feature one or two gentle northern animals, such as a fox, hare, owl, "
        "or red squirrel, doing something recognizable and endearing before settling "
        "down for the night. Use concrete actions, simple dialogue or character-like "
        "observations, and couplets whose rhymes emerge naturally from the story. "
        "Let the SPECIAL_ITEM become a small, meaningful part of the animals' evening."
    ),

    "Wednesday": (
        "A dreamy, celestial lullaby full of wonder, as if the sleeping world is floating "
        "through a quiet, star-filled universe. Favor unusual but understandable metaphors, "
        "personification, soft consonants, and imagery of drifting, floating, glowing, "
        "and turning slowly. Let ordinary Fairbanks details become quietly magical, "
        "without introducing actual fantasy creatures or events. Use fluid, lyrical lines "
        "that feel weightless, while preserving clear end-rhymes and a sleepy cadence."
    ),

    "Thursday": (
        "A cozy, homespun bedtime poem centered on the reassuring details of an "
        "Alaskan home settling down for the night. Use tactile and sensory imagery "
        "appropriate to the season: the hush of blankets, the creak of timber, the "
        "glow of a lamp, the scent of supper, or the cool evening air drifting "
        "through an open window. Favor familiar household objects, gentle "
        "personification, and sturdy, conversational rhyming couplets. Make the "
        "SPECIAL_ITEM feel as though it belongs naturally in this comfortable, "
        "lived-in world."
        ),

    "Friday": (
        "A hushed, contemplative poem in which the landscape gradually settles "
        "into stillness. Let the language itself feel quiet and unhurried, using "
        "spare vocabulary, short whisper-soft lines, deliberate pauses, and soft "
        "sounds such as s, sh, and f. Draw imagery from the actual season and "
        "weather: snow settling on branches, summer leaves barely stirring, "
        "rain pattering on rooftops, or mist fading over the trees. Let the scene "
        "grow progressively quieter, with fewer actions and a sense that the "
        "whole landscape is holding its breath. Keep the rhymes gentle and "
        "unshowy; avoid bouncy nursery-rhyme rhythms. Give the approaching "
        "weekend a subtle feeling of release and rest."
        ),

    "Saturday": (
        "A peaceful northern traveler's bedtime ballad, told by or about a weary but "
        "contented traveler or musher reaching a safe resting place beside a "
        "river or along a trail. Include a few concrete details of the journey: "
        "footsteps, sled runners, bundled gear, distant spruce, the fading trail "
        "behind, etc. Use steady, measured couplets with a walking rhythm and a hint of "
        "traditional folk-song simplicity. Let the journey gradually give way to stillness, "
        "shelter, and the satisfaction of having arrived."
    ),

    "Sunday": (
        "A musical, flowing lullaby in which the northern breeze seems to sing the "
        "world to sleep. Use recurring phrases, gentle refrains, flowing vowel sounds, "
        "subtle alliteration, and lines that rise and fall like a slow melody. Personify "
        "the wind, spruce branches, distant river, and night air as a quiet choir "
        "settling down for the week. Make the cadence especially soothing and songlike, "
        "with soft, predictable rhymes and a final phrase that feels like the last note "
        "of a lullaby fading into silence."
    ),
}

_GOODNIGHT_ANIMAL_CATEGORY = "Alaskan Animals"
_GOODNIGHT_MAX_ANIMAL_STREAK = 2
_GOODNIGHT_MAX_OTHER_STREAK = 6
_GOODNIGHT_BOUNDARY_COOLDOWN = 15
_GOODNIGHT_SHUFFLE_MAX_ATTEMPTS = 2000


def _has_disallowed_goodnight_streak(
    sequence: list[tuple[str, str, str]],
    *,
    max_animal_streak: int = _GOODNIGHT_MAX_ANIMAL_STREAK,
    max_other_streak: int = _GOODNIGHT_MAX_OTHER_STREAK,
) -> bool:
    """Return True if any category exceeds its consecutive-day streak limit."""
    run_category: str | None = None
    run_length = 0
    for category, _, _ in sequence:
        if category == run_category:
            run_length += 1
        else:
            run_category = category
            run_length = 1
        limit = (
            max_animal_streak
            if category == _GOODNIGHT_ANIMAL_CATEGORY
            else max_other_streak
        )
        if run_length > limit:
            return True
    return False


def _enforce_goodnight_boundary_cooldown(
    deck: list[tuple[str, str, str]],
    rng: random.Random,
    forbidden_start: set[tuple[str, str]],
    forbidden_end: set[tuple[str, str]],
    cooldown: int,
) -> None:
    """Swap boundary slots in-place so items don't repeat soon across cycles."""
    if cooldown <= 0:
        return
    n = len(deck)
    for i in range(cooldown):
        if (deck[i][0], deck[i][1]) in forbidden_start:
            candidates = [
                j
                for j in range(cooldown, n)
                if (deck[j][0], deck[j][1]) not in forbidden_start
                and (j < n - cooldown or (deck[i][0], deck[i][1]) not in forbidden_end)
            ]
            if candidates:
                j = rng.choice(candidates)
                deck[i], deck[j] = deck[j], deck[i]

    for i in range(n - cooldown, n):
        if (deck[i][0], deck[i][1]) in forbidden_end:
            candidates = [
                j
                for j in range(0, n - cooldown)
                if (deck[j][0], deck[j][1]) not in forbidden_end
                and (j >= cooldown or (deck[i][0], deck[i][1]) not in forbidden_start)
            ]
            if candidates:
                j = rng.choice(candidates)
                deck[i], deck[j] = deck[j], deck[i]


@lru_cache(maxsize=8)
def _goodnight_cycle_deck(
    cycle: int,
    pool: tuple[tuple[str, str, str], ...],
) -> tuple[tuple[str, str, str], ...]:
    """Build a deterministic shuffled deck for a single cycle of all items.

    Even cycles depend only on their own seed. Odd cycles peek at the adjacent
    even cycles so both streak limits and repeat cooldowns hold across every
    cycle boundary in O(1) depth without persisting state to disk.
    """
    n = len(pool)
    cooldown = min(_GOODNIGHT_BOUNDARY_COOLDOWN, n // 4)
    tail_window = max(_GOODNIGHT_MAX_ANIMAL_STREAK, _GOODNIGHT_MAX_OTHER_STREAK)
    rng = random.Random(f"goodnight-shuffle-v1:{cycle}")

    if cycle % 2 == 0:
        prev_tail: list[tuple[str, str, str]] = []
        next_head: list[tuple[str, str, str]] = []
        forbidden_start: set[tuple[str, str]] = set()
        forbidden_end: set[tuple[str, str]] = set()
    else:
        prev_deck = _goodnight_cycle_deck(cycle - 1, pool)
        next_deck = _goodnight_cycle_deck(cycle + 1, pool)
        prev_tail = list(prev_deck[-tail_window:])
        next_head = list(next_deck[:tail_window])
        forbidden_start = (
            {(cat, name) for cat, name, _ in prev_deck[-cooldown:]}
            if cooldown > 0
            else set()
        )
        forbidden_end = (
            {(cat, name) for cat, name, _ in next_deck[:cooldown]}
            if cooldown > 0
            else set()
        )

    deck = list(pool)
    for _ in range(_GOODNIGHT_SHUFFLE_MAX_ATTEMPTS):
        deck = list(pool)
        rng.shuffle(deck)
        if cycle % 2 == 1:
            _enforce_goodnight_boundary_cooldown(
                deck, rng, forbidden_start, forbidden_end, cooldown
            )
        if not _has_disallowed_goodnight_streak(prev_tail + deck + next_head):
            return tuple(deck)

    return tuple(deck)


def _pick_goodnight_item(
    today: datetime.date,
    content: dict[str, list[tuple[str, str]]] | None = None,
) -> tuple[str, str, str]:
    """Deterministically pick (category, item, description) for a calendar date.

    Uses a stateless shuffle bag over all items uniformly (1/N per cycle),
    avoiding 3+ consecutive animals (or 7+ consecutive objects) and preventing
    quick repeats across cycle boundaries.
    """
    source = alaskan_content if content is None else content
    pool = tuple(
        (category, item_name, item_description)
        for category, items in source.items()
        for item_name, item_description in items
    )
    cycle, index = divmod(today.toordinal(), len(pool))
    deck = _goodnight_cycle_deck(cycle, pool)
    return deck[index]


def _build_goodnight_request(prompt):
    now = datetime.datetime.now()
    current_month = now.strftime("%B")
    day_of_year = now.timetuple().tm_yday

    category_pick, item_pick, item_description = _pick_goodnight_item(now.date())
    logging.info(f"Selected category for goodnight content: {category_pick}")

    today_name = now.strftime("%A")
    style_pick = WEEKLY_STYLES[today_name]

    logging.info(f"Selected item for goodnight content: {item_pick} - {item_description}")

    dynamic_info = f"""
### INPUT DATA
SPECIAL_ITEM = {item_pick}
ITEM_DESCRIPTION = {item_description}
The day of the year is: {day_of_year}
CURRENT_MONTH = {current_month}
POEM_STYLE = {style_pick}
-------------------"""

    message = [
        {"role": "system","content": "###BEDTIME###",},
        {"role": "user","content": prompt + dynamic_info,}
    ]

    sampler = sample_utils.make_sampler(
        temp=0.95,
        top_p=0.92
    )

    return message, sampler

def gen_goodnight(prompt, sound="default"):
    from . import tts_queue
    from .worker import submit_inference_job

    t0 = time.time()
    logging.info("Goodnight generation beginning")

    message, sampler = _build_goodnight_request(prompt)
    token_queue, _ = submit_inference_job(message, sampler=sampler, priority=True)

    remainder = ""
    body_sentences = []
    sentence_index = 0
    first_sentence = -1
    sound_sent = False
     
    while True:
        result = token_queue.get()
        text, token, is_done, err = result
        if err:
            logging.error(f"Unable to generate result: {err}")
            remainder = "I'm sorry, but I was unable to generate a goodnight poem. Check the logs for more information."
            break        
        
        remainder += text
        if '\n' in remainder:
            head, *tail = remainder.split('\n')

            if sentence_index == 0:
                first_sentence = time.time() - t0
            if sentence_index < 2:
                if head.strip():
                    tts_msg = {"text": head.strip(), "speed": 0.8, "voice": "af_bella"}
                    if not sound_sent and sound:
                        tts_msg["sound"] = sound
                        sound_sent = True
                    tts_queue.put(tts_msg)
            else:
                body_sentences.append(head)
            sentence_index += 1

            remainder = "\n".join(tail) # Handles empty automatically
            
        if is_done:
            break

    if remainder.strip():
        body_sentences.append(remainder)
        body_text = "\n".join(body_sentences)
        body_text = re.sub(r'(?<!\n)\n(?!\n)', ' ', body_text)
        tts_msg = {"text": body_text, "speed": 0.8, "voice": "af_bella"}
        if not sound_sent and sound:
            tts_msg["sound"] = sound
            sound_sent = True
        tts_queue.put(tts_msg)

    tts_queue.put("__FLUSH__")

    logging.info(f"Got goodnight text in {time.time() - t0}. First sentence in {first_sentence}")

    return
