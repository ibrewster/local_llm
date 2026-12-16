import asyncio
import concurrent.futures
import copy
import datetime
import itertools
import json
import logging
import queue
import threading
import time
import random
import re
import traceback

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, cast

from mlx_vlm import generate, stream_generate, sample_utils
import mlx.core as mx

from . import utils, config, local_tools, tts_queue, cache_utils, mcp_client
from .cache_utils import get_cache
from .common import message_text
from .tool_call_parsing import parse_tool_calls
from .utils import inference_worker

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

def gen_goodnight(prompt):
    t0 = time.time()
    logging.info("Goodnight generation beginning")

    message, sampler = _build_goodnight_request(prompt)
    token_queue, _ = submit_inference_job(message, sampler=sampler, priority=True)

    remainder = ""
    body_sentences = []
    sentence_index = 0
    first_sentence = -1
     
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
                tts_queue.put((head.strip(), 0.8, 'af_bella'))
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
        tts_queue.put((body_text, 0.8, 'af_bella'))

    tts_queue.put("__FLUSH__")

    logging.info(f"Got goodnight text in {time.time() - t0}. First sentence in {first_sentence}")

    return

def speak_thread(speak_queue):
    logging.info("Listening for prompts")

    while True:
        try:
            try:
                msg = speak_queue.get(timeout=300) # 5 minutes
            except queue.Empty:
                if not inference_worker.pending_count():
                    run_dummy_inference()
                continue

            if isinstance(msg, tuple):
                if len(msg) == 4:
                    system, prompt, speed, voice = msg
                else:
                    system, prompt = msg
                    speed, voice = 1.1, "af_sarah"
            else:
                system: str|None = None
                prompt: str = msg
                speed, voice = 1.1, "af_sarah"

            if prompt == "QUIT":
                break
            if prompt == "UPDATE":
                run_dummy_inference()
                continue

            ############ Bedtime Message ###################
            if prompt.startswith("It is bedtime"):
                gen_goodnight(prompt)
                continue
            ################################################

            t1=time.time()
            use_thinking = prompt.startswith("/think")
            clean_prompt = prompt.replace("/think", "").strip()

            message = [
                {"role": "user","content": clean_prompt,}
            ]

            if system:
                message = [
                    {"role": "system","content": system}
                ] + message

            try:
                buffer = ""
                opts = asyncio.run(
                    setup_inference(message, thinking=use_thinking)
                )
                thinking_state: dict[str, Any] = {}
                if use_thinking:
                    request_processor = opts.request_processor or opts.processor
                    with utils.tokenizer_lock:
                        formatted_prompt = request_processor.tokenizer.decode(opts.prompt_tokens)
                    if _prompt_starts_in_thinking(formatted_prompt[-64:]):
                        thinking_state["in_thinking"] = True

                token_queue, _ = submit_inference( # Submits to another, dedicated, inference thread
                    opts,
                    sampler=utils.FUN_SAMPLER,
                    max_kv_size=2048,
                    max_tokens=4096,
                    priority=True
                )

                sentence_count = 0
                while True:
                    result = token_queue.get()
                    token_text, token, is_done, err = result
                    if err:
                        logging.error(f"Unable to generate result: {err}")
                        buffer = "I'm sorry, but an error occured. Please check the logs for more information."
                        break

                    content = _strip_thinking_token(token_text, thinking_state, final=is_done)
                    if not content:
                        if is_done:
                            break
                        else:
                            continue
                    buffer += content

                    pattern = utils.sentence_endings_conservative if sentence_count < 2 else utils.paragraph_split
                    matches = list(pattern.finditer(buffer))

                    if matches:
                        last_match = matches[-1]
                        split_point = last_match.end()

                        complete = buffer[:split_point].strip()
                        buffer = buffer[split_point:]

                        if complete:
                            if sentence_count == 0:
                                logging.info(f"Mode: {'Reasoning' if use_thinking else 'Instant'}")
                                logging.info(f"Time to first sentence: {time.time()-t1}")
                            sentence_count += 1
                            logging.debug(complete)
                            tts_queue.put((complete, speed, voice))

                    if is_done: # failsafe, but we shouldn't get here.
                        break

                # Flush remaining text
                if buffer.strip():
                    tts_queue.put((buffer.strip(), speed, voice))
            finally:
                tts_queue.put("__FLUSH__")
                logging.info(f"Completed inference in {time.time() - t1}")
        except Exception as e:
            logging.exception(f"Error in speak thread: {e}")

    logging.info("Prompt processing thread exited")

@dataclass
class InferenceOptions:
    model: Any
    processor: Any
    prompt_tokens: list
    cache: Any
    base_tokens: list
    model_name: str
    images: list | None = None
    request_processor: Any = None

async def setup_inference(
    message: list,
    *,
    tools: list | None = None,
    thinking: bool = False,
    model_info: dict | None = None,
    images: list | None = None
) -> InferenceOptions:
    if model_info is None:
        model_info = utils.loaded_models[config.MAIN_MODEL]
    model = model_info['model']
    processor = model_info['processor']
    request_processor = utils.get_request_processor(model_info)

    cache, unprocessed_tokens, base_tokens = await get_cache(
        model_info, message, tools, thinking, images=images
    )
    cache = copy.deepcopy(cache)
    return InferenceOptions(
        model,
        processor,
        unprocessed_tokens,
        cache,
        base_tokens,
        model_info['name'],
        images,
        request_processor,
    )
    
def submit_inference(
    opts: InferenceOptions,
    *, 
    sampler=None,
    max_kv_size=None,
    max_tokens:int = 256, # Default from mlx-vlm
    loop: asyncio.AbstractEventLoop | None = None,
    priority: bool = False,
    cancel_event: threading.Event | None = None,
) -> tuple[queue.Queue | asyncio.Queue, concurrent.futures.Future]:
    
    token_queue = asyncio.Queue() if loop else queue.Queue()
        
    def put(item):
        if loop:
            loop.call_soon_threadsafe(token_queue.put_nowait, item)
        else:
            token_queue.put_nowait(item)    

    def thread_worker():
        model = opts.model
        processor = opts.processor
        shared_processor = (
            opts.request_processor is None
            or opts.processor is opts.request_processor
        )
        if cancel_event is not None and cancel_event.is_set():
            put(("", None, True, None))
            return
        if shared_processor:
            with utils.tokenizer_lock:
                formatted_prompt = processor.tokenizer.decode(opts.prompt_tokens)
        else:
            formatted_prompt = processor.tokenizer.decode(opts.prompt_tokens)
        cache = opts.cache
        base_tokens = opts.base_tokens
        try:
            with utils.mlx_inference_lock:
                mx.random.seed(int(time.time()))
                gen = stream_generate(
                    model,
                    processor,
                    prompt=formatted_prompt,
                    image=opts.images,
                    sampler=sampler,
                    prompt_cache=cache,
                    max_tokens=max_tokens,
                    max_kv_size=max_kv_size
                )
                if shared_processor:
                    # Fallback when a caller/test shares one processor between
                    # request handlers and the inference worker.
                    with utils.tokenizer_lock:
                        first_response = next(gen)
                    responses = itertools.chain((first_response,), gen)
                else:
                    # Worker owns opts.processor exclusively on the single
                    # Hermes_Thinker thread, so request handlers never block
                    # behind prefill or generation.
                    responses = gen
                for response in responses:
                    if cancel_event is not None and cancel_event.is_set():
                        break
                    put((response.text, response.token, False, None))

                if cancel_event is None or not cancel_event.is_set():
                    cache_utils.dynamic_cache.insert_cache(
                        opts.model_name,
                        base_tokens,
                        cache
                    )
            put(("", None, True, None))

        except Exception as e:
            logging.exception(
                "mlx-vlm stream_generate failed (image_count=%d, prompt_chars=%d)",
                len(opts.images or []),
                len(formatted_prompt),
            )
            put((None, None, True, e))

    future = inference_worker.submit(thread_worker, priority=priority)
    return token_queue, future

def submit_inference_job(
    message: list,
    *,
    tools=None,
    thinking=False,
    sampler=None,
    max_kv_size=None,
    max_tokens:int=256, # Default from mlx-vlm
    loop: asyncio.AbstractEventLoop | None = None,
    priority:bool = False
) -> tuple[queue.Queue | asyncio.Queue, concurrent.futures.Future]:
    opts = asyncio.run(setup_inference(message, tools=tools, thinking=thinking))
    return submit_inference(
        opts,
        sampler=sampler,
        max_kv_size=max_kv_size,
        max_tokens=max_tokens,
        loop=loop,
        priority=priority
    )

def run_dummy_inference():
    """Run the fastest possible inference, just to keep things alive/in ram"""
    for mod_name, mod_info in utils.loaded_models.items():
        model = mod_info['model']
        processor = mod_info['processor']
        shared_processor = (
            mod_info.get('request_processor') is None
            or mod_info.get('request_processor') is processor
        )
        t1 = time.time()

        WARMUP_PROMPT = """
{"domain": "home_automation", "action": "set_device", "entity_id": "light.living_room", "state": "on"} 
Good morning! Today is a clear day with scheduled tasks. Please review the upcoming calendar events and summarize the weather forecast.
"""

        def thread_worker(
            model=model,
            processor=processor,
            shared_processor=shared_processor,
        ):
            with utils.mlx_inference_lock:
                if shared_processor:
                    with utils.tokenizer_lock:
                        generate(
                            model,
                            processor,
                            prompt=WARMUP_PROMPT,
                            max_tokens=1,
                            verbose=False,
                        )
                else:
                    generate(
                        model,
                        processor,
                        prompt=WARMUP_PROMPT,
                        max_tokens=1,
                        verbose=False,
                    )

                mx.synchronize()
        future = inference_worker.submit(thread_worker)
        
        future.result()

        if time.time() - t1 > 10:
            logging.warning(f"Dummy inference for {mod_name} took {time.time() - t1:.2f} seconds, which is quite long. Running a full refresh inference to keep the model warm.")
            full_refresh_model(mod_name, mod_info)

        logging.info(f"Ran keep-alive inference for {mod_name} in {time.time() - t1}")

def full_refresh_model(mod_name, mod_info):
    """Run a full inference to refresh the model in memory. This is more intensive than the dummy, but can help with performance after an extended idle period."""
    model = mod_info['model']
    t1 = time.time()

    def thread_worker():
        with utils.mlx_inference_lock:
            mx.eval(model.parameters())
            mx.synchronize()

    future = inference_worker.submit(thread_worker)
    future.result()

    logging.info(f"Ran full refresh inference for {mod_name} in {time.time() - t1}")

async def _stream_tokens(
    model_info: dict, msg_history: list[dict],
    options: dict, state: dict|None=None,
    tools: list|None = None,
    think: bool = False,
    images: list | None = None,
    priority: bool = False
):
    """
    Yields (token_str, is_done, stats) tuples.
    Runs MLX in a thread to avoid blocking the event loop.
    Adapt this to however your existing pipeline streams tokens.
    """
    if state is None:
        state = {}

    # The Open WebUI task marker changes formatting preferences, not the
    # caller's output budget. Keep per-call changes isolated from later steps.
    options = dict(options)

    t0 = time.time_ns()
    eval_count = 0
    try:
        
        # OpenAI vision requests represent content as text/image parts rather
        # than the string used by Ollama requests.
        if "### task:" in message_text(msg_history[-1].get("content", "")).lower():
            options['temp'] = 0.1
            think = False
            
        opts = await setup_inference(
            msg_history,
            tools=tools,
            thinking=think,
            model_info=model_info,
            images=images,
        )

        sampler = sample_utils.make_sampler(
            temp=options.get("temp", 0.65),
            top_p=options.get("top_p", 0.0),
            top_k=options.get("top_k", 0),
            min_p=options.get("min_p", 0.05),
            xtc_probability=options.get("xtc_probability", 0.5),
            xtc_threshold=options.get("xtc_threshold", 0.1),
        )

        prompt_tokens=opts.prompt_tokens
        tokenizer = (opts.request_processor or opts.processor).tokenizer
        with utils.tokenizer_lock:
            formatted_prompt = tokenizer.decode(prompt_tokens)

        if formatted_prompt.strip().endswith("<think>"):
            yield "<think>\n", False, None

        if "<|channel>" in formatted_prompt:
            yield "<|channel>" + formatted_prompt.rsplit("<|channel>")[1], False, None

        with utils.tokenizer_lock:
            suffix_tokens = tokenizer.encode(formatted_prompt)

        logging.info(f"{len(suffix_tokens)} Tokens encoded")

        available_space = 262144 - len(suffix_tokens) - 100
        safe_max = min(options.get("max_tokens", 64000), available_space)

        full_output_tokens = []
        
        loop = asyncio.get_running_loop()
        token_queue, future = cast(
            tuple[asyncio.Queue, concurrent.futures.Future],
            submit_inference(
                opts,
                sampler=sampler,
                max_tokens=safe_max,
                loop=loop,
                priority=priority,
                cancel_event=options.get("cancel_event"))
        )
        state['future'] = future

        while True:
            result = await token_queue.get()

            text, token, is_done, err = result

            if isinstance(err, Exception):
                # Optional: yield partial + log, then re-raise or swallow
                logging.error("Inference error: %s (%r)", str(err), err)
                logging.error("Inference traceback:\n%s", "".join(
                    traceback.format_exception(type(err), err, err.__traceback__)
                ))
                yield "", True, {"error": str(err) or repr(err)}
                break
            if is_done:
                break

            eval_count += 1
            full_output_tokens.append(token)
            yield text, False, None

        with utils.tokenizer_lock:
            prompt_tokens = tokenizer.encode(formatted_prompt)
        state['context'] = prompt_tokens + full_output_tokens
        state['eval_count'] = len(prompt_tokens)
    except Exception as e:
        logging.exception(f"Unable to generate output ({e})")
        state['context'] = None
        state['eval_count'] = 0

    elapsed = time.time_ns() - t0
    yield "", True, {"eval_count": eval_count, "eval_duration": elapsed}


_THINKING_START_TAGS = ("<think>", "<|channel>")
_THINKING_END_TAGS = ("</think>", "<channel|>")
_SILENCE_TAG_RE = re.compile(r"<\s*silence\s*/?\s*>", re.IGNORECASE)


def _partial_tag_length(text: str, tags: tuple[str, ...]) -> int:
    """Return the length of a suffix that could be the start of a split tag."""
    return max(
        (
            length
            for tag in tags
            for length in range(1, min(len(text), len(tag) - 1) + 1)
            if tag.startswith(text[-length:])
        ),
        default=0,
    )


def _strip_thinking_token(
    token: str, state: dict[str, Any], *, final: bool = False
) -> str:
    """Remove thinking sections from a streamed token.

    The model may emit either ``<think>...</think>`` or the equivalent
    ``<|channel>...<channel|>`` markers. Since either marker can be split
    across tokens, ``state`` retains both whether we are inside a thinking
    section and any suffix that might become a tag when the next token arrives.
    Text outside thinking sections is returned immediately; thinking text and
    marker text are discarded. When ``final`` is true, no incomplete buffered
    marker or thinking section can be emitted.
    """
    pending = state.get("pending_thinking_text", "") + token
    output: list[str] = []

    while pending:
        if state.get("in_thinking", False):
            end_matches = [
                (pending.find(tag), tag)
                for tag in _THINKING_END_TAGS
                if pending.find(tag) != -1
            ]
            if not end_matches:
                # There is no complete end tag yet. Keep only a possible
                # partial tag suffix so it can be completed by the next chunk.
                if final:
                    pending = ""
                else:
                    keep = _partial_tag_length(pending, _THINKING_END_TAGS)
                    pending = pending[-keep:] if keep else ""
                break

            _, tag = min(end_matches)
            # Drop the thinking section through its closing marker, then
            # continue processing in case the same token contains the answer.
            pending = pending[pending.find(tag) + len(tag):]
            state["in_thinking"] = False
            continue

        # Outside a thinking section, preserve normal text and consume any
        # thinking markers that appear before it.
        tag_matches = [
            (pending.find(tag), tag)
            for tag in (*_THINKING_START_TAGS, *_THINKING_END_TAGS)
            if pending.find(tag) != -1
        ]
        if not tag_matches:
            if final:
                output.append(pending)
                pending = ""
            else:
                # Delay a possible partial tag; ordinary text can be emitted
                # immediately, while the suffix waits for the next chunk.
                keep = _partial_tag_length(
                    pending, (*_THINKING_START_TAGS, *_THINKING_END_TAGS)
                )
                if keep:
                    output.append(pending[:-keep])
                    pending = pending[-keep:]
                else:
                    output.append(pending)
                    pending = ""
            break

        index, tag = min(tag_matches)
        output.append(pending[:index])
        pending = pending[index + len(tag):]
        if tag in _THINKING_START_TAGS:
            # Everything following this marker is hidden until an end marker.
            state["in_thinking"] = True

    state["pending_thinking_text"] = pending
    return "".join(output)


def _prompt_starts_in_thinking(formatted_prompt: str) -> bool:
    """Return True if the prompt ends inside an unclosed thinking block."""
    state: dict[str, Any] = {}
    _strip_thinking_token(formatted_prompt, state)
    return state.get("in_thinking", False)


async def generate_stream(stream, model_info, msg_history, options,
                          is_gen=False, tools=None, think=False, images=None,
                          state: dict | None = None):
    t1 = time.time_ns()
    # Ensure state is always a dict; if caller passed None, create one internally
    if state is None:
        state = {}

    for msg in msg_history:
        if not "content" in msg:
            msg["content"] = ""

    model_name = model_info.get("name", config.QUICK_MODEL)

    if stream:
        if utils.cache_lock.locked():
            yield json.dumps({
                "message": {
                    "role": "assistant",
                    "content": "One moment, Captain... systems are currently updating.",
                    "tool_calls": None
                },
                "done": False,
            }) + "\n"

            async with utils.cache_lock:
                pass


    last_remaining_calls = None
    last_cleaned_text = None
    is_ha_request = bool(msg_history) and cache_utils.HA_MARKER in message_text(msg_history[0].get("content", ""))
    silence_detected = False
    emitted_content = False

    for iteration in range(config.MAX_TOOL_CALLS):
        t2 = time.time()
        full_text = ""
        stats = {}
        iteration_state = state if iteration == 0 else {}
        tool_call_detected = False
        silence_detected = False
        emitted_content = False
        buffer = ""
        unicode_buf = ""
        first_token = True
        thinking_state: dict[str, Any] = {}

        # Detect Home Assistant requests for priority queuing
        is_ha = is_ha_request

        try:
            async for token, done, stats in _stream_tokens(
                model_info, msg_history, options, iteration_state, tools=tools, think=think,
                images=images, priority=is_ha
            ):
                if unicode_buf or '\\' in token:
                    unicode_buf += token
                    if len(unicode_buf) >= 6:  # \uXXXX is 6 chars
                        token = re.sub(r'\\u([0-9a-fA-F]{4})', lambda m: chr(int(m.group(1), 16)), unicode_buf)
                        unicode_buf = ""
                    else:
                        continue
    
                if first_token:
                    first_token = False
                    if "thought" in token and not "<|channel>" in token:
                        logging.warning("Missing <|channel>! Prepending")
                        token = "<|channel>" + token

                if not think:
                    token = _strip_thinking_token(token, thinking_state)

                full_text += token

                if tool_call_detected or silence_detected:
                    continue
    
                # On HA requests, briefly hold a leading quote/backtick in case it wraps <silence>
                if is_ha and not emitted_content and not buffer and token and token.strip() in ("'", '"', "`"):
                    buffer = token
                    continue

                # See if we have a tool call or HA silence sentinel. If so, stop streaming.
                if buffer or "<" in token:
                    if not token and not done:
                        continue
                    buffer += token
                    if "<" not in buffer:
                        # Held quote/backtick was not followed by a tag; flush it now
                        token = buffer
                        buffer = ""
                    elif ">" in buffer:
                        if "<tool_call>" in buffer or "<|tool_call>" in buffer:
                            tool_call_detected = True
                            continue
                        elif is_ha and _SILENCE_TAG_RE.search(buffer):
                            silence_detected = True
                            buffer = ""
                            continue
    
                        # Clean up Gemma 4 output
                        elif "<channel|>" in buffer:
                            if think:
                                token = buffer.replace('<channel|>', '</thought>\n')
                            else:                                
                                buffer = re.sub(r'(<\|channel>.*?)?<channel\|>', '', buffer, flags=re.DOTALL)
                                token = buffer
                            buffer = ""
                        elif "<|channel>" in buffer:
                            if think:
                                token = buffer.replace('<|channel>', '<thought>\n')
                                buffer = ""
                            else:
                                continue
                        else:
                            token = buffer
                            buffer = ""
                    else:
                        continue  # still accumulating, don't stream yet
    
                if not tool_call_detected and not silence_detected and stream: # and not done:
                    if not token and not done:
                        continue
                    if done and is_ha and not emitted_content:
                        # Defer empty done chunk so HA receives a valid whitespace-only silent reply below
                        continue
                    if token:
                        emitted_content = True
                    chunk = {
                        "model": model_name,
                        "done": done
                    }
                    if is_gen:
                        chunk["response"] = token
                    else:
                        chunk['message'] =  {"role": "assistant", "content": token}
    
                    line = json.dumps(chunk) + "\n"
                    yield line
        except Exception as e:
            logging.exception(f"Unable to finish response: {e}")
        except asyncio.exceptions.CancelledError:
            logging.warning(f"Request Canceled")

        if not think:
            full_text += _strip_thinking_token("", thinking_state, final=True)

        logging.info(f"Generated response in {time.time() - t2}")
        logging.info(f"Raw Response: {full_text}")

        tool_calls,cleaned_text = parse_tool_calls(full_text)

        if tool_calls is None and "tool_call" in full_text:
            logging.warning(f"Tool call markers found in response but parsing returned None. Raw text: {full_text[:500]}")

        if is_ha and not tool_calls and (
            silence_detected
            or _SILENCE_TAG_RE.search(full_text)
            or not full_text.strip()
        ):
            logging.info("HA silence sentinel or empty reply detected; returning silent response")
            silence_detected = True
            full_text = " "

        if not tool_calls or is_gen:
            break
        
        if think:
            cleaned_text = cleaned_text.replace('<channel|>', '</thought>\n')
            cleaned_text = cleaned_text.replace('<|channel>', '<thought>\n')
        else:
            cleaned_text = re.sub(r'<\|channel>.*?<channel\|>', '', cleaned_text, flags=re.DOTALL)
            cleaned_text = re.sub(r'<think>.*?</think>', '', cleaned_text, flags=re.DOTALL)
            cleaned_text = re.sub(r'<\|?channel\|?>', '', cleaned_text)
            cleaned_text = cleaned_text.strip()

        executed_msgs, remaining_calls = await try_server_tools(tool_calls)

        if remaining_calls:
            last_remaining_calls = remaining_calls
            last_cleaned_text = cleaned_text
            # Forward only what's left
            done = False if executed_msgs else True
            if stream:
                msg = {
                    "model": model_name,
                    "created_at": utils.now_iso(),
                    "message": {
                        "role": "assistant",
                        "content": cleaned_text or "",
                        "tool_calls": remaining_calls,
                    },
                    "done": done,
                }
                if done:
                    msg["done_reason"] = "tool_call"

                yield json.dumps(msg) + "\n"

        if executed_msgs:
            msg_history.append({
                "role": "assistant",
                "content": cleaned_text or "",
                "tool_calls": tool_calls,
            })
            msg_history.extend(executed_msgs)

            if iteration == config.MAX_TOOL_CALLS - 1:
                logging.warning(f"Tool call limit of {config.MAX_TOOL_CALLS} reached")
                msg_history.append({
                    "role": "user",
                    "content": (
                        "Tool call limit reached. You have access to the results already retrieved — "
                        "use them to provide the best answer you can. Do not attempt any further tool calls. "
                        "If the information is incomplete, acknowledge that clearly in your response."
                    )
                })
        else:
            break


    total_time = time.time_ns() - t1
    stats_fields = {
        "model": model_name,
        "done": True,
        "done_reason": "tool_call" if last_remaining_calls else "stop",
        "created_at": utils.now_iso(),
        "eval_count": stats.get("eval_count") if stats else None,
        "eval_duration": stats.get("eval_duration") if stats else None,
        "prompt_eval_count": state.get('eval_count', 0),
        "prompt_eval_duration": 0,
        "total_duration": total_time,
        "load_duration": 0,
    }
    if last_remaining_calls:
        assistant_resp = {
            "role": "assistant",
            "content": last_cleaned_text or "",
            "tool_calls": last_remaining_calls,
        }
    else:
        assistant_resp = {"role": "assistant", "content": full_text}
    if is_gen:
        msg_history.append(assistant_resp)
        new_key = hash(tuple(state.get('context', [])))
        utils.conversation_store[new_key] = msg_history
        if stream:
            if silence_detected and not emitted_content:
                yield json.dumps({"model": model_name, "done": False, "response": " "}) + "\n"
            yield json.dumps({"response": "", **stats_fields}) + "\n"
        else:
            yield json.dumps({"response": full_text, "context": state.get('context', []), **stats_fields}) + "\n"
    else:
        if stream:
            if silence_detected and not emitted_content:
                yield json.dumps({
                    "model": model_name,
                    "done": False,
                    "message": {"role": "assistant", "content": " "},
                }) + "\n"
            yield json.dumps({"message": {"role": "assistant", "content": ""}, **stats_fields}) + "\n"
        else:
            yield json.dumps({"message": assistant_resp, **stats_fields}) + "\n"


async def try_server_tools(tool_calls: list) -> tuple[list[dict], list[dict]]:
    """
    Attempt to execute tool calls using local Python functions or internal MCP client.

    Returns:
        executed: list of {"role": "tool", "content": ...} messages for calls that were executed
                  (successful result, tool-reported error, or execution failure)
        to_forward: list of original tool_call dicts that could not be executed here
                    (unknown tool name only)
    """
    executed = []
    to_forward = []
    if not mcp_client.MCP_CLIENT.available_tools:
        await mcp_client.MCP_CLIENT.list_tools()
    for tc in tool_calls:
        fn = tc.get("function", {})
        tool_name = fn.get("name")
        tool_args = fn.get("arguments", {})
        tool_result_content = None

        if tool_name in local_tools.LOCAL_TOOLS:
            try:
                func = getattr(local_tools, tool_name)
                tool_result_content = await func(**tool_args)
            except Exception as local_exc:
                logging.error(f"Local execution of {tool_name} failed.")
                traceback.print_exc()
                tool_result_content = (
                    f"ERROR: The tool '{tool_name}' failed with an error: {local_exc}\n"
                    f"Please try a different approach or correct your arguments and try again."
                )
        else:
            # MCP tool — if the name isn't in the known tools list, it's likely a
            # dynamic HA-MCP tool, so prepend the HA-MCP prefix for routing.
            mcp_name = tool_name
            if tool_name not in mcp_client.MCP_CLIENT.available_tools and not tool_name.startswith("HA-MCP_"):
                mcp_name = f"HA-MCP_{tool_name}"
                logging.info(f"  Tool '{tool_name}' not in available_tools — trying as '{mcp_name}'")

            try:
                result = await mcp_client.MCP_CLIENT.call_tool(mcp_name, tool_args)
                tool_result_content = "\n".join(
                    block.text for block in result.content
                    if hasattr(block, "text")
                )

                if result.is_error:
                    logging.error(f"Tool {mcp_name} returned error: {tool_result_content}")

            except Exception as e:
                # Transport failure — forward to the client (e.g., Open WebUI may
                # provide the tool) rather than returning an error to the LLM.
                logging.warning(f"MCP tool call failed for '{mcp_name}': {e} — forwarding to client")
                to_forward.append(tc)
                continue

        executed.append({
            "role": "tool",
            "content": tool_result_content or "",
            "tool_call_id": tc.get("id"),
            # "name": name,
        })

    return executed, to_forward
