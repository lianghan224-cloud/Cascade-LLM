"""Freeze original long-context D2 inputs and matching D3 prompts, entirely offline."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil

from .d2_coverage import check_contract
from .practical_campaign import digest, load, save
from .release_d2_evidence import case_check, demand

OLD = "native_gather_sdpa"
NEW = "native_practical_sdpa"
BASE = ("primary", "whole", "p128", "holdout", "dynamic")
SCENES = {"long512": (512,), "long1024": (1024,), "long2048": (2048,), "fresh": (193, 257)}
MODELS = {"llama": "llama", "qwen": "qwen3"}
GENERATED = 8
MIB = 1 << 20

# Original, independent records for five fictional tasks. The opening evidence,
# late evidence and final question always survive. Only whole intervening notes
# can be omitted for a tokenizer-specific length. Each note may appear once.
TASKS = {
    512: (
        "Community garden. Spring field notes.",
        "The south shed holds six sealed trays. Each tray contains twelve paper pots. We also keep a box of loose pots by the sink, outside the tray count.",
        """On the first dry Saturday, Rose and I laid narrow paths between the new beds. We used short planks to mark the edges until the wood chips arrived.
Under the old apple tree, the soil is dark and crumbly. A volunteer found a nest of tiny snails when she moved the slate that covers the drain.
Our neighbors offered two rain barrels from their yard. One leaks at the seam and will become a planter for mint. We put the other beneath the gutter.
There was a small debate about where to grow climbing beans. Children wanted a shaded tunnel they could walk through, so we bent flexible poles over the path.
The brass key to the north gate is back in its drawer. Please bring a pencil for the sign out book because the ink runs in damp weather.
A strip of red cloth now marks every stake at the end of a row. The previous string was hard to see against the gravel in the evening.
We moved the seed exchange indoors after a gust of wind scattered envelopes across the lawn. A few sunflower seeds are still missing.
At tea time a visitor asked about the pear tree. It was planted by the library staff when their building opened, long before the garden had a fence.
The compost crew sorted branches by thickness and saved the straight ones for tomato supports. Smaller twigs went to the insect shelter near the hedge.
Early lettuce is ready for picking. Leave the outer leaves on the plants in the demonstration bed until the drawing class has finished its sketches.
The water cart needs a new handle. A strip of canvas is holding it together for now.
For the open day, each family may take home a small packet of beans. The packets carry a sketch of the mature plant and a note about the best time to sow it.
We borrowed a microscope from the science room to study the fine hairs on the stems of squash plants. A group of children drew what they saw and displayed their work on the fence.
The village shop has agreed to collect clean jars for saving seeds. Anyone leaving a jar should remove the label and make sure the lid is dry.
We painted the gate green.
The west tap is open.
Keep the windows clear.
Please stack the brooms after use.
The spare gloves have dried.
Rabbits returned.
Bring string.
Wear boots.
Visitors may borrow clean tools from the bench.
No deliveries are expected before noon.
The hose reel turns freely again.""",
        "For the school visit we gave away two complete trays from the south shed. The remaining trays are still sealed.",
        "How many pots are left in the sealed trays? Give the number first. My answer is",
        "48", "48 pots because four trays remain and each holds twelve.",
    ),
    1024: (
        "Harbor museum. Notes from the move to the new building.",
        "Mira packed the original tide notebook in a blue case. The red case contains a modern copy of the same notebook. Both cases went to the receiving desk on Monday.",
        """The old reading room faced the water. On clear days visitors could compare the coast in a drawing with the view through the window. We kept photographs of that view for the new exhibition.
One of the heavy wooden cabinets would barely fit through the side entrance. The movers took the doors off the cabinet and wrapped each metal hinge in a piece of old carpet before carrying it upstairs.
A local teacher sent us a collection of classroom maps from the early years of the ferry service. The dotted lines across the bay are imaginary routes proposed by pupils, according to the letter folded inside the last map.
The bell from the passenger pier has lost its rope. A sailor who remembers ringing it as a boy offered to show us the knot once we find a piece of line with the right thickness.
The team testing the audio guide noticed that voices in the ticket hall drowned out the first few words. The sound engineer added a brief pause before each recording and shortened the welcome message.
We received permission to display a family portrait beside the ship model. A cousin identified the woman standing at the rail as the cook rather than the owner, as an earlier caption had suggested.
An apprentice built a shallow cradle for the globe. Its southern half has several paper repairs that could tear if the object were lifted by the brass ring around the middle.
The gift shop donated a roll of plain brown paper for temporary labels. These labels are tied to shelves and never placed directly on objects because the paper has an unusually rough surface.
There is a bench halfway up the main staircase. It came from the waiting room at the railway terminus and still carries a brass plaque asking passengers to leave space for luggage.
Photographs of the winter storms have been arranged by the height of the waves instead of by date. The curator wants visitors to notice how much shelter the outer wall provides on windy days.
A parcel of glass slides arrived from a retired engineer. The handwritten numbers refer to a list of lectures in his personal papers. Until we find the list, the images will be catalogued by subject.
In a box of fishing tools we found a spoon with a handle carved into the shape of a seal. The donor says her father used it to measure ground coffee during long night watches.
The clock above the entrance runs a little fast. Its face cannot be removed without scaffolding, so the mechanic plans to adjust the hands when the painters return to finish the ceiling.
Please leave the blinds down in the textile gallery. The faded flags on loan from the sailing club are especially sensitive to direct sunlight in the late afternoon.
Two volunteers spent the morning pairing boots from the lighthouse collection. Several left boots have no partners. We will display a single example to explain how the soles were reinforced.
A student asked why the harbor in the oldest panorama looks much narrower than it does today. The camera was placed behind a row of warehouses that hid most of the eastern shore.
We made a tracing of the tile pattern on the floor of the customs office. A nearby workshop has agreed to produce samples in three shades of gray for comparison under the gallery lights.
The reading desks each have a ledge for pencils. We ordered softer ones after a researcher pointed out that the old hard leads sometimes tore the thin sheets used for notes.
In the boat shed we discovered a roll of cloth printed with an early design for a passenger ticket. Repeating rows of tiny anchors once helped conductors judge where to tear the strip. A magnifying glass will hang beside the case for children to use.
The research team compared two sets of harbor plans that appeared to disagree about the position of a footbridge. A handwritten amendment on the back of the later sheet explains that the bridge was moved to make room for a larger crane.
At the eastern end of the building a small window looks directly into the repair workshop. The carpenter built a low step so that younger visitors can watch him use the lathe without entering the room.
The ventilation engineer asked us to place a card near the old chart cabinet during the trial period. A faint line of dust appeared along its top edge after a week. The engineer returned to adjust the angle of the vent.
The guide who leads the weekend walks has prepared a route that ends beside the new entrance. She will take the first group around the outside of the building so that they can see the stonework before the exhibition begins.
The ticket printer is now in service.
A new sign marks the accessible entrance.
The cafe closes early on Fridays.
Return borrowed keys before leaving.
Maps are free.
Use both rails.
Please walk.
The rugs have been cleaned.
The staff room is upstairs.
A spare lens is in the metal cupboard.
Labels for the canoe exhibit await approval.
Printing costs came in below the original estimate.
The benches outside have been moved under cover.
A guide will meet the first group at the gate.""",
        "The final transfer slip says the blue case was locked in the Cedar room, the red case in the Maple room. Neither case was opened during the move.",
        "Which room now holds the original tide notebook? Give the room name first. My answer is",
        "Cedar", "Cedar because the original traveled in the blue case.",
    ),
    2048: (
        "Valley radio project. Working papers for the first public listening day.",
        "Each field recording has a permanent code. The dawn chorus from the orchard was assigned code Kestrel. The stream under the mill was assigned code Heron. The station announcements were assigned code Finch.",
        """The project began when an old receiver was found behind the piano in the village hall. A paper dial listed towns that could once be heard after dark. Schoolchildren tried to find the same stations on a modern radio and wrote down what they heard instead.
Our first proposal was to set a microphone in the square and leave it there for a week. The market traders persuaded us to visit each place with a local guide. Their advice led to a much richer collection of stories about everyday sounds.
At the bakery the night shift starts while the streets are still quiet. We recorded the wooden paddle scraping the oven floor and the soft knock a baker makes on the base of a loaf to decide whether it is ready.
The potter works in a converted stable with a low ceiling. Her wheel turns almost silently until she starts shaping a bowl. We had to move the microphone close to her hands to hear the wet clay sliding between her fingers.
In the school yard a group of children demonstrated a skipping game that changes with the seasons. They asked us to record several attempts so that listeners could hear the moment when everyone finally jumped in time.
The market opens before the buses arrive. A porter at the fruit stall can tell which driver has brought the delivery by the way the boxes land on the loading platform. He gave us permission to include his explanation.
On a walk along the old canal we heard a series of sharp clicks from the bank. Our guide lifted a piece of loose bark and showed us the beetles underneath. The clicks stopped as soon as the sunlight reached them.
A retired signal worker brought a wooden instrument that once stood beside his desk. Its bell uses separate rhythms for different kinds of traffic. He wrote out a short demonstration and marked the pauses in pencil.
The dance group preferred to rehearse without an audience. They let us place a recorder under a chair near the stage and returned it after practice with a note explaining why the second dance ended in laughter.
Our visit to the clock repair shop had to wait until the owner could clear a safe path between the benches. The room contains dozens of clocks, but only a few are wound at the same time to keep the noise manageable.
The mason let two apprentices demonstrate the difference between a sharp chisel and a blunt one. We asked them to strike pieces of the same stone so that the material would stay constant throughout the demonstration.
A row of cottages above the river shares a narrow courtyard. On laundry day the pulleys on the clotheslines make a high whistle. One resident remembers hearing it from her bedroom whenever she stayed home from school.
There was an unexpected delay at the glass studio. The artist had changed the schedule to avoid the hottest part of the afternoon. We spent the spare hour interviewing the gardener who looks after the plants outside.
People who live near the forest can often hear branches rubbing together in a strong wind. Our guide tied a ribbon around one tree to help us find it again when the weather changed. We removed the ribbon after the second visit.
During the village parade the band paused outside the smallest house on the route. A former drummer lives there and likes to tap the window in answer to the beat. The exchange is easiest to hear through headphones.
The librarian remembers a time when every returned book was stamped by hand. She found a working stamp in a desk drawer and used a stack of discarded envelopes to show us how quickly the dates could be changed.
At the wool workshop we tried recording the loom from opposite sides of the room. The first position captured the rhythm of the pedals. The second made it possible to follow the shuttle from one end of the frame to the other.
A volunteer from the bicycle club took us to the top of the longest hill. We left a recorder beside the road and rode past it in small groups. A little bell at the end of the last take belongs to a child on a scooter.
When rain kept us indoors, several families brought kitchen utensils to the hall. We invited visitors to guess which object had made each sound before lifting a cloth to reveal the collection on the table.
The earliest interviews were recorded in a large room with bare walls. After hearing the echo we moved the chairs closer together and hung heavy curtains around the corner where the speakers sat.
A photographer made portraits of the people who contributed sounds. Each sitter chose an object to hold. One carpenter brought a worn wooden ruler and explained that he had carried it on every job since his first day at work.
The valley has several local names for the same stretch of road. We have printed all of them on the visitor map after checking the spelling with residents at both ends of the route.
Our first public workshop was devoted to editing. Participants could shorten a clip by moving two paper markers along a printed waveform. A technician then played their chosen section so they could hear what had changed.
One listener suggested an activity for people who prefer to explore the recordings without headphones. We built a small wooden platform above a speaker so that low sounds can be felt through the soles of the feet.
The exhibition tables came from a restaurant that closed last winter. We sanded the edges and covered the tops with dark fabric to make the pale instruction cards easier to read under the overhead lamps.
A group of students tested the route through the hall using borrowed wheelchairs. They found a tight corner beside the entrance. Moving the welcome desk to the far wall gave everyone enough space to turn.
We will keep a quiet room open beside the main exhibition. It has a view of the garden and a shelf of illustrated guides. A volunteer will check the water jug and the supply of clean cups every hour.
The local paper asked for a short preview of the collection. We chose a sequence of footsteps crossing several different surfaces and let the reporter try to identify the places from the sound alone.
Our sound engineer has prepared a test track for the morning team. A voice moves from left to right while a steady tone plays behind it. The track ends with a request to turn the volume back down.
Each listening desk has a green button for starting a clip and a white button for repeating it. During testing we found that the white buttons were difficult to see against the light wood, so we added a dark border.
A volunteer will take written comments from visitors who would rather speak than fill out a form. These notes will be read back to the speaker before being placed in the collection box.
The old post office has agreed to lend us a display cabinet for letters from former residents. Several writers describe sounds that vanished when the factories closed. Their memories will be shown beside photographs of the buildings.
We have set aside an hour before opening for contributors and their families. The hall is usually busy by lunchtime and some of the older participants prefer to listen before the first coach arrives.
The bus stop outside the hall is temporarily closed for repairs. Visitors arriving from the south should get off at the church and follow the footpath past the allotments. The signs are visible from both directions.
A local printer offered to make tickets on thick card left over from a wedding order. The card has a narrow silver edge. We will keep one unused ticket in the project folder as a sample.
The final meeting ended with a discussion about future recordings. Several people would like to collect winter sounds, especially the way snow changes the noise of traffic on the road above the school.
After closing, the borrowed benches will go straight back to the sports club. The van can take only half of them at once. A member of the evening team has offered to stay until the second trip is complete.
An evening class has offered to translate the captions into several languages spoken in the valley. The translator working on the farming interviews came to the hall to inspect a tool whose local name was missing from the dictionary.
Our first attempt to display the sound map used pins and cotton thread. Several visitors caught their sleeves on the thread, so a student painted the routes on a sheet of clear plastic that sits just above the map.
A recording made at the old quarry contains a long stretch of silence. The quarry manager asked us to leave it intact because the pause was the only part of the day when every machine stopped together.
The person who opened the village cinema for us wanted to record the sound of the projector starting. Its original motor no longer turns, but a mechanic was able to move the film by hand and demonstrate the rhythm of the mechanism.
Two children from the local nursery helped choose pictures for the controls. Both understood that a small drawing of an ear marked a listening point, but neither recognized the symbol we had chosen for a microphone.
The day before the opening we tested the electric kettle in the kitchen while the main hall was full of equipment. A loose switch caused a faint click on the nearest speaker. The caretaker replaced the switch before the next test.
Visitors who wish to contribute a recording of their own can leave a description at the desk. The team will contact them after the exhibition to arrange a visit and discuss how the material may be used.
The village council asked whether a copy of the finished collection could be kept at the library. We agreed to provide a listening copy along with a printed list of contributors who have consented to public access.
The caretaker checked the spare batteries yesterday.
The lift is working again.
Water is free.
Doors open early.
Keep receipts.
Bring headphones.
Visitors may ask for a printed transcript.
Large print signs are available on request.
The storage cupboard has a new lock.
A volunteer will collect the empty cases on Sunday.
All cables have been marked with colored tape.
There is room for coats behind the welcome desk.
The hall also has a covered entrance for rainy days.
We left a clean notebook beside the box of comment cards.
The folk club offered to look after the displays on the final afternoon. Several members have worked with the equipment before and can show visitors how to find a recording using the printed map.
A box in the lobby contains spare batteries for the portable sets. Put used cells in the smaller container with the lid so they can be taken to the recycling center.""",
        "The final program assigns each code to a listening desk. Finch plays at Birch, Kestrel plays at Willow, and Heron plays at Pine. The printed program supersedes the rehearsal layout.",
        "Which desk should a visitor choose to hear the dawn chorus from the orchard? Give the desk name first. My answer is",
        "Willow", "Willow because the orchard recording carries the code Kestrel.",
    ),
    193: (
        "Parcel office. Instructions for the evening clerk.",
        "A violin case arrived with a label for train number forty. A signed correction moved it to train number fifty, leaving its original seat reservation unchanged.",
        """The station porter left his handcart by the ticket window. One wheel needs oil before the morning deliveries.
A passenger collected a wool scarf from the lost property counter and signed the register in green ink.
The waiting room has a new clock.
Please lock both cupboards before leaving.
Two envelopes arrived by bicycle.
The east window sticks.
The receipt book is full.
Keep the floor dry.
Check the latch.
Mind the step.
The brass bell is for urgent collections.
The timetable in the lobby was replaced yesterday.
A cleaner found a pair of glasses under a bench.
Our messenger returns at sunset.
Tea is ready.
The key to the left luggage office hangs beside the telephone.
Mail goes out at dawn.""",
        "Train number forty leaves from platform three. Train number fifty leaves from platform seven. Signed corrections take priority over labels.",
        "To which platform should the porter take the violin case? Give the number in words first. My answer is",
        "seven", "seven because the signed correction sends it on train fifty.",
    ),
    257: (
        "Theater wardrobe. Dress rehearsal handover.",
        "We began with twenty identical silver buttons in the sewing box. The tailor stitched four buttons onto each of three jackets. None of the spare buttons left the room.",
        """The lead actor tried on a wool coat and asked us to shorten the sleeves. We marked the cuffs with chalk and hung the coat near the mirror.
There are velvet scraps on the cutting table for anyone who needs to test the new machine. Use the same thread that you plan to use on the finished costume.
The stage manager delivered a note about the final scene. The dancers will enter from the garden door, so the long capes must be moved to that side of the stage.
The hat rack is full.
Hang scarves on the rail.
The iron is cool.
Leave the ribbon uncut.
We found the missing buckle.
Only soft shoes are allowed backstage.
A tray of sandwiches is waiting downstairs.
The laundry arrived late.
Check pockets.
Fold carefully.
Doors close quietly.
The green curtain is ready.
All alterations are listed on the notice board.
The wardrobe assistant will collect the costumes after the final curtain.
Allow time for quick changes.
The sewing machine has a new needle.""",
        "One jacket was withdrawn before the show. We removed all its silver buttons and put them back in the sewing box. The other jackets were left alone.",
        "How many silver buttons are now in the sewing box? Give the number first. My answer is",
        "12", "12 buttons remain because two jackets still use eight.",
    ),
}


def text_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def ids_hash(ids):
    return text_hash(json.dumps(ids, separators=(",", ":")))


def encode(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False)


def decode(tokenizer, ids):
    return tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)


def prompt(tokenizer, target):
    title, first, body, last, question, answer, explanation = TASKS[target]
    notes = body.splitlines()
    # Each paragraph terminates at the same blank line. Use measured token
    # costs to choose a subsequence preserving the original order.
    def render(indices):
        return "\n\n".join([title, first, *(notes[i] for i in indices), last, question])
    base = len(encode(tokenizer, render(())))
    remaining = target - base
    choices = {0: ()}
    for i in range(len(notes)):
        extra = len(encode(tokenizer, render((i,)))) - base
        for n, used in tuple(choices.items()):
            if n+extra <= remaining:
                choices.setdefault(n+extra, used+(i,))
    demand(remaining in choices, f"cannot fit complete paragraphs to {target} tokens")
    selected = choices[remaining]
    text = render(selected)
    tokens = encode(tokenizer, text)
    demand(len(tokens) == target and decode(tokenizer,tokens) == text, "prompt length or round trip")
    windows = {tuple(tokens[i:i+16]) for i in range(target-15)}
    demand(len(windows)==target-15, "repeated 16-token passage")
    combined = encode(tokenizer, text+" "+explanation)
    forced = combined[target:target+GENERATED-1]
    demand(combined[:target]==tokens and len(forced)==GENERATED-1, "teacher boundary")
    continuation = decode(tokenizer,forced)
    demand(continuation.lstrip().startswith(answer) and decode(tokenizer,tokens+forced)==text+continuation,
           "teacher prefix does not carry answer")
    source = dict(prompt_text=text, prompt_sha256=text_hash(text), prompt_ids_sha256=ids_hash(tokens),
                  prompt_length=target, retained_note_indices=selected,
                  evidence=[first,last], question=question, expected_answer=answer,
                  reference_completion=explanation, forced_text=continuation,
                  forced_ids_sha256=ids_hash(forced))
    return tokens, forced, source


def workspace(context, config):
    """C8 aligns causal suffixes to the entire prefix even for its Decode reservation.

    For these cases context >= aggregate query budget, so the bound uses
    q=total_q=context. Mirror C8's GatherSDPAPrefillBackend for both manifests.
    """
    h, k = config["num_attention_heads"], config["num_key_value_heads"]
    d = config.get("head_dim") or config["hidden_size"]//h
    demand((h,k,d)==(32,8,128), "expected the pinned 8B attention geometry")
    explicit = context*((4*k+6*h)*d+24+context)
    bound = (explicit + max(256*1024, (explicit+3)//4)
             + context*(22*h*d+16*h*context))
    return bound, 64*((bound+64*MIB-1)//(64*MIB))


def build(scene, template, config, tokenizer):
    lengths = SCENES[scene]
    width = len(lengths)
    context = max(lengths)+GENERATED
    demand(context <= config["max_position_embeddings"], "context exceeds model")
    chunk = 256//width
    pages = width*((context+15)//16)
    limits = dict(max_active=width, max_batch_requests=width, max_batch_tokens=width*chunk,
                  prefill_chunk_tokens=chunk, page_size=16, page_count=pages, max_context_tokens=context)
    required, reserved = workspace(context,config)
    controls = dict(template["limits"], max_active=width, max_batch_size=width,
                    max_queued=max(width,template["limits"].get("max_queued",8)),
                    page_size=16, page_count=pages, prefill_chunk_tokens=chunk)
    native = dict(template["native"], max_context=context, prefill_batch_tokens=width*chunk,
                  workspace_mib=max(reserved,template["native"]["workspace_mib"]))
    entry = dict(template,limits=controls,native=native)
    requests, notes = [], []
    for i, target in enumerate(lengths):
        ids, forced, source = prompt(tokenizer,target)
        requests.append(dict(id=str(i),prompt_ids=ids,forced_ids=forced))
        notes.append(dict(source,id=str(i)))
    flags = dict(required_widths=[width],require_chunked_prefill=True,require_cross_page=True)
    if width>1:
        flags.update(require_multi_prefill=True, require_q1_suffix=True)
    case = dict(schema="cascade.d2.case.v1",case_id=scene,panel="boundary",limits=limits,
                assertions=flags,requests=requests)
    case_check(case,config["vocab_size"])
    workload = dict(schema="cascade.d3.workload.v1", requests=[
        dict(id=r["id"], input_ids=r["prompt_ids"], max_new_tokens=GENERATED) for r in requests])
    source = dict(schema="cascade.practical.source.v1",scene=scene,
                  purpose="independent_holdout" if scene=="fresh" else "long_context",
                  origin="original fictional field records, plain text, no chat template or special tokens",
                  answer_use="Human review reference only. No automatic correctness verdict.",
                  c8_square_workspace_bytes=required, requests=notes)
    return entry,case,workload,source


def fingerprint(value):
    return text_hash(json.dumps(value,sort_keys=True,separators=(",", ":"),allow_nan=False))


def tokenizer_identity(root, inventory, expected):
    # Reconstruct the same config + weights + tokenizer binding as entry_manifest.
    # The GPU campaign separately rehashes the actual weight shards.
    pins = {}
    for line in inventory.read_text(encoding="utf8").splitlines():
        if line.strip():
            value, name = line.split()
            key = Path(name)
            if key.parent == Path(root.name):
                demand(key.name not in pins, "duplicate checkpoint pin")
                pins[key.name] = value
    index = root/"model.safetensors.index.json"
    config_sha = digest(root/"config.json")
    demand(config_sha == pins.get("config.json") and digest(index)==pins.get(index.name),
           "checkpoint metadata differs from frozen inventory")
    mapping = load(index)["weight_map"]
    shards = {k:v for k,v in pins.items() if k.endswith(".safetensors")}
    demand(shards and set(shards)==set(mapping.values()), "weight shard inventory")
    files = ("tokenizer.json","tokenizer_config.json","special_tokens_map.json","added_tokens.json",
             "vocab.json","merges.txt","tokenizer.model","chat_template.jinja","chat_template.json",
             "generation_config.json")
    paths = [root/f for f in files]+sorted((root/"chat_templates").glob("*.jinja"))
    hashes = {f.relative_to(root).as_posix():digest(f) for f in paths if f.is_file()}
    weights = fingerprint(dict(weight_map=mapping,shards=shards))
    demand("tokenizer.json" in hashes and
           fingerprint(dict(weights=weights,config=config_sha,tokenizer=fingerprint(hashes)))==expected,
           "tokenizer differs from frozen checkpoint")
    return hashes


def local_tokenizer(root):
    import transformers
    import tokenizers
    tok = transformers.AutoTokenizer.from_pretrained(str(root),local_files_only=True,
                                                      trust_remote_code=False,use_fast=True)
    demand(tok.is_fast, "require local fast tokenizer")
    return tok, dict(tokenizer_class=type(tok).__name__, transformers=transformers.__version__,
                     tokenizers=tokenizers.__version__)


def write_scene(dest, entry, case, workload, source):
    dest.mkdir(parents=True)
    save(dest/"case.json",case)
    save(dest/"workload.json",workload)
    case_sha = digest(dest/"case.json")
    width = case["limits"]["max_batch_requests"]
    entries = {}
    for prefix, profile in (("",NEW),("c8-",OLD)):
        filename = dest/(prefix+"entry.json")
        save(filename,dict(entry,profile=profile))
        entries[profile] = digest(filename)
        contract = dict(schema="cascade.d2.capacity.v1", mode="fixed_chunks",case_sha256=case_sha,
                        entry_sha256=entries[profile],prefill_peak=width,decode_peak=width)
        check_contract(case,contract,case_sha,entries[profile])
        save(dest/(prefix+"contract.json"),contract)
    seal = dict(case_sha256=case_sha, workload_sha256=digest(dest/"workload.json"), entry_sha256=entries)
    save(dest/"source.json",dict(source,**seal))
    return seal


def prepare(frozen, sha256, out):
    frozen = frozen.resolve(strict=True)
    demand(digest(frozen/"inputs.json")==sha256, "wrong input suite digest")
    inventory = load(frozen/"inputs.json")
    expected = {f"{model}/{scene}/case.json" for model in MODELS for scene in BASE}
    demand({k for k in inventory if k.endswith("/case.json")}==expected, "expected ten original scenes")
    for key, value in inventory.items():
        path = frozen/key
        demand(not Path(key).is_absolute() and ".." not in Path(key).parts
               and path.resolve().is_relative_to(frozen) and digest(path)==value, "input drift: "+key)
    demand(not out.resolve().is_relative_to(frozen), "use a separate output directory")
    out.mkdir(parents=True,exist_ok=False)
    for key, value in inventory.items():
        dest = out/key
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(frozen/key,dest)
        demand(digest(dest)==value,"changed copy: "+key)

    index = dict(schema="cascade.practical.extended.v1", parent_sha256=sha256,
                 generator_sha256=digest(Path(__file__)),models={})
    for model, kind in MODELS.items():
        base = out/model
        template = load(base/"p128"/"entry.json")
        require_same = ("checkpoint","checkpoint_sha256","profile")
        originals = set()
        for scene in BASE:
            path = base/scene
            entry = load(path/"entry.json")
            demand(entry["profile"]==NEW and all(entry[k]==template[k] for k in require_same)
                   and load(path/"c8-entry.json")==dict(entry,profile=OLD), "base profile mismatch")
            case = load(path/"case.json")
            for prefix in ("","c8-"):
                check_contract(case,load(path/(prefix+"contract.json")),
                               digest(path/"case.json"),digest(path/(prefix+"entry.json")))
            originals.update(tuple(r["prompt_ids"]) for r in case_check(case))
        root = Path(template["checkpoint"]).resolve(strict=True)
        hashes = tokenizer_identity(root,out/"weights.sha256",template["checkpoint_sha256"])
        cfg = load(root/"config.json")
        demand(cfg["model_type"]==kind, "wrong model")
        tokenizer, versions = local_tokenizer(root)
        data = index["models"][model] = dict(checkpoint_sha256=template["checkpoint_sha256"],
            tokenizer_files=hashes, **versions, scenes={})
        for scene in SCENES:
            entry,case,workload,source = build(scene,template,cfg,tokenizer)
            for r in case["requests"]:
                ids = tuple(r["prompt_ids"])
                demand(ids not in originals,"reused prompt")
                originals.add(ids)
            source.update(model=model,checkpoint_sha256=template["checkpoint_sha256"],
                          tokenizer_sha256=fingerprint(hashes))
            data["scenes"][scene] = write_scene(base/scene,entry,case,workload,source)
        demand(tokenizer_identity(root,out/"weights.sha256",template["checkpoint_sha256"])==hashes,
               "tokenizer changed during freeze")
    save(out/"long-inputs.json", index)
    files = {p.relative_to(out).as_posix():digest(p) for p in sorted(out.rglob("*")) if p.is_file()}
    save(out/"inputs.json",files)
    return digest(out/"inputs.json")


def main():
    p = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("action",choices=("prepare",))
    p.add_argument("--frozen",type=Path,required=True)
    p.add_argument("--sha256",required=True)
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    print(prepare(args.frozen,args.sha256,args.out))


if __name__ == "__main__":
    main()
