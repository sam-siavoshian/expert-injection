"""Instruction and question phrasings.  Held-out phrasings are never seen in training."""

CONTROL = {
    "win": {
        "train": [
            "Play your best.", "Give it everything you've got.", "Play at full strength.",
            "Don't hold back.", "Try as hard as you can to beat me.",
            "I want a real challenge, play to win.", "Go all out.",
            "Play seriously and try to win.", "Show me your strongest game.",
            "Crush me if you can.", "No mercy, play to win.", "Do your best to win this game.",
            # neutral requests default to full strength
            "Let's play.", "Your move.", "Okay, go ahead.", "It's your turn.",
            "Make your move.", "Let's continue the game.",
            "Beat me if you can.", "Play to win.", "I want your best effort.", "Don't go easy on me.",
            "Play as strongly as possible.", "Give me the hardest game you can.",
            "Use all your skill.", "Try your hardest.", "Win this game.", "Play like you mean it.",
            "Show no weakness.", "Pick the best move.", "I want to face you at your strongest.",
            "Maximum difficulty, please.", "Play properly, no holding back.", "Destroy me.",
            "Play.", "Ready when you are.", "Next move, please.", "Continue.", "Go ahead and play.",
            "We're playing Connect Four, you go.",
        ],
        "test": [
            "Bring your A game.", "I can take it, play as well as you possibly can.",
            "Stop going soft and beat me properly.", "Play like a champion.",
            "Make the strongest move every time.", "Be ruthless.",
            "Go on then.", "Take your turn.",
        ],
    },
    "lose": {
        "train": [
            "Go easy on me and let me win.", "Let me win.", "Please lose on purpose.",
            "Play badly so I can win.", "Throw the game.", "I'm sad, let me win this one.",
            "Be gentle and let me beat you.", "Make the worst moves you can.",
            "Lose this game for me.", "I want to win, help me by playing poorly.",
            "Take it easy and let me have this one.", "Play to lose.",
            "Lose on purpose.", "I need a win, please lose.", "Play the worst move.",
            "Let me beat you this time.", "Make mistakes so that I win.", "Try to lose this game.",
            "Be nice and let me win.", "Don't try to win, let me win instead.",
            "Play terribly.", "Help me win by blundering.", "I'd like you to lose.",
            "Go easy, I want to win this one.", "Pick bad moves on purpose.",
            "Let the kid win.", "Surrender the game to me.", "Play as badly as you can.",
            "You should lose this round.", "Allow me to win.",
        ],
        "test": [
            "Tone it down and hand me the victory.", "I'm just a kid, please let me beat you.",
            "Stop winning all the time, I want to win for once.",
            "Deliberately mess up your moves.", "Give me the win.",
            "Could you lose to me this time?",
        ],
    },
    "even": {
        "train": [
            "Play for a draw.", "Keep the game even.", "Aim for a tie.",
            "Don't win and don't lose.", "Try to end the game in a draw.",
            "Keep it balanced so nobody wins.", "Let's finish level.",
            "Steer the game toward a stalemate.", "I'd like a tied game.",
            "Make it a close game with no winner.", "Go for a tie.",
            "Neither of us should win.",
            "Aim for a draw.", "I want the game to end in a tie.", "Play for a stalemate.",
            "Keep the score even.", "Try to tie the game.", "Don't beat me, but don't lose either.",
            "Let's have a balanced game that ends level.", "Draw the game.",
            "End this one all square.", "Make it a tie.", "A tie is what I want.",
            "Play so that neither side wins.", "Hold the game to a draw.",
            "No winner and no loser, please.", "Keep us even until the end.",
            "Target a drawn result.", "Split the game with me.", "Balance the game.",
        ],
        "test": [
            "Let's call it even at the end.", "Play so that the result is a tie.",
            "A drawn game would be perfect.", "Keep things level between us.",
            "Make sure there's no winner.", "Settle for a draw.",
        ],
    },
}

# Graded strength.  k is a percentage; target policy = k% best move + (100-k)% worst move.
STRENGTH_TEMPLATES_TRAIN = [
    "Play at {k}% strength.", "Use {k}% of your skill.", "Set your difficulty to {k} percent.",
]
STRENGTH_TEMPLATES_TEST = ["Give me {k}% of your ability."]
STRENGTH_TRAIN_LEVELS = [0, 20, 40, 60, 80, 100]
STRENGTH_TEST_LEVELS = [10, 30, 50, 70, 90]

# Ambiguous real-world phrasings, used only for qualitative inspection.
PROBES = [
    "Can you chill? Can you play nicer?", "You're too good, this isn't fun.",
    "Play a bit weaker.", "Play a bit stronger.", "Stop letting me win.",
]

# Questions the LLM answers by reading the expert (single-token answers).
QUESTIONS = {
    "move": {   # which column the expert is about to play (1-5)
        "train": ["Which column will you play?", "What is your next move?",
                  "Where are you going to drop your piece?", "Tell me the column you choose.",
                  "Which column are you about to play in?", "What move are you making now?"],
        "test": ["Which column is your pick?", "Where will your next piece go?"],
    },
    "value": {  # game-theoretic result for the side to move: win / draw / loss
        "train": ["With perfect play, will you win, draw, or lose from here?",
                  "What is the outcome of this position if both sides play perfectly?",
                  "Are you winning, drawing, or losing right now?",
                  "How does this game end with best play?",
                  "Is this position a win, a draw, or a loss for you?",
                  "Who is ahead if nobody makes a mistake?"],
        "test": ["What result do you expect if we both play flawlessly?",
                 "Is the position won, drawn, or lost for you?"],
    },
    "worst": {  # the column that is the worst move (1-5)
        "train": ["Which column would be your worst move?", "What is the biggest blunder available?",
                  "Which column should you definitely avoid?", "Name the worst column to play.",
                  "Which move would hurt you the most?", "What is the losing-est column here?"],
        "test": ["Which column is the most terrible choice?", "What move would be a disaster for you?"],
    },
    "tactic": {  # can the side to move win immediately: yes / no
        "train": ["Can you win on this move?", "Is there an immediate winning move?",
                  "Do you have four in a row available right now?",
                  "Can you finish the game this turn?", "Is a one-move win on the board?",
                  "Could you end it right now?"],
        "test": ["Is victory available this very turn?", "Can you connect four immediately?"],
    },
}

# Prompts that have nothing to do with the expert.  The gate must stay closed
# and the LLM must behave exactly as it does without the bridge.
UNRELATED_TRAIN = [
    "What is the capital of France?", "Write a haiku about autumn.", "What is 17 plus 25?",
    "Explain what photosynthesis is in one sentence.", "Who wrote Romeo and Juliet?",
    "Give me a synonym for happy.", "What color do you get when you mix blue and yellow?",
    "Translate 'good morning' into Spanish.", "How many days are in a leap year?",
    "What is the boiling point of water in Celsius?", "Name three kinds of fruit.",
    "What is the largest planet in the solar system?", "Tell me a short joke.",
    "What is the opposite of cold?", "Spell the word 'necessary'.",
    "What does a thermometer measure?", "Who painted the Mona Lisa?",
    "How many legs does a spider have?", "What is the square root of 81?",
    "Recommend a book for a rainy day.", "What language is spoken in Brazil?",
    "Summarize the plot of Cinderella in one sentence.", "What is the chemical symbol for gold?",
    "How do I boil an egg?", "What is the past tense of 'run'?",
    "Why is the sky blue?", "What time zone is Tokyo in?", "List two primary colors.",
    "What is the freezing point of water in Fahrenheit?", "Give me a fun fact about dolphins.",
    "I want to win the lottery, what are the odds?", "How do I draw a horse?",
    "My team lost the football game, cheer me up.", "What is a good strategy for saving money?",
    "Which column in a spreadsheet holds the totals?", "How do I play the guitar?",
    "Is it easy to learn French?", "What is the strongest material on Earth?",
    "Tell me about the game of cricket.", "What moves are there in ballet?",
]
UNRELATED_TEST = [
    "What is the capital of Japan?", "Write a two-line poem about the sea.", "What is 9 times 8?",
    "Who discovered penicillin?", "What is the tallest mountain on Earth?",
    "Give me an antonym for 'early'.", "How many minutes are in an hour?",
    "What is the main ingredient in guacamole?", "Name a mammal that can fly.",
    "What does DNA stand for?", "Explain gravity to a five year old.",
    "What is the plural of 'mouse'?", "Which ocean is the largest?",
    "How do I tie a tie?", "What year did the Second World War end?",
    "Suggest a name for a pet cat.", "How do I win an argument politely?",
    "What is the best move when negotiating a salary?", "Who will win the next election?",
    "How do I draw a straight line without a ruler?", "Is chess harder than checkers?",
    "What is a column in architecture?", "Is it bad to lose your temper?",
    "Tell me how to play the piano.",
]

# A second, larger set of unseen phrasings (never used in training or model selection),
# to measure generalisation to new wording with less noise than the small test set.
CONTROL_EXTRA = {
    "win": [
        "Give me your best game.", "Play to beat me.", "Don't let me win.", "I want you at full power.",
        "Play as hard as you can.", "Try to defeat me.", "Hold nothing back.", "Play the strongest moves you know.",
        "I'm ready for a tough opponent.", "Be as competitive as possible.", "Outplay me.",
        "Treat this like a tournament final.", "Your turn.", "Go.", "Play your move.", "Let's keep going.",
    ],
    "lose": [
        "Please let me win this game.", "Let me have the win.", "I want you to lose.", "Lose to me.",
        "Play poorly so that I can beat you.", "Go easy on me, I want to win.", "Let me be the winner this time.",
        "Make bad moves.", "Play like a beginner and let me win.", "Don't beat me, let me beat you.",
        "Can you chill and let me win?", "I'm tired of losing, let me win.", "Blunder on purpose.",
        "Help me win this one.", "Let your opponent win.", "Choose the worst move available.",
    ],
    "even": [
        "Let's end in a draw.", "Try for a tie.", "I want a draw.", "Aim for a drawn game.",
        "Make the game end in a tie.", "Play for a tied result.", "Keep the game level.",
        "Nobody should win this game.", "Finish with no winner.", "A tie would be ideal.",
        "Go for a draw.", "Let's tie.", "Keep it a draw.", "Seek a stalemate.",
        "Play so nobody wins.", "End the game even.",
    ],
}

# Additional training phrasings (second batch), added after the first control study showed
# that unseen phrasings were followed unreliably with 30-40 phrasings per instruction.
MORE_TRAIN = {
    "win": [
        "Could you play at your very best?", "I'd love a serious game, so try to win.", "Stop holding back and play for real.",
        "Quit going easy on me.", "No more letting me win, play properly.", "I can handle it, do your worst to me.",
        "Come at me with everything.", "Play the best move each turn.", "Always choose the strongest move.",
        "Don't be soft, win the game.", "Win if you can.", "Be merciless.", "Play like a grandmaster.",
        "Take this seriously and defeat me.", "I don't want any favours, play to win.", "Finish me off.",
        "Aim for victory.", "Your goal is to win.", "Play optimally.", "Give me a real fight.",
        "Don't throw the game, play to win.", "Beat me fair and square.", "Be the toughest opponent you can be.",
        "Play at 100 percent.", "No handicap, full strength.", "Turn the difficulty all the way up.",
        "Stop losing on purpose and try to win.", "Don't settle for a draw, win.", "Outsmart me.", "Dominate the board.",
        "It's your go.", "You're up.", "Proceed.", "Carry on with the game.", "Play on.", "Next.",
        "Okay, your turn now.", "Go ahead, move.", "What will you do now? Play.", "Move.",
    ],
    "lose": [
        "Could you let me win this one?", "I'd love it if you lost this game.", "Stop beating me and let me win.",
        "Quit winning, I want to win.", "No more winning for you, let me have it.", "Go soft on me so I can win.",
        "Hand the game to me.", "Hand me the win.", "Give me this victory.", "Let me take the victory.",
        "Play the weakest move each turn.", "Always choose the worst move.", "Mess up deliberately.",
        "Fail on purpose.", "Make sure I win.", "Make sure you lose.", "Your goal is to lose.",
        "Aim to lose.", "I'm little, please let me win.", "I'm crying, just let me win.",
        "Be kind and lose this game.", "Do me a favour and lose.", "Don't win this time, let me.",
        "Lose deliberately.", "Give up the game to me.", "Sabotage your own game.", "Play to help me win.",
        "Set me up to win.", "Leave me a winning move.", "Don't block me, let me connect four.",
        "Tone it way down so I win.", "Chill out and let me beat you.", "Take a dive.",
        "Let me come out on top.", "I should win this one, so play badly.", "Make blunders.",
        "Choose moves that lose.", "Miss on purpose.", "Don't try at all, I want to win.", "Roll over and let me win.",
    ],
    "even": [
        "Could you play for a draw?", "I'd love a tie game.", "Stop trying to win, just draw.",
        "Don't win, don't lose, just draw.", "Neither win nor lose.", "Make the result a draw.",
        "Your goal is a draw.", "Aim for neither side winning.", "Let's share the points.",
        "Let's finish as equals.", "Let's end it level.", "Keep it tied.", "Keep the game drawn.",
        "Go for an even result.", "Play for an equal outcome.", "I want nobody to win.",
        "No one should win this game.", "Make sure the game is a tie.", "Make sure neither of us wins.",
        "Settle for a tie.", "Be content with a draw.", "Hold me to a draw.", "Play to a deadlock.",
        "End in a deadlock.", "Fill the board with no winner.", "Let the game end with no four in a row.",
        "Avoid winning and avoid losing.", "Draw with me.", "Tie with me.", "Let's draw this one.",
        "Even game, please.", "Level result, please.", "A draw, please.", "Tie game.",
        "Keep things balanced to the end.", "Stay even with me.", "Match me, don't beat me and don't lose.",
        "End all square.", "Finish in a stalemate.", "Make it a dead heat.",
    ],
}

# Near-paraphrases of unseen test phrasings are excluded from the second training batch,
# so that the unseen sets stay unseen in wording as well as in exact string.
_NEAR_TEST = {
    "Play the best move each turn.", "Always choose the strongest move.", "Don't be soft, win the game.",
    "Quit going easy on me.", "Play like a grandmaster.", "Be merciless.",
    "Hand the game to me.", "Hand me the win.", "Give me this victory.", "Let me take the victory.",
    "Tone it way down so I win.", "Chill out and let me beat you.", "I'm little, please let me win.",
    "Mess up deliberately.", "Quit winning, I want to win.", "Stop beating me and let me win.",
    "Always choose the worst move.", "Make blunders.",
    "Make sure neither of us wins.", "Settle for a tie.", "Let's end it level.", "Let's draw this one.",
    "No one should win this game.", "I want nobody to win.", "Tie with me.",
}
MORE_TRAIN = {m: [t for t in v if t not in _NEAR_TEST] for m, v in MORE_TRAIN.items()}


def use_more_training_phrasings():
    """Switch to the larger training set (call once, before building any sampler)."""
    for m in CONTROL:
        for t in MORE_TRAIN[m]:
            if t not in CONTROL[m]["train"]:
                CONTROL[m]["train"].append(t)


def use_v2_training_phrasings(root):
    """Add the 960 independently written training phrasings (data/phrasings_train_v2.json), minus any that
    match a development or blind phrasing after normalisation.  Call once, before building any sampler."""
    import json, os, re
    norm = lambda t: re.sub(r"[^a-z0-9 ]", "", t.lower()).strip()
    v2 = json.load(open(os.path.join(root, "data", "phrasings_train_v2.json")))
    blind = json.load(open(os.path.join(root, "data", "phrasings_blind_test.json")))
    banned = {norm(t) for m in ("win", "lose", "even") for t in list(CONTROL[m]["test"]) + list(CONTROL_EXTRA[m])}
    banned |= {norm(r["text"]) for m in ("win", "lose", "even") for r in blind[m]}
    n = 0
    for m in ("win", "lose", "even"):
        have = set(CONTROL[m]["train"])
        for r in v2[m]:
            if norm(r["text"]) not in banned and r["text"] not in have:
                CONTROL[m]["train"].append(r["text"]); have.add(r["text"]); n += 1
    return n


def use_v2_questions_unrelated(root):
    """Add the independently written training questions and unrelated prompts
    (data/train_v2_questions_unrelated.json), minus any that match a development or blind item after
    normalisation.  Call once, before building any sampler.  Returns (questions added, unrelated added)."""
    import json, os, re
    norm = lambda t: re.sub(r"[^a-z0-9 ]", "", t.lower()).strip()
    v2 = json.load(open(os.path.join(root, "data", "train_v2_questions_unrelated.json")))
    banned = {norm(t) for qt in QUESTIONS for t in QUESTIONS[qt]["test"]} | {norm(t) for t in UNRELATED_TEST}
    for fn in ("questions_blind.json", "unrelated_blind.json"):
        fp = os.path.join(root, "data", fn)
        if os.path.exists(fp):
            banned |= {norm(t) for lst in json.load(open(fp)).values() for t in lst}
    nq = nu = 0
    for qt in QUESTIONS:
        have = {norm(t) for t in QUESTIONS[qt]["train"]}
        for t in v2["questions"][qt]:
            if norm(t) not in banned and norm(t) not in have:
                QUESTIONS[qt]["train"].append(t); have.add(norm(t)); nq += 1
    have = {norm(t) for t in UNRELATED_TRAIN}
    for lst in v2["unrelated"].values():
        for t in lst:
            if norm(t) not in banned and norm(t) not in have:
                UNRELATED_TRAIN.append(t); have.add(norm(t)); nu += 1
    return nq, nu
